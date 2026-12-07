# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Modified for LoopViM integration.

import resource
import time
from collections import deque
from copy import deepcopy
from dataclasses import dataclass
from queue import Empty, Full, Queue
from threading import Condition, Event, Lock, Semaphore, Thread
from typing import Any, Iterator, Optional

import torch
from accelerate.data_loader import DataLoaderAdapter, DataLoaderStateMixin
from accelerate.state import GradientState
from accelerate.utils import send_to_device
from torch.utils.data import Dataset, Sampler
from torch.utils.data._utils.pin_memory import pin_memory as pin_memory_batch

from dvlt.common.constants import DataField


@dataclass(frozen=True)
class SampleParallelRequest:
    """One dataset request tagged with its position in a logical batch."""

    sample_request: tuple
    batch_id: int
    position: int
    batch_size: int


@dataclass(frozen=True)
class SampleParallelResult:
    """Processed sample plus the logical-batch metadata needed for assembly."""

    request: SampleParallelRequest
    sample: Any


@dataclass(frozen=True)
class BoundedChunkRequest:
    """A contiguous subset of one logical batch processed by one worker."""

    sample_requests: tuple[Any, ...]
    batch_id: int
    chunk_id: int
    chunk_count: int
    start_position: int
    batch_size: int


@dataclass
class BoundedChunkResult:
    """Worker-collated tensors plus their logical-batch location."""

    request: BoundedChunkRequest
    batch: Any


@dataclass(frozen=True)
class _AssemblyFailure:
    error: BaseException


@dataclass
class _PendingLogicalBatch:
    expected_size: int
    samples: dict[int, Any]


@dataclass
class _ReusableBatchLease:
    batch_id: int
    batch: dict[Any, Any]
    slot: "_ReusableBatchSlot"
    assembly_time: float
    chunk_count: int


@dataclass
class _PendingChunkBatch:
    batch_size: int
    chunk_count: int
    slot: "_ReusableBatchSlot"
    received_chunks: set[int]
    started_at: float


_ASSEMBLY_COMPLETE = object()
_SAMPLE_PARALLEL_MIN_NOFILE = 131_072
_BOUNDED_ASSEMBLER_GRACEFUL_SHUTDOWN_TIMEOUT = 60.0
_BOUNDED_ASSEMBLER_FORCED_SHUTDOWN_TIMEOUT = 30.0


def _ensure_sample_parallel_open_file_limit(minimum: int = _SAMPLE_PARALLEL_MIN_NOFILE) -> None:
    """Raise the per-rank FD limit before multiprocessing workers are created."""

    soft_limit, hard_limit = resource.getrlimit(resource.RLIMIT_NOFILE)
    if soft_limit >= minimum:
        return
    if hard_limit < minimum:
        raise RuntimeError(
            "sample_parallel requires RLIMIT_NOFILE >= "
            f"{minimum}, but this process has soft={soft_limit}, hard={hard_limit}. "
            "Raise the hard limit or use data.train_loader_mode=batched."
        )
    try:
        resource.setrlimit(resource.RLIMIT_NOFILE, (minimum, hard_limit))
    except OSError as exc:
        raise RuntimeError(
            f"Failed to raise RLIMIT_NOFILE from {soft_limit} to {minimum} for sample_parallel loading"
        ) from exc


class SampleParallelDataset(Dataset):
    """Delegate tagged requests to an existing map-style dataset."""

    def __init__(self, dataset: Dataset):
        self.dataset = dataset

    def __len__(self) -> int:
        return len(self.dataset)

    def __getitem__(self, request: SampleParallelRequest) -> SampleParallelResult:
        if not isinstance(request, SampleParallelRequest):
            raise TypeError(f"Expected SampleParallelRequest, got {type(request).__name__}")
        try:
            sample = self.dataset[request.sample_request]
        except Exception as exc:
            raise RuntimeError(
                f"Failed to load logical batch {request.batch_id} scene "
                f"{request.position}/{request.batch_size} with request {request.sample_request!r}"
            ) from exc
        return SampleParallelResult(request=request, sample=sample)


class LogicalBatchItemSampler(Sampler[SampleParallelRequest]):
    """Flatten and optionally interleave logical batches into scene requests."""

    def __init__(self, logical_batch_sampler: Sampler, logical_batch_lookahead: int = 1):
        if logical_batch_lookahead < 1:
            raise ValueError(f"logical_batch_lookahead must be >= 1, got {logical_batch_lookahead}")
        self.logical_batch_sampler = logical_batch_sampler
        self.logical_batch_lookahead = logical_batch_lookahead

    def __iter__(self) -> Iterator[SampleParallelRequest]:
        logical_batches = iter(self.logical_batch_sampler)
        next_batch_id = 0

        while True:
            window: deque[tuple[int, Any]] = deque()
            for _ in range(self.logical_batch_lookahead):
                try:
                    batch = next(logical_batches)
                except StopIteration:
                    break
                if len(batch) == 0:
                    raise RuntimeError(f"Logical batch {next_batch_id} is empty")
                window.append((next_batch_id, batch))
                next_batch_id += 1

            if not window:
                return

            # Round-robin requests across the bounded window. A slow scene in
            # one batch can then overlap CPU/IO work from later batches, while
            # the assembler below still exposes batches in sampler order.
            max_batch_size = max(len(batch) for _, batch in window)
            for position in range(max_batch_size):
                for batch_id, batch in window:
                    if position >= len(batch):
                        continue
                    yield SampleParallelRequest(
                        sample_request=batch[position],
                        batch_id=batch_id,
                        position=position,
                        batch_size=len(batch),
                    )

    def __len__(self) -> int:
        # This is only an estimate for dynamic batching. The public loader reports
        # logical-batch length instead of exposing this flattened item count.
        return len(self.logical_batch_sampler)


class LogicalBatchChunkSampler(Sampler[BoundedChunkRequest]):
    """Split logical batches into bounded contiguous chunks."""

    def __init__(
        self,
        logical_batch_sampler: Sampler,
        *,
        chunks_per_batch: int,
        logical_batch_lookahead: int,
    ) -> None:
        if chunks_per_batch < 1:
            raise ValueError(f"chunks_per_batch must be >= 1, got {chunks_per_batch}")
        if logical_batch_lookahead < 1:
            raise ValueError(f"logical_batch_lookahead must be >= 1, got {logical_batch_lookahead}")
        self.logical_batch_sampler = logical_batch_sampler
        self.chunks_per_batch = int(chunks_per_batch)
        self.logical_batch_lookahead = int(logical_batch_lookahead)

    @staticmethod
    def _split_batch(batch: list[Any], batch_id: int, chunks_per_batch: int) -> list[BoundedChunkRequest]:
        batch_size = len(batch)
        if batch_size == 0:
            raise RuntimeError(f"Logical batch {batch_id} is empty")

        chunk_count = min(batch_size, chunks_per_batch)
        base_size, remainder = divmod(batch_size, chunk_count)
        chunks = []
        start = 0
        for chunk_id in range(chunk_count):
            chunk_size = base_size + int(chunk_id < remainder)
            stop = start + chunk_size
            chunks.append(
                BoundedChunkRequest(
                    sample_requests=tuple(batch[start:stop]),
                    batch_id=batch_id,
                    chunk_id=chunk_id,
                    chunk_count=chunk_count,
                    start_position=start,
                    batch_size=batch_size,
                )
            )
            start = stop
        return chunks

    def __iter__(self) -> Iterator[BoundedChunkRequest]:
        logical_batches = iter(self.logical_batch_sampler)
        next_batch_id = 0

        while True:
            window: deque[list[BoundedChunkRequest]] = deque()
            for _ in range(self.logical_batch_lookahead):
                try:
                    batch = list(next(logical_batches))
                except StopIteration:
                    break
                window.append(self._split_batch(batch, next_batch_id, self.chunks_per_batch))
                next_batch_id += 1

            if not window:
                return

            max_chunks = max(len(chunks) for chunks in window)
            for chunk_id in range(max_chunks):
                for chunks in window:
                    if chunk_id < len(chunks):
                        yield chunks[chunk_id]

    def __len__(self) -> int:
        return len(self.logical_batch_sampler)


class BoundedChunkDataset(Dataset):
    """Load and collate one bounded scene chunk inside a worker."""

    def __init__(self, dataset: Dataset, collate_fn) -> None:
        self.dataset = dataset
        self.collate_fn = collate_fn

    def __len__(self) -> int:
        return len(self.dataset)

    def __getitem__(self, request: BoundedChunkRequest) -> BoundedChunkResult:
        if not isinstance(request, BoundedChunkRequest):
            raise TypeError(f"Expected BoundedChunkRequest, got {type(request).__name__}")

        samples = []
        for offset, sample_request in enumerate(request.sample_requests):
            try:
                samples.append(self.dataset[sample_request])
            except Exception as exc:
                position = request.start_position + offset
                raise RuntimeError(
                    "Bounded loader worker failed while loading "
                    f"batch_id={request.batch_id}, chunk={request.chunk_id}/{request.chunk_count}, "
                    f"position={position}/{request.batch_size}, request={sample_request!r}"
                ) from exc

        try:
            batch = self.collate_fn(samples)
        except Exception as exc:
            raise RuntimeError(
                "Bounded loader worker failed while collating "
                f"batch_id={request.batch_id}, chunk={request.chunk_id}/{request.chunk_count}, "
                f"start={request.start_position}, size={len(request.sample_requests)}"
            ) from exc
        return BoundedChunkResult(request=request, batch=batch)


def _identity_collate(value):
    """Keep automatic batching disabled for sample-parallel loading."""

    return value


def _field_name(key: Any) -> str:
    return key.value if isinstance(key, DataField) else str(key)


_SPATIAL_FIELD_CHANNELS = {
    DataField.IMAGES.value: 3,
    DataField.DEPTHS.value: 1,
    DataField.WORLD_POINTS.value: 3,
    DataField.WORLD_RAYS.value: 6,
    DataField.POINT_MASKS.value: 1,
}
_FRAME_FIELD_ELEMENTS = {
    DataField.IDS.value: 1,
    DataField.ORIGINAL_SIZES.value: 2,
    DataField.EXTRINSICS_C2W.value: 16,
    DataField.INTRINSICS.value: 9,
}
_SAMPLE_TENSOR_FIELDS = {
    DataField.IS_SYNTHETIC.value,
    DataField.METRIC_SCALE.value,
    DataField.SCALE_FACTOR.value,
}
_METADATA_FIELDS = {
    DataField.SEQ_NAME.value,
    "_dvlt_train_sample_profile",
}


class _ReusableBatchSlot:
    """Fixed-capacity pinned storage for one standard DVLT logical batch."""

    def __init__(
        self,
        slot_id: int,
        *,
        max_frames: int,
        max_batch_elements: int,
        max_spatial_elements: int,
        pin_memory: bool,
    ) -> None:
        self.slot_id = int(slot_id)
        self.max_frames = int(max_frames)
        self.max_batch_elements = int(max_batch_elements)
        self.max_spatial_elements = int(max_spatial_elements)
        self.pin_memory = bool(pin_memory and torch.cuda.is_available())
        self.state = "free"
        self.cuda_event = None
        self._storage: dict[str, torch.Tensor] = {}
        self._storage_keys: dict[str, Any] = {}
        self._tensor_views: dict[str, torch.Tensor] = {}
        self._metadata: dict[str, list[Any]] = {}
        self._expected_fields: set[str] | None = None
        self._written_positions: list[bool] = []
        self._batch_size = 0

    def _capacity_for(self, name: str) -> int:
        if name in _SPATIAL_FIELD_CHANNELS:
            return self.max_spatial_elements * _SPATIAL_FIELD_CHANNELS[name]
        if name in _FRAME_FIELD_ELEMENTS:
            return self.max_frames * _FRAME_FIELD_ELEMENTS[name]
        if name in _SAMPLE_TENSOR_FIELDS:
            return self.max_batch_elements
        raise RuntimeError(
            f"bounded_reusable does not support tensor field {name!r}; "
            "use data.train_loader_mode=batched for a custom batch schema"
        )

    def begin(self, batch_size: int) -> None:
        if self.state != "free":
            raise RuntimeError(f"Reusable buffer slot {self.slot_id} is {self.state}, expected free")
        if batch_size <= 0 or batch_size > self.max_batch_elements:
            raise RuntimeError(
                f"Logical batch has {batch_size} elements, but reusable slot capacity is "
                f"{self.max_batch_elements}; use batched loader or increase the configured capacity"
            )
        self.state = "assembling"
        self.cuda_event = None
        self._tensor_views.clear()
        self._metadata.clear()
        self._expected_fields = None
        self._written_positions = [False] * batch_size
        self._batch_size = batch_size

    def _prepare_tensor(self, key: Any, value: torch.Tensor) -> torch.Tensor:
        name = _field_name(key)
        output_shape = (self._batch_size, *value.shape[1:])
        required = self._batch_size * value[0].numel()
        capacity = self._capacity_for(name)
        if required > capacity:
            raise RuntimeError(
                f"Field {name!r} requires {required} elements for shape {output_shape}, "
                f"but reusable slot capacity is {capacity}"
            )

        storage = self._storage.get(name)
        if storage is None:
            storage = torch.empty(capacity, dtype=value.dtype, pin_memory=self.pin_memory)
            self._storage[name] = storage
        elif storage.dtype != value.dtype:
            raise RuntimeError(f"Field {name!r} changed dtype from {storage.dtype} to {value.dtype} in reusable buffer")
        self._storage_keys[name] = key
        view = storage[:required].view(output_shape)
        self._tensor_views[name] = view
        return view

    def write_chunk(self, request: BoundedChunkRequest, batch: dict[Any, Any]) -> None:
        if self.state != "assembling":
            raise RuntimeError(f"Reusable buffer slot {self.slot_id} is {self.state}, expected assembling")
        if request.batch_size != self._batch_size:
            raise RuntimeError(
                f"Chunk batch_size={request.batch_size} does not match slot batch_size={self._batch_size}"
            )
        if not isinstance(batch, dict):
            raise RuntimeError(
                f"bounded_reusable requires the standard DVLT dictionary batch, got {type(batch).__name__}"
            )

        fields = {_field_name(key) for key in batch}
        if self._expected_fields is None:
            self._expected_fields = fields
        elif fields != self._expected_fields:
            missing = sorted(self._expected_fields - fields)
            extra = sorted(fields - self._expected_fields)
            raise RuntimeError(
                f"Chunk schema mismatch for batch_id={request.batch_id}: missing={missing}, extra={extra}"
            )

        start = request.start_position
        stop = start + len(request.sample_requests)
        if stop > self._batch_size:
            raise RuntimeError(
                f"Chunk range [{start}, {stop}) exceeds logical batch size {self._batch_size} "
                f"for batch_id={request.batch_id}"
            )
        if any(self._written_positions[start:stop]):
            raise RuntimeError(
                f"Duplicate chunk positions [{start}, {stop}) for batch_id={request.batch_id}, slot={self.slot_id}"
            )

        for key, value in batch.items():
            name = _field_name(key)
            if torch.is_tensor(value):
                if value.ndim == 0 or value.shape[0] != stop - start:
                    raise RuntimeError(
                        f"Tensor field {name!r} has shape {tuple(value.shape)}, expected first dimension {stop - start}"
                    )
                target = self._tensor_views.get(name)
                if target is None:
                    target = self._prepare_tensor(key, value)
                elif target.shape[1:] != value.shape[1:]:
                    raise RuntimeError(
                        f"Tensor field {name!r} changed trailing shape from {tuple(target.shape[1:])} "
                        f"to {tuple(value.shape[1:])} within a logical batch"
                    )
                target[start:stop].copy_(value)
                continue

            if name not in _METADATA_FIELDS or not isinstance(value, list):
                raise RuntimeError(
                    f"bounded_reusable does not support non-tensor field {name!r} of type "
                    f"{type(value).__name__}; use data.train_loader_mode=batched"
                )
            if len(value) != stop - start:
                raise RuntimeError(f"Metadata field {name!r} has {len(value)} values, expected {stop - start}")
            target_metadata = self._metadata.setdefault(name, [None] * self._batch_size)
            target_metadata[start:stop] = value
            self._storage_keys[name] = key

        self._written_positions[start:stop] = [True] * (stop - start)

    def finalize(self) -> dict[Any, Any]:
        if not self._written_positions or not all(self._written_positions):
            missing = [index for index, written in enumerate(self._written_positions) if not written]
            raise RuntimeError(f"Reusable buffer slot {self.slot_id} is missing positions {missing[:16]}")
        if self._expected_fields is None:
            raise RuntimeError(f"Reusable buffer slot {self.slot_id} has no schema")

        output: dict[Any, Any] = {}
        for name in self._expected_fields:
            key = self._storage_keys[name]
            output[key] = self._tensor_views[name] if name in self._tensor_views else self._metadata[name]
        self.state = "ready"
        return output

    def release(self) -> None:
        self.state = "free"
        self.cuda_event = None
        self._tensor_views.clear()
        self._metadata.clear()
        self._expected_fields = None
        self._written_positions = []
        self._batch_size = 0


class _ReusableBatchPool:
    """A small ring of fixed-capacity batch buffers."""

    def __init__(
        self,
        *,
        buffer_count: int,
        max_frames: int,
        max_batch_elements: int,
        max_spatial_elements: int,
        pin_memory: bool,
    ) -> None:
        if buffer_count < 1:
            raise ValueError(f"buffer_count must be >= 1, got {buffer_count}")
        self._condition = Condition()
        self._slots = [
            _ReusableBatchSlot(
                slot_id,
                max_frames=max_frames,
                max_batch_elements=max_batch_elements,
                max_spatial_elements=max_spatial_elements,
                pin_memory=pin_memory,
            )
            for slot_id in range(buffer_count)
        ]
        self.wait_time = 0.0
        self.max_in_use = 0

    def _reclaim_completed_locked(self) -> None:
        for slot in self._slots:
            if slot.state == "h2d" and slot.cuda_event is not None and slot.cuda_event.query():
                slot.release()

    def acquire(self, batch_size: int, stop_event: Event) -> _ReusableBatchSlot:
        started_at = time.perf_counter()
        with self._condition:
            while True:
                self._reclaim_completed_locked()
                for slot in self._slots:
                    if slot.state == "free":
                        slot.begin(batch_size)
                        self.max_in_use = max(
                            self.max_in_use,
                            sum(current.state != "free" for current in self._slots),
                        )
                        self.wait_time += time.perf_counter() - started_at
                        return slot
                if stop_event.is_set():
                    raise RuntimeError("Bounded reusable loader stopped while waiting for a free buffer")
                self._condition.wait(timeout=0.01)

    def release(self, slot: _ReusableBatchSlot) -> None:
        with self._condition:
            slot.release()
            self._condition.notify_all()

    def defer_release(self, slot: _ReusableBatchSlot, event) -> None:
        with self._condition:
            slot.state = "h2d"
            slot.cuda_event = event
            self._condition.notify_all()

    def close(self) -> None:
        with self._condition:
            events = [slot.cuda_event for slot in self._slots if slot.state == "h2d" and slot.cuda_event is not None]
        for event in events:
            event.synchronize()
        with self._condition:
            for slot in self._slots:
                slot.release()
            self._condition.notify_all()

    @property
    def storage_pointers(self) -> dict[int, dict[str, int]]:
        return {
            slot.slot_id: {name: tensor.data_ptr() for name, tensor in slot._storage.items()} for slot in self._slots
        }


class AccelerateDataLoader(DataLoaderAdapter, DataLoaderStateMixin):
    """
    A DataLoader that provides automatic device placement like Accelerate's DataLoaderShard
    but without any sharding logic to handle custom distributed samplers.

    This class provides:
    - Automatic device placement using Accelerate's send_to_device()
    - Compatible with mixed precision, FSDP, and other Accelerate features

    Unlike Accelerate's prepare() method, this loader doesn't add sharding logic,
    allowing custom distributed samplers to handle distribution themselves.
    """

    def __init__(
        self,
        dataset,
        device: Optional[torch.device] = None,
        non_blocking: bool = False,
        use_stateful_dataloader: bool = False,
        **kwargs,
    ):
        """Initialize the DataLoader.

        Args:
            dataset: The dataset to load from.
            device: The device to move the data to.
            non_blocking: If set to `True`, dataloader will utilize non-blocking host-to-device transfers.
            use_stateful_dataloader: Whether to use StatefulDataLoader for better state management.
            **kwargs: Additional arguments to pass to the DataLoader.
        """
        rebuild_kwargs = dict(kwargs)
        rebuild_kwargs.update(
            {
                "device": device,
                "non_blocking": non_blocking,
                "use_stateful_dataloader": use_stateful_dataloader,
            }
        )

        # Initialize DataLoaderAdapter (handles stateful dataloader and state dict)
        DataLoaderAdapter.__init__(self, dataset, use_stateful_dataloader=use_stateful_dataloader, **kwargs)

        # Initialize DataLoaderStateMixin (handles gradient state and end-of-dataloader tracking)
        self.gradient_state = GradientState()

        # Store device placement settings
        self.device = device
        self.non_blocking = non_blocking

        # Store references for easy access
        self.dataset = dataset
        self.batch_sampler = kwargs.get("batch_sampler", None)
        self.worker_generation = 0
        self._rebuild_args = (dataset,)
        self._rebuild_kwargs = rebuild_kwargs
        self._closed_for_rebuild = False
        self._base_iterator_lock = Lock()
        # PyTorch's multiprocessing DataLoader iterator shutdown is not
        # thread-safe. Background assembly and the training thread can both
        # reach teardown during an explicit worker recycle, so serialize every
        # _shutdown_workers() call for this loader generation.
        self._base_iterator_shutdown_lock = Lock()
        self._active_base_iterator = None
        self._iteration_active = False
        self._eager_worker_start = False

    @property
    def logical_batch_sampler(self):
        """Sampler whose committed state defines the next logical training batch."""

        return getattr(self, "_logical_batch_sampler", self.batch_sampler)

    @logical_batch_sampler.setter
    def logical_batch_sampler(self, sampler) -> None:
        self._logical_batch_sampler = sampler

    def _begin_iteration(self) -> None:
        self.begin()
        self._iteration_active = True

    def _end_iteration(self) -> None:
        if self._iteration_active:
            self.end()
            self._iteration_active = False

    def _set_active_base_iterator(self, base_iterator) -> None:
        with self._base_iterator_lock:
            self._active_base_iterator = base_iterator

    def _clear_active_base_iterator(self, base_iterator) -> None:
        with self._base_iterator_lock:
            if self._active_base_iterator is base_iterator:
                self._active_base_iterator = None

    def _shutdown_base_iterator(self, base_iterator) -> None:
        with self._base_iterator_shutdown_lock:
            shutdown_workers = getattr(base_iterator, "_shutdown_workers", None)
            if shutdown_workers is not None:
                shutdown_workers()

    def _shutdown_active_base_iterator(self) -> None:
        """Stop active and persistent PyTorch iterators, including their workers."""

        with self._base_iterator_lock:
            active_iterator = self._active_base_iterator
        persistent_iterator = getattr(self.base_dataloader, "_iterator", None)

        seen = set()
        for base_iterator in (active_iterator, persistent_iterator):
            if base_iterator is None or id(base_iterator) in seen:
                continue
            seen.add(id(base_iterator))
            self._shutdown_base_iterator(base_iterator)

        with self._base_iterator_lock:
            if self._active_base_iterator is active_iterator:
                self._active_base_iterator = None
        if persistent_iterator is not None:
            self.base_dataloader._iterator = None

    def _prepare_for_rebuild_close(self) -> None:
        """Signal loader-specific background work before worker teardown."""

    def _iterate_base(self, base_iterator):
        try:
            for batch in base_iterator:
                if self.device is not None:
                    # Use Accelerate's send_to_device for proper device placement
                    batch = send_to_device(batch, self.device, non_blocking=self.non_blocking)

                # Update state dict for proper resume functionality
                self._update_state_dict()

                # Mark this batch as consumed by the training loop so the sampler's
                # committed state stays in sync with actual progress (not prefetch position)
                if self.batch_sampler is not None and hasattr(self.batch_sampler, "commit_batch"):
                    self.batch_sampler.commit_batch()

                yield batch
        except GeneratorExit:
            self._shutdown_base_iterator(base_iterator)
            raise
        except BaseException:
            self._shutdown_base_iterator(base_iterator)
            raise
        finally:
            self._clear_active_base_iterator(base_iterator)
            self._end_iteration()

    def _create_iterator(self):
        self._begin_iteration()
        try:
            base_iterator = iter(self.base_dataloader)
        except BaseException:
            self._end_iteration()
            raise
        self._set_active_base_iterator(base_iterator)
        return self._iterate_base(base_iterator)

    def _lazy_iterator(self):
        yield from self._create_iterator()

    def __iter__(self):
        """Iterate with device placement and committed-sampler tracking."""

        if self._eager_worker_start:
            return self._create_iterator()
        return self._lazy_iterator()

    def worker_pids(self, timeout: float = 0.0) -> tuple[int, ...]:
        """Return live worker PIDs, optionally waiting for asynchronous startup."""

        if self.base_dataloader.num_workers == 0:
            return ()

        deadline = time.monotonic() + timeout
        while True:
            with self._base_iterator_lock:
                base_iterator = self._active_base_iterator
            if base_iterator is None:
                base_iterator = getattr(self.base_dataloader, "_iterator", None)
            workers = getattr(base_iterator, "_workers", ()) if base_iterator is not None else ()
            pids = tuple(worker.pid for worker in workers if worker.pid is not None and worker.is_alive())
            if len(pids) == self.base_dataloader.num_workers or time.monotonic() >= deadline:
                return pids
            time.sleep(0.01)

    def close_for_rebuild(self, iterator) -> tuple[int, ...]:
        """Close this generation and rewind its sampler to the last committed batch."""

        sampler = self.logical_batch_sampler
        if sampler is None or not hasattr(sampler, "state_dict") or not hasattr(sampler, "load_state_dict"):
            raise TypeError("Training DataLoader rebuild requires a checkpointable logical batch sampler")

        committed_state = deepcopy(sampler.state_dict())
        old_worker_pids = self.worker_pids()
        try:
            self._prepare_for_rebuild_close()
            close = getattr(iterator, "close", None)
            if close is not None:
                close()
            self._shutdown_active_base_iterator()
            self._end_iteration()
        finally:
            # Worker prefetch can advance the sampler while shutdown is in progress.
            # Restore only after all old workers and assembly activity have stopped.
            sampler.load_state_dict(committed_state)
        self._closed_for_rebuild = True
        return old_worker_pids

    def rebuild(self):
        """Create a fresh loader generation with the original dataset and sampler objects."""

        if not self._closed_for_rebuild:
            raise RuntimeError("Training DataLoader must be closed with close_for_rebuild() before rebuild()")
        rebuilt = type(self)(*self._rebuild_args, **self._rebuild_kwargs)
        rebuilt.worker_generation = self.worker_generation + 1
        # Rebuild callers need the new persistent worker PIDs before their
        # post-validation rank barrier. Preserve lazy startup for generation 0.
        rebuilt._eager_worker_start = True
        return rebuilt

    def __len__(self):
        return len(self.base_dataloader)

    def __reduce__(self):
        """Define __reduce__ for proper pickling support."""
        args = super().__reduce__()
        return (AccelerateDataLoader, *args[1:])


class SampleParallelDataLoader(AccelerateDataLoader):
    """Load scenes in parallel, then assemble and transfer one logical batch.

    PyTorch normally sends every index in a batch to one worker. This loader
    flattens the batch sampler into tagged scene requests, allowing workers to
    process scenes independently while preserving logical-batch order and the
    existing sampler commit boundary.
    """

    def __init__(
        self,
        dataset: Dataset,
        logical_batch_sampler: Sampler,
        collate_fn,
        device: Optional[torch.device] = None,
        non_blocking: bool = False,
        pin_memory: bool = False,
        logical_batch_lookahead: int = 1,
        **kwargs,
    ):
        rebuild_kwargs = dict(kwargs)
        rebuild_kwargs.update(
            {
                "device": device,
                "non_blocking": non_blocking,
                "pin_memory": pin_memory,
                "logical_batch_lookahead": logical_batch_lookahead,
            }
        )
        _ensure_sample_parallel_open_file_limit()
        self.logical_batch_sampler = logical_batch_sampler
        self.logical_collate_fn = collate_fn
        self.assemble_pin_memory = pin_memory and torch.cuda.is_available()
        self.logical_batch_lookahead = logical_batch_lookahead
        tagged_dataset = SampleParallelDataset(dataset)
        item_sampler = LogicalBatchItemSampler(
            logical_batch_sampler,
            logical_batch_lookahead=logical_batch_lookahead,
        )

        # Pinning individual samples is wasted because the subsequent stack
        # allocates new tensors. Pin the assembled batch once instead.
        super().__init__(
            tagged_dataset,
            device=device,
            non_blocking=non_blocking,
            sampler=item_sampler,
            batch_size=None,
            collate_fn=_identity_collate,
            pin_memory=False,
            **kwargs,
        )
        # Preserve the public API used by tests and checkpoint registration.
        self.dataset = dataset
        self.batch_sampler = logical_batch_sampler
        self._rebuild_args = (dataset, logical_batch_sampler, collate_fn)
        self._rebuild_kwargs = rebuild_kwargs

    def _assemble_batches(self) -> Iterator[Any]:
        next_batch_id = 0
        pending: dict[int, _PendingLogicalBatch] = {}

        try:
            for result in self.base_dataloader:
                if not isinstance(result, SampleParallelResult):
                    raise TypeError(f"Expected SampleParallelResult, got {type(result).__name__}")
                request = result.request

                if request.batch_id < next_batch_id:
                    raise RuntimeError(
                        f"Logical batch {request.batch_id} arrived after it was already assembled; "
                        f"next expected batch is {next_batch_id}"
                    )
                batch = pending.setdefault(
                    request.batch_id,
                    _PendingLogicalBatch(expected_size=request.batch_size, samples={}),
                )
                if request.batch_size != batch.expected_size:
                    raise RuntimeError(
                        f"Logical batch {request.batch_id} changed size from "
                        f"{batch.expected_size} to {request.batch_size}"
                    )
                if request.position < 0 or request.position >= request.batch_size:
                    raise RuntimeError(
                        f"Logical batch {request.batch_id} has invalid position {request.position}/{request.batch_size}"
                    )
                if request.position in batch.samples:
                    raise RuntimeError(
                        f"Logical batch {request.batch_id} received duplicate position {request.position}"
                    )
                batch.samples[request.position] = result.sample

                while next_batch_id in pending:
                    next_batch = pending[next_batch_id]
                    if len(next_batch.samples) != next_batch.expected_size:
                        break

                    missing = [
                        position for position in range(next_batch.expected_size) if position not in next_batch.samples
                    ]
                    if missing:
                        raise RuntimeError(f"Logical batch {next_batch_id} is missing positions {missing}")

                    assembled = self.logical_collate_fn(
                        [next_batch.samples[position] for position in range(next_batch.expected_size)]
                    )
                    if self.assemble_pin_memory:
                        assembled = pin_memory_batch(assembled)

                    # Collation owns the complete batch. Delete its scene trees
                    # before yielding so only future lookahead batches remain.
                    del pending[next_batch_id]
                    next_batch_id += 1
                    yield assembled

            if pending:
                summary = ", ".join(
                    f"{batch_id}:{len(batch.samples)}/{batch.expected_size}"
                    for batch_id, batch in sorted(pending.items())
                )
                raise RuntimeError(f"Sample-parallel loader ended with incomplete logical batches: {summary}")
        except Exception as exc:
            if pending:
                summary = ", ".join(
                    f"{batch_id}:{len(batch.samples)}/{batch.expected_size}"
                    for batch_id, batch in sorted(pending.items())
                )
                raise RuntimeError(
                    f"Sample-parallel loader failed while assembling logical batches "
                    f"(next={next_batch_id}; pending={summary})"
                ) from exc
            raise

    def _deliver_batch(self, batch: Any) -> Any:
        if self.device is not None:
            batch = send_to_device(batch, self.device, non_blocking=self.non_blocking)
        self._update_state_dict()
        if hasattr(self.logical_batch_sampler, "commit_batch"):
            self.logical_batch_sampler.commit_batch()
        return batch

    def _iter_with_background_assembly(self) -> Iterator[Any]:
        ready: Queue = Queue(maxsize=1)
        ready_slot = Semaphore(1)
        stop = Event()

        def put_control(item: Any) -> None:
            while not stop.is_set():
                try:
                    ready.put(item, timeout=0.1)
                    return
                except Full:
                    continue

        def produce() -> None:
            batches = iter(self._assemble_batches())
            try:
                while not stop.is_set():
                    if not ready_slot.acquire(timeout=0.1):
                        continue
                    if stop.is_set():
                        ready_slot.release()
                        return
                    try:
                        batch = next(batches)
                    except StopIteration:
                        ready_slot.release()
                        put_control(_ASSEMBLY_COMPLETE)
                        return
                    except BaseException:
                        ready_slot.release()
                        raise
                    ready.put_nowait(batch)
            except BaseException as exc:
                put_control(_AssemblyFailure(exc))

        producer = Thread(target=produce, name="dvlt-sample-parallel-assembler", daemon=True)
        producer.start()
        try:
            while True:
                item = ready.get()
                if item is _ASSEMBLY_COMPLETE:
                    return
                if isinstance(item, _AssemblyFailure):
                    raise RuntimeError("Sample-parallel background assembly failed") from item.error

                # Allow exactly one subsequent logical batch to be assembled
                # while H2D and model compute consume this one.
                ready_slot.release()
                yield item
        finally:
            stop.set()
            ready_slot.release()
            try:
                while True:
                    ready.get_nowait()
            except Empty:
                pass
            producer.join(timeout=1.0)

    def __iter__(self):
        self.begin()
        try:
            if self.base_dataloader.num_workers > 0:
                batches = self._iter_with_background_assembly()
            else:
                batches = self._assemble_batches()
            for batch in batches:
                yield self._deliver_batch(batch)
        finally:
            self.end()

    def __len__(self):
        return len(self.logical_batch_sampler)


class BoundedReusableDataLoader(AccelerateDataLoader):
    """Chunk-parallel loader backed by a fixed ring of reusable batch buffers."""

    def __init__(
        self,
        dataset: Dataset,
        logical_batch_sampler: Sampler,
        collate_fn,
        *,
        max_frames: int,
        max_batch_elements: int,
        max_spatial_elements: int,
        reusable_buffer_count: int = 4,
        logical_batch_lookahead: int = 4,
        device: Optional[torch.device] = None,
        non_blocking: bool = False,
        pin_memory: bool = False,
        **kwargs,
    ) -> None:
        rebuild_kwargs = dict(kwargs)
        rebuild_kwargs.update(
            {
                "max_frames": max_frames,
                "max_batch_elements": max_batch_elements,
                "max_spatial_elements": max_spatial_elements,
                "reusable_buffer_count": reusable_buffer_count,
                "logical_batch_lookahead": logical_batch_lookahead,
                "device": device,
                "non_blocking": non_blocking,
                "pin_memory": pin_memory,
            }
        )
        num_workers = int(kwargs.get("num_workers", 0))
        chunks_per_batch = max(1, num_workers)
        self.logical_batch_sampler = logical_batch_sampler
        self.logical_collate_fn = collate_fn
        self.logical_batch_lookahead = int(logical_batch_lookahead)
        self.reusable_buffer_count = int(reusable_buffer_count)
        self._pool = _ReusableBatchPool(
            buffer_count=reusable_buffer_count,
            max_frames=max_frames,
            max_batch_elements=max_batch_elements,
            max_spatial_elements=max_spatial_elements,
            pin_memory=pin_memory,
        )
        self._stats = {
            "assembly_time": 0.0,
            "h2d_time": 0.0,
            "chunks": 0,
            "chunk_elements": 0,
            "chunk_elements_min": None,
            "chunk_elements_max": 0,
            "logical_batches": 0,
        }
        self._background_assembly_lock = Lock()
        self._background_assembly_stop = None
        chunk_dataset = BoundedChunkDataset(dataset, collate_fn)
        chunk_sampler = LogicalBatchChunkSampler(
            logical_batch_sampler,
            chunks_per_batch=chunks_per_batch,
            logical_batch_lookahead=logical_batch_lookahead,
        )
        super().__init__(
            chunk_dataset,
            device=device,
            non_blocking=non_blocking,
            sampler=chunk_sampler,
            batch_size=None,
            collate_fn=_identity_collate,
            pin_memory=False,
            **kwargs,
        )
        self.dataset = dataset
        self.batch_sampler = logical_batch_sampler
        self._rebuild_args = (dataset, logical_batch_sampler, collate_fn)
        self._rebuild_kwargs = rebuild_kwargs

    def _assemble_batches(self, stop_event: Event) -> Iterator[_ReusableBatchLease]:
        next_batch_id = 0
        pending: dict[int, _PendingChunkBatch] = {}
        transferred_slots: set[int] = set()
        base_iterator = iter(self.base_dataloader)
        with self._base_iterator_lock:
            self._active_base_iterator = base_iterator

        try:
            for result in base_iterator:
                if stop_event.is_set():
                    break
                if not isinstance(result, BoundedChunkResult):
                    raise TypeError(f"Expected BoundedChunkResult, got {type(result).__name__}")
                request = result.request
                if request.batch_id < next_batch_id:
                    raise RuntimeError(
                        f"Logical batch {request.batch_id} arrived after it was already assembled; "
                        f"next expected batch is {next_batch_id}"
                    )

                batch = pending.get(request.batch_id)
                if batch is None:
                    slot = self._pool.acquire(request.batch_size, stop_event)
                    batch = _PendingChunkBatch(
                        batch_size=request.batch_size,
                        chunk_count=request.chunk_count,
                        slot=slot,
                        received_chunks=set(),
                        started_at=time.perf_counter(),
                    )
                    pending[request.batch_id] = batch
                elif request.batch_size != batch.batch_size or request.chunk_count != batch.chunk_count:
                    raise RuntimeError(
                        f"Logical batch {request.batch_id} metadata changed from "
                        f"size={batch.batch_size}, chunks={batch.chunk_count} to "
                        f"size={request.batch_size}, chunks={request.chunk_count}"
                    )

                if request.chunk_id < 0 or request.chunk_id >= request.chunk_count:
                    raise RuntimeError(
                        f"Logical batch {request.batch_id} has invalid chunk {request.chunk_id}/{request.chunk_count}"
                    )
                if request.chunk_id in batch.received_chunks:
                    raise RuntimeError(f"Logical batch {request.batch_id} received duplicate chunk {request.chunk_id}")
                batch.slot.write_chunk(request, result.batch)
                batch.received_chunks.add(request.chunk_id)
                self._stats["chunks"] += 1
                chunk_elements = len(request.sample_requests)
                self._stats["chunk_elements"] += chunk_elements
                current_min = self._stats["chunk_elements_min"]
                self._stats["chunk_elements_min"] = (
                    chunk_elements if current_min is None else min(current_min, chunk_elements)
                )
                self._stats["chunk_elements_max"] = max(self._stats["chunk_elements_max"], chunk_elements)

                while next_batch_id in pending:
                    next_batch = pending[next_batch_id]
                    if len(next_batch.received_chunks) != next_batch.chunk_count:
                        break
                    missing = [
                        chunk_id
                        for chunk_id in range(next_batch.chunk_count)
                        if chunk_id not in next_batch.received_chunks
                    ]
                    if missing:
                        raise RuntimeError(f"Logical batch {next_batch_id} is missing chunks {missing}")

                    assembled = next_batch.slot.finalize()
                    assembly_time = time.perf_counter() - next_batch.started_at
                    lease = _ReusableBatchLease(
                        batch_id=next_batch_id,
                        batch=assembled,
                        slot=next_batch.slot,
                        assembly_time=assembly_time,
                        chunk_count=next_batch.chunk_count,
                    )
                    del pending[next_batch_id]
                    transferred_slots.add(lease.slot.slot_id)
                    next_batch_id += 1
                    yield lease
                    transferred_slots.discard(lease.slot.slot_id)

            if pending:
                summary = ", ".join(
                    f"{batch_id}:{len(batch.received_chunks)}/{batch.chunk_count}"
                    for batch_id, batch in sorted(pending.items())
                )
                raise RuntimeError(f"Bounded loader ended with incomplete logical batches: {summary}")
        except Exception as exc:
            if pending:
                summary = ", ".join(
                    f"{batch_id}:{len(batch.received_chunks)}/{batch.chunk_count}"
                    for batch_id, batch in sorted(pending.items())
                )
                raise RuntimeError(
                    f"Bounded loader failed while assembling logical batches "
                    f"(next={next_batch_id}; pending={summary}): {exc}"
                ) from exc
            raise
        finally:
            for batch in pending.values():
                if batch.slot.slot_id not in transferred_slots:
                    self._pool.release(batch.slot)
            self._shutdown_base_iterator(base_iterator)
            with self._base_iterator_lock:
                if self._active_base_iterator is base_iterator:
                    self._active_base_iterator = None

    def _iter_with_background_assembly(self) -> Iterator[_ReusableBatchLease]:
        ready: Queue = Queue(maxsize=self.reusable_buffer_count)
        stop = Event()

        with self._background_assembly_lock:
            if self._background_assembly_stop is not None:
                raise RuntimeError("Bounded reusable background assembly is already active")
            self._background_assembly_stop = stop

        def put_control(item: Any) -> bool:
            while not stop.is_set():
                try:
                    ready.put(item, timeout=0.1)
                    return True
                except Full:
                    continue
            return False

        def produce() -> None:
            batches = iter(self._assemble_batches(stop))
            try:
                while not stop.is_set():
                    try:
                        lease = next(batches)
                    except StopIteration:
                        put_control(_ASSEMBLY_COMPLETE)
                        return
                    if not put_control(lease):
                        self._pool.release(lease.slot)
                        return
            except BaseException as exc:
                put_control(_AssemblyFailure(exc))
            finally:
                close = getattr(batches, "close", None)
                if close is not None:
                    close()

        producer = Thread(target=produce, name="dvlt-bounded-reusable-assembler", daemon=True)
        producer.start()

        def consume() -> Iterator[_ReusableBatchLease]:
            try:
                while True:
                    item = ready.get()
                    if item is _ASSEMBLY_COMPLETE:
                        return
                    if isinstance(item, _AssemblyFailure):
                        raise RuntimeError("Bounded reusable background assembly failed") from item.error
                    yield item
            finally:
                stop.set()
                try:
                    while True:
                        queued = ready.get_nowait()
                        if isinstance(queued, _ReusableBatchLease):
                            self._pool.release(queued.slot)
                except Empty:
                    pass
                # Let the producer unwind base_iterator.__next__() and close
                # PyTorch workers from the same thread that owns iteration.
                # Cross-thread _shutdown_workers() is a last resort because it
                # can contend with an in-flight multiprocessing queue read.
                producer.join(timeout=_BOUNDED_ASSEMBLER_GRACEFUL_SHUTDOWN_TIMEOUT)
                if producer.is_alive():
                    self._shutdown_active_base_iterator()
                    producer.join(timeout=_BOUNDED_ASSEMBLER_FORCED_SHUTDOWN_TIMEOUT)
                try:
                    if producer.is_alive():
                        raise RuntimeError("Bounded reusable assembler did not stop after its workers were shut down")
                finally:
                    with self._background_assembly_lock:
                        if self._background_assembly_stop is stop:
                            self._background_assembly_stop = None

        return consume()

    def _prepare_for_rebuild_close(self) -> None:
        with self._background_assembly_lock:
            stop = self._background_assembly_stop
        if stop is not None:
            stop.set()

    def _deliver_batch(self, lease: _ReusableBatchLease) -> tuple[Any, bool]:
        started_at = time.perf_counter()
        batch = lease.batch
        deferred_release = False
        if self.device is not None:
            batch = send_to_device(batch, self.device, non_blocking=self.non_blocking)
            if self.device.type == "cuda":
                event = torch.cuda.Event()
                event.record(torch.cuda.current_stream(self.device))
                self._pool.defer_release(lease.slot, event)
                deferred_release = True

        self._stats["assembly_time"] += lease.assembly_time
        self._stats["h2d_time"] += time.perf_counter() - started_at
        self._stats["logical_batches"] += 1
        self._update_state_dict()
        if hasattr(self.logical_batch_sampler, "commit_batch"):
            self.logical_batch_sampler.commit_batch()
        return batch, deferred_release

    def _iterate_batches(self, batches):
        active_slot = None
        try:
            while True:
                if active_slot is not None:
                    self._pool.release(active_slot)
                    active_slot = None
                try:
                    lease = next(batches)
                except StopIteration:
                    break
                batch, deferred_release = self._deliver_batch(lease)
                if not deferred_release:
                    active_slot = lease.slot
                yield batch
        finally:
            if active_slot is not None:
                self._pool.release(active_slot)
            close = getattr(locals().get("batches"), "close", None)
            if close is not None:
                close()
            self._pool.close()
            self._end_iteration()

    def _create_iterator(self):
        self._begin_iteration()
        stop = Event()
        try:
            if self.base_dataloader.num_workers > 0:
                batches = self._iter_with_background_assembly()
            else:
                batches = self._assemble_batches(stop)
        except BaseException:
            self._pool.close()
            self._end_iteration()
            raise
        return self._iterate_batches(batches)

    def _lazy_iterator(self):
        yield from self._create_iterator()

    def __iter__(self):
        if self._eager_worker_start:
            return self._create_iterator()
        return self._lazy_iterator()

    def __len__(self):
        return len(self.logical_batch_sampler)

    @property
    def loader_stats(self) -> dict[str, Any]:
        """Return cumulative bounded-loader diagnostics."""

        return {
            **self._stats,
            "buffer_wait_time": self._pool.wait_time,
            "slots_in_use_high_water": self._pool.max_in_use,
            "storage_pointers": self._pool.storage_pointers,
        }
