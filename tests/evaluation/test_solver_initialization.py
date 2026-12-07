"""Solver setup must not change inference work or hide setup failures as OOM."""
from contextlib import nullcontext
from types import SimpleNamespace

import pytest
import torch

from dvlt.evaluation import models, profiling


@pytest.fixture
def fake_cuda(monkeypatch):
    for name in ('set_num_threads', 'set_num_interop_threads', 'manual_seed'):
        monkeypatch.setattr(torch, name, lambda *a, **kw: None)
    monkeypatch.setattr(torch, 'autocast', lambda *a, **kw: nullcontext())
    for name in ('synchronize', 'empty_cache', 'reset_peak_memory_stats'):
        monkeypatch.setattr(torch.cuda, name, lambda: None)
    monkeypatch.setattr(torch.cuda, 'is_bf16_supported', lambda: True)
    monkeypatch.setattr(torch.cuda, 'get_device_properties', lambda _: SimpleNamespace(
        name='fixture', total_memory=100, uuid='fixture'))
    monkeypatch.setattr(torch.cuda, 'max_memory_allocated', lambda: 10)
    monkeypatch.setattr(torch.cuda, 'max_memory_reserved', lambda: 20)
    monkeypatch.setattr(profiling, 'synthetic_views', lambda *a: [{'img': torch.zeros(16)}])


@pytest.mark.parametrize('family', ['da3', 'dvlt'])
def test_initialization_precedes_load_and_preserves_eight_forwards(monkeypatch, fake_cuda, family):
    events = []

    class Model:
        def parameters(self):
            return []

        def __call__(self, *a, **kw):
            events.append('forward')

    def load(*a, **kw):
        events.append('load')
        return Model()

    monkeypatch.setattr(models, 'load_model', load)
    monkeypatch.setattr(profiling, 'initialize_cuda_linalg', lambda: events.append('initialize'))
    result = profiling.measure(dict(id='fixture', family=family, resolution=2,
                                    data_norm_type='identity', inference_kwargs={}), 2)
    assert result['status'] == 'ok'
    assert events == (['initialize', 'load'] if family == 'da3' else ['load']) + ['forward'] * 8
    assert len(result['timings_s']) == 5
    assert len(result['warmup_timings_s']) == 3
    assert ('cuda_linalg_initialization' in result) == (family == 'da3')


@pytest.mark.parametrize('error', ['CUDA out of memory', 'CUSOLVER_STATUS_INTERNAL_ERROR'])
def test_solver_setup_failure_is_not_a_model_capacity_boundary(monkeypatch, fake_cuda, error):
    def fail():
        raise RuntimeError(error)

    monkeypatch.setattr(profiling, 'initialize_cuda_linalg', fail)
    monkeypatch.setattr(models, 'load_model', lambda *a, **kw: pytest.fail('Must stop before loading'))
    result = profiling.measure(dict(id='fixture', family='da3', inference_kwargs={}), 750)
    assert result['status'] == 'error'
    assert result['failed_stage'] == 'cuda_linalg_init'
    assert 'timings_s' not in result
