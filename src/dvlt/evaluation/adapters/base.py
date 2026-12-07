# Copyright (c) Meta Platforms, Inc. and affiliates.
# Licensed under the Apache License, Version 2.0.
# Adapted from MapAnything for the portable LoopViM benchmark.

import torch


class InferenceAdapter(torch.nn.Module):
    def __init__(self, network):
        super().__init__()
        self.model = network
        self.dtype = torch.bfloat16
        self.geometric_input_config = {"overall_prob": 0.0}

    @property
    def network(self):
        return self.model
