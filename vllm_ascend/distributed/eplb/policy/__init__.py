# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
from dataclasses import dataclass

import numpy as np
import torch


@dataclass(frozen=True)
class PreparedLoadStats:
    """Policy-prepared load values and optional leading-axis weights.

    ``values`` is ``[layers, experts]`` or
    ``[samples, layers, experts]``. ``sample_counts`` is optional
    ``[samples]`` shared across ranks.
    """

    values: torch.Tensor
    sample_counts: np.ndarray | None = None


@dataclass(frozen=True)
class OwnedLayerLoadStats:
    """Owner-sharded policy-prepared load values for one rank's layers.

    ``values`` is ``[samples, owned_layers, logical_experts]`` (``owned_layers``
    may be 0 when ``num_layers < group_size``). ``layer_indices`` is a 1D
    integer array matching ``np.arange(owner_rank, num_layers, group_size)``.
    """

    values: torch.Tensor
    layer_indices: np.ndarray
    num_layers: int
    sample_counts: np.ndarray | None = None
    generation: int | None = None


__all__ = ["OwnedLayerLoadStats", "PreparedLoadStats"]
