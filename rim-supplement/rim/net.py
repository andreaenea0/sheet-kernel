"""Dense CPU inference for the four residual blocks of Local."""

import numpy as np
from scipy.special import expit


def _layer(weights, name, inputs, outputs, side):
    """Pack OIHW cross-correlation filters in the order of NHWC patches."""
    kernel = weights[name + ".weight"]
    bias = weights[name + ".bias"]
    if kernel.shape != (outputs, inputs, side, side) or bias.shape != (outputs,):
        raise ValueError(f"unexpected parameter shape in {name}")
    if kernel.dtype != np.float32 or bias.dtype != np.float32:
        raise ValueError(f"expected float32 parameters in {name}")
    packed = np.ascontiguousarray(kernel.transpose(2, 3, 1, 0))
    return packed.reshape(-1, outputs), bias


def _silu(x):
    x *= expit(x)
    return x


def decode(features, weights):
    """Map float32 [N,11,11,20] features to [N,11,11,3] before cropping.

    The weights are a mapping of the original state-dict names to arrays.
    Neither the mapping nor the input array is modified.
    """
    x = np.asarray(features, dtype=np.float32)
    if x.ndim != 4 or x.shape[1:] != (11, 11, 20):
        raise ValueError("expected features of shape (N, 11, 11, 20)")
    stem, stem_bias = _layer(weights, "stem", 20, 32, 1)
    blocks = [
        (_layer(weights, f"units.{i}.0", 32, 32, 3),
         _layer(weights, f"units.{i}.2", 32, 32, 3))
        for i in range(4)
    ]
    head, head_bias = _layer(weights, "end.1", 32, 3, 1)

    # Reuse a zero border and at most 1.1 MiB of contiguous patch storage.
    chunk = 8
    capacity = min(chunk, len(x))
    padded = np.zeros((capacity, 13, 13, 32), dtype=np.float32)
    windows = np.lib.stride_tricks.sliding_window_view(
        padded, (3, 3), axis=(1, 2)
    ).transpose(0, 1, 2, 4, 5, 3)
    patches = np.empty(windows.shape, dtype=np.float32)

    def conv3(values, layer):
        kernel, bias = layer
        n = len(values)
        padded[:n, 1:-1, 1:-1] = values.reshape(n, 11, 11, 32)
        patches[:n] = windows[:n]
        # Keep each matrix small and the reduction order independent of N.
        result = patches[:n].reshape(n, 121, 288) @ kernel
        result += bias
        return result

    out = np.empty((len(x), 11, 11, 3), dtype=np.float32)
    for start in range(0, len(x), chunk):
        batch = x[start:start + chunk]
        f = batch.reshape(len(batch), 121, 20) @ stem
        f += stem_bias
        for first, second in blocks:
            residual = conv3(_silu(conv3(f, first)), second)
            residual *= 0.5
            f += residual
        y = _silu(f) @ head
        y += head_bias
        out[start:start + len(batch)] = y.reshape(-1, 11, 11, 3)
    return out
