"""The few operations Keras does not offer in the same form on TensorFlow and PyTorch.

Everything else in the models, losses and searches is written with `keras.ops`, so the same code
trains on NVIDIA GPUs and TPUs (TensorFlow) and on an Apple GPU (PyTorch with Metal).
"""
from __future__ import annotations

import keras

NAME = keras.backend.backend()  # "tensorflow" or "torch"


def uniform(shape, seed, low: float = 0.0, high: float = 1.0):
    """Random numbers that depend only on `seed`, a pair of integers. The backends draw differently."""
    if NAME == "tensorflow":
        import tensorflow as tf

        return tf.random.stateless_uniform(shape, seed, minval=low, maxval=high)
    import torch

    device = keras.ops.zeros(()).device  # wherever Keras currently places its tensors
    generator = torch.Generator(device).manual_seed(_mix(seed))
    return torch.rand(tuple(shape), generator=generator, device=device) * (high - low) + low


def fold(seed, n: int):
    """A new independent seed. None stays None, which switches randomness off."""
    if seed is None:
        return None
    if NAME == "tensorflow":
        import tensorflow as tf

        return tf.stack([seed[0] + n, seed[1]])
    return seed[0] + n, seed[1]


def _mix(seed) -> int:
    """Spread the pair over 63 bits (splitmix64): PyTorch's CPU generator reads only the low half."""
    z = (int(seed[0]) * 0x9E3779B97F4A7C15 + int(seed[1]) + 0x632BE59BD9B4E019) % 2**64
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9 % 2**64
    z = (z ^ (z >> 27)) * 0x94D049BB133111EB % 2**64
    return (z ^ (z >> 31)) >> 1


def detect_engine():
    """The training engine for this machine and Keras backend."""
    if NAME == "torch":
        from .torch_engine import detect
    elif NAME == "tensorflow":
        from .tf_engine import detect
    else:
        raise RuntimeError(f"KERAS_BACKEND={NAME} is not supported. Use 'tensorflow' or 'torch'.")
    return detect()
