# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Lossless compression of a delta record, independent of its encoding."""

import threading
from abc import ABC, abstractmethod
from dataclasses import dataclass

import torch

from torchtitan.config import Configurable


class DeltaCompression(Configurable, ABC):
    @dataclass(kw_only=True, slots=True)
    class Config(Configurable.Config):
        pass

    @abstractmethod
    def compress(self, record: torch.Tensor) -> torch.Tensor:
        """Compress a contiguous uint8 tensor. Implementations may run concurrently."""

    @abstractmethod
    def decompress(self, payload: torch.Tensor) -> torch.Tensor:
        """Recover the encoded record; the output may borrow the input buffer."""


class NoDeltaCompression(DeltaCompression):
    """Send records uncompressed."""

    @dataclass(kw_only=True, slots=True)
    class Config(DeltaCompression.Config):
        pass

    def __init__(self, config: Config):
        pass

    def compress(self, record: torch.Tensor) -> torch.Tensor:
        return record

    def decompress(self, payload: torch.Tensor) -> torch.Tensor:
        return payload


class ZstdDeltaCompression(DeltaCompression):
    """Compress CPU byte tensors with zstd."""

    @dataclass(kw_only=True, slots=True)
    class Config(DeltaCompression.Config):
        pass

    def __init__(self, config: Config):
        # TODO: switch to compression.zstd once TorchTitan requires Python 3.14.
        import zstandard

        self._zstd = zstandard
        # One compressor and decompressor per thread: callers run concurrently, and
        # a zstandard (de)compressor must not be used by several threads at once.
        self._per_thread = threading.local()

    def compress(self, record: torch.Tensor) -> torch.Tensor:
        compressor = getattr(self._per_thread, "compressor", None)
        if compressor is None:
            # Level 1, the fastest standard level: the trainer compresses on every
            # push.
            compressor = self._per_thread.compressor = self._zstd.ZstdCompressor(
                level=1
            )
        return torch.frombuffer(
            bytearray(compressor.compress(record.numpy())), dtype=torch.uint8
        )

    def decompress(self, payload: torch.Tensor) -> torch.Tensor:
        decompressor = getattr(self._per_thread, "decompressor", None)
        if decompressor is None:
            decompressor = self._per_thread.decompressor = self._zstd.ZstdDecompressor()
        # Use writable storage: torch tensors cannot represent read-only bytes.
        return torch.frombuffer(
            bytearray(decompressor.decompress(payload.numpy())), dtype=torch.uint8
        )
