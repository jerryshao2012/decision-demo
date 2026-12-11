"""Shared loader for omlab/VLX-Decide-1.0-2B on macOS (MPS with CPU fallback)."""

from __future__ import annotations

import logging
import os
import sys
import torch
from transformers import AutoModel


class _SkipCudaKernelFallback(logging.Filter):
    """Hide CUDA-only kernel fallback warnings on non-CUDA platforms (macOS MPS/CPU)."""

    def filter(self, record: logging.LogRecord) -> bool:
        msg = record.getMessage()
        return (
            "causal_conv1d" not in msg
            and "flash-linear-attention" not in msg
        )


def _configure_logging() -> None:
    if not torch.cuda.is_available():
        flt = _SkipCudaKernelFallback()
        logger = logging.getLogger("transformers")
        logger.addFilter(flt)
        for handler in logger.handlers:
            handler.addFilter(flt)


MODEL_ID = os.environ.get("VLX_MODEL_ID", "omlab/VLX-Decide-1.0-2B")


def select_device() -> str:
    env_device = os.environ.get("VLX_DEVICE")
    if env_device:
        return env_device
    if torch.cuda.is_available():
        return "cuda:0"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def load_model(device: str | None = None, verify: str = "size"):
    _configure_logging()
    target = device or select_device()
    try:
        model = AutoModel.from_pretrained(
            MODEL_ID,
            trust_remote_code=True,
            device=target,
            verify=verify,
        )
        print(f"Loaded {MODEL_ID} on device={target}", file=sys.stderr)
        return model
    except Exception as exc:
        if target == "cpu" or device is not None:
            raise
        print(
            f"Warning: failed to load on {target} ({exc}); falling back to cpu.",
            file=sys.stderr,
        )
        model = AutoModel.from_pretrained(
            MODEL_ID,
            trust_remote_code=True,
            device="cpu",
            verify=verify,
        )
        print(f"Loaded {MODEL_ID} on device=cpu", file=sys.stderr)
        return model
