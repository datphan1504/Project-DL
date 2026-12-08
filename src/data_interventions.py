"""Compatibility imports for the original data-ablation API."""

from src.data.compression import ReencodeJPEG
from src.data.resolution import LimitResolution

__all__ = ["LimitResolution", "ReencodeJPEG"]
