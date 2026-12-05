"""tinyzpii: tokenizer-free, numpy-only PII detection for English and Portuguese."""

from .detector import Entity, PIIDetector, detect, get_detector, redact  # noqa: F401
from .labels import LABELS  # noqa: F401

__version__ = "0.1.1"
