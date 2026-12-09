"""Classify CJK script and typeface styles (書體) from single-character crops."""
from __future__ import annotations

from .taxonomy import StyleTaxonomy, load_taxonomy

__all__ = ["StyleTaxonomy", "load_taxonomy"]
__version__ = "0.1.0"
