"""Data connectors for macro indicators and customer target series."""

from __future__ import annotations

from documentation_protocol.connectors.macro import load_macro_table
from documentation_protocol.connectors.targets import load_target_series

__all__ = ["load_macro_table", "load_target_series"]
