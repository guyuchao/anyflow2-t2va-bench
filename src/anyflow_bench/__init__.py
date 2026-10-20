"""Frozen audiovisual benchmark prompts and isolated evaluation API."""
from .api import AnyFlowBench, generation_samples, summary_row

__all__ = ["AnyFlowBench", "generation_samples", "summary_row"]
__version__ = "0.2.5"
