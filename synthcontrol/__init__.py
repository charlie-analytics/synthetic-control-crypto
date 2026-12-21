"""Synthetic control (Abadie) event studies for crypto assets, numpy and pandas only."""

from .solver import fit_weights, project_simplex
from .donors import is_eligible_donor
from .engine import cumulative_path, longest_run, placebo_p_values, run_event
from .summary import confidence_label, summarize

__version__ = "0.1.0"
