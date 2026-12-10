"""Experiment runner: config -> matrix of runs -> worker processes -> results."""

from .plan import RunSpec, expand, order, parse_shard, shard
from .run import run_experiment, summarize

__all__ = ["RunSpec", "expand", "order", "parse_shard", "run_experiment", "shard", "summarize"]
