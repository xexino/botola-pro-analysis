"""Botola Pro layer on top of the generic football-analysis pipeline.

- ``match_config``: load a per-match YAML (teams, jersey colours, video, pitch size).
- ``pipeline``: build a ``FootballVideoProcessor`` from a match config.
- ``report``: turn saved tracks into per-team and per-track statistics.
"""
from .match_config import MatchConfig, TeamConfig, load_match_config

__all__ = ["MatchConfig", "TeamConfig", "load_match_config"]
