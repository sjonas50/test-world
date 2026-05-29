"""Plane 6 — read-only observation (faction detection, economy, governance)."""

from agora.observation.graph_sync import SocialEdge, build_social_edges
from agora.observation.leiden import CommunityAssignment, run_leiden
from agora.observation.metrics import (
    activity_by_tick,
    economy_summary,
    gini,
    governance_timeline,
)

__all__ = [
    "CommunityAssignment",
    "SocialEdge",
    "activity_by_tick",
    "build_social_edges",
    "economy_summary",
    "gini",
    "governance_timeline",
    "run_leiden",
]
