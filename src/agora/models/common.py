"""Shared identifier aliases and enums for AGORA domain models.

Kept dependency-free so every other model module can import from here without
risking an import cycle.
"""

from __future__ import annotations

import enum
from typing import Annotated
from uuid import UUID

from pydantic import Field

# --- Identifier aliases (semantic names over primitives) ---
AgentId = str
RunId = UUID
ReceiptId = UUID
ResourceName = str
AssetName = str
ChannelId = str
LocaleId = str
RuleId = str

# A non-negative quantity used for resources/assets/needs.
Quantity = Annotated[float, Field(ge=0)]

# Sentinel recipient for a broadcast `speak`.
BROADCAST = "broadcast"


class Phase(enum.IntEnum):
    """The five deterministic phases of a tick."""

    PHYSICS = 1
    PERCEIVE = 2
    ACT = 3
    RESOLVE = 4
    WAKE_SET = 5


class Enforcement(enum.StrEnum):
    """How a registered rule is enforced."""

    SOCIAL = "social"  # visible norm; world does not enforce. Compliance voluntary.
    ENFORCED = "enforced"  # compiled into the rule VM; violating intents rejected.


class StoreScope(enum.StrEnum):
    """Visibility scope for a key/value written to the shared store."""

    PUBLIC = "public"
    CHANNEL = "channel"
    SELF = "self"


class CapabilityTier(enum.IntEnum):
    """Logged (not enforced) model capability tier."""

    OPEN = 0  # local / open-weight
    MID = 1  # mid frontier
    TOP = 2  # top frontier
