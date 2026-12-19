"""secdogie-node: the resident node process (see ``node.py``, ``quic_sync.py``, and ``cli.py``)."""
from __future__ import annotations

from .node import Node, NodeConfig
from .quic_sync import QuicSkillSyncService, attach_quic_skill_sync

__version__ = "0.2.0"

__all__ = ["Node", "NodeConfig", "QuicSkillSyncService", "attach_quic_skill_sync"]
