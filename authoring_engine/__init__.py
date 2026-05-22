"""Authoring Engine: 800+ parameter short-form fiction authoring system."""
from .parameters.catalogue import PARAMETERS, by_id, by_category, count
from .parameters.schema import Parameter
from .parameters.profiles import Profile, load_profile
from .knowledge.store import KnowledgeStore
from .knowledge.graph import KnowledgeGraph
from .engine.planner import Planner
from .engine.drafter import Drafter
from .engine.critic import Critic

__version__ = "0.1.0"

__all__ = [
    "PARAMETERS",
    "Parameter",
    "Profile",
    "KnowledgeStore",
    "KnowledgeGraph",
    "Planner",
    "Drafter",
    "Critic",
    "by_id",
    "by_category",
    "count",
    "load_profile",
]
