"""Explaining the probability that is actually displayed, for all three candidate models.

The layering is deliberate and one-directional:

    scores     one adapter per model: the additive score and the parts it is made of
    decompose  the exact arithmetic of the normalisation, shared by all three
    pack       the two publishable objects - why it is what it is, why it moved
    render     deterministic sentences, built from a pack and from nothing else

Nothing above `pack` touches race data, so the time boundary in the design document has one
place to be enforced rather than three.
"""

from .decompose import (
    Allocation,
    DeltaExplanation,
    FieldMove,
    link_scale,
    path_weights,
    to_z,
    two_player_shapley,
)
from .pack import LevelExplanation, Threat, evidence, explain_change, explain_level, shap_summary
from .render import render, render_level
from .scores import CondLogitScorer, EBMScorer, GBMScorer, Scored, scorer_for

__all__ = [
    "Allocation",
    "CondLogitScorer",
    "DeltaExplanation",
    "EBMScorer",
    "FieldMove",
    "GBMScorer",
    "LevelExplanation",
    "Scored",
    "Threat",
    "evidence",
    "explain_change",
    "explain_level",
    "link_scale",
    "path_weights",
    "render",
    "render_level",
    "scorer_for",
    "shap_summary",
    "to_z",
    "two_player_shapley",
]
