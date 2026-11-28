"""GARC generalist gaming agent — offline, frame-only, no model, no network."""
from .agent import GeneralistAgent
from .types import Action, Frame, GameBrief

__all__ = ["GeneralistAgent", "Action", "Frame", "GameBrief"]
__version__ = "0.1.0"
