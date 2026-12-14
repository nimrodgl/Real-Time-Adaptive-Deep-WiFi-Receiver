"""NumPy online equalizer and checkpoint loading."""
from ai.online.checkpoint import load_checkpoint
from ai.online.model import BayesianOnlineModel

__all__ = ["BayesianOnlineModel", "load_checkpoint"]
