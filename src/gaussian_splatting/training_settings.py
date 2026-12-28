from dataclasses import dataclass, field

from .backends.backend import TrainingBackend


@dataclass(frozen=True, kw_only=True)
class TrainingSettings:
    """
    Everything ``GaussianTrainer.load`` builds a trainer from: the ``training`` section of a configuration.

    Attributes
    ----------
    backend : TrainingBackend
        Engine that trains, written by value.
    parameters : dict[str, object | None]
        Fields of the parameter dataclass of the engine, ``MsplatParameters`` or ``MetalGaussParameters``; missing ones
        take their defaults, and ``GaussianTrainer.load`` checks them.
    """

    backend: TrainingBackend
    parameters: dict[str, object | None] = field(default_factory=dict, hash=False)
