"""Problem-specific models used by the teaching examples."""

from .ngsolve_darcy_constant_model import (
    ConstantLognormalDarcyInput,
    ConstantLognormalDarcyModel,
)
from .ngsolve_darcy_level import DarcyLevel
from .ngsolve_darcy_SPDE_model import (
    FixedReferenceSPDESampler,
    SPDEConfig,
    SPDEDarcyInput,
    SPDEDarcyModel,
)


__all__ = [
    "ConstantLognormalDarcyInput",
    "ConstantLognormalDarcyModel",
    "DarcyLevel",
    "FixedReferenceSPDESampler",
    "SPDEConfig",
    "SPDEDarcyInput",
    "SPDEDarcyModel",
]
