"""Shared type aliases used across MiniML."""

from collections.abc import Sequence
from typing import TypeAlias

Number: TypeAlias = int | float
Vector: TypeAlias = Sequence[Number]
FeatureMatrix: TypeAlias = Sequence[Sequence[Number]]
