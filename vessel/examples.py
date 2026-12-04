"""Ordinary functions: a numerical loop emerges from heap evolution."""
from dataclasses import dataclass


@dataclass(frozen=True)
class RootState:
    estimate: float
    radicand: float
    tolerance: float = 1e-10


def refine(state: RootState) -> RootState:
    if state.estimate <= 0 or state.radicand <= 0:
        raise ValueError("This example requires a positive estimate and radicand")
    if abs(state.estimate * state.estimate - state.radicand) <= state.tolerance:
        return state
    return RootState((state.estimate + state.radicand / state.estimate) / 2,
                     state.radicand, state.tolerance)


def root(state: RootState) -> float:
    if abs(state.estimate * state.estimate - state.radicand) > state.tolerance:
        raise ValueError("Root estimate has not converged")
    return state.estimate
