"""Destination rules for the current disaster behavior profile."""
from enum import Enum

from aegis_simulation_disasters import Scenario


class Destination(Enum):
    GROUND = "ground assembly"
    ROOF = "rooftop refuge"
    UPPER = "temporary upper-floor refuge"


def destinations_for(scenario):
    if scenario == Scenario.EARTHQUAKE:
        return (Destination.GROUND,)
    if scenario == Scenario.FLOOD:
        return (Destination.ROOF, Destination.UPPER)
    return (Destination.GROUND, Destination.ROOF)
