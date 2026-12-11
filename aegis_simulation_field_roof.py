"""R3-only incident effects on the open roof, confined to the simulated building."""
from collections import deque

from aegis_simulation_disasters import Scenario
from aegis_simulation_field_map import PhysicalField
from aegis_simulation_hydraulics import HydraulicFlood, water_severity


class RooftopField(PhysicalField):
    def __init__(self, building, blueprint, disaster, roof_damage=None, *, hatch_only_fire=False, drainage=False, standard=False):
        super().__init__(building, blueprint, disaster)
        self.roof_flame = {}
        self.roof_water = {}
        self.wet_entries = {}
        self.custom_roof_damage = roof_damage
        self.hatch_only_fire = hatch_only_fire
        self.hydraulics = (HydraulicFlood(self, disaster.origins, disaster.severity, recovery=drainage, standard=standard)
                           if disaster.hydraulic else None)
        if self.hydraulics is not None:
            self._publish_water()

    def advance(self):
        kind = self.disaster.scenario
        if self.hatch_only_fire and kind == Scenario.FIRE:
            self.disaster.advance()
        else:
            super().advance()
        if kind == Scenario.FIRE:
            self.roof_flame = {upper: self.building.severity_at(lower)
                               for upper, lower in self.blueprint.hatches.items()
                               if self.building.severity_at(lower) and
                               self.blueprint.vertical[lower, upper] not in self.building.closed_staircases}
            if self.hatch_only_fire:
                # Each open hatch is its own smoke/heat region. No hazard crosses the roof deck.
                self.roof_hazard = self.roof_flame.copy()
                return
            for cell, level in self.roof_flame.items():
                self.roof_hazard[cell] = max(self.roof_hazard.get(cell, 0), level)
        elif kind == Scenario.EARTHQUAKE:
            self._aftershock()
        elif kind == Scenario.FLOOD:
            if self.hydraulics is None:
                self._rise()
            else:
                self.hydraulics.advance(self.disaster.tick)
                self._publish_water()

    def _publish_water(self):
        indoor, roof = {}, {}
        for cell, depth in self.hydraulics.depths.items():
            if cell in self.blueprint.indoor:
                indoor[cell] = water_severity(depth)
            elif cell in self.blueprint.roof_cells:
                roof[cell] = water_severity(depth)
        if self.building.disaster_severity != indoor or self.roof_water != roof:
            self.disaster.events += 1
        self.building.set_disaster_severity(indoor)
        self.roof_water = self.roof_hazard = roof

    def _aftershock(self):
        d = self.disaster
        scale = (1.5, 1, 0.65)[d.severity-1]
        if self.custom_roof_damage is not None:
            cells, at = self.custom_roof_damage, round(8*scale)
        else:
            cells, at = {self.blueprint.boarding_cell}, round(46*scale)
        if d.tick == at and cells:
            self.roof_blocked.update(cells)
            d.events += 1

    def _rise(self):
        d, base = self.disaster, self.blueprint
        for upper, lower in base.hatches.items():
            shaft = base.vertical[lower,upper]
            if self.building.severity_at(lower) >= 2 and shaft not in self.building.closed_staircases:
                self.wet_entries.setdefault(upper, d.tick)
        levels = {}
        for source, started in self.wet_entries.items():
            maximum = (d.tick-started)//d.wave_interval
            seen = {source}
            pending = deque([(source,0)])
            while pending:
                cell, depth = pending.popleft()
                age = d.tick-started-depth*d.wave_interval
                levels[cell] = max(levels.get(cell,0), min(3, 1+age//d.stage_duration))
                if depth < maximum:
                    for target in base.adjacency[cell]:
                        if target in base.roof_cells and target not in seen and target not in self.roof_blocked:
                            seen.add(target)
                            pending.append((target,depth+1))
        if any(level != self.roof_water.get(cell,0) for cell,level in levels.items()):
            d.events += 1
        self.roof_water = self.roof_hazard = levels
