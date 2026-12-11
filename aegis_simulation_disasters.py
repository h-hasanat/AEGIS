"""Tick-driven hazard models and conservative movement deadlines."""
from enum import Enum
from heapq import heapify, heappop, heappush
from math import inf

from aegis_navigation_search import multi_source_bfs
from aegis_simulation_building import UNSAFE_SEVERITY


class Scenario(str, Enum):
    CLEAR = "Clear"
    FIRE = "Fire"
    EARTHQUAKE = "Earthquake"
    FLOOD = "Flood"


# (ticks per spread edge, ticks between water levels), indexed by severity.
FLOOD_RISE = ((6, 5), (4, 4), (2, 3))


class Disaster:
    """Own the clock and apply only this scenario's contributions to the graph."""

    def __init__(self, building, scenario=Scenario.CLEAR, *, sources=None, severity=2, damage_sites=None,
                 rising_flood=False, flood_rise=None, flood_source_exclusions=(), hydraulic=False, standard=False):
        if type(severity) is not int or not 1 <= severity <= 3:
            raise ValueError("Disaster severity must be a whole number from 1 to 3.")
        self.building = building
        self.scenario = Scenario(scenario)
        self.hydraulic = hydraulic and self.scenario == Scenario.FLOOD
        self.standard = standard
        self.tick = 0
        self.events = 0
        self._forecast_revision = -1
        self._forecast = {}
        self.origins = {}
        self.severity = severity
        self.damage_sites = damage_sites
        self.flood_direction = 1 if rising_flood else -1
        self.building.clear_disaster()
        self.flood_source_exclusions = set(flood_source_exclusions)
        self.wave_interval, self.stage_duration = {
            Scenario.FIRE: ((12, 4), (9, 3), (6, 2))[severity - 1],
            Scenario.FLOOD: ((9, 7), (7, 5), (5, 3))[severity - 1],
        }.get(self.scenario, (0, 0))
        if self.wave_interval:
            if self.scenario == Scenario.FLOOD and flood_rise is not None:
                self.wave_interval, self.stage_duration = flood_rise
                if min(flood_rise) < 1:
                    raise ValueError("Flood rise intervals must be positive simulation ticks.")
                seeds = self._ground_sources(sources)
            else:
                seeds = self._default_sources() if sources is None else sources
            self.origins = dict.fromkeys(seeds, 0)
            if not self.origins.keys() <= building.spread_adjacency.keys():
                raise ValueError("Disaster sources must be structurally open cells")
            if not self.hydraulic:
                self._publish_levels()

    def _ground_sources(self, sources):
        pool = {cell for cell in self.building.spread_adjacency
                if cell[0] == 0 and cell not in self.flood_source_exclusions and cell not in self.building.exits}
        requested = self._default_sources() if not sources else sorted(sources)
        return {min(pool, key=lambda cell: (abs(cell[1]-seed[1]) + abs(cell[2]-seed[2]), cell))
                for seed in requested} if pool else set()

    def _default_sources(self):
        b = self.building
        preferred = ([(0, b.height - 2, 1), (0, b.height - 2, b.width - 2)] if self.scenario == Scenario.FLOOD
                     else [(0, 1, 1), (b.floor_count - 1, b.height - 2, b.width - 2)])
        if self.standard and self.scenario == Scenario.FIRE:
            preferred = preferred[:1]
        cells = set()
        for floor, row, col in preferred:
            available = (cell for cell in b.spread_adjacency.keys() - cells if cell[0] == floor)
            source = min(available, default=None, key=lambda cell: (abs(cell[1] - row) + abs(cell[2] - col), cell))
            if source is not None:
                cells.add(source)
        return sorted(cells)

    @property
    def arrival_times(self):
        """Earliest scheduled ignition or inundation tick for each reachable cell."""
        revision = self.building.structure_revision
        if self.wave_interval and not self.hydraulic and self._forecast_revision != revision:
            topology = self.building.spread_adjacency
            if self.standard and self.scenario == Scenario.FIRE:
                self._forecast = self._fire_arrivals(topology)
                self._forecast_revision = revision
                return self._forecast
            if self.scenario == Scenario.FLOOD:
                # R3 propagates horizontal or upward. Archived policies retain their original direction.
                topology = {source: [target for target in edges
                                     if (target[0]-source[0])*self.flood_direction >= 0]
                            for source, edges in topology.items()}
            distances = multi_source_bfs(topology, self.origins)
            next_wave = (self.tick // self.wave_interval + 1) * self.wave_interval
            self._forecast = {cell: next_wave + (distance - 1) * self.wave_interval
                              for cell, distance in distances.items() if distance > 0}
            self._forecast.update(self.origins)
            self._forecast_revision = revision
        return self._forecast

    def _fire_arrivals(self, topology):
        # Orthogonal spread follows the walls and closed doors represented by
        # topology. Open doors and shafts take longer than open floor cells.
        forecast = dict.fromkeys(self.origins, self.tick)
        frontier = [(self.tick, cell) for cell in self.origins]
        heapify(frontier)
        while frontier:
            arrival, source = heappop(frontier)
            if arrival != forecast[source]:
                continue
            for destination in topology.get(source, ()):
                delay = self.wave_interval
                if source[0] != destination[0]:
                    delay += self.wave_interval
                elif destination in self.building.doors:
                    delay += max(1, self.wave_interval // 2)
                proposed = arrival + delay
                if proposed < forecast.get(destination, inf):
                    forecast[destination] = proposed
                    heappush(frontier, (proposed, destination))
        forecast.update(self.origins)
        return forecast

    def shaking(self):
        """Return the current standard earthquake pulse and its relative strength."""
        if not self.standard or self.scenario != Scenario.EARTHQUAKE:
            return None, 0.0
        scale = (1.5, 1, 0.65)[self.severity - 1]
        for at, strength in ((8, 1.0), (14, .65), (32, .48), (46, .35), (54, .26)):
            onset = round(at * scale)
            age = self.tick - onset
            duration = max(1, round((5 if at == 8 else 3) * scale))
            if 0 <= age < duration:
                return onset, strength * (1 - age / duration)
        return None, 0.0

    def movement_rule(self):
        """Capture a forecast for routes planned now, with one edge per tick."""
        if not self.wave_interval or self.hydraulic:
            return None
        forecast = self.arrival_times
        start_tick = self.tick
        ramp = (UNSAFE_SEVERITY - 1) * self.stage_duration

        def allowed(source, target, steps):
            arrival = start_tick + steps + 1
            # The source must be safe through departure and the destination through its next departure.
            return (arrival < forecast.get(source, inf) + ramp and
                    arrival + 1 < forecast.get(target, inf) + ramp)

        return allowed

    def unsafe_at(self, cell):
        return self.arrival_times.get(cell, inf) + (UNSAFE_SEVERITY - 1) * self.stage_duration

    def structural_forecast(self):
        """Published synthetic scenario prognosis, separate from actual graph changes."""
        if self.scenario != Scenario.EARTHQUAKE:
            return {}, {}
        scale = (1.5, 1, 0.65)[self.severity - 1]
        b = self.building
        if self.damage_sites is not None:
            return {cell: round(8 * scale) for cell in self.damage_sites}, {}
        cells = {(0, b.corridor_row, 3): round(8 * scale)}
        cells.update({(b.floor_count - 1, row, b.width // 2): round(32 * scale)
                      for row in (b.corridor_row - 1, b.corridor_row)})
        edges = {shaft: round(tick * scale) for shaft, tick in (("WEST_STAIR", 14), ("EAST_STAIR", 54))}
        return cells, edges

    def advance(self):
        if self.hydraulic:
            self.tick += 1
        elif self.wave_interval:
            # Forecast before changing the clock so an edit just before a wave can affect that wave.
            forecast = self.arrival_times
            self.tick += 1
            for cell, arrival in forecast.items():
                if arrival == self.tick:
                    self.origins[cell] = arrival
            self._publish_levels()
        else:
            self.tick += 1
            if self.scenario == Scenario.EARTHQUAKE:
                self._earthquake()

    def _publish_levels(self):
        levels = {cell: min(UNSAFE_SEVERITY, 1 + (self.tick - arrival) // self.stage_duration)
                  for cell, arrival in self.origins.items()}
        previous = self.building.disaster_severity
        self.events += sum(level == UNSAFE_SEVERITY and previous.get(cell, 0) < UNSAFE_SEVERITY
                           for cell, level in levels.items())
        self.building.set_disaster_severity(levels)

    def _earthquake(self):
        b = self.building
        tick_scale = (1.5, 1, 0.65)[self.severity - 1]
        if self.damage_sites is not None:
            if self.tick == round(8 * tick_scale) and self.damage_sites:
                b.structural_damage.update(self.damage_sites)
                b.rebuild_graph()
                self.events += 1
            return
        cross_section = (b.corridor_row - 1, b.corridor_row)
        if self.tick == round(8 * tick_scale):
            b.structural_damage.add((0, b.corridor_row, 3))
        elif self.tick == round(14 * tick_scale):
            b.damaged_stairs.add("WEST_STAIR")
        elif self.tick == round(32 * tick_scale):
            b.structural_damage.update((b.floor_count - 1, row, b.width // 2) for row in cross_section)
        elif self.tick == round(54 * tick_scale):
            b.damaged_stairs.add("EAST_STAIR")
        else:
            return
        b.rebuild_graph()
        self.events += 1
