"""Architectural topology, private physics and the shared sensor map."""
from collections import defaultdict, deque
from dataclasses import dataclass
from functools import lru_cache
from heapq import heapify, heappop, heappush
from math import ceil, inf
from types import MappingProxyType

from aegis_navigation_graph import WeightedDigraph
from aegis_navigation_search import multi_source_bfs
from aegis_simulation_building import MultiFloorBuilding, UNSAFE_SEVERITY
from aegis_simulation_disasters import Scenario
from aegis_simulation_hydraulics import UNSAFE_MM

DIRECTIONS = ((-1, 0), (0, -1), (0, 1), (1, 0))


def outward(cell, height):
    _, row, col = cell
    if row == 0:
        return -1, 0
    if row == height - 1:
        return 1, 0
    return (0, -1) if col == 0 else (0, 1)


class Blueprint:
    """Read-only layout derived from architectural fields before physics starts."""

    def __init__(self, building, *, rooftop=True, air_layout=False):
        self.floors = building.floor_count
        self.width, self.height = building.width, building.height
        self.entrances = self.exits = tuple(sorted(building.exits))
        self.indoor = frozenset(building.walkable)
        self.doors = frozenset(building.doors)
        self.rooms = tuple(building.rooms)
        self.exterior = frozenset((0, r, c)
                                  for r in range(-7, self.height + 7)
                                  for c in range(-7, self.width + 7)
                                  if not (0 <= r < self.height and 0 <= c < self.width))
        self.assembly = MappingProxyType({exit_cell: frozenset(self.apron(exit_cell, d, side)
                                         for d in range(3, 8) for side in range(-2, 3))
                                         for exit_cell in self.exits})
        self.ground = frozenset().union(*self.assembly.values())
        roof = self.floors
        self.roof_cells = frozenset((roof, r, c) for r in range(1, self.height - 1)
                                    for c in range(1, self.width - 1)) if rooftop else frozenset()
        self.roof_zone = frozenset((roof, r, c) for r in range(self.height // 2 - 2, self.height // 2 + 3)
                                   for c in range(self.width // 2 - 3, self.width // 2 + 4)) & self.roof_cells
        cells = self.indoor | self.exterior | self.roof_cells
        edges = {cell: {} for cell in sorted(cells)}
        self.vertical = {}
        self.hatches = {}
        exits = set(self.exits)
        for source in edges:
            floor, row, col = source
            for dr, dc in DIRECTIONS:
                target = (floor, row + dr, col + dc)
                if target not in cells:
                    continue
                if (source in self.exterior) != (target in self.exterior):
                    inside = target if source in self.exterior else source
                    outside = source if source in self.exterior else target
                    if inside not in exits or self.apron(inside, 1) != outside:
                        continue
                edges[source][target] = 1 + 0.75 * (target in self.doors)
        explicit_roof = air_layout and getattr(building, "explicit_roof_access", False)
        for shaft, landings in sorted(building.stair_landings.items()):
            for floor, position in sorted(landings.items()):
                if floor + 1 in landings:
                    self._connect(edges, (floor, *position), (floor + 1, *landings[floor + 1]), shaft)
                if floor == roof - 1 and rooftop and not explicit_roof:
                    self.hatches[(roof, *position)] = (floor, *position)
                    self._connect(edges, (floor, *position), (roof, *position), shaft)
        if rooftop:
            for lower in sorted(getattr(building, "roof_access", ())):
                upper = (roof, *lower[1:])
                if upper not in self.hatches:
                    self.hatches[upper] = lower
                    self._connect(edges, lower, upper, "ROOF_HATCH")
        if rooftop and not explicit_roof and not self.hatches and roof == 1:
            lower = (0, building.corridor_row, 2)
            upper = (1, *lower[1:])
            if lower in self.indoor:
                self.hatches[upper] = lower
                self._connect(edges, lower, upper, "ROOF_HATCH")
        self.adjacency = MappingProxyType({pos: MappingProxyType(neighbors) for pos, neighbors in edges.items()})
        self.vertical = MappingProxyType(self.vertical)
        self.hatches = MappingProxyType(self.hatches)
        self.boarding_cell = None
        if air_layout and self.roof_cells:
            original_zone = self.roof_zone
            self.roof_zone = original_zone - self.hatches.keys()
            preferred = (roof, self.height // 2, min(self.width-2, self.width//2+4))
            self.boarding_cell = min(self.roof_cells - original_zone - self.hatches.keys(),
                                     key=lambda c: (abs(c[1]-preferred[1])+abs(c[2]-preferred[2]), c))
        self.room_cells = MappingProxyType({r.name: frozenset(
            (r.floor, row, col) for row in range(r.top, r.bottom + 1) for col in range(r.left, r.right + 1)
            if (r.floor, row, col) in self.indoor) for r in self.rooms})

    def _connect(self, edges, first, second, shaft):
        if first in edges and second in edges:
            edges[first][second] = edges[second][first] = 3
            self.vertical[first, second] = self.vertical[second, first] = shaft

    def apron(self, exit_cell, depth, side=0):
        dr, dc = outward(exit_cell, self.height)
        return 0, exit_cell[1] + dr * depth - dc * side, exit_cell[2] + dc * depth + dr * side

    def deployment(self, count):
        pads = list(dict.fromkeys(self.apron(exit_cell, depth, offset)
                                 for depth in (2, 1, 3, 4, 5)
                                 for offset in (2, -2, 3, -3, 4, -4, 1, -1, 5, -5)
                                 for exit_cell in self.entrances))
        pads = [pad for pad in pads if pad in self.exterior and pad not in self.ground]
        if count > len(pads):
            raise ValueError("The building entrances cannot accommodate the requested fleet.")
        return pads[:count]


class PhysicalField:
    """Simulator-only access to occupiability, links and incident conditions."""

    def __init__(self, building, blueprint, disaster):
        self.building, self.blueprint, self.disaster = building, blueprint, disaster
        self.roof_hazard = {}
        self.roof_blocked = set()
        self.smoke_origins = {}

    def advance(self):
        self.disaster.advance()
        if self.disaster.scenario != Scenario.FIRE or not self.blueprint.roof_cells:
            return
        tick = self.disaster.tick
        for upper, lower in self.blueprint.hatches.items():
            shaft = self.blueprint.vertical[lower, upper]
            if self.building.severity_at(lower) and shaft not in self.building.closed_staircases:
                self.smoke_origins.setdefault(upper, tick)
        # Smoke moves slowly on the exposed deck. A blocked hatch stops new ingress.
        self.roof_hazard = {cell: level for cell in self.blueprint.roof_cells
                            if (level := self._smoke_level(cell, tick))}

    def _smoke_level(self, cell, tick):
        if not self.smoke_origins:
            return 0
        age = max(tick - started - 8 * (abs(cell[1] - source[1]) + abs(cell[2] - source[2]))
                  for source, started in self.smoke_origins.items())
        return min(3, 1 + age // 8) if age >= 0 else 0

    def blocked(self, cell):
        if cell in self.blueprint.indoor:
            b = self.building
            return cell in b.dynamic_obstacles or cell in b.structural_damage or cell in b.closed_exits
        return cell in self.roof_blocked or cell not in self.blueprint.adjacency

    def severity(self, cell):
        return (self.roof_hazard.get(cell, 0) if cell in self.blueprint.roof_cells
                else self.building.severity_at(cell) if cell in self.blueprint.indoor else 0)

    def open(self, cell):
        return not self.blocked(cell) and self.severity(cell) < UNSAFE_SEVERITY

    def link(self, source, target, *, protected_robot=False):
        open_cell = self.structurally_open if protected_robot else self.open
        return (target in self.blueprint.adjacency.get(source, ())
                and open_cell(source) and open_cell(target)
                and self.blueprint.vertical.get((source, target)) not in self.building.closed_staircases)

    def structurally_open(self, cell):
        return not self.blocked(cell)


@dataclass(frozen=True)
class Observation:
    tick: int
    blocked: bool
    severity: int


class ProtectedNavigation:
    """Structural view of the same sensor reports. Human hazard deadlines remain separate."""

    _heuristic = staticmethod(MultiFloorBuilding._heuristic)
    forecast_revision = 0

    def __init__(self, observed):
        self.observed = observed
        self.graph = WeightedDigraph()
        self.deadlines = {}
        self._obstructions = None
        self.cells = observed.cells

    @property
    def adjacency(self):
        return self.graph.adjacency

    @property
    def observation_revision(self):
        return self.observed.observation_revision

    @property
    def structural_revision(self):
        return self.graph.revision

    def refresh(self, closed):
        blocked = frozenset(cell for cell, report in self.cells.items() if report.blocked)
        stamp = blocked, frozenset(closed)
        if stamp == self._obstructions:
            return
        self._obstructions = stamp
        self.graph.replace({cell: {peer: weight for peer, weight in edges.items()
                                  if peer not in blocked and (cell, peer) not in closed}
                            for cell, edges in self.observed.blueprint.adjacency.items() if cell not in blocked})

    def safe_until(self, cell):
        return inf

    def movement(self, tick):
        return None


class DiscoveredField:
    """Routes use the blueprint plus timestamped reports, including forecast seeds."""

    shortest_path = MultiFloorBuilding.shortest_path
    _search = MultiFloorBuilding._search
    _heuristic = staticmethod(MultiFloorBuilding._heuristic)

    def __init__(self, blueprint, scenario, *, rising_flood=False, roof_forecast=False,
                 hatch_only_fire=False, flood_rise=None, protected_robots=False, hydraulic=False,
                 incremental_graph=False):
        self.blueprint, self.scenario = blueprint, scenario
        self.flood_direction = 1 if rising_flood else -1
        self.roof_forecast = roof_forecast
        self.hatch_only_fire = hatch_only_fire
        self.flood_rise = flood_rise
        self.hydraulic = hydraulic
        self.depth_readings = {}
        self.depth_predictions = {}
        self._depth_forecast_dirty = False
        self.first_stage_report = {}
        self.graph = WeightedDigraph()
        self.cells = {}
        self._observation_tick = None
        self._observations = {}
        self.edges = {}
        self.deadlines = {}
        self.forecast_revision = 0
        self.structural_revision = 0
        self.observation_revision = 0
        self.floor_observation_revision = defaultdict(int)
        self.on_observation = None
        self._changed = True
        self._dirty_cells = set() if incremental_graph else None
        self.protected = ProtectedNavigation(self) if protected_robots else None
        self.refresh(0)

    @property
    def adjacency(self):
        return self.graph.adjacency

    def observe(self, cell, tick, blocked, severity):
        if cell not in self.blueprint.adjacency:
            return False
        previous = self.cells.get(cell)
        if previous and tick < previous.tick:
            return False
        if tick != self._observation_tick:
            self._observations.clear()
            self._observation_tick = tick
        key = blocked, severity
        current = self._observations.get(key)
        if current is None:
            current = self._observations[key] = Observation(tick, blocked, severity)
        self.cells[cell] = current
        if self.roof_forecast and cell in self.blueprint.roof_cells and (previous is None or previous.severity != severity):
            self.first_stage_report[cell] = tick
        if self.on_observation is not None:
            self.on_observation(cell, previous, current)
        changed = (previous.blocked != blocked or previous.severity != severity
                   if previous else bool(blocked or severity))
        if previous is None or changed:
            self.observation_revision += 1
            self.floor_observation_revision[cell[0]] += 1
        self._changed |= changed
        if changed and self._dirty_cells is not None:
            self._dirty_cells.add(cell)
        return changed

    def observe_depth(self, cell, tick, depth):
        """Project measured local rise only. Physical movement still checks the actual depth."""
        last = self.depth_readings.get(cell)
        if last is not None and last[0] >= tick:
            return
        self.depth_readings[cell] = tick, depth
        predict = None
        if last is not None and last[1] < depth < UNSAFE_MM:
            horizon = ceil((UNSAFE_MM - depth) * (tick - last[0]) / (depth - last[1]))
            if horizon <= 32:
                predict = tick + horizon
        previous = self.depth_predictions.get(cell)
        if predict is None:
            self.depth_predictions.pop(cell, None)
        else:
            self.depth_predictions[cell] = predict
        if previous != predict:
            self._depth_forecast_dirty = True

    def observe_edge(self, source, target, tick, usable):
        key = (source, target)
        if key not in self.blueprint.vertical:
            return False
        previous = self.edges.get(key)
        if previous and tick < previous[0]:
            return False
        self.edges[key] = (tick, usable)
        self.edges[target, source] = (tick, usable)
        changed = (previous[1] if previous else True) != usable
        if previous is None or changed:
            self.observation_revision += 1
            self.floor_observation_revision[source[0]] += 1
            self.floor_observation_revision[target[0]] += 1
        self._changed |= changed
        if changed and self._dirty_cells is not None:
            self._dirty_cells.update((source, target))
        return changed

    def refresh(self, tick):
        if self.hydraulic and self._depth_forecast_dirty:
            self._depth_forecast_dirty = False
            if self.deadlines != self.depth_predictions:
                self.deadlines = self.depth_predictions.copy()
                self.forecast_revision += 1
        if not self._changed:
            return
        self._changed = False
        base = self.blueprint
        unsafe = {cell for cell, o in self.cells.items() if o.blocked or o.severity >= UNSAFE_SEVERITY}
        closed = {edge for edge, (_, usable) in self.edges.items() if not usable}
        if self.protected is not None:
            self.protected.refresh(closed)
        previous = self.adjacency
        dirty = self._dirty_cells
        if dirty is not None and previous:
            # Blueprint links are bidirectional. A changed cell affects its
            # outgoing row and the weights or availability of incoming edges.
            affected = dirty | {peer for cell in dirty for peer in base.adjacency[cell]}
            dirty.clear()
        else:
            affected = None
        graph = {}
        changed = topology_changed = False
        if affected is not None:
            replacements = {}
            for source in affected:
                before = previous.get(source)
                after = None if source in unsafe else {
                    target: weight + 4 * self.cells[target].severity if target in self.cells else weight
                    for target, weight in base.adjacency[source].items()
                    if target not in unsafe and (source, target) not in closed
                }
                if after != before:
                    changed = True
                    topology_changed |= (before is None or after is None or before.keys() != after.keys())
                    replacements[source] = after
            if changed and topology_changed:
                # Preserve blueprint iteration order when a cell reopens.
                for source in base.adjacency:
                    edges = replacements.get(source, previous.get(source))
                    if edges is not None:
                        graph[source] = edges
            elif changed:
                graph = previous | replacements
        else:
            graph = {
                source: {
                    target: weight + 4 * self.cells[target].severity if target in self.cells else weight
                    for target, weight in neighbors.items() if target not in unsafe and (source, target) not in closed
                }
                for source, neighbors in base.adjacency.items() if source not in unsafe
            }
            changed = graph != previous
            topology_changed = changed and (graph.keys() != previous.keys() or
                any(edges.keys() != previous[cell].keys() for cell, edges in graph.items()))
        if topology_changed:
            self.structural_revision += 1
        if changed:
            self.graph.replace(graph, topology_changed=topology_changed)
        forecast = self.depth_predictions if self.hydraulic else self._forecast(tick, closed)
        if forecast != self.deadlines:
            self.deadlines = forecast.copy() if self.hydraulic else forecast
            self.forecast_revision += 1

    def _forecast(self, tick, closed):
        if self.scenario not in (Scenario.FIRE, Scenario.FLOOD):
            return {}
        base = self.blueprint
        # Conservative model rates, independent of the simulator's hidden severity and seed schedule.
        wave, ramp = (6, 2) if self.scenario == Scenario.FIRE else (5, 3)
        if self.scenario == Scenario.FLOOD and self.flood_rise:
            wave, ramp = self.flood_rise
        sources = {cell: obs for cell, obs in self.cells.items() if obs.severity and not obs.blocked
                   and (not self.roof_forecast or cell in base.indoor)}
        if not sources:
            return self._roof_deadlines({}, closed) if self.roof_forecast else {}
        topology = {s: [t for t in neighbors if t not in base.exterior and (s, t) not in closed
                        and (not self.roof_forecast or t in base.indoor)
                        and not (t in self.cells and self.cells[t].blocked)
                        and (self.scenario != Scenario.FLOOD or (t[0]-s[0])*self.flood_direction >= 0)]
                    for s, neighbors in base.adjacency.items() if s not in base.exterior}
        distances = multi_source_bfs(topology, sources)
        forecast = {cell: tick + hops * wave + ramp for cell, hops in distances.items() if hops}
        forecast.update({cell: tick if obs.severity >= 3 else obs.tick + (3 - obs.severity) * ramp
                         for cell, obs in sources.items()})
        if self.roof_forecast:
            forecast.update(self._roof_deadlines(forecast, closed))
        return forecast

    def _roof_deadlines(self, interior, closed):
        """Project incident spread across the roof from public reports and known hatches."""
        base = self.blueprint
        flood = self.scenario == Scenario.FLOOD
        if not flood and self.hatch_only_fire:
            return {upper: min(interior.get(lower, inf), self.cells[upper].tick
                              if upper in self.cells and self.cells[upper].severity >= UNSAFE_SEVERITY else inf)
                    for upper, lower in base.hatches.items()
                    if (lower, upper) not in closed and (lower in interior or
                        upper in self.cells and self.cells[upper].severity >= UNSAFE_SEVERITY)}
        wave, ramp = (self.flood_rise or (5, 3)) if flood else (8, 8)
        starts = {}
        for upper, lower in base.hatches.items():
            if (lower, upper) not in closed and lower in interior:
                # Flood enters at level two below the hatch. Smoke can enter at level one.
                starts[upper] = interior[lower] - (ramp if flood else 4)
        for cell, at in self.first_stage_report.items():
            observation = self.cells[cell]
            if observation.severity:
                start = at - (observation.severity-1)*ramp
                starts[cell] = min(starts.get(cell, inf), start)
        pending = [(at, cell) for cell, at in starts.items()]
        heapify(pending)
        while pending:
            time, cell = heappop(pending)
            if time != starts[cell]:
                continue
            for target in base.adjacency[cell]:
                if target in base.roof_cells and time+wave < starts.get(target, inf):
                    starts[target] = time+wave
                    heappush(pending, (time+wave, target))
        deadlines = {cell: time+2*ramp for cell, time in starts.items()}
        if not flood:
            for upper, lower in base.hatches.items():
                if upper in deadlines and lower in interior and (lower, upper) not in closed:
                    deadlines[upper] = min(deadlines[upper], interior[lower])
        for cell in deadlines:
            report = self.cells.get(cell)
            if report and report.severity < UNSAFE_SEVERITY:
                # A fresh safe report bounds an older front extrapolation.
                dwell = 1 + 2*ramp if not report.severity else 1
                deadlines[cell] = max(deadlines[cell], report.tick+dwell)
        return deadlines

    def safe_until(self, cell):
        return self.deadlines.get(cell, inf)

    def movement(self, tick):
        if not self.deadlines:
            return None
        deadlines = self.deadlines
        return lambda a, b, elapsed: (tick + elapsed + 1 < deadlines.get(a, inf)
                                      and tick + elapsed + 2 < deadlines.get(b, inf))


def ray_offsets(radius):
    for dr in range(-radius, radius + 1):
        for dc in range(-radius, radius + 1):
            if max(abs(dr), abs(dc)) == radius:
                yield ((round(dr * step / radius), round(dc * step / radius))
                       for step in range(1, radius + 1))


@lru_cache(maxsize=8)
def cached_ray_offsets(radius):
    return tuple(tuple(ray) for ray in ray_offsets(radius))


def scan(field, position, radius=7, *, reuse_rays=False):
    """Floor-local line of sight. The first obstruction is visible, its far side is hidden."""
    floor, row, col = position
    visible = {position}
    rays = []
    offsets = cached_ray_offsets(radius) if reuse_rays else ray_offsets(radius)
    blocked = field.blocked
    for offsets_on_ray in offsets:
        ray = [position]
        for dr, dc in offsets_on_ray:
            cell = floor, row+dr, col+dc
            prior = ray[-1]
            if cell == prior:
                continue
            if cell[1] != prior[1] and cell[2] != prior[2]:
                if blocked((floor, cell[1], prior[2])) or blocked((floor, prior[1], cell[2])):
                    break
            ray.append(cell)
            visible.add(cell)
            if blocked(cell):
                break
        rays.append((ray, blocked(ray[-1])))
    return visible, rays


class RoomGraph:
    """Contract connected cells by architectural region, keeping split regions distinct."""

    def __init__(self, blueprint):
        self.base = blueprint
        self.revision = -1
        self.owner = {}
        self.adjacency = {}
        room_for = {cell: room for room, cells in blueprint.room_cells.items() for cell in cells}
        landings = {a for a, _ in blueprint.vertical}
        self.labels = {cell: (
            ("entrance/exit", cell) if cell in blueprint.exits else ("stair", cell) if cell in landings else
            ("door", cell) if cell in blueprint.doors else ("room", room_for[cell]) if cell in room_for else
            ("roof", cell[0]) if cell in blueprint.roof_cells else
            ("outside", 0) if cell in blueprint.exterior else ("corridor", cell[0]))
            for cell in blueprint.adjacency}

    def refresh(self, knowledge):
        if self.revision == knowledge.structural_revision:
            return
        graph = knowledge.adjacency
        self.owner = {}
        for cell in graph:
            if cell in self.owner:
                continue
            node = self.labels[cell], cell
            self.owner[cell] = node
            pending = deque([cell])
            while pending:
                source = pending.popleft()
                for target in graph[source]:
                    if (target not in self.owner and self.labels[target] == node[0]
                            and source in graph[target]):
                        self.owner[target] = node
                        pending.append(target)
        adjacency = defaultdict(set)
        for source, targets in graph.items():
            start = self.owner[source]
            adjacency[start]
            for target in targets:
                end = self.owner[target]
                if end != start:
                    adjacency[start].add(end)
        self.adjacency = dict(adjacency)
        self.revision = knowledge.structural_revision

    def distances(self, cell):
        start = self.owner.get(cell)
        return multi_source_bfs(self.adjacency, [start]) if start is not None else {}

