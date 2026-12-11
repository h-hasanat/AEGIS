"""Cell-volume flood physics and a finite ground-level pumping system."""
from collections import defaultdict, deque
from enum import StrEnum
from itertools import islice
from operator import itemgetter

FLOOR_HEIGHT_MM = 2800
DEEP_MM = 120
UNSAFE_MM = 450
INFLOW_PER_GROUND_CELL = (5, 12, 26)
STANDARD_INFLOW_PER_GROUND_CELL = (3, 5, 9)
STANDARD_INFLOW_RAMP_TICKS = (24, 18, 12)
STANDARD_VERTICAL_FLUX_LIMIT = 90
STANDARD_SURFACE_FILM_MM = 2
# The standard incident represents a rising, pressurized external supply.
# Its clock is accelerated for gameplay, while each cell still stores litres.
STANDARD_TICKS_PER_FLOOR = (30, 22, 16)
STANDARD_SHAFT_WATER_MM = 6
REPAIR_DELAY = 6
REPAIR_DURATION = 36


def water_severity(depth):
    if depth >= UNSAFE_MM:
        return 3
    if depth >= DEEP_MM:
        return 2
    return int(depth > 0)


class DrainageState(StrEnum):
    OPERATIONAL = "Operational"
    LIMITED = "Limited capacity"
    OFFLINE = "Offline"
    FAILED = "Failed"
    REPAIR = "Under repair"
    RESTORED = "Restored"


class DrainageMachine:
    """Service state advances independently of the hydraulic solver."""

    def __init__(self, ground_area, *, fitted):
        self.fitted = fitted
        self.state = DrainageState.LIMITED if fitted else DrainageState.OFFLINE
        self.rated_capacity = ground_area * 52
        self.limited_capacity = ground_area * 4
        self.overloaded_ticks = 0
        self.repair_start = None
        self.repair_end = None
        self.revision = 0
        self.events = []

    @property
    def capacity(self):
        if self.state in (DrainageState.OPERATIONAL, DrainageState.RESTORED):
            return self.rated_capacity
        return self.limited_capacity if self.state == DrainageState.LIMITED else 0

    def transition(self, tick, state, reason):
        if self.state != state:
            self.state = state
            self.revision += 1
            self.events.append(dict(tick=tick, state=state.value, reason=reason))

    def fail(self, tick, reason, *, schedule_repair=True):
        if self.state in (DrainageState.OFFLINE, DrainageState.REPAIR, DrainageState.FAILED):
            return
        self.transition(tick, DrainageState.FAILED, reason)
        self.repair_start = tick + REPAIR_DELAY if schedule_repair else None

    def begin_repair(self, tick):
        if self.state != DrainageState.FAILED:
            return False
        self.transition(tick, DrainageState.REPAIR, "Site crew servicing the pump and restoring full power")
        self.repair_start = None
        self.repair_end = tick + REPAIR_DURATION
        return True

    def advance(self, tick, inflow):
        if self.state == DrainageState.LIMITED:
            self.overloaded_ticks = self.overloaded_ticks + 1 if inflow > self.capacity else 0
            if self.overloaded_ticks >= 24:
                self.fail(tick, "Backup power tripped after sustained inflow above limited pump capacity")
        if self.repair_start is not None and tick >= self.repair_start:
            self.begin_repair(tick)
        if self.repair_end is not None and tick >= self.repair_end:
            self.repair_end = None
            self.transition(tick, DrainageState.RESTORED, "Pump repair completed; full capacity available")

    def snapshot(self, drained):
        return dict(state=self.state.value, fitted=self.fitted, capacity_l_per_tick=self.capacity,
                    drained_l_per_tick=drained, crew_start_tick=self.repair_start,
                    repair_due_tick=self.repair_end)


class HydraulicFlood:
    """Equal-area cells store water. Open edges transfer water down a head gradient."""

    def __init__(self, field, sources, severity, *, recovery=False, standard=False):
        self.field = field
        self.standard = standard
        self.sources = tuple(sorted(c for c in sources if not standard or c[0] == 0))
        self.ground = frozenset(c for c in field.blueprint.indoor if c[0] == 0)
        # One unit is a litre spread over a one-square-metre model cell (one mm).
        rates = STANDARD_INFLOW_PER_GROUND_CELL if standard else INFLOW_PER_GROUND_CELL
        self.inflow_capacity = len(self.ground) * rates[severity - 1]
        self.supply_head_mm = FLOOR_HEIGHT_MM * (field.blueprint.floors + 1)
        self._head_rise_ticks = STANDARD_TICKS_PER_FLOOR[severity - 1]
        self._inflow_ramp_ticks = STANDARD_INFLOW_RAMP_TICKS[severity - 1]
        self._pressure_head = 0
        self._pressurized = set()
        self.machine = DrainageMachine(len(self.ground), fitted=recovery and not standard)
        self.depths = dict.fromkeys(self.sources, 60)
        self.initial_volume = sum(self.depths.values())
        self.volume = self.initial_volume
        self.total_inflow = self.total_drained = self.inflow = self.drained = 0
        self.trend = "steady"
        self.revision = 0
        self._topology = None
        self._edges = ()
        self._floor_edge_ends = ()
        self._horizontal = {}
        self._feed_cells = ()
        self._intakes = ()
        self._component = {}
        self._shaft_links = ()
        self._shaft_outlets = {}
        self.first_wet = dict.fromkeys(self.sources, 0)
        self.drained_readings = {}

    @staticmethod
    def elevation(cell):
        return FLOOR_HEIGHT_MM * cell[0]

    def refresh_topology(self):
        f = self.field
        stamp = f.building.structure_revision, frozenset(f.roof_blocked)
        if stamp == self._topology:
            return
        self._topology = stamp
        domain = (f.blueprint.indoor | f.blueprint.roof_cells) - f.building.static_blocked
        self._edges = tuple((a, b, self.elevation(b) - self.elevation(a)) for a in sorted(domain)
                            for b in f.blueprint.adjacency[a] if a < b and b in domain
                            and f.link(a, b, protected_robot=True))
        edge_counts = [0] * (f.blueprint.floors + 1)
        self._horizontal = {c: [] for c in self.ground if f.structurally_open(c)}
        for a, b, rise in self._edges:
            edge_counts[a[0]] += 1
            if not rise and a[0] == 0:
                self._horizontal[a].append(b)
                self._horizontal[b].append(a)
        for floor in range(1, len(edge_counts)):
            edge_counts[floor] += edge_counts[floor - 1]
        self._floor_edge_ends = tuple(edge_counts)
        # A broken main supplies its immediate connected ground catchment.
        distance = {c: 0 for c in self.sources if c in self._horizontal}
        search = deque(distance)
        while search:
            c = search.popleft()
            if distance[c] >= 5:
                continue
            for peer in self._horizontal[c]:
                if peer not in distance:
                    distance[peer] = distance[c] + 1
                    search.append(peer)
        self._feed_cells = tuple(sorted(distance))
        corridor = f.building.corridor_row
        self._intakes = tuple(c for c in self._horizontal
                              if (c[1] == corridor and c[2] % 3 == 0) or c in self.sources)
        if self.standard:
            self._map_pressure_paths(domain)

    def _map_pressure_paths(self, domain):
        horizontal = defaultdict(list)
        shafts = []
        for a, b, rise in self._edges:
            if rise:
                shafts.append((a, b))
            else:
                horizontal[a].append(b)
                horizontal[b].append(a)
        components = {}
        for origin in sorted(domain):
            if origin in components:
                continue
            components[origin] = origin
            pending = deque([origin])
            while pending:
                for peer in horizontal.get(pending.popleft(), ()):
                    if peer not in components:
                        components[peer] = origin
                        pending.append(peer)
        # Pressurized spill is local to the connected landing. The rest of the
        # floor receives water only through its open horizontal edges.
        outlets = {}
        for landing in {upper for _, upper in shafts}:
            cells = {landing}
            frontier = cells.copy()
            for _ in range(2):
                frontier = {neighbor for cell in frontier for neighbor in horizontal[cell]} - cells
                cells.update(frontier)
            outlets[landing] = cells
        self._component = components
        self._shaft_links = shafts
        self._shaft_outlets = outlets

    def _pressure_outlets(self, tick):
        """The same finite supply can discharge through connected wet shafts."""
        self._pressure_head = min(self.supply_head_mm, tick * FLOOR_HEIGHT_MM // self._head_rise_ticks)
        capacity = self.inflow_capacity * min(tick, self._inflow_ramp_ticks) // self._inflow_ramp_ticks
        connected = {self._component[cell] for cell in self._feed_cells}
        self._pressurized.clear()
        outlets = defaultdict(set)
        for lower, upper in self._shaft_links:
            wet_since = self.first_wet.get(lower)
            if (self._component[lower] in connected and wet_since is not None
                    and self.depths.get(lower, 0) >= STANDARD_SHAFT_WATER_MM
                    and tick - wet_since >= self._head_rise_ticks
                    and self._pressure_head > self.elevation(upper)):
                connected.add(self._component[upper])
                self._pressurized.add((lower, upper))
                outlets[upper[0]].update(self._shaft_outlets[upper])
        if not outlets:
            return [(self._feed_cells, capacity)]
        # Split one finite breach flow between the ground catchment and the
        # floors served by submerged shafts.
        elevated = capacity * 45 // 100
        share, extra = divmod(elevated, len(outlets))
        return [(self._feed_cells, capacity - elevated), *(
            (sorted(outlets[floor]), share + (index < extra))
            for index, floor in enumerate(sorted(outlets)))]

    def propagate(self):
        """Use the pre-transfer state for all flux proposals and conserve water."""
        outgoing = defaultdict(list)
        levels = self.depths
        if not levels or not self._edges:
            return
        standard = self.standard
        divisor = 4 if standard else 6
        vertical_limit = STANDARD_VERTICAL_FLUX_LIMIT if standard else 340
        # Edges are ordered by their lower endpoint's floor. Both endpoints
        # above the highest wet floor are dry in this pre-transfer snapshot.
        highest = max(map(itemgetter(0), levels))
        edge_end = self._floor_edge_ends[min(highest, len(self._floor_edge_ends) - 1)]
        depth_at = levels.get
        pressured = self._pressurized
        for a, b, rise in islice(self._edges, edge_end):
            left, right = depth_at(a, 0), depth_at(b, 0)
            if not left and not right:
                continue
            gradient = left - right - rise
            if rise and (a, b) in pressured:
                # Supply pressure supports the column in this shaft. Other
                # open shafts still allow ordinary gravity drainage.
                gradient += rise
            transfer = abs(gradient) // divisor
            if not transfer:
                continue
            if rise and transfer > vertical_limit:
                transfer = vertical_limit
            if gradient > 0 and left:
                outgoing[a].append((b, left if left < transfer else transfer))
            elif gradient < 0 and right:
                outgoing[b].append((a, right if right < transfer else transfer))
        changes = defaultdict(int)
        for origin, targets in outgoing.items():
            demand = sum(amount for _, amount in targets)
            available = max(0, levels[origin] - STANDARD_SURFACE_FILM_MM) if standard else levels[origin]
            for peer, amount in targets:
                units = amount if demand <= available else amount * available // demand
                if standard and units:
                    # An indoor cell cannot hold a column taller than its ceiling.
                    space = FLOOR_HEIGHT_MM - depth_at(peer, 0) - changes.get(peer, 0)
                    if space < units:
                        units = space if space > 0 else 0
                if units:
                    changes[origin] -= units
                    changes[peer] += units
        for cell, amount in changes.items():
            levels[cell] = levels.get(cell, 0) + amount
            if levels[cell] == 0:
                del levels[cell]

    def pump(self):
        self.drained_readings.clear()
        if not self.machine.capacity:
            return 0
        # The pump manifold can draw only from a wet ground basin connected to an intake.
        levels = self.depths
        draw = {c for c in self._intakes if c in levels}
        pending = deque(draw)
        while pending:
            for peer in self._horizontal[pending.popleft()]:
                if peer in levels and peer not in draw:
                    draw.add(peer)
                    pending.append(peer)
        volume = sum(levels[c] for c in draw)
        cap = min(volume, self.machine.capacity)
        if not cap:
            return 0
        remainder = cap
        for cell in sorted(draw):
            amount = min(levels[cell], max(1, levels[cell] * cap // volume), remainder)
            levels[cell] -= amount
            remainder -= amount
            if amount:
                self.drained_readings[cell] = levels[cell]
            if not levels[cell]:
                del levels[cell]
            if not remainder:
                break
        # Distribute leftover litre-rounding across still-wet eligible cells.
        for cell in sorted(draw & levels.keys(), key=lambda c: (-levels[c], c)):
            if not remainder:
                break
            amount = min(levels[cell], remainder)
            levels[cell] -= amount
            remainder -= amount
            if amount:
                self.drained_readings[cell] = levels[cell]
            if not levels[cell]:
                del levels[cell]
        return cap - remainder

    def advance(self, tick):
        self.refresh_topology()
        feeds = (self._pressure_outlets(tick) if self.standard
                 else [(self._feed_cells, self.inflow_capacity)])
        self.inflow = 0
        for cells, capacity in feeds:
            if not cells:
                continue
            share, extra = divmod(capacity, len(cells))
            for index, cell in enumerate(cells):
                local = self.depths.get(cell, 0)
                head = self._pressure_head - self.elevation(cell) if self.standard else self.supply_head_mm
                supply = min(share + int(index < extra), max(0, (head - local) // 4))
                if self.standard:
                    supply = min(supply, FLOOR_HEIGHT_MM - local)
                if supply:
                    self.depths[cell] = local + supply
                    self.inflow += supply
        if not self.standard:
            self.machine.advance(tick, self.inflow)
        self.propagate()
        self.drained = 0 if self.standard else self.pump()
        self.total_inflow += self.inflow
        self.total_drained += self.drained
        end = self.initial_volume + self.total_inflow - self.total_drained
        self.trend = "rising" if end > self.volume else "falling" if end < self.volume else "steady"
        self.volume = end
        for cell in self.depths:
            self.first_wet.setdefault(cell, tick)
        self.revision += 1

    @property
    def recovering(self):
        return bool(self.machine.repair_start is not None or self.machine.repair_end is not None
                    or self.drained > self.inflow and self.volume > 0)

    def snapshot(self):
        floors = defaultdict(int)
        for cell, depth in self.depths.items():
            floors[cell[0]] = max(floors[cell[0]], depth)
        first_wet = {}
        for cell, tick in self.first_wet.items():
            floor = cell[0]
            first_wet[floor] = min(tick, first_wet.get(floor, tick))
        return dict(volume_l=self.volume, initial_volume_l=self.initial_volume, trend=self.trend,
                    inflow_l_per_tick=self.inflow, total_inflow_l=self.total_inflow, total_drained_l=self.total_drained,
                    max_depth_mm=max(floors.values(), default=0), floors_max_depth_mm=dict(sorted(floors.items())),
                    highest_wet_floor=max(floors, default=None), supply_head_mm=self.supply_head_mm, drainage=self.machine.snapshot(self.drained),
                    current_supply_head_mm=self._pressure_head if self.standard else self.supply_head_mm,
                    crew_history=self.machine.events.copy(),
                    first_wet_tick_by_floor=dict(sorted(first_wet.items())))

