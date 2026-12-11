"""Procedural multi-floor building model with weighted directed navigation."""
from dataclasses import dataclass
from math import isfinite
from time import perf_counter_ns

from aegis_navigation_graph import WeightedDigraph
from aegis_navigation_instrumentation import current_metrics
from aegis_navigation_search import Algorithm, astar, bfs, dfs, dijkstra

Location = tuple[int, int, int]  # floor, row, column
UNSAFE_SEVERITY = 3


@dataclass(frozen=True)
class BuildingConfig:
    width: int = 25
    height: int = 18
    floors: int = 3

    def __post_init__(self):
        if self.width < 12:
            raise ValueError("Building width must be at least 12 cells")
        if self.height < 12:
            raise ValueError("Building height must be at least 12 cells")
        if self.floors < 1:
            raise ValueError("A building must have at least one floor")


@dataclass(frozen=True)
class Room:
    floor: int
    number: int
    top: int
    left: int
    bottom: int
    right: int
    name: str


class MultiFloorBuilding:
    """A generated building and its directed, weighted walkable-cell graph.

    Edges are directed because entering a cell can have asymmetric hazard,
    congestion and doorway costs. Stair shafts connect matching landings on
    adjacent floors and can be closed independently.
    """

    def __init__(self, config=None):
        self.config = config or BuildingConfig()
        self.width = self.config.width
        self.height = self.config.height
        self.floor_count = self.config.floors
        self.corridor_row = self.height // 2
        self.rooms = []
        self.corridors = set()
        self.doors = set()
        self.exits = set()
        self.charging_stations = set()
        self.stair_landings = {}
        self.staircase_ids = ("WEST_STAIR", "EAST_STAIR")
        self.blocked_stairs = set()
        self.static_blocked = set()
        self.walkable = set()
        self.dynamic_obstacles = set()
        self.closed_exits = set()
        self.hazard_severity = {}
        self.congestion_costs = {}
        self.disaster_severity = {}
        self.structural_damage = set()
        self.damaged_stairs = set()
        self.spread_adjacency = {}
        self.structure_revision = 0
        self.graph = WeightedDigraph()
        self.rebuild_layout()

    @property
    def adjacency(self):
        return self.graph.adjacency

    @property
    def revision(self):
        return self.graph.revision

    @property
    def closed_staircases(self):
        return self.blocked_stairs | self.damaged_stairs

    @property
    def active_hazards(self):
        return {cell: self.severity_at(cell) for cell in self.hazard_severity.keys() | self.disaster_severity.keys()}

    def in_bounds(self, loc):
        f, r, c = loc
        return 0 <= f < self.floor_count and 0 <= r < self.height and 0 <= c < self.width

    def rebuild_layout(self):
        """Create six rooms per floor, central halls, exits and two stairwells."""
        w, h, nf = self.width, self.height, self.floor_count
        corridor_top = self.corridor_row - 1
        corridor_bottom = self.corridor_row
        vertical_walls = (w // 3, (2*w) // 3)
        segments = [(1, vertical_walls[0]-1),
                    (vertical_walls[0]+1, vertical_walls[1]-1),
                    (vertical_walls[1]+1, w-2)]
        self.rooms.clear()
        self.corridors.clear()
        self.doors.clear()
        self.exits.clear()
        self.charging_stations.clear()
        self.stair_landings.clear()
        self.static_blocked.clear()

        for floor in range(nf):
            for row in (corridor_top, corridor_bottom):
                self.corridors.update((floor, row, col) for col in range(1, w-1))
            # Perimeter walls. Two ground-level exits remain open to outside.
            for col in range(w):
                for row in (0, h-1):
                    loc = (floor, row, col)
                    if floor == 0 and col == w//2:
                        self.exits.add(loc)
                    else:
                        self.static_blocked.add(loc)
            for row in range(h):
                for col in (0, w-1):
                    self.static_blocked.add((floor, row, col))

            # North and south room bands open onto the central corridor.
            bands = ((1, corridor_top-1), (corridor_bottom+1, h-2))
            number = 1
            for top, bottom in bands:
                door_row = (top+bottom)//2
                for left, right in segments:
                    if left > right:
                        continue
                    self.rooms.append(Room(floor, number, top, left, bottom, right,
                                           f"F{floor+1}-R{number}"))
                    number += 1
                    door_col = (left+right)//2
                    door = (floor, bottom if top == 1 else top, door_col)
                    self.doors.add(door)
                    # Room division walls and door openings.
                    for wall_col in vertical_walls:
                        self.static_blocked.update(
                            (floor, row, wall_col) for row in range(top, bottom+1)
                            if row != door_row
                        )
                        self.doors.add((floor, door_row, wall_col))
                    wall_row = bottom if top == 1 else top
                    self.static_blocked.update(
                        (floor, wall_row, col) for col in range(left, right+1)
                        if col != door_col
                    )

            # A two-stair spine and a small bank of chargers sit in the hall.
            for stair_id, col in zip(self.staircase_ids, (2, w-3)):
                landing = (self.corridor_row, col)
                self.stair_landings.setdefault(stair_id, {})[floor] = landing
            charger_cols = sorted({w//2, min(w//2+1, w-3)})
            self.charging_stations.update((floor, self.corridor_row, col) for col in charger_cols)

        self.walkable = {
            (floor, row, col)
            for floor in range(nf) for row in range(h) for col in range(w)
            if (floor, row, col) not in self.static_blocked
        }
        self.dynamic_obstacles.intersection_update(self.walkable)
        self.closed_exits.intersection_update(self.exits)
        self.rebuild_graph()

    def traversable(self, loc):
        return loc in self.adjacency

    def severity_at(self, loc):
        return max(self.hazard_severity.get(loc, 0), self.disaster_severity.get(loc, 0))

    def _edge_cost(self, destination, base_cost=1.0):
        severity = self.severity_at(destination)
        congestion = self.congestion_costs.get(destination, 0.0)
        door = 0.75 if destination in self.doors else 0.0
        return base_cost + severity*4.0 + congestion + door

    def rebuild_graph(self):
        """Rebuild structural edges and publish the weighted navigation graph."""
        topology = {loc: [] for loc in self.walkable - self.dynamic_obstacles
                    - self.structural_damage - self.closed_exits}
        for loc in topology:
            floor, row, col = loc
            for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                neighbor = (floor, row+dr, col+dc)
                if neighbor in topology:
                    topology[loc].append(neighbor)
        closed_stairs = self.closed_staircases
        for stair_id, landings in self.stair_landings.items():
            if stair_id in closed_stairs:
                continue
            for floor in range(self.floor_count-1):
                if floor not in landings or floor + 1 not in landings:
                    continue
                lower = (floor, *landings[floor])
                upper = (floor+1, *landings[floor+1])
                if lower in topology and upper in topology:
                    topology[lower].append(upper)
                    topology[upper].append(lower)
        if topology != self.spread_adjacency:
            self.spread_adjacency = topology
            self.structure_revision += 1
        self._refresh_weights()

    def _refresh_weights(self):
        safe = {loc for loc in self.spread_adjacency if self.severity_at(loc) < UNSAFE_SEVERITY}
        self.graph.replace({
            source: {target: self._edge_cost(target, 3.0 if source[0] != target[0] else 1.0)
                     for target in targets if target in safe}
            for source, targets in self.spread_adjacency.items() if source in safe
        })

    def set_obstacle(self, loc, blocked=True):
        if loc not in self.walkable:
            return False
        if blocked:
            self.dynamic_obstacles.add(loc)
        else:
            self.dynamic_obstacles.discard(loc)
        self.rebuild_graph()
        return True

    def set_stair_blocked(self, stair_id, blocked=True):
        if stair_id not in self.stair_landings:
            raise KeyError(f"Unknown staircase: {stair_id}")
        if blocked:
            self.blocked_stairs.add(stair_id)
        else:
            self.blocked_stairs.discard(stair_id)
        self.rebuild_graph()

    def set_exit_open(self, loc, is_open=True):
        if loc not in self.exits:
            raise ValueError(f"Not an emergency exit: {loc}")
        if is_open:
            self.closed_exits.discard(loc)
        else:
            self.closed_exits.add(loc)
        self.rebuild_graph()

    def set_hazard(self, loc, severity):
        if loc not in self.walkable:
            raise ValueError(f"Hazard location is not walkable: {loc}")
        level = int(severity)
        if level > 0:
            self.hazard_severity[loc] = level
        else:
            self.hazard_severity.pop(loc, None)
        self._refresh_weights()

    def set_congestion(self, loc, cost):
        if loc not in self.walkable:
            raise ValueError(f"Congestion location is not walkable: {loc}")
        cost = float(cost)
        if not isfinite(cost):
            raise ValueError("Congestion cost must be finite")
        self.congestion_costs[loc] = max(0.0, cost)
        self._refresh_weights()

    def set_disaster_severity(self, levels):
        if levels != self.disaster_severity:
            self.disaster_severity = levels
            self._refresh_weights()

    def clear_disaster(self):
        self.disaster_severity = {}
        self.structural_damage.clear()
        self.damaged_stairs.clear()
        self.rebuild_graph()

    def shortest_path(self, start: Location, goal: Location, algorithm=Algorithm.DIJKSTRA, *, allowed=None):
        """Return the selected route and its current weight, or ``([], inf)``."""
        metrics = current_metrics.get()
        if metrics is None:
            return self._search(start, goal, algorithm, allowed)
        started = perf_counter_ns()
        initial_nodes = metrics.expanded_nodes
        try:
            return self._search(start, goal, algorithm, allowed)
        finally:
            metrics.record(Algorithm(algorithm).value, perf_counter_ns() - started, metrics.expanded_nodes - initial_nodes)

    def _search(self, start, goal, algorithm, allowed):
        if not self.graph.weakly_connected(start, goal):
            return [], float("inf")
        if algorithm == Algorithm.ASTAR:
            return astar(self.adjacency, start, goal, self._heuristic, allowed)
        search = {Algorithm.BFS: bfs, Algorithm.DFS: dfs, Algorithm.DIJKSTRA: dijkstra}[algorithm]
        return search(self.adjacency, start, goal, allowed)

    @staticmethod
    def _heuristic(start, goal):
        return 3 * abs(start[0] - goal[0]) + abs(start[1] - goal[1]) + abs(start[2] - goal[2])

    def exits_reachable_from(self, start):
        reached = self.graph.reachable_from(start)
        return [exit_loc for exit_loc in sorted(self.exits) if exit_loc in reached]

    def floor_cells(self, floor):
        return {(row, col) for f, row, col in self.walkable if f == floor}

    def floor_walls(self, floor):
        walls = self.static_blocked | self.dynamic_obstacles | self.structural_damage
        return {(row, col) for f, row, col in walls if f == floor}
