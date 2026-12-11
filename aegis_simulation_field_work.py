"""Mission sizing and exclusive floor/room search assignments."""
from collections import Counter
from dataclasses import dataclass
from enum import Enum
from math import ceil
from time import perf_counter_ns

from aegis_navigation_instrumentation import current_metrics
from aegis_navigation_structures import PriorityQueue
from aegis_simulation_field_map import RoomGraph
from aegis_simulation_rescue import VictimState


class RoomState(str, Enum):
    UNEXPLORED = "UNEXPLORED"
    ASSIGNED = "ASSIGNED"
    SEARCHING = "SEARCHING"
    VICTIM_DETECTED = "VICTIM_DETECTED"
    RESCUE_IN_PROGRESS = "RESCUE_IN_PROGRESS"
    CLEARED = "CLEARED"
    CURRENTLY_INACCESSIBLE = "CURRENTLY_INACCESSIBLE"
    CONFIRMED_INACCESSIBLE = "CONFIRMED_INACCESSIBLE"
    REINSPECTION_REQUIRED = "REINSPECTION_REQUIRED"


@dataclass
class RoomSearch:
    name: str
    floor: int
    cells: frozenset
    owner: str | None = None
    state: RoomState = RoomState.UNEXPLORED
    verified: int = 0
    since: int = 0


def recommendation(blueprint, ratio=3, capacity=12):
    room_count = Counter(room.floor for room in blueprint.rooms)
    desired = [ceil(room_count[f] / ratio) for f in range(blueprint.floors)]
    # Oversized floors add one unit if the resource and entrance limits allow it.
    for floor in range(blueprint.floors):
        area = sum(len(blueprint.room_cells[r.name]) for r in blueprint.rooms if r.floor == floor)
        if area > 90 * max(1, room_count[floor]):
            desired[floor] += 1
    limits = min(capacity, max(1, 8 * len(blueprint.entrances)))
    allocation = [0] * len(desired)
    for floor in floor_order(desired)[:limits]:
        allocation[floor] += 1
    return tuple(allocation)


def floor_order(desired):
    return [floor for cycle in range(max(desired, default=0))
            for floor, count in enumerate(desired) if count > cycle]


class FloorCoordinator:
    """Claims rooms using discovered links, coverage and existing rescue ownership."""

    def __init__(self, blueprint):
        self.graph = RoomGraph(blueprint)
        self.rooms = {room.name: RoomSearch(room.name, room.floor, blueprint.room_cells[room.name])
                      for room in blueprint.rooms if blueprint.room_cells[room.name]}
        self.claims = {}
        self.duplicates = 0
        self._distance_cache = {}
        self._graph_revision = -1

    def release(self, robot):
        name = self.claims.pop(robot.id, None)
        if name is not None:
            self.rooms[name].owner = None

    def reinspection(self, cell, tick):
        for room in self.rooms.values():
            if cell in room.cells and room.state == RoomState.CLEARED:
                room.since = tick
                room.state = RoomState.REINSPECTION_REQUIRED

    def distances(self, cell, graph_mode):
        if not graph_mode:
            return {}
        node = self.graph.owner.get(cell)
        if node not in self._distance_cache:
            metrics = current_metrics.get()
            started = perf_counter_ns()
            result = self.graph.distances(cell)
            if metrics is not None:
                metrics.expanded_nodes += len(result)
                metrics.record("Room graph BFS", perf_counter_ns() - started, len(result))
            self._distance_cache[node] = result
        return self._distance_cache[node]

    def refresh(self, known, robots, tasks, rescued, now):
        self.graph.refresh(known)
        if self._graph_revision != self.graph.revision:
            self._graph_revision = self.graph.revision
            self._distance_cache.clear()
        reachable = set()
        for robot in robots:
            if robot.operational and not robot.recalling and not robot.withdrawn:
                reachable.update(self.distances(robot.position, True))
        active_by_room = {}
        for key, task in tasks.items():
            if key not in rescued:
                for room in self.rooms.values():
                    if task.position in room.cells:
                        active_by_room.setdefault(room.name, []).append(task)
                        break
        for name, room in self.rooms.items():
            room.verified = sum(cell in known.cells and known.cells[cell].tick >= room.since for cell in room.cells)
            pending = active_by_room.get(name, [])
            unverified = [cell for cell in room.cells if cell not in known.cells or known.cells[cell].tick < room.since]
            if pending:
                room.state = (RoomState.RESCUE_IN_PROGRESS if any(task.owner for task in pending)
                              else RoomState.VICTIM_DETECTED)
            elif not unverified:
                room.state = RoomState.CLEARED
            elif not any(self.graph.owner.get(cell) in reachable for cell in unverified):
                room.state = RoomState.CURRENTLY_INACCESSIBLE
            elif room.since:
                room.state = RoomState.REINSPECTION_REQUIRED
            elif room.owner:
                room.state = RoomState.SEARCHING if room.verified else RoomState.ASSIGNED
            else:
                room.state = RoomState.SEARCHING if room.verified else RoomState.UNEXPLORED
            if room.state in (RoomState.CLEARED, RoomState.CURRENTLY_INACCESSIBLE) and room.owner:
                self.claims.pop(room.owner, None)
                room.owner = None

    def choices(self, robot, known, hierarchical):
        distances = self.distances(robot.position, hierarchical)
        queue = PriorityQueue()
        for room in self.rooms.values():
            if room.owner not in (None, robot.id) or room.state in (RoomState.CLEARED, RoomState.CURRENTLY_INACCESSIBLE):
                continue
            unverified = {cell for cell in room.cells
                          if cell not in known.cells or known.cells[cell].tick < room.since}
            if not unverified:
                continue
            points = (unverified | {cell for target in unverified for cell in known.adjacency.get(target, ())
                                    if cell in room.cells}) & known.adjacency.keys()
            if hierarchical:
                points = {p for p in points if self.graph.owner.get(p) in distances}
            if not points:
                continue
            floor_penalty = 0 if room.floor in robot.floors else 16
            point_rank = lambda cell: (known._heuristic(robot.position, cell)
                                      - 1.25 * sum(target in unverified for target in known.adjacency[cell]),
                                      cell == robot.position, cell)
            options = sorted(points, key=point_rank)[:5]
            estimate = distances[self.graph.owner[options[0]]] if hierarchical else point_rank(options[0])[0]
            queue.push((floor_penalty + estimate - 6 * (room.owner == robot.id), room.name), (room, options))
        while queue:
            yield queue.pop()

    def claim(self, robot, room):
        if room.owner not in (None, robot.id):
            self.duplicates += 1
            return False
        if self.claims.get(robot.id) != room.name:
            self.release(robot)
            self.claims[robot.id] = room.name
            room.owner = robot.id
            return True
        return False

