"""Allocate distinct, reachable scouting frontiers from the shared LiDAR map."""
from collections import deque
from time import perf_counter_ns

from aegis_navigation_instrumentation import current_metrics


class FrontierSurvey:
    def __init__(self, world):
        self.world = world
        self.goals = {}
        self.last_coverage = None
        self.gain_cache = {}

    def _information(self, target):
        if target not in self.gain_cache:
            w = self.world
            edges = w.building.adjacency
            around = {neighbor for cell in edges[target] for neighbor in edges[cell] if neighbor[0] == target[0]}
            around.update(cell for cell in edges[target] if cell[0] == target[0])
            self.gain_cache[target] = len((around | {target}) - w.visible)
        return self.gain_cache[target]

    def choices(self, robot):
        w, origin = self.world, robot.position
        if self.last_coverage != (len(w.visible), w.building.revision):
            self.last_coverage = len(w.visible), w.building.revision
            self.gain_cache.clear()
        other_goals = {goal for owner, goal in self.goals.items() if owner != robot.id and
                       w.rescue.available(w.robots_by_id[owner])}
        existing = self.goals.get(robot.id)
        if (existing in w.building.adjacency and existing != origin and existing not in other_goals
                and self._information(existing) > 0 and w.coordination.waits.get(robot.id, 0) < 5):
            yield existing

        reachable = self.distance(origin, w.parked_cells() - {origin})
        ranked = []
        survey = {point for points in w.survey_points.values() for point in points} - robot.surveyed
        for cell, travel in reachable.items():
            if cell == origin or cell == existing or cell in other_goals:
                continue
            gain = self._information(cell)
            if not gain:
                continue
            overlaps = any(other[0] == cell[0] and abs(other[1] - cell[1]) + abs(other[2] - cell[2]) <= 4
                           for other in other_goals)
            slack = w.safe_until(cell) - w.steps - travel
            useful_window = 0 if slack >= 24 else max(0, slack) / 6
            floor = 0 if cell[0] in robot.floors else 9
            rooms = 7 if cell in survey else 0
            unknown = 3 if cell not in w.visible else 0
            score = 0.95 * travel + floor + 14 * overlaps - 0.72 * gain - rooms - unknown - useful_window
            ranked.append((score, cell))
        yield from (cell for _, cell in sorted(ranked)[:12])

    def distance(self, origin, blocked=frozenset()):
        started = perf_counter_ns()
        w = self.world
        allowed = w.movement_rule()
        distance = {origin: 0}
        queue = deque([origin])
        while queue:
            cell = queue.popleft()
            elapsed = distance[cell]
            for target in w.building.adjacency.get(cell, ()):
                if target not in distance and target not in blocked and (allowed is None or allowed(cell, target, elapsed)):
                    distance[target] = elapsed + 1
                    queue.append(target)
        metrics = current_metrics.get()
        if metrics is not None:
            metrics.expanded_nodes += len(distance)
            metrics.record("Frontier BFS", perf_counter_ns() - started, len(distance))
        return distance
