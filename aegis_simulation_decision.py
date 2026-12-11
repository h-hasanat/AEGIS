"""Deadline- and energy-aware evaluation of multi-leg rescue options."""
from dataclasses import dataclass
from math import inf, isfinite

from aegis_navigation_search import Algorithm

MOVE_ENERGY = 0.45
# The existing battery model charges motion, but not stationary waiting.
WAIT_ENERGY = 0.0


@dataclass(frozen=True)
class RescuePlan:
    approach: tuple
    escort: tuple
    exit: tuple
    charger: tuple | None
    eta: int
    waits: int
    energy: float
    slack: float
    weight: float
    deadline: float = inf

    def explanation(self):
        slack = "No modeled deadline" if not isfinite(self.slack) else f"{int(self.slack)} ticks safety slack"
        x = self.exit
        return f"ETA {self.eta} ticks / {slack} / Exit F{x[0]+1} R{x[1]} C{x[2]} / {self.energy:.1f}% energy"


class DecisionPlanner:
    def __init__(self, mission):
        self.world = mission
        self.tick = -1
        self.cache = {}
        self.chargers = {}

    def _begin(self):
        if self.tick != self.world.steps:
            self.tick = self.world.steps
            self.cache.clear()
            self.chargers.clear()

    def _schedule(self, owner, path, delay=0, *, follower=False):
        """Insert bounded waits at conflicting cells, checking both entity deadlines."""
        w = self.world
        table = w.coordination.table
        allowed = w.movement_rule()
        steps = delay
        wait = 0
        slack = w.safe_until(path[0]) - (w.steps + delay)
        for source, target in zip(path, path[1:]):
            while not table.free(owner, source, target, w.steps + steps + 1):
                if wait == 6 or (allowed and not allowed(source, source, steps + int(follower))):
                    return None
                wait += 1
                steps += 1
            if allowed and not allowed(source, target, steps + int(follower)):
                return None
            slack = min(slack, w.safe_until(source) - (w.steps + steps + 1 + int(follower)),
                        w.safe_until(target) - (w.steps + steps + 2 + int(follower)))
            steps += 1
        return steps, wait, slack

    def charger_route(self, source, delay=0, owner=None):
        self._begin()
        key = (source, delay, owner)
        if key not in self.chargers:
            b = self.world.building
            queues = self.world.charging.queues
            stations = sorted(b.charging_stations, key=lambda s: (b._heuristic(source, s) + 4 * len(queues.get(s, ())), s))
            options = []
            for station in stations[:4]:
                if not b.traversable(station):
                    continue
                route, cost = self.world.rescue.route(source, station, delay=delay)
                if not route:
                    continue
                turns = len(route) - 1 + 4 * len(queues.get(station, ()))
                if self.world.steps + delay + turns + 2 < self.world.safe_until(station):
                    options.append((turns + cost * 0.15, route))
            self.chargers[key] = min(options, default=(inf, []), key=lambda item: item[0])[1]
        return self.chargers[key]

    def plan(self, robot, task, *, escorting=False):
        self._begin()
        key = (robot.id, robot.position, task.position, escorting, round(robot.battery, 2), self.world.building.revision)
        if key not in self.cache:
            self.cache[key] = self._evaluate(robot, task, escorting)
        return self.cache[key]

    def _evaluate(self, robot, task, escorting):
        w = self.world
        source = robot.position
        options = []
        approaches = [([source], 0)] if escorting else [w.rescue.route(source, task.position, method)
                                                       for method in (Algorithm.ASTAR, Algorithm.BFS)]
        has_approach = False
        safe_exit = False
        for approach, approach_cost in approaches:
            if not approach:
                continue
            arrival = self._schedule(robot.id, approach)
            if arrival is None:
                continue
            has_approach = True
            start = approach[-1]
            for exit_cell, line in w.rescue.exit_queues.items():
                escort, cost = w.rescue.route(start, exit_cell, delay=arrival[0] + int(w.outdoor))
                if not escort:
                    continue
                scheduled = self._schedule(robot.id, escort, arrival[0], follower=w.outdoor)
                if scheduled is None:
                    continue
                eta, waits, slack = scheduled
                service_wait = max(0, len(line) * (2 if w.outdoor else 1) - max(0, eta - 1))
                if service_wait:
                    staging = escort[-2] if len(escort) > 1 else exit_cell
                    slack = min(slack, w.safe_until(staging) - w.steps - eta - service_wait - 2)
                eta += service_wait + (3 if w.outdoor else 0)
                slack = min(slack, arrival[2], w.safe_until(exit_cell) - w.steps - eta)
                if slack <= 0:
                    continue
                safe_exit = True
                charger = self.charger_route(exit_cell, eta, robot.id)
                if not charger:
                    continue
                total_wait = arrival[1] + waits + service_wait
                energy = ((len(approach) + len(escort) + len(charger) - 3) * MOVE_ENERGY
                          + total_wait * WAIT_ENERGY + w.config.reserve_energy)
                if energy <= robot.battery:
                    options.append(RescuePlan(tuple(approach), tuple(escort), exit_cell, charger[-1], eta,
                                              total_wait, energy, slack, approach_cost + cost))
        if options:
            return min(options, key=lambda p: (p.eta + p.weight * 0.2 + 10 / max(p.slack, 1), p.energy)), ""
        if safe_exit:
            return None, "Insufficient energy or no safe post-escort charger"
        if has_approach:
            return None, "No exit itinerary meets the forecast deadline and reservations"
        return None, "No safe approach from this unit"


class F1DecisionPlanner(DecisionPlanner):
    """Evaluate an itinerary's actual lead, follower and exterior timing."""

    def _options(self, source, target, delay=0, detour=None):
        seen = set()
        methods = [(Algorithm.ASTAR, None), (Algorithm.BFS, None)]
        if detour is not None and self.world.coordination.table.cells:
            methods.append((Algorithm.ASTAR, detour))
        for method, restriction in methods:
            path, weight = self.world.rescue.route(source, target, method, delay, extra_allowed=restriction)
            fingerprint = tuple(path)
            if path and fingerprint not in seen:
                seen.add(fingerprint)
                yield path, weight

    def _deadline(self, source, target):
        w = self.world
        deadline = min(w.safe_until(source), w.safe_until(target))
        if source[0] != target[0]:
            for shaft, landings in w.building.stair_landings.items():
                if landings.get(source[0]) == source[1:] and landings.get(target[0]) == target[1:]:
                    return min(deadline, w.shaft_deadlines.get(shaft, inf))
        return deadline

    def _leg(self, robot, path, start, follower=None):
        w = self.world
        allowed, table = w.movement_rule(), w.coordination.table
        now, wait, slack, deadline = start, 0, inf, inf
        for source, target in zip(path, path[1:]):
            def free():
                tick = w.steps + now + 1
                return (table.free(robot, source, target, tick) and (follower is None or
                        table.free(f"escort:{robot}", follower, source, tick) or
                        table.cells.get((tick, source)) == robot))

            while not free():
                if (wait == 4 or (allowed and (not allowed(source, source, now) or
                                              (follower is not None and not allowed(follower, follower, now))))):
                    return None
                wait += 1
                now += 1
            if allowed and (not allowed(source, target, now) or
                            (follower is not None and not allowed(follower, source, now))):
                return None
            for a, b in ((source, target),) if follower is None else ((source, target), (follower, source)):
                window = self._deadline(a, b)
                if window - w.steps - now - 1 < slack:
                    slack, deadline = window - w.steps - now - 1, window
            if follower is not None:
                follower = source
            now += 1
        return now, wait, slack, deadline, follower

    def _evaluate(self, robot, task, escorting):
        w = self.world
        rule = w.movement_rule()
        source = robot.position
        table = w.coordination.table
        detour = lambda a, b, elapsed: table.free(robot.id, a, b, w.steps + elapsed + 1)
        approaches = [([source], 0)] if escorting else list(self._options(source, task.position, detour=detour))
        if not approaches:
            return None, "has no safe approach"
        options = []
        exit_window = False
        for approach, approach_cost in approaches:
            arrival = self._leg(robot.id, approach, 0)
            if arrival is None:
                continue
            pickup = approach[-1]
            start = arrival[0] + int(len(approach) == 1 and not escorting)
            follower = (task.position if escorting else pickup) if w.outdoor else None
            if start > arrival[0] and rule and not rule(pickup, pickup, arrival[0]):
                continue
            for exit_cell, queue in w.rescue.exit_queues.items():
                if not w.building.traversable(exit_cell):
                    continue
                exit_options = self._options(pickup, exit_cell, start, detour=lambda a, b, delay:
                                             detour(a, b, start + delay))
                for escort, cost in exit_options:
                    leg = self._leg(robot.id, escort, start, follower)
                    if leg is None:
                        continue
                    eta, travel_wait, slack, deadline, human = leg
                    service_wait = max(0, len([owner for owner in queue if owner != robot.id]) * 2 - eta)
                    stages = ((human, exit_cell), (exit_cell, exit_cell)) if w.outdoor else ()
                    if w.outdoor and human == exit_cell:
                        stages = stages[1:]
                    if stages and (stages[0][0] != exit_cell and
                                   exit_cell not in w.building.adjacency.get(stages[0][0], {})):
                        continue
                    start_service = eta - int(len(escort) > 1)
                    if rule and (any(not rule(human, human, start_service + offset) for offset in range(service_wait)) or
                                 any(not rule(a, b, start_service + service_wait + offset)
                                     for offset, (a, b) in enumerate(stages))):
                        continue
                    # The person reaches the threshold on the same tick as the escort where possible.
                    eta += service_wait + (2 if w.outdoor and len(escort) > 1 else len(stages) + int(w.outdoor))
                    slack, deadline = min((slack, deadline), (arrival[2], arrival[3]),
                                          (w.safe_until(exit_cell) - w.steps - eta + 1, w.safe_until(exit_cell)))
                    if slack <= 0:
                        continue
                    exit_window = True
                    charger = self.charger_route(exit_cell, eta, robot.id)
                    if not charger:
                        continue
                    energy = (len(approach) + len(escort) + len(charger) - 3) * MOVE_ENERGY + w.config.reserve_energy
                    if energy <= robot.battery:
                        waits = arrival[1] + travel_wait + service_wait
                        options.append(RescuePlan(tuple(approach), tuple(escort), exit_cell, charger[-1],
                                                  eta, waits, energy, slack, approach_cost + cost, deadline))
        if options:
            return min(options, key=lambda p: (p.eta + p.weight * 0.18 + 12 / max(p.slack, 1), p.energy)), ""
        if exit_window:
            return None, "Insufficient energy or no safe post-escort charger"
        return None, "has no exit itinerary within the forecast and reservation window"
