"""Persistent victim tasks, fleet recovery, and per-exit service queues."""
from collections import deque
from dataclasses import dataclass, field
from enum import Enum
import logging

from aegis_navigation_search import Algorithm
from aegis_navigation_structures import PriorityQueue
from aegis_simulation_building import Location, UNSAFE_SEVERITY
from aegis_simulation_decision import MOVE_ENERGY, RescuePlan
from aegis_simulation_disasters import Scenario
from aegis_simulation_scheduling import RescueScheduler


EXIT_CAPACITY = 1
logger = logging.getLogger("aegis")


class VictimState(str, Enum):
    HIDDEN = "Hidden"
    DETECTED = "Detected"
    ASSIGNED = "Assigned"
    ASSISTED = "Assisted"
    ESCORTING = "Escorting"
    EXIT_QUEUE = "Waiting at exit"
    WALKING_OUT = "Walking to assembly"
    UNREACHABLE = "Unreachable"
    EVACUATED = "Evacuated"
    EVACUATED_OUTSIDE = "Evacuated outside"
    PROTECTED_AT_ROOFTOP = "Protected at rooftop"
    WAITING_ROOF = "Waiting at rooftop"
    BOARDING_AIR = "Boarding helicopter"
    ONBOARD_AIR = "Onboard helicopter"
    EVACUATED_AIR = "Delivered by air"


@dataclass
class VictimTask:
    id: str
    position: Location
    priority: int
    state: VictimState = VictimState.HIDDEN
    owner: str | None = None
    assisted: bool = False
    recovery: bool = False
    detected_at: int | None = None
    evacuated_at: int | None = None
    previous_position: Location | None = None
    exit_used: Location | None = None
    history: list[tuple[int, str]] = field(default_factory=list)
    first_assignment: int | None = None
    last_assigned_robot: str | None = None

    def record(self, tick, event):
        self.history.append((tick, event))

    def move(self, target):
        self.previous_position = self.position
        self.position = target


@dataclass(frozen=True)
class FleetEvent:
    tick: int
    message: str


@dataclass
class Bid:
    robot: object
    score: float
    plan: RescuePlan | None = None


class RescueCoordinator:
    def __init__(self, mission, rng):
        self.world = mission
        self.tasks = {cell: VictimTask(f"V{index+1}", cell, rng.choices((1, 2, 3), (3, 4, 3))[0])
                      for index, cell in enumerate(sorted(mission.survivors))}
        self.events = []
        self.exit_queues = {cell: deque() for cell in sorted(mission.building.exits)}
        self.reviewed = {}
        self.scheduler = RescueScheduler(self) if mission.f1 else None

    def assembly_path(self, exit_cell):
        floor, row, col = exit_cell
        if row in (0, self.world.building.height - 1):
            step = -1 if row == 0 else 1
            return (exit_cell, (floor, row + step, col), (floor, row + 2 * step, col))
        step = -1 if col == 0 else 1
        return (exit_cell, (floor, row, col + step), (floor, row, col + 2 * step))

    @property
    def reservations(self):
        return self.world.coordination.table.cells

    def log(self, message):
        event = FleetEvent(self.world.steps, message)
        if self.events and self.events[-1] == event:
            return
        self.events.append(event)
        logger.info("Tick %d | %s", event.tick, message)

    def detect(self):
        for cell in sorted(self.world.found):
            task = self.tasks[cell]
            if task.state == VictimState.HIDDEN:
                task.state = VictimState.DETECTED
                task.detected_at = self.world.steps
                task.record(self.world.steps, "Detected by fleet LiDAR")
                self.log(f"{task.id} detected on floor {task.position[0] + 1}")

    def route(self, start, goal, algorithm=Algorithm.ASTAR, delay=0, *, extra_allowed=None):
        allowed = self.world.movement_rule()
        if delay and allowed is not None:
            rule = allowed
            allowed = lambda a, b, steps: rule(a, b, steps + delay)
        if extra_allowed is not None:
            hazard_rule = allowed
            allowed = lambda a, b, steps: (hazard_rule is None or hazard_rule(a, b, steps)) and extra_allowed(a, b, steps)
        b = self.world.building
        parked = self.world.parked_cells() - {start}
        if goal in parked:
            return [], float("inf")
        path, cost = b.shortest_path(start, goal, algorithm, allowed=allowed)
        if not parked.intersection(path):
            return path, cost

        def restriction(source, target, steps):
            return target not in parked and (allowed is None or allowed(source, target, steps))

        return b.shortest_path(start, goal, algorithm, allowed=restriction)

    def exit_route(self, start, algorithm=Algorithm.ASTAR, *, delay=0, battery=float("inf")):
        choices = []
        for cell, line in self.exit_queues.items():
            path, cost = self.route(start, cell, algorithm, delay)
            if not path or (len(path) - 1) * MOVE_ENERGY > battery:
                continue
            eta = delay + len(path) - 1
            wait = max(0, len(line) // EXIT_CAPACITY + 1 - eta) if line else 0
            if wait and self.world.predictive:
                staging = path[-2] if len(path) > 1 else cell
                deadline = min(self.world.disaster.unsafe_at(staging), self.world.disaster.unsafe_at(cell))
                if self.world.steps + eta + wait + 1 >= deadline:
                    continue
            choices.append((cost + wait * 3, path, cost + wait))
        if not choices:
            return [], float("inf")
        _, path, cost = min(choices, key=lambda option: option[0])
        return path, cost

    def escort_route(self, start, battery, algorithm=Algorithm.ASTAR, *, delay=0):
        for choice in dict.fromkeys((algorithm, Algorithm.ASTAR, Algorithm.BFS)):
            path, cost = self.exit_route(start, choice, delay=delay, battery=battery)
            if path:
                return path, cost
        return [], float("inf")

    def approach_route(self, robot, destination, algorithm=Algorithm.ASTAR):
        for choice in dict.fromkeys((algorithm, Algorithm.ASTAR, Algorithm.BFS)):
            path, cost = self.route(robot.position, destination, choice)
            if path:
                delay = len(path) - 1
                escort, escort_cost = self.escort_route(destination, robot.battery - delay * MOVE_ENERGY, delay=delay)
                if escort:
                    return path, cost + escort_cost
        return [], float("inf")

    def _bid(self, robot, task):
        if self.world.optimized:
            plan, reason = self.world.planner.plan(robot, task)
            if plan is None:
                if robot.task is None and not robot.reserve:
                    robot.decision = f"{task.id}: {reason}"
                return None
            floor = 0 if task.position[0] in robot.floors else 7
            load = (100 - robot.battery) / 15
            return Bid(robot, plan.eta + plan.weight * 0.18 + floor + load, plan)
        approach, cost = self.approach_route(robot, task.position)
        if not approach:
            return None
        if not self.world.predictive:
            return Bid(robot, len(approach))
        floor_penalty = 0 if task.position[0] in robot.floors else 12
        traffic = sum((self.world.steps + step, cell) in self.reservations
                      for step, cell in enumerate(approach[1:7], 1))
        return Bid(robot, cost + len(approach) * 0.6 + (100 - robot.battery) / 20 + floor_penalty + traffic * 2)

    @staticmethod
    def available(robot):
        return (robot.operational and not robot.returning and robot.task is None
                and robot.repair_target is None and robot.battery > 0)

    def assign(self):
        if self.scheduler is not None:
            self.scheduler.assign()
            return
        w = self.world
        active = [r for r in w.robots if r.operational and not r.returning and r.task is None and r.battery >= MOVE_ENERGY]
        backups = [r for r in w.reserves if not r.deployed and self.available(r)]
        if w.optimized:
            self._match_primaries(active, backups)
        pending = PriorityQueue()
        for key, task in self.tasks.items():
            if task.state not in {VictimState.HIDDEN, VictimState.EVACUATED, VictimState.WALKING_OUT} and task.owner is None:
                age = w.steps - (task.detected_at if task.detected_at is not None else w.steps)
                slack = w.disaster.unsafe_at(task.position) - w.steps if w.predictive else float("inf")
                urgency = task.priority * 20 + max(0, 45 - slack) + age
                nearest = min((w.building._heuristic(r.position, task.position) for r in active), default=0)
                pending.push((-urgency, not task.recovery) if w.predictive else (nearest, key), key)
        while pending and (active or backups):
            key = pending.pop()
            task = self.tasks[key]
            operational = [r for r in w.robots if r.operational]
            age = w.steps - (task.detected_at if task.detected_at is not None else w.steps)
            imminent = w.predictive and w.safe_until(task.position) - w.steps <= 30
            reserves = backups if task.recovery or not operational or (imminent and age >= 6) or (w.optimized and age >= 12) else []
            candidates = active + reserves
            if not candidates:
                continue
            signature = (w.building.revision, w.building.structure_revision,
                         tuple((r.id, r.position, r.battery) for r in candidates))
            if self.reviewed.get(key) == signature:
                continue
            primary = [r for r in active if not r.reserve]
            deployed = [r for r in active if r.reserve]
            busy_feasible = any(self._soon_available(r, task) for r in operational if r not in active and not r.reserve)
            local = [r for r in reserves if r.home[0] == task.position[0]]
            remote = [r for r in reserves if r.home[0] != task.position[0]]
            bid = self._best_bid(primary, task) or self._best_bid(deployed, task)
            if bid is None and not busy_feasible:
                bid = self._best_bid(local, task) or self._best_bid(remote, task)
            if bid is None:
                if busy_feasible:
                    continue
                self.reviewed[key] = signature
                if task.state != VictimState.UNREACHABLE:
                    task.state = VictimState.UNREACHABLE
                    task.record(w.steps, "No feasible assignment through current exits")
                    self.log(f"{task.id} currently unreachable by available fleet")
                continue
            self._take(key, bid, active, backups)

    def _match_primaries(self, active, backups):
        """Rank the best current pairs while protecting scarce candidate robots."""
        w = self.world
        primaries = [r for r in active if not r.reserve]
        if not primaries:
            return
        pending = [(key, self.tasks[key]) for key in sorted(w.found - w.evacuated)
                   if self.tasks[key].owner is None and self.tasks[key].state != VictimState.WALKING_OUT]
        pending.sort(key=lambda pair: (w.safe_until(pair[1].position) - 8 * pair[1].priority, pair[1].detected_at or 0))
        matrix = {key: [bid for robot in primaries if (bid := self._bid(robot, task)) is not None]
                  for key, task in pending[:8]}
        while primaries and matrix:
            queue = PriorityQueue()
            for key, bids in matrix.items():
                task = self.tasks[key]
                feasible = [bid for bid in bids if bid.robot in primaries]
                age = w.steps - (task.detected_at or 0)
                for bid in feasible:
                    scarcity = 12 / len(feasible)
                    closing = max(0, 44 - bid.plan.slack)
                    utility = 14 * task.priority + age + closing + scarcity - bid.score * 0.45
                    queue.push((-utility, bid.score, task.id, bid.robot.id), (key, bid))
            if not queue:
                break
            key, bid = queue.pop()
            self._take(key, bid, active, backups)
            primaries.remove(bid.robot)
            del matrix[key]

    def _take(self, key, bid, active, backups):
        w, task, robot = self.world, self.tasks[key], bid.robot
        if robot in active:
            active.remove(robot)
        else:
            backups.remove(robot)
            robot.deployed = True
            w.robots.append(robot)
            robot.decision = f"Backup deployed for {task.id}: no feasible primary available"
            self.log(f"{robot.id} backup deployed from floor {robot.home[0] + 1} for {task.id}; no feasible primary available")
        if not robot.reserve:
            robot.decision = f"Assigned {task.id} after checking approach, exit and battery"
            if task.position[0] not in robot.initial_floors:
                w.metrics.cross_floor_assists += 1
                robot.decision = f"Assisting floor {task.position[0] + 1} with {task.id}"
        robot.repair_target = None
        robot.task = key
        robot.plan = bid.plan
        w.charging.release(robot.id)
        w.coordination.attempts.pop(robot.id, None)
        robot.escorting = False
        robot.route = list(bid.plan.approach) if bid.plan else []
        robot.route_revision = w.building.revision
        robot.forecast_revision = w.building.structure_revision
        task.owner = robot.id
        task.state = VictimState.ASSIGNED
        if task.first_assignment is None:
            task.first_assignment = w.steps
        if task.last_assigned_robot is not None and task.last_assigned_robot != robot.id:
            w.metrics.ownership_changes += 1
        task.last_assigned_robot = robot.id
        w.metrics.assignments += 1
        robot.rescue_retries = 0
        task.record(w.steps, f"Assigned to {robot.id}")
        self.log(f"{task.id} {'reassigned' if task.recovery else 'assigned'} to {robot.id}")

    def _soon_available(self, robot, task):
        deadline = self.world.disaster.unsafe_at(task.position) if self.world.predictive else float("inf")
        if not robot.returning and robot.task is None:
            return False
        if robot.returning:
            return (robot.position in self.world.building.charging_stations and
                    self.world.building.graph.weakly_connected(robot.position, task.position) and
                    deadline > self.world.steps + 24)
        return (robot.escorting and 0 < len(robot.route) <= 8
                and self.world.building.graph.weakly_connected(robot.position, task.position)
                and deadline > self.world.steps + 20)

    def no_pending_route(self):
        pending = [task for task in self.tasks.values() if task.state != VictimState.EVACUATED]
        return bool(pending) and all(task.state == VictimState.UNREACHABLE for task in pending)

    def review_reachability(self, task):
        building = self.world.building
        reachable = building.traversable(task.position) and any(
            building.graph.weakly_connected(task.position, cell) for cell in self.exit_queues
            if building.traversable(cell))
        if not reachable and task.state != VictimState.UNREACHABLE:
            task.state = VictimState.UNREACHABLE
            reason = f"{task.id} has no connection to an open exit on the current map"
            task.record(self.world.steps, reason)
            self.log(reason)
        elif reachable and task.state == VictimState.UNREACHABLE:
            task.state = VictimState.ASSISTED if task.assisted else VictimState.DETECTED
        return reachable

    def _best_bid(self, robots, task):
        bids = (self._bid(robot, task) for robot in robots)
        return min((bid for bid in bids if bid is not None), default=None,
                   key=lambda bid: (bid.score, bid.robot.id))

    def release(self, robot, reason=None):
        if robot.task is not None:
            task = self.tasks[robot.task]
            task.owner = None
            task.recovery = True
            task.state = VictimState.ASSISTED if task.assisted else VictimState.DETECTED
            detail = f"Released at {task.position} by {robot.id}" + (f" because {reason}" if reason else "")
            task.record(self.world.steps, detail)
            self.reviewed.pop(robot.task, None)
            self.log(f"{task.id} {detail[0].lower() + detail[1:]}")
        robot.task = None
        robot.plan = None
        robot.escorting = False
        robot.repair_target = None
        robot.route.clear()
        self.release_reservations(robot)
        for line in self.exit_queues.values():
            if robot.id in line:
                line.remove(robot.id)

    def fail(self, robot, *, permanent, reason):
        if robot.destroyed or (robot.disabled_since is not None and not permanent):
            return
        robot.last_known = robot.position
        self.release(robot, reason if self.world.f1 else None)
        robot.disabled_since = None if permanent else self.world.steps
        robot.destroyed = permanent
        robot.state = "DESTROYED" if permanent else "DISABLED"
        self.world.charging.release(robot.id)
        robot.decision = reason
        self.world.coordination.forget(robot.id)
        self.log(f"{robot.id} {robot.state.lower()} at {robot.last_known} ({reason})")

    def assess_damage(self):
        w = self.world
        b = w.building
        for robot in w.fleet:
            pos = robot.position
            if pos in b.structural_damage:
                self.fail(robot, permanent=True, reason="structural collapse")
            elif w.scenario == Scenario.FIRE and b.severity_at(pos) >= UNSAFE_SEVERITY:
                self.fail(robot, permanent=True, reason="severe fire")
            elif not b.traversable(pos):
                self.fail(robot, permanent=False, reason="unsafe or obstructed tile")
                if (w.scenario == Scenario.FLOOD and b.severity_at(pos) >= UNSAFE_SEVERITY
                        and robot.disabled_since is not None and w.steps - robot.disabled_since >= 12):
                    self.fail(robot, permanent=True, reason="prolonged inundation")
            elif robot.battery < MOVE_ENERGY and pos not in b.charging_stations:
                if robot.disabled_since is None and not robot.destroyed:
                    w.battery_depletions += 1
                self.fail(robot, permanent=False, reason="battery depleted")

    def assign_repairs(self):
        assigned = {r.repair_target for r in self.world.robots if r.repair_target}
        candidates = [r for r in self.world.robots if self.available(r)]
        for target in self.world.fleet:
            if target.disabled_since is None or target.id in assigned:
                continue
            bids = []
            for robot in candidates:
                path, cost = self.repair_route(robot, target)
                if path and (len(path) - 1) * MOVE_ENERGY < robot.battery:
                    bids.append((cost, robot.id, robot))
            if bids:
                _, _, helper = min(bids)
                helper.repair_target = target.id
                candidates.remove(helper)
                self.log(f"{helper.id} assigned to recover {target.id}")

    def repair_route(self, helper, target):
        building = self.world.building
        if (target.disabled_since is None or not building.traversable(target.position)
                or building.severity_at(target.position) > 1):
            return [], float("inf")
        floor, row, col = target.position
        neighbors = [(floor, row + dr, col + dc) for dr, dc in ((0, 1), (1, 0), (0, -1), (-1, 0))]
        forecast = self.world.movement_rule()

        def allowed(source, cell, steps):
            return building.severity_at(cell) <= 1 and (forecast is None or forecast(source, cell, steps))

        routes = []
        for cell in neighbors:
            if not building.traversable(cell) or building.severity_at(cell) > 1:
                continue
            route, cost = building.shortest_path(helper.position, cell, Algorithm.ASTAR, allowed=allowed)
            if route and allowed(cell, target.position, len(route) - 1):
                routes.append((route, cost))
        return min((option for option in routes if option[0]), default=([], float("inf")), key=lambda pair: pair[1])

    def try_repair(self, helper):
        target = self.world.robots_by_id[helper.repair_target]
        b = self.world.building
        near = (helper.position[0] == target.position[0] and
                sum(abs(a - c) for a, c in zip(helper.position, target.position)) == 1)
        allowed = self.world.movement_rule()
        if (near and target.disabled_since is not None and b.traversable(target.position)
                and b.severity_at(helper.position) <= 1 and b.severity_at(target.position) <= 1
                and (allowed is None or allowed(helper.position, target.position, 0))):
            target.disabled_since = None
            target.battery = max(target.battery, 35)
            target.returning = target.deployed or not target.reserve
            target.state = "ACTIVE" if target.returning else "STANDBY"
            helper.repair_target = None
            self.log(f"{helper.id} restored {target.id} from adjacent safe cell")

    def release_reservations(self, robot):
        self.world.coordination.table.release(robot.id)
        self.world.coordination.table.release(f"escort:{robot.id}")

    def queue_entrances(self, proposals, priority):
        for cell, line in self.exit_queues.items():
            contenders = [owner for owner in priority if proposals.get(owner) == cell
                          and self.world.robots_by_id[owner].escorting]
            after = [owner for owner in line if owner in contenders]
            after.extend(owner for owner in contenders if owner not in after)
            line.clear()
            line.extend(after)
            for owner in after[EXIT_CAPACITY:]:
                proposals.pop(owner)
                robot = self.world.robots_by_id[owner]
                robot.decision = "Waiting for an open exit service slot"
                if self.world.outdoor and robot.task is not None:
                    self.tasks[robot.task].state = VictimState.EXIT_QUEUE

    def reached(self, robot, moved, previous=None):
        if robot.task is None:
            return
        key = robot.task
        task = self.tasks[key]
        if robot.escorting and moved:
            before = task.position
            task.move(previous if self.world.outdoor else robot.position)
            if task.position != before or task.state == VictimState.EXIT_QUEUE:
                task.state = VictimState.ESCORTING
            robot.state = "ESCORTING"
        elif robot.position == task.position and not robot.escorting:
            self.world.found.add(key)
            robot.escorting = task.assisted = True
            task.state = VictimState.ASSISTED
            self.world.rescued.add(key)
            task.record(self.world.steps, f"Assisted by {robot.id}")
            robot.state = "RESCUING"
            self.log(f"{robot.id} assisted {task.id} at {task.position}")

    def service_exits(self):
        w = self.world
        if w.outdoor:
            self._service_assembly()
            return
        for cell, line in self.exit_queues.items():
            eligible = {r.id: r for r in w.robots if r.escorting and r.operational and r.position == cell}
            if not w.building.traversable(cell):
                line.clear()
                continue
            remaining = [owner for owner in line if w.robots_by_id[owner].escorting
                         and w.robots_by_id[owner].operational]
            line.clear()
            line.extend(remaining)
            line.extend(robot_id for robot_id in eligible if robot_id not in remaining)
            for _ in range(EXIT_CAPACITY):
                if not line or line[0] not in eligible:
                    break
                robot = eligible[line.popleft()]
                task = self.tasks[robot.task]
                task.state = VictimState.EVACUATED
                task.evacuated_at = w.steps
                task.owner = None
                w.evacuated.add(robot.task)
                robot.task = None
                robot.escorting = False
                robot.route.clear()
                robot.state = "ACTIVE"
                self.release_reservations(robot)
                self.log(f"{robot.id} evacuated {task.id} through {cell}")
            for robot_id in line:
                w.robots_by_id[robot_id].state = "EXIT QUEUE"

    def _service_assembly(self):
        w = self.world
        for key, victim in self.tasks.items():
            if victim.state == VictimState.WALKING_OUT:
                path = self.assembly_path(victim.exit_used)
                victim.move(path[2])
                victim.state = VictimState.EVACUATED
                victim.evacuated_at = w.steps
                victim.record(w.steps, f"Reached assembly zone at {victim.position}")
                w.evacuated.add(key)
                self.log(f"{victim.id} reached the outside assembly area via {victim.exit_used}")

        for exit_cell in self.exit_queues:
            if not w.building.traversable(exit_cell):
                continue
            robot = next((r for r in w.robots if r.escorting and r.operational and r.position == exit_cell), None)
            if robot is None:
                continue
            victim = self.tasks[robot.task]
            if victim.position != exit_cell:
                if exit_cell in w.building.adjacency.get(victim.position, {}):
                    victim.move(exit_cell)
                    victim.state = VictimState.EXIT_QUEUE
                continue
            victim.exit_used = exit_cell
            victim.move(self.assembly_path(exit_cell)[1])
            victim.state = VictimState.WALKING_OUT
            victim.owner = None
            victim.record(w.steps, f"Passed through exit with {robot.id}")
            robot.task = None
            robot.escorting = False
            robot.plan = None
            robot.route.clear()
            robot.state = "ACTIVE"
            self.release_reservations(robot)
            self.log(f"{victim.id} passed through exit {exit_cell} with {robot.id}")

    def accounting(self):
        counts = dict.fromkeys((state.value for state in VictimState), 0)
        for task in self.tasks.values():
            counts[task.state.value] += 1
        return counts
