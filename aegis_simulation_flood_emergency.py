"""Flood dispatch ranking and telemetry for sensor-driven emergency response."""
from time import perf_counter_ns

from aegis_navigation_structures import PriorityQueue
from aegis_simulation_field_r11 import FloorTeamRescue
from aegis_simulation_rescue import Bid, VictimState
from aegis_simulation_scheduling import match


class FloodEmergencyRescue(FloorTeamRescue):
    """Route bids use the shared per-tick work limit and never preempt a viable escort."""

    def __init__(self, world):
        super().__init__(world)
        self.review_counts = {}
        self.last_candidates = {}
        self.decision_ticks = {}
        self.decision_ns = 0
        self.longest_decision_ns = 0
        self.decision_rounds = 0

    def signature(self):
        world = self.world
        return (world.knowledge.forecast_revision, world.knowledge.structural_revision, len(world.detected),
                world.air.enabled, world.air.pad_available,
                tuple((robot.id, self.available(robot), robot.task) for robot in world.fleet))

    def _pending(self, key, task):
        return key not in self.world.managed_people and task.owner is None

    def has_pending(self):
        return any(self._pending(key, task) for key, task in self.world.detected.items())

    def _urgency(self, task, approach=0):
        world = self.world
        floor = task.position[0]
        slack = world.safe_until(task.position) - world.steps - approach
        pressure = max(0, min(36, 36 - slack))
        age = world.steps - (task.detected_at if task.detected_at is not None else world.steps)
        return pressure * 3 + task.priority * 9 + max(0, 12 - 4*floor) + min(36, age)

    def _candidates(self, ready):
        world = self.world
        queue = PriorityQueue()
        for key, task in sorted(world.detected.items()):
            if not self._pending(key, task):
                continue
            if task.position not in world.knowledge.adjacency:
                task.state = VictimState.UNREACHABLE
                continue
            if task.state == VictimState.UNREACHABLE:
                task.state = VictimState.DETECTED
            estimate = min((self.earliest(robot.position, task.position) for robot in ready), default=0)
            rank = self._urgency(task, estimate)
            # Explicit age of review keeps the bounded shortlist from starving other incidents.
            last = self.last_review.get(key)
            wait = max(0, world.steps - (last if last is not None else world.steps - 1))
            queue.push((-rank - min(180, 16 * wait), estimate, task.id), key)
        keys = []
        while queue and len(keys) < 8:
            key = queue.pop()
            self.last_review[key] = world.steps
            keys.append(key)
        return keys

    def evaluate(self, robot, keys, *, active=False):
        for key in keys:
            self.decision_ticks.setdefault(key, self.world.steps)
        return super().evaluate(robot, keys, active=active)

    def assign(self):
        started = perf_counter_ns()
        try:
            self._dispatch()
        finally:
            elapsed = perf_counter_ns() - started
            self.decision_rounds += 1
            self.decision_ns += elapsed
            self.longest_decision_ns = max(self.longest_decision_ns, elapsed)

    def _dispatch(self):
        world = self.world
        self.primary_reviews.clear()
        ready = [robot for robot in world.robots if self.available(robot)]
        keys = self._candidates(ready)
        for reserve in (False, True):
            robots = [robot for robot in ready if robot.reserve == reserve]
            options = []
            for key in keys:
                if world.planner.remaining <= 0:
                    break
                task = world.detected[key]
                nearest = sorted(robots, key=lambda robot: (self.earliest(robot.position, task.position),
                                                            task.position[0] not in robot.floors, robot.id))
                group = reserve, key
                # Rotate alternatives after a failed shortlist. Start over when availability changes.
                roster = tuple(robot.id for robot in nearest)
                if self.last_candidates.get(group) != frozenset(roster):
                    self.review_counts[group] = 0
                    self.last_candidates[group] = frozenset(roster)
                offset = self.review_counts.get(group, 0) % max(1, len(nearest))
                nearest = nearest[offset:] + nearest[:offset]
                feasible = 0
                for robot in nearest[:4]:
                    if world.planner.remaining <= 0:
                        break
                    self.review_counts[group] = self.review_counts.get(group, 0) + 1
                    plan = self.bid_plan(robot, key)
                    if not plan:
                        continue
                    approach = len(plan.approach)-1
                    score = plan.eta + .15*plan.weight
                    utility = self._urgency(task, approach) - .6*score - 5*plan.intermediate
                    options.append((key, Bid(robot, score, plan), utility))
                    feasible += 1
                    if feasible == 2:
                        break
            for key, bid, _ in match(options):
                if self.take(bid.robot, key, bid.plan):
                    keys.remove(key)
        world.backup_recovery(keys)

    def telemetry(self):
        world = self.world
        return dict(rounds=self.decision_rounds, computation_ms=self.decision_ns / 1e6,
                    longest_round_ms=self.longest_decision_ns / 1e6,
                    first_evaluation_ticks={world.detected[key].id: tick for key, tick in self.decision_ticks.items()},
                    detection_to_evaluation_ticks={
                        world.detected[key].id: tick - world.detected[key].detected_at
                        for key, tick in self.decision_ticks.items() if world.detected[key].detected_at is not None})

