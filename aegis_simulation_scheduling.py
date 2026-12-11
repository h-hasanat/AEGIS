"""F1 dispatch priorities and bounded, maximum-cardinality weighted assignment."""
from dataclasses import dataclass
from math import inf

from aegis_navigation_structures import PriorityQueue


def priority(world, task, plan=None):
    age = world.steps - (task.detected_at if task.detected_at is not None else world.steps)
    slack = (world.safe_until(task.position) - world.steps) if plan is None else plan.slack
    # Cap the forecast bonus. Sustained waiting can outweigh every fixed triage bonus.
    pressure = max(0, min(30, 30 - slack))
    return 12 * task.priority + age + pressure + (6 if task.recovery else 0)


@dataclass
class Edge:
    source: int
    target: int
    cost: float
    capacity: int


def match(options):
    """Return (victim, bid, utility) pairs via successive shortest augmenting paths."""
    if not options:
        return []
    victims = sorted({key for key, _, _ in options})
    robots = sorted({bid.robot.id for _, bid, _ in options})
    left = {key: index + 1 for index, key in enumerate(victims)}
    right = {key: index + 1 + len(left) for index, key in enumerate(robots)}
    sink = len(left) + len(right) + 1
    edges = []

    def connect(source, target, cost=0):
        edges.extend((Edge(source, target, cost, 1), Edge(target, source, -cost, 0)))

    for node in left.values():
        connect(0, node)
    for node in right.values():
        connect(node, sink)
    bindings = []
    for key, bid, utility in options:
        bindings.append((len(edges), key, bid, utility))
        connect(left[key], right[bid.robot.id], -utility)

    while True:
        distances = [inf] * (sink + 1)
        parents = [None] * (sink + 1)
        distances[0] = 0
        for _ in range(sink):
            changed = False
            for index, edge in enumerate(edges):
                candidate = distances[edge.source] + edge.cost
                if edge.capacity and candidate < distances[edge.target] - 1e-9:
                    distances[edge.target] = candidate
                    parents[edge.target] = index
                    changed = True
            if not changed:
                break
        if parents[sink] is None:
            break
        node = sink
        while node:
            index = parents[node]
            edges[index].capacity = 0
            edges[index ^ 1].capacity = 1
            node = edges[index].source
    return [(key, bid, utility) for index, key, bid, utility in bindings if not edges[index].capacity]


class RescueScheduler:
    def __init__(self, coordinator):
        self.coordinator = coordinator
        self.world = coordinator.world
        self.last_review = {}

    def shortlist(self, pending, capacity):
        waiting, review_due = PriorityQueue(), PriorityQueue()
        for key in pending:
            task = self.coordinator.tasks[key]
            rank = -priority(self.world, task), task.id
            waiting.push(rank, key)
            review_due.push((self.last_review.get(key, -1), *rank), key)
        selected = []
        # Keep part of the window for patients repeatedly excluded by forecast or triage rank.
        if len(pending) > capacity:
            selected.extend(review_due.pop() for _ in range(capacity // 3))
        included = set(selected)
        while waiting and len(selected) < capacity:
            key = waiting.pop()
            if key not in included:
                selected.append(key)
        for key in selected:
            self.last_review[key] = self.world.steps
        return selected

    def assign(self):
        rescue, world = self.coordinator, self.world
        active = [robot for robot in world.robots if rescue.available(robot)]
        reserves = [robot for robot in world.reserves if not robot.deployed and rescue.available(robot)]
        if not active and not reserves:
            return
        pending = []
        for key in sorted(world.found - world.evacuated):
            task = rescue.tasks[key]
            if task.owner is None and task.exit_used is None and rescue.review_reachability(task):
                pending.append(key)
        keys = self.shortlist(pending, max(12, 3 * len(active)))
        rejections = {key: [] for key in keys}
        for group in ([r for r in active if not r.reserve], [r for r in active if r.reserve]):
            options = []
            for key in keys:
                task = rescue.tasks[key]
                feasible = self.bids(key, group, rejections)
                for bid in feasible:
                    rank = priority(world, task, bid.plan) + 8 / len(feasible)
                    # Prefer local work during a finite egress window, so one floor retains coverage.
                    floor_penalty = 0 if task.position[0] in bid.robot.floors else (12 if world.shaft_deadlines else 4)
                    options.append((key, bid, rank - 0.65 * bid.score - floor_penalty))
            selected = match(options)
            used = {bid.robot.id: rescue.tasks[key].id for key, bid, _ in selected}
            for key, bid, utility in selected:
                alternatives = []
                for other_key, other, _ in options:
                    if other_key == key and other.robot is not bid.robot:
                        reason = f"selected for {used[other.robot.id]}" if other.robot.id in used else "lower fleet objective"
                        alternatives.append(f"{other.robot.id} {reason} (cost {other.score:.1f})")
                self.dispatch(key, bid, utility, active, reserves, rejections[key] + alternatives)
                keys.remove(key)

        operational = [robot for robot in world.robots if robot.operational and not robot.reserve]
        for key in keys:
            task = rescue.tasks[key]
            age = world.steps - (task.detected_at if task.detected_at is not None else world.steps)
            imminent = world.safe_until(task.position) - world.steps <= 30 or bool(world.shaft_deadlines)
            if (reserves and (task.recovery or not operational or age >= (6 if imminent else 12))
                    and not any(rescue._soon_available(robot, task) for robot in operational if robot not in active)):
                local = [r for r in reserves if r.home[0] == task.position[0]]
                remote = [r for r in reserves if r.home[0] != task.position[0]]
                choices = self.bids(key, local, rejections) or self.bids(key, remote, rejections)
                if choices:
                    bid = min(choices, key=lambda choice: (choice.score, choice.robot.id))
                    self.dispatch(key, bid, priority(world, task, bid.plan), active, reserves, rejections[key])
                    continue
            if rejections[key] and world.steps % 8 == 0 and task.owner is None:
                reasons = "; ".join(rejections[key][:3])
                task.record(world.steps, f"Still waiting. {reasons}")

    def bids(self, key, robots, rejections):
        task = self.coordinator.tasks[key]
        bids = []
        for robot in robots:
            bid = self.coordinator._bid(robot, task)
            if bid is None:
                _, reason = self.world.planner.plan(robot, task)
                rejections[key].append(f"{robot.id} {reason}")
            else:
                bids.append(bid)
        return bids

    def dispatch(self, key, bid, utility, active, reserves, alternatives):
        world, rescue = self.world, self.coordinator
        task = rescue.tasks[key]
        mode = "reserve fallback" if bid.robot not in active else "fleet matching"
        rescue._take(key, bid, active, reserves)
        plan = bid.plan
        hazard = f"tick {int(plan.deadline)}" if plan.deadline < inf else "none forecast"
        slack = f"{plan.slack:.0f} ticks" if plan.slack < inf else "unbounded"
        summary = (f"{bid.robot.id} selected {task.id} by {mode} (triage {task.priority}, priority "
                   f"{priority(world, task, plan):.0f}, ETA {plan.eta}, deadline {hazard}, slack {slack}, "
                   f"cost {bid.score:.1f}, utility {utility:.1f})")
        if alternatives:
            summary += ". Alternatives: " + "; ".join(alternatives[:5])
        bid.robot.decision = f"{mode.capitalize()} selected {task.id} (ETA {plan.eta}, cost {bid.score:.1f})"
        task.record(world.steps, summary)
        rescue.log(summary)
