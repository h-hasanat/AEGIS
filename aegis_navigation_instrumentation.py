"""Measurements for live graph searches and paired benchmark missions."""
from contextlib import contextmanager
from contextvars import ContextVar
from collections import Counter, OrderedDict, deque
import csv
import json
from math import inf, isfinite
from pathlib import Path
from time import perf_counter_ns
from dataclasses import dataclass, field


@dataclass
class NavigationMetrics:
    searches: int = 0
    expanded_nodes: int = 0
    search_ns: int = 0
    replans: int = 0
    path_cost: float = 0.0
    conflicts: int = 0
    collisions: int = 0
    deadlocks: int = 0
    cross_floor_assists: int = 0
    assignments: int = 0
    ownership_changes: int = 0
    exploration_ticks: int = 0
    by_algorithm: dict = field(default_factory=dict)

    def record(self, algorithm, elapsed, expanded):
        self.searches += 1
        self.search_ns += elapsed
        counters = self.by_algorithm.setdefault(algorithm, {"calls": 0, "expanded_nodes": 0, "elapsed_ns": 0})
        counters["calls"] += 1
        counters["expanded_nodes"] += expanded
        counters["elapsed_ns"] += elapsed


current_metrics = ContextVar("navigation_metrics", default=None)


current_trace = ContextVar("route_calculation_trace", default=None)
current_actor = ContextVar("route_actor", default=None)


@dataclass(frozen=True)
class SearchGraph:
    """The final parent links of one actual search, including distinct timed states."""

    tick: int
    kind: str
    parents: dict
    state_labels: bool = False
    path: tuple = ()
    cost: float | None = None

    def cell(self, node):
        return node[0] if self.state_labels else node


class SearchGraphs:
    """Keep search trees and one ordered list of committed moves per robot."""

    def __init__(self):
        self.latest = {}
        self.travel = {}

    def save(self, robot, algorithm, graph):
        key = robot.id, algorithm
        # Keep a useful tree when a brief later search discovers only its start.
        if len(graph.parents) > 1 or (graph.parents and key not in self.latest):
            self.latest[key] = graph

    def moved(self, robot_id, tick, source, target):
        self.travel.setdefault(robot_id, []).append((tick, source, target))

    def export(self, directory):
        if not self.latest:
            raise ValueError("Run the mission to generate search graphs first.")
        directory.mkdir(parents=True, exist_ok=True)
        with (directory / "search_graphs.json").open("w", encoding="utf-8") as output:
            json.dump([
                {"robot": robot, "algorithm": algorithm.value, "tick": graph.tick, "kind": graph.kind,
                 "state_labels": graph.state_labels, "nodes_and_parents": tuple(graph.parents.items()),
                 "path": graph.path, "cost": graph.cost}
                for (robot, algorithm), graph in sorted(self.latest.items())
            ], output, separators=(",", ":"))
        return directory / "search_graphs.json"


@contextmanager
def planning_actor(world, robot, purpose, *, victim=None, room=None):
    recorder = getattr(world, "route_tracer", None)
    if not (getattr(recorder, "automatic", False) or getattr(world, "search_graphs", None) is not None):
        yield
        return
    token = current_actor.set((robot, purpose, victim, room))
    try:
        yield
    finally:
        current_actor.reset(token)
OPERATION = {
    "FIFO": ("enqueue", "dequeue"),
    "LIFO": ("push", "pop"),
    "min-heap": ("heap_insert", "heap_remove"),
}


class RouteTrace:
    """One real planning request, with exact counters and a bounded event prefix."""

    live_preview = False
    frontier_limit = 12
    annotation_limit = 32

    def __init__(self, number, robot, selected, purpose, tick, source, target, budget):
        self.number = number
        self.robot = robot
        self.selected = selected
        self.purpose = purpose
        self.tick = tick
        self.source = source
        self.target = target
        self.budget = budget
        self.steps = []
        self.phases = []
        self.dropped_steps = 0
        self.annotations = deque(maxlen=self.annotation_limit)
        self.dropped_annotations = 0
        self.result = {}
        self.commit = {}
        self.fallback = None
        self.elapsed_ns = 0
        self.phase = None
        self._counts = Counter()
        self._started = perf_counter_ns()
        self._last_expanded = None

    @property
    def detailed(self):
        return len(self.steps) < self.budget

    def start(self, algorithm, frontier, source, target, **fields):
        self.phase = dict(algorithm=algorithm, structure=frontier, source=source, target=target,
                          **fields)
        self.phases.append(self.phase)
        self._counts = Counter()
        self._phase_start = perf_counter_ns()
        self._last_expanded = None
        self.event("initial", node=source, depth=0, g=0.0, other_initial_distance=inf, **fields)

    def finish(self, reason, *, discovered, path=(), cost=None):
        self.event("search_end", reason=reason)
        self.phase.update(self._counts)
        self.phase.update(reason=reason, discovered=discovered, path=path, cost=cost,
                          elapsed_ns=perf_counter_ns() - self._phase_start)
        self.phase = None

    def event(self, kind, **values):
        if self.phase is not None:
            self._counts[kind] += 1
        if self.detailed:
            self.steps.append(dict(index=len(self.steps), phase=len(self.phases)-1 if self.phase else None,
                                   kind=kind, **values))
        else:
            self.dropped_steps += 1

    def note(self, kind, **values):
        if len(self.annotations) == self.annotation_limit:
            self.dropped_annotations += 1
        step = len(self.steps) if self.detailed and not self.elapsed_ns else None
        self.annotations.append(dict(kind=kind, recorded_step=step, **values))
        if not self.elapsed_ns:
            self.event(kind, **values)

    def reject_route(self, reason, path=(), **fields):
        self.note("route_rejected", reason=reason, path=path, **fields)

    def operation(self, pending, node, depth, insert, *, records, parent=None, **fields):
        kind = OPERATION[self.phase["structure"]][not insert]
        size = len(pending)
        self._counts["maximum_frontier"] = max(self._counts["maximum_frontier"], size)
        if not self.detailed:
            self._counts[kind] += 1
            self.dropped_steps += 1
            return
        entries = pending.snapshot(self.frontier_limit) if hasattr(pending, "snapshot") else _deque_prefix(
            pending, self.frontier_limit
        )
        self.event(kind, node=node, depth=depth, parent=parent,
                   frontier=tuple(records(item) for item in entries),
                   frontier_size=size, **fields)

    def expand(self, node, depth, parent=None, **fields):
        if (self.detailed and self.phase["structure"] == "LIFO" and self._last_expanded is not None
                and self._last_expanded != parent):
            self.event("backtrack", node=node, previous_node=self._last_expanded, parent=parent,
                       depth=depth)
        self._last_expanded = node
        self.event("expanded", node=node, depth=depth, parent=parent, **fields)

    def edge(self, source, target, weight, reason, **fields):
        self.event("edge", source=source, node=target, weight=weight, reason=reason, **fields)

    def adopted(self, algorithm, path, cost, status):
        self.target = path[-1] if path else self.target
        self.result = dict(algorithm=algorithm, path=path, path_length=max(0, len(path)-1),
                           path_cost=cost, status=status)

    @property
    def playback_count(self):
        return len(self.steps) + sum(event["recorded_step"] is None for event in self.annotations)

    def playback_event(self, index):
        if index < len(self.steps):
            return self.steps[index]
        tail = [event for event in self.annotations if event["recorded_step"] is None]
        return dict(tail[index-len(self.steps)], index=index, phase=None)

    def snapshot(self):
        return _json_values(dict(
            request=self.number, robot=self.robot, selected_algorithm=self.selected,
            objective=self.purpose, request_tick=self.tick, source=self.source, target=self.target,
            phases=self.phases, steps=self.steps, route_evidence=list(self.annotations),
            result=self.result, fallback=self.fallback, physical_commit=self.commit,
            capture_elapsed_ns=self.elapsed_ns, truncated=bool(self.dropped_steps or self.dropped_annotations),
            dropped_steps=self.dropped_steps, dropped_route_evidence=self.dropped_annotations,
        ))

    def export(self, directory):
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        stem = f"algorithm_{self.robot}_{self.tick}_{self.number}_{perf_counter_ns()}"
        path = directory / stem
        data = self.snapshot()
        path.with_suffix(".json").write_text(json.dumps(data, indent=2, allow_nan=False),
                                             encoding="utf-8")
        context = {key: data[key] for key in ("request", "robot", "selected_algorithm", "objective",
                                               "request_tick", "truncated", "dropped_steps",
                                               "dropped_route_evidence")}
        rows = [dict(section="request", **{k: data[k] for k in ("source", "target", "capture_elapsed_ns")})]
        rows.extend(dict(section="search", phase=index, **phase) for index, phase in enumerate(data["phases"]))
        rows.extend(dict(section="step", **event) for event in data["steps"])
        rows.extend(dict(section="route_evidence", **event) for event in data["route_evidence"])
        for key in ("fallback", "result", "physical_commit"):
            if data[key]:
                rows.append(dict(section=key, **data[key]))
        columns = list(dict.fromkeys((*context, *(key for row in rows for key in row))))
        with path.with_suffix(".csv").open("w", newline="", encoding="utf-8") as output:
            writer = csv.DictWriter(output, fieldnames=columns)
            writer.writeheader()
            for row in rows:
                writer.writerow({key: json.dumps(value) if isinstance(value, (dict, list)) else value
                                 for key, value in (context | row).items()})
        return path


def _deque_prefix(queue, limit):
    from itertools import islice
    return tuple(islice(queue, limit))


def _json_values(value):
    if isinstance(value, float) and not isfinite(value):
        return "Infinity" if value == inf else "-Infinity"
    if isinstance(value, dict):
        return {str(key): _json_values(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_json_values(item) for item in value]
    return value


class TraceRecorder:
    """User-controlled capture for one robot with bounded retention across selections."""

    trace_type = RouteTrace

    def __init__(self, *, steps=512, requests=12):
        self.step_limit = steps
        self.records = deque(maxlen=requests)
        self.robot = None
        self.objective = None
        self.algorithm = None
        self.remaining = 0
        self.sequence = 0
        self._tracked = OrderedDict()

    def arm(self, robot, *, objective=None, algorithm=None, count=1):
        self.robot, self.objective, self.algorithm = robot, objective, algorithm
        self.remaining = count

    def matches(self, robot, purpose, algorithm):
        return (self.remaining > 0 and self.robot == robot
                and (self.objective is None or self.objective == objective_group(purpose))
                and (self.algorithm is None or self.algorithm == algorithm))

    @contextmanager
    def capture(self, robot, selected, purpose, tick, source, target=None, *, executor=None):
        active = current_trace.get()
        if active is not None or not self.matches(robot, purpose, executor or selected):
            yield active
            return
        self.sequence += 1
        self.remaining -= 1
        trace = self.trace_type(self.sequence, robot, selected, purpose, tick, source, target, self.step_limit)
        token = current_trace.set(trace)
        try:
            yield trace
        finally:
            trace.elapsed_ns = perf_counter_ns() - trace._started
            self.records.append(trace)
            current_trace.reset(token)

    def track(self, trace, path, algorithm):
        path = tuple(path)
        if len(path) > 1:
            self._tracked[trace.robot] = (trace, path, algorithm)
            self._tracked.move_to_end(trace.robot)
            while len(self._tracked) > self.records.maxlen:
                self._tracked.popitem(last=False)

    def invalidate(self, robot):
        self._tracked.pop(robot, None)

    def observing(self, robot):
        return robot in self._tracked

    def held(self, robot, tick, code, detail, **evidence):
        tracked = self._tracked.get(robot.id)
        if tracked and tuple(robot.route) == tracked[1]:
            tracked[0].note("physical_move_rejected", reason=detail, code=code, arrival_tick=tick,
                            node=evidence.get("target"), source=robot.position, **evidence)

    def moved(self, robot, target, tick, movement, authoritative):
        entry = self._tracked.get(robot.id)
        if entry is None:
            return
        trace, path, algorithm = entry
        if target != path[1] or tuple(robot.route) != path:
            self._tracked.pop(robot.id, None)
            return
        actual = authoritative or algorithm
        if actual != algorithm:
            self._tracked.pop(robot.id, None)
            return
        if not trace.commit:
            trace.commit.update(algorithm=actual, steps=0, first_tick=tick, first_edge=movement)
        trace.commit.update(steps=trace.commit["steps"] + 1, last_tick=tick, last_edge=movement)
        if len(path) > 2:
            self._tracked[robot.id] = trace, path[1:], algorithm
        else:
            self._tracked.pop(robot.id, None)


def objective_group(purpose):
    if "room" in purpose or "floor intake" in purpose or "area search" in purpose:
        return "Room search"
    return purpose.capitalize()
