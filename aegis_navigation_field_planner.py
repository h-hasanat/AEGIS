"""Revision-aware route and shared arrival searches for the F4 field policy."""
from contextlib import nullcontext
from bisect import bisect_right
from collections import Counter, OrderedDict, deque
from dataclasses import dataclass, field, replace
from enum import StrEnum
from heapq import heappop, heappush
from itertools import count, islice
from math import ceil, inf
from time import perf_counter_ns
from weakref import ref

from aegis_navigation_instrumentation import SearchGraph, current_actor, current_trace
from aegis_navigation_search import Algorithm
from aegis_navigation_structures import PriorityQueue
from aegis_services_mission_history import PersistentTrace



def _queue_entry(item):
    return dict(node=item[0], depth=item[1])


def _heap_entry(item):
    priority, sequence, record = item
    return dict(node=record[0], depth=record[1], g=record[2], priority=priority, sequence=sequence)


def _arrival_entry(cell):
    return dict(node=cell)


class RouteStatus(StrEnum):
    FOUND = "route found"
    UNREACHABLE = "currently unreachable"
    FORECAST = "forecast-infeasible"
    BLOCKED = "temporarily blocked"
    DEFERRED = "search budget exhausted"


@dataclass(frozen=True)
class RouteResult:
    status: RouteStatus
    path: tuple = ()
    cost: float = inf
    algorithm: Algorithm | None = None
    provenance: int | None = field(default=None, compare=False)
    graph_ref: object = field(default=None, repr=False, compare=False)


@dataclass
class ArrivalTree:
    origin: tuple
    parents: dict
    distances: dict
    complete: bool
    provenance: int | None = None
    recorder: object = field(default=None, repr=False, compare=False)
    robot: object = field(default=None, repr=False, compare=False)
    tick: int = 0

    def route(self, cell):
        if cell not in self.parents:
            return ()
        track = []
        while cell is not None:
            track.append(cell)
            cell = self.parents[cell]
        path = tuple(reversed(track))
        trace = current_trace.get()
        if getattr(trace, "archive", None) is not None:
            trace.note("tree_path", original_request=self.provenance, algorithm="BFS", path=path, node=path[-1],
                       recorded_kind="ancestry reconstruction")
        actor = current_actor.get()
        robot = actor[0] if actor is not None else self.robot
        if self.recorder is not None and robot is not None:
            self.recorder.candidate(self.provenance, robot, path, self.tick)
        return path


class FieldPlanner:
    """Cache paths and distance trees with independent topology and forecast epochs."""

    def __init__(self, world, work_limit=24000, *, instrument=True, knowledge=None, shared=None):
        self.world = world
        self.knowledge = world.knowledge if knowledge is None else knowledge
        self.shared = shared
        self.stats = world.stats if instrument else Counter()
        self.metrics = world.metrics if instrument else None
        self.limit = work_limit
        self._remaining = work_limit
        self.tick = None
        self.terrain_epoch = None
        self.paths = OrderedDict()
        self.arrivals_cache = OrderedDict()
        self.temporal = OrderedDict()
        self._arrival_index_epoch = None
        self._arrival_index = None
        self._arrival_rows = None
        self._arrival_masks = OrderedDict()
        self._indoor_obstacles = OrderedDict()
        self._arrival_deadline_epoch = None
        self._arrival_deadlines = None
        self._arrival_expirations = ()
        self.executions = {}
        self.committed = Counter()
        self.applied = {}
        self.fallbacks = Counter()
        self.fallback_reports = {}
        self.last_execution = None
        self.last_applied = None

    @property
    def remaining(self):
        return self.shared.remaining if self.shared is not None else self._remaining

    @remaining.setter
    def remaining(self, value):
        if self.shared is not None:
            self.shared.remaining = value
        else:
            self._remaining = value

    def begin(self):
        world = self.world
        if self.shared is not None:
            self.shared.begin()
        if self.tick != world.steps:
            self.tick = world.steps
            if self.shared is None:
                self.remaining = self.limit
            self.temporal.clear()
        revision = self.knowledge.graph.revision
        if self.terrain_epoch != revision:
            self.terrain_epoch = revision
            self.paths.clear()
            self.arrivals_cache.clear()
            self.temporal.clear()

    @staticmethod
    def remember(cache, key, value, limit):
        cache[key] = value
        if len(cache) > limit:
            cache.popitem(last=False)

    def obstacles(self, source, blocked=(), *, service_access=None):
        world = self.world
        unit_cells = {unit.position for unit in world.fleet if not unit.destroyed and
                      (not unit.operational or unit.withdrawn or (unit.reserve and not unit.deployed))}
        service = world.service.blocked_cells(service_access) if getattr(world, "service", None) else set()
        if getattr(world, "air", None) and world.air.uses_pad:
            service.add(world.air.pad)
        forbidden = unit_cells | set(blocked) | world.known_people() | service
        forbidden.discard(source)
        local = frozenset(forbidden)
        if getattr(world, "r65", False) and source not in world.blueprint.exterior:
            outside = self._indoor_obstacles.get(local)
            if outside is None:
                outside = world.blueprint.exterior | local
                self.remember(self._indoor_obstacles, local, outside, 64)
            return outside
        return local

    @staticmethod
    def path_cost(graph, path):
        return sum(graph[a][b] for a, b in zip(path, path[1:]))

    def inspect(self, robot, purpose, source=None, target=None, *, executor=None, independent=False):
        recorder = getattr(self.world, "route_tracer", None)
        if recorder is None or not recorder.remaining:
            active = current_trace.get()
            return nullcontext(active if active and active.robot == robot.id else None)
        actor = current_actor.get() if getattr(recorder, "automatic", False) else None
        extra = {}
        if getattr(recorder, "automatic", False):
            task = getattr(self.world, "detected", {}).get(getattr(robot, "task", None))
            coordinator = getattr(self.world, "coordinator", None)
            room = getattr(coordinator, "claims", {}).get(robot.id)
            room = getattr(coordinator, "room_at", {}).get(target, room)
            room = getattr(room, "name", room)
            victim = task.id if task else None
            if actor and actor[0] is robot:
                if purpose == "point route":
                    purpose = actor[1]
                victim, room = actor[2] or victim, actor[3] or room
            extra = dict(victim=victim, room=room, independent=independent)
        return recorder.capture(robot.id, self.world.algorithm.value, purpose, self.world.steps,
                                robot.position if source is None else source, target, executor=executor, **extra)

    def _edge_recorder(self, trace, deadlines, departure, *, owner=None, speed=None):
        # An individual search runs against one view of the navigation graphs.
        # Resolve the graph views once and reuse the outgoing rows within each expansion.
        world = self.world
        blueprint = getattr(world, "blueprint", None)
        human_map = getattr(world, "knowledge", None)
        robot_map = getattr(world, "robot_map", human_map)
        base_graph = blueprint.adjacency if blueprint else {}
        human_graph = human_map.adjacency if human_map else None
        robot_graph = robot_map.adjacency if robot_map else None
        human_deadlines = human_map.deadlines if human_map else None
        search_graph = self.knowledge.adjacency
        follows_robot_edges = search_graph is robot_graph
        follows_human_edges = search_graph is human_graph
        forecast_active = bool(deadlines)
        # A persistent trace can take ownership of the event dictionary. Other
        # recorders continue to receive the standard keyword-based event call.
        if type(trace) is PersistentTrace:
            emit = trace._append
        else:
            def emit(kind, values):
                trace.event(kind, **values)
        empty = {}
        last_source = None
        base_edges = robot_edges = human_edges = empty
        source_deadline = inf

        def record(source, target, weight, reason, tick, depth, reservation=None):
            nonlocal last_source, base_edges, robot_edges, human_edges, source_deadline
            if not trace.detailed:
                emit("edge", {})
                return
            if source is not last_source:
                last_source = source
                base_edges = base_graph.get(source, empty)
                robot_edges = (robot_graph.get(source, ())
                               if robot_graph is not None and not follows_robot_edges else None)
                human_edges = (human_graph.get(source, ())
                               if human_graph is not None and not follows_human_edges else None)
                if forecast_active:
                    source_deadline = deadlines.get(source, inf)
            base_weight = base_edges.get(target)
            vertical = base_weight is not None and source[0] != target[0]
            target_deadline = deadlines.get(target, inf) if forecast_active else inf
            safety_slack = min(source_deadline - tick, target_deadline - (tick + 1)) if forecast_active else inf
            values = {
                "departure": departure,
                "base_cost": 0.0 if vertical else base_weight,
                "vertical_cost": base_weight if vertical else 0.0,
                "hazard_cost": weight - base_weight if base_weight is not None else None,
                "arrival_tick": tick,
                "source_deadline": source_deadline,
                "target_deadline": target_deadline,
                "safety_slack": safety_slack,
                "reservation_owner": owner,
                "reservation_allowed": reservation,
                "robot_traversable": (True if follows_robot_edges else
                                      target in robot_edges if robot_edges is not None else None),
                "human_traversable": (True if follows_human_edges else
                                      target in human_edges if human_edges is not None else None),
                "human_forecast_deadline": human_deadlines.get(target, inf) if human_deadlines is not None else None,
                "depth": depth,
                "speed": speed,
                "source": source,
                "node": target,
                "weight": weight,
                "reason": reason,
            }
            if speed is None:
                del values["speed"]
            emit("edge", values)

        return record

    def valid(self, path, obstacles, delay=0, owner=None, speed=1):
        world = self.world
        known = self.knowledge
        deadline = known.deadlines
        when = world.steps + delay
        trace = current_trace.get()
        if not path or path[0] not in known.adjacency or deadline.get(path[0], inf) <= when:
            if trace:
                trace.reject_route("invalid origin or departure deadline", path, departure=when)
            return False
        for source, target in zip(path, path[1:]):
            when += speed
            if target in obstacles or target not in known.adjacency.get(source, ()):
                if trace:
                    trace.reject_route("route validation: occupied or absent directed edge", path,
                                       source=source, node=target, arrival_tick=when)
                return False
            if when >= deadline.get(source, inf) or when + 1 >= deadline.get(target, inf):
                if trace:
                    trace.reject_route("route validation: forecast deadline", path, source=source, node=target,
                                       arrival_tick=when, source_deadline=deadline.get(source, inf),
                                       target_deadline=deadline.get(target, inf))
                return False
            if owner is not None and not world.table.free(owner, source, target, when):
                if trace:
                    trace.reject_route("route validation: collision reservation", path, source=source,
                                       node=target, arrival_tick=when, reservation_owner=owner)
                return False
        return True

    def _record(self, name, expanded, started):
        self.remaining -= expanded
        if self.metrics is not None:
            self.metrics.expanded_nodes += expanded
            self.metrics.record(name, perf_counter_ns() - started, expanded)

    @staticmethod
    def _arrival_trace_events(trace):
        if type(trace) is not PersistentTrace:
            def enqueue(pending, node, depth, parent=None):
                trace.operation(pending, node, depth, True, records=_arrival_entry, parent=parent)

            def expand(pending, node, depth, parent, tick):
                trace.operation(pending, node, depth, False, records=_arrival_entry)
                trace.expand(node, depth, parent, arrival_tick=tick)

            return enqueue, expand

        # The persistent FIFO format records only the item and frontier size.
        # Build the final dictionaries directly so they can be queued as-is.
        emit = trace._append
        counts = trace._counts

        def enqueue(pending, node, depth, parent=None):
            size = len(pending)
            if size > counts["maximum_frontier"]:
                counts["maximum_frontier"] = size
            emit("enqueue", {"node": node, "depth": depth, "parent": parent, "frontier_size": size,
                             "operation_item": {"node": node, "depth": depth}})

        def expand(pending, node, depth, parent, tick):
            # A dequeue cannot increase the maximum recorded by enqueue.
            emit("dequeue", {"node": node, "depth": depth, "parent": None, "frontier_size": len(pending),
                             "operation_item": {"node": node, "depth": depth}})
            trace._last_expanded = node
            emit("expanded", {"node": node, "depth": depth, "parent": parent, "arrival_tick": tick})

        return enqueue, expand

    def arrivals(self, source, *, blocked=(), delay=0, speed=1, timed=True, service_access=None, upward=False,
                 ignore_occupancy=False, robot=None, purpose=None, goals=None):
        """One monotone earliest-arrival tree serves every target at this departure."""
        args = blocked, delay, speed, timed, service_access, upward, ignore_occupancy
        recorder = getattr(self.world, "route_tracer", None)
        if getattr(recorder, "automatic", False):
            active = current_trace.get()
            actor = current_actor.get()
            unit = robot or (actor[0] if actor else None)
            if unit is not None:
                objective = purpose or (actor[1] if actor else "shared route planning")
                if active and purpose is None:
                    objective = active.purpose + " · arrival tree"
                with self.inspect(unit, objective, source, executor="BFS", independent=True) as trace:
                    tree = self._arrivals(source, *args, actor=unit)
                    if trace:
                        trace.adopted(None, (), None, "arrival tree complete" if tree.complete else
                                      RouteStatus.DEFERRED.value)
                    return tree
        tree = self._arrivals(source, *args, goals=goals) if goals is not None else self._arrivals(source, *args)
        graphs = getattr(self.world, "search_graphs", None) if self.metrics is not None else None
        if graphs is not None:
            actor = current_actor.get()
            unit = robot or (actor[0] if actor else None)
            if unit is not None and tree.parents:
                kind = "Target arrival tree" if goals is not None else "Arrival tree"
                graphs.save(unit, Algorithm.BFS, SearchGraph(tree.tick, kind, tree.parents))
        return tree

    def _arrivals(self, source, blocked, delay, speed, timed, service_access, upward, ignore_occupancy,
                  actor=None, goals=None):
        self.begin()
        world = self.world
        known = self.knowledge
        graph = known.adjacency
        if ignore_occupancy:
            forbidden = (world.blueprint.exterior if getattr(world, "r65", False)
                         and source not in world.blueprint.exterior else frozenset())
        else:
            forbidden = self.obstacles(source, blocked, service_access=service_access)
        deadlines = known.deadlines if timed else {}
        departure = world.steps + delay
        timing = (known.forecast_revision, departure, speed) if deadlines else None
        key = (source, forbidden, timing, upward)
        cache = self.temporal if timing is not None else self.arrivals_cache
        self.stats["tree_queries"] += 1
        trace = current_trace.get()
        # The live panel illustrates point searches. Leave shared arrival-tree
        # optimizations and the target-specific cache intact during a preview.
        if getattr(trace, "live_preview", False):
            trace = None
        if goals is not None and trace is None and getattr(world, "r65", False):
            goals = frozenset(goal for goal in goals if goal in graph and goal not in forbidden)
            if key not in cache:
                key = (*key, goals)
        else:
            goals = None
        if key in cache:
            cache.move_to_end(key)
            self.stats["tree_hits"] += 1
            if trace:
                trace.note("cache_hit", cached_algorithm="BFS", reason="shared arrival tree",
                           original_request=getattr(cache[key], "provenance", None))
            tree = cache[key]
            if actor is not None:
                return replace(tree, robot=actor, tick=world.steps)
            return tree
        begin = perf_counter_ns()
        budget = self.remaining
        if trace:
            trace.start("BFS", "FIFO", source, None, departure=departure, speed=speed,
                        mode="shared predictive arrival tree" if deadlines else "shared grid arrival tree",
                        work_budget=budget)
        if source not in graph or deadlines.get(source, inf) <= departure:
            if trace:
                trace.finish("invalid origin or departure deadline", discovered=0)
            return ArrivalTree(source, {}, {}, True)
        if trace is None and getattr(world, "r65", False) and (len(graph) >= 1500 or goals is not None):
            parents, distances, expanded, complete = self._indexed_arrivals(
                source, forbidden, deadlines, departure, speed, upward, budget, goals
            )
        else:
            distances = {source: 0}
            parents = {source: None}
            pending = deque([source])
            record_edge = self._edge_recorder(trace, deadlines, departure, speed=speed) if trace else None
            if trace:
                enqueue, expand = self._arrival_trace_events(trace)
                enqueue(pending, source, 0)
            expanded = 0
            depth = 0
            deadline = deadlines.get
            # Only the current layer is present at the start of a round. Keep the
            # original FIFO order and frontier sizes, even if the budget ends mid-layer.
            while pending and expanded < budget:
                layer_size = ceil(min(len(pending), budget - expanded))
                expanded += layer_size
                next_depth = depth + 1
                tick = departure + next_depth * speed
                next_departure = tick + 1
                for _ in range(layer_size):
                    cell = pending.popleft()
                    if trace:
                        expand(pending, cell, depth, parents[cell], tick - speed)
                    source_deadline = deadline(cell, inf)
                    if tick >= source_deadline:
                        if trace:
                            trace.event("node_rejected", node=cell, reason="source forecast deadline", arrival_tick=tick,
                                        source_deadline=source_deadline)
                        continue
                    if not trace:
                        for neighbor in graph[cell]:
                            if (neighbor not in parents and neighbor not in forbidden
                                    and (not upward or neighbor[0] >= cell[0])
                                    and next_departure < deadline(neighbor, inf)):
                                distances[neighbor] = next_depth
                                parents[neighbor] = cell
                                pending.append(neighbor)
                        continue
                    for neighbor, weight in graph[cell].items():
                        if upward and neighbor[0] < cell[0]:
                            reason = "upward-only route"
                        elif neighbor in forbidden:
                            reason = "occupied or blocked"
                        elif neighbor in parents:
                            reason = "already discovered at an earlier or equal level"
                        elif next_departure >= deadline(neighbor, inf):
                            reason = "target forecast deadline"
                        else:
                            reason = None
                        record_edge(cell, neighbor, weight, reason, tick, next_depth)
                        if reason is None:
                            distances[neighbor] = next_depth
                            parents[neighbor] = cell
                            pending.append(neighbor)
                            enqueue(pending, neighbor, next_depth, cell)
                depth = next_depth
            complete = not pending
        self._record("Shared predictive BFS" if deadlines else "Shared grid BFS", expanded, begin)
        if getattr(world, "r45", False):
            self._measure(Algorithm.BFS, expanded, begin, purpose="shared reachability")
        recorder = getattr(world, "route_tracer", None) if getattr(trace, "archive", None) else None
        tree = ArrivalTree(source, parents, distances, complete,
                           trace.number if recorder is not None else None, recorder, actor, world.steps)
        if trace:
            trace.finish("tree complete" if tree.complete else "planning work budget exhausted",
                         discovered=len(parents))
        if tree.complete:
            self.remember(cache, key, tree, 40)
        else:
            self.stats["budget_exhausted"] += 1
        return tree

    def prepare_arrival_index(self):
        """Index immutable topology without running a search."""
        known = self.knowledge
        revision = known.structural_revision
        if self._arrival_index_epoch == revision:
            return self._arrival_index
        graph = known.adjacency
        if self._arrival_index is None:
            # Both navigation views use the same blueprint. Keep cell IDs stable
            # while hazard reports add or remove traversable cells.
            cells = tuple(self.world.blueprint.adjacency)
            numbers = {cell: index for index, cell in enumerate(cells)}
            links, upward_links = [()] * len(cells), [()] * len(cells)
            self._arrival_index = cells, numbers, links, upward_links, [inf] * len(cells)
        else:
            cells, numbers, links, upward_links, _ = self._arrival_index
        previous = self._arrival_rows or {}
        for cell, edges in graph.items():
            if graph is not previous and edges is previous.get(cell):
                continue
            index = numbers[cell]
            links[index] = tuple(numbers[peer] for peer in edges)
            upward_links[index] = tuple(numbers[peer] for peer in edges if peer[0] >= cell[0])
        for cell in previous.keys() - graph.keys():
            index = numbers[cell]
            links[index] = upward_links[index] = ()
        self._arrival_rows = graph
        self._arrival_index_epoch = revision
        self._arrival_deadline_epoch = None
        return self._arrival_index

    def arrival_mask(self, forbidden, numbers):
        """Start a search with forbidden blueprint cell IDs already marked."""
        mask = self._arrival_masks.get(forbidden)
        if mask is None:
            mask = bytearray(len(numbers))
            for cell in forbidden:
                index = numbers.get(cell)
                if index is not None:
                    mask[index] = 1
            self.remember(self._arrival_masks, forbidden, mask, 64)
        return mask.copy()

    def _indexed_arrivals(self, source, forbidden, deadlines, departure, speed, upward, budget, goals):
        cells, numbers, links, upward_links, no_deadlines = self.prepare_arrival_index()
        known = self.knowledge
        if deadlines and known.forecast_revision != self._arrival_deadline_epoch:
            self._arrival_deadlines = no_deadlines.copy()
            expirations = []
            for cell, deadline in deadlines.items():
                index = numbers.get(cell)
                if index is not None:
                    self._arrival_deadlines[index] = deadline
                    expirations.append((deadline, index))
            self._arrival_expirations = sorted(expirations)
            self._arrival_deadline_epoch = known.forecast_revision
        expires = self._arrival_deadlines if deadlines else no_deadlines

        # Forbidden cells and discovered cells both leave the eligible frontier.
        # Record discovery order explicitly to preserve FIFO ties and graph output.
        start = numbers[source]
        goal_mask = None
        remaining_goals = -1
        if goals is not None:
            goal_mask = bytearray(len(cells))
            remaining_goals = 0
            for goal in goals:
                if goal != source:
                    goal_mask[numbers[goal]] = 1
                    remaining_goals += 1
        visited = self.arrival_mask(forbidden, numbers)
        visited[start] = 1
        discovered = [start]
        parent_ids = [-1] * len(cells)
        depths = [0] * len(cells)
        neighbors = upward_links if upward else links
        capacity = ceil(min(len(cells), budget))
        head, depth = 0, 0
        if not deadlines and goal_mask is None:
            # The list iterator follows appended nodes in FIFO order. The
            # untimed full tree needs only the depth of the current parent.
            for head, node in enumerate(discovered, 1):
                if head > capacity:
                    head -= 1
                    break
                depth = depths[node] + 1
                for peer in neighbors[node]:
                    if not visited[peer]:
                        visited[peer] = 1
                        parent_ids[peer] = node
                        depths[peer] = depth
                        discovered.append(peer)
        else:
            # Once a target deadline is past it remains unavailable in
            # subsequent BFS layers. Mark it once in the frontier mask.
            expirations = self._arrival_expirations if deadlines and speed >= 0 else ()
            expired = 0
            while head < len(discovered) and head < capacity and remaining_goals:
                stop = min(len(discovered), capacity)
                depth += 1
                tick = departure + depth * speed
                next_departure = tick + 1
                cutoff = bisect_right(expirations, (next_departure, len(cells)), expired)
                for _, node in expirations[expired:cutoff]:
                    visited[node] = 1
                expired = cutoff
                for offset in range(head, stop):
                    node = discovered[offset]
                    if deadlines and tick >= expires[node]:
                        continue
                    for peer in neighbors[node]:
                        if not visited[peer] and (speed >= 0 or next_departure < expires[peer]):
                            visited[peer] = 1
                            parent_ids[peer] = node
                            depths[peer] = depth
                            discovered.append(peer)
                            if goal_mask is not None and goal_mask[peer]:
                                remaining_goals -= 1
                    if not remaining_goals:
                        stop = offset + 1
                        break
                head = stop

        parents = {source: None}
        distances = {source: 0}
        # Build each dictionary in discovery order. The two independent
        # comprehensions avoid hashing and unpacking work in a mixed loop.
        order = discovered[1:]
        parents.update({cells[node]: cells[parent_ids[node]] for node in order})
        distances.update({cells[node]: depths[node] for node in order})
        complete = head == len(discovered) or remaining_goals == 0
        return parents, distances, head, complete

    def _point(self, source, target, forbidden, algorithm, delay, owner, upward, graph_robot=None):
        world = self.world
        if not getattr(world, "r5", False) or not (self.knowledge.deadlines or owner is not None):
            return self._legacy_point(source, target, forbidden, algorithm, delay, owner, upward, graph_robot)
        if algorithm == Algorithm.DFS:
            # Preserve the selected DFS's ordinary feasible branch order. Leave work for
            # the complete label search if a longer branch consumed a frontier cell.
            held = self.remaining // 2
            self.remaining -= held
            try:
                first = self._legacy_point(source, target, forbidden, algorithm, delay, owner, upward, graph_robot)
            finally:
                self.remaining += held
            if first.path and self.valid(first.path, forbidden, delay, owner):
                return first
        return self._timed_point(source, target, forbidden, algorithm, delay, owner, upward, graph_robot)

    def _legacy_point(self, source, target, forbidden, algorithm, delay, owner, upward, graph_robot=None):
        world = self.world
        graph = self.knowledge.adjacency
        deadlines = self.knowledge.deadlines
        begin = perf_counter_ns()
        expanded = 0
        systematic = getattr(world, "r45", False)
        pending = PriorityQueue() if not systematic or algorithm in (Algorithm.ASTAR, Algorithm.DIJKSTRA) else None
        step_queue = deque([(source, 0)]) if algorithm in (Algorithm.BFS, Algorithm.DFS) else None
        origin = source, 0
        parents, cost_to = {origin: None}, {origin: 0.0}
        if pending is not None:
            pending.push(0, (source, 0, 0.0))
        latest = max((when for when, _ in world.table.cells), default=0) if owner else 0
        departure = world.steps + delay
        trace = current_trace.get()
        record_edge = self._edge_recorder(trace, deadlines, departure, owner=owner) if trace else None
        if trace:
            structure = "min-heap" if step_queue is None else "LIFO" if algorithm == Algorithm.DFS else "FIFO"
            trace.start(algorithm.value, structure, source, target, departure=departure, speed=1,
                        mode="cell search", work_budget=self.remaining, exact_until=latest,
                        heuristic=("3 * |floor-floor(goal)| + |row-row(goal)| + |col-col(goal)|"
                                   if algorithm == Algorithm.ASTAR else None))
            if step_queue is not None:
                trace.operation(step_queue, source, 0, True, records=_queue_entry)
            else:
                trace.operation(pending, source, 0, True, records=_heap_entry, g=0.0, f=0,
                                reason="initial heap priority is seeded at zero")
        result = None
        while (step_queue if step_queue is not None else pending) and expanded < self.remaining:
            if step_queue is None:
                cell, depth, cost = pending.pop()
            else:
                cell, depth = step_queue.pop() if algorithm == Algorithm.DFS else step_queue.popleft()
                k = (cell, depth if owner and departure + depth <= latest else 0)
                cost = cost_to[k]
            state = cell, depth if owner and departure + depth <= latest else 0
            if trace:
                frontier, render = (pending, _heap_entry) if step_queue is None else (step_queue, _queue_entry)
                trace.operation(frontier, cell, depth, False, records=render, g=cost)
            if cost != cost_to[state]:
                if trace:
                    trace.event("stale_entry", node=cell, depth=depth, g=cost, previous=cost_to[state])
                continue
            if trace:
                trace.expand(cell, depth, parents[state][0] if parents[state] else None, g=cost,
                             arrival_tick=departure + depth, state=state)
            expanded += 1
            if cell == target:
                route = []
                while state is not None:
                    route.append(state[0])
                    state = parents[state]
                result = RouteResult(RouteStatus.FOUND, tuple(reversed(route)), cost, algorithm)
                break
            tick = departure + depth + 1
            # The static search is reusable. Reservation-aware searches also check time.
            if (owner or systematic) and tick >= deadlines.get(cell, inf):
                if trace:
                    trace.event("node_rejected", node=cell, reason="source forecast deadline", arrival_tick=tick,
                                source_deadline=deadlines[cell])
                continue
            neighbors = graph[cell].items()
            if systematic and algorithm == Algorithm.DFS:
                # Push farther neighbors first. The last-in frontier still drives depth-first expansion.
                neighbors = sorted(neighbors, key=lambda item: self.knowledge._heuristic(item[0], target), reverse=True)
            for neighbor, weight in neighbors:
                reason = None
                reservation = None
                if neighbor in forbidden:
                    reason = "occupied or blocked"
                elif upward and neighbor[0] < cell[0]:
                    reason = "upward-only route"
                elif (owner or systematic) and tick + 1 >= deadlines.get(neighbor, inf):
                    reason = "target forecast deadline"
                elif owner:
                    reservation = world.table.free(owner, cell, neighbor, tick)
                    if not reservation:
                        reason = "collision reservation"
                if record_edge:
                    record_edge(cell, neighbor, weight, reason, tick, depth + 1, reservation)
                if reason:
                    continue
                next_state = neighbor, depth + 1 if owner and tick <= latest else 0
                next_cost = cost + weight
                rejected = next_state in cost_to and (step_queue is not None or next_cost >= cost_to[next_state])
                if trace and not trace.detailed:
                    trace.event("relaxation" if step_queue is None else "discovery")
                elif trace:
                    fields = dict(node=neighbor, source=cell, depth=depth + 1, previous=cost_to.get(next_state, inf),
                                  current_distance=cost, weight=weight, candidate=next_cost, accepted=not rejected,
                                  formula="d(v) = min(d(v), d(u) + w(u,v))" if step_queue is None
                                  else "record first discovery", reason=("already discovered" if step_queue
                                  is not None else "existing distance is no larger") if rejected else None,
                                  value=cost_to[next_state] if rejected else next_cost,
                                  parent=None if rejected else cell)
                    trace.event("relaxation" if step_queue is None else "discovery", **fields)
                if rejected:
                    continue
                cost_to[next_state], parents[next_state] = next_cost, state
                if step_queue is not None:
                    step_queue.append((neighbor, depth + 1))
                    if trace:
                        trace.operation(step_queue, neighbor, depth + 1, True, records=_queue_entry,
                                        parent=cell)
                else:
                    heuristic = self.knowledge._heuristic(neighbor, target) if algorithm == Algorithm.ASTAR else 0
                    priority = next_cost + heuristic
                    pending.push(priority, (neighbor, depth + 1, next_cost))
                    if trace:
                        trace.operation(pending, neighbor, depth + 1, True, records=_heap_entry,
                                        parent=cell, g=next_cost, h=heuristic, f=priority,
                                        formula="f(n) = g(n) + h(n)" if algorithm == Algorithm.ASTAR else None)
        exhausted = result is None and bool(step_queue if step_queue is not None else pending)
        if trace:
            trace.finish("path found" if result else "planning work budget exhausted" if exhausted
                         else "frontier exhausted", discovered=len(cost_to),
                         path=result.path if result else (), cost=result.cost if result else None)
        self._record("Reservation " + algorithm.value if owner else algorithm.value, expanded, begin)
        if systematic:
            self._measure(algorithm, expanded, begin, result,
                          "reservation-aware route" if owner else "point-to-point route")
        if exhausted:
            self.stats["budget_exhausted"] += 1
            result = RouteResult(RouteStatus.DEFERRED)
        elif result is None:
            result = RouteResult(RouteStatus.BLOCKED if owner else RouteStatus.UNREACHABLE)
        return self._search_result(result, graph_robot, algorithm, "Point search", parents)

    def _timed_point(self, source, target, forbidden, algorithm, delay, owner, upward, graph_robot=None):
        """Search exact reservation times, then retain only useful monotone arrival labels."""
        world = self.world
        graph, deadlines = self.knowledge.adjacency, self.knowledge.deadlines
        begin = perf_counter_ns()
        departure = world.steps + delay
        trace = current_trace.get()
        if deadlines.get(source, inf) <= departure:
            if trace:
                trace.reject_route("source forecast deadline", source=source, departure=departure,
                                   source_deadline=deadlines[source])
            return RouteResult(RouteStatus.FORECAST)
        record_edge = self._edge_recorder(trace, deadlines, departure, owner=owner) if trace else None
        # Reservation tables also contain directed-edge claims.
        latest = max((key[0] for table in (world.table.cells, world.table.edges)
                      for key in table), default=0) if owner is not None else 0
        horizon = max(0, latest - departure)
        weighted = algorithm in (Algorithm.ASTAR, Algorithm.DIJKSTRA)
        astar = algorithm == Algorithm.ASTAR
        heuristic = self.knowledge._heuristic
        native_heap = weighted and (trace is None or getattr(trace, "live_preview", False))
        pending = [] if native_heap else PriorityQueue() if weighted else deque()
        order = count() if native_heap else None
        # Each accepted record has its own immutable ancestry, even after dominance removal.
        origin = source, 0, 0.0
        parents = {origin: None}
        labels = {source: {0: 0.0}}
        if trace:
            structure = "min-heap" if weighted else "LIFO" if algorithm == Algorithm.DFS else "FIFO"
            trace.start(algorithm.value, structure, source, target, departure=departure, speed=1,
                        mode="time and cost labels", work_budget=self.remaining, exact_until=departure + horizon,
                        reservation_owner=owner, heuristic=(
                            "3 * |floor-floor(goal)| + |row-row(goal)| + |col-col(goal)|"
                            if algorithm == Algorithm.ASTAR else None))

        def push(record):
            cell, depth, cost = record
            if weighted:
                estimate = heuristic(cell, target) if astar else 0
                priority = cost + estimate
                if native_heap:
                    heappush(pending, (priority, next(order), record))
                else:
                    pending.push(priority, record)
                if trace:
                    parent = parents[record]
                    trace.operation(pending, cell, depth, True, records=_heap_entry,
                                    parent=parent[0] if parent else None, g=cost, h=estimate, f=priority,
                                    formula="f(n) = g(n) + h(n)" if algorithm == Algorithm.ASTAR else None)
            else:
                pending.append(record)
                if trace:
                    parent = parents[record]
                    trace.operation(pending, cell, depth, True, records=_queue_entry,
                                    parent=parent[0] if parent else None, g=cost)

        push(origin)
        expanded = 0
        result = None
        budget = self.remaining
        while pending and expanded < budget:
            if native_heap:
                _, _, record = heappop(pending)
            else:
                record = pending.popleft() if algorithm == Algorithm.BFS else pending.pop()
            cell, depth, cost = record
            if trace:
                trace.operation(pending, cell, depth, False, records=_heap_entry if weighted else _queue_entry,
                                g=cost)
            if labels[cell].get(depth) != cost:
                if trace:
                    trace.event("stale_entry", node=cell, depth=depth, g=cost, previous=labels[cell].get(depth),
                                reason="arrival label replaced or dominated")
                continue
            if trace:
                trace.expand(cell, depth, parents[record][0] if parents[record] else None, g=cost,
                             arrival_tick=departure + depth, state=record)
            expanded += 1
            if cell == target:
                route = []
                while record is not None:
                    route.append(record[0])
                    record = parents[record]
                result = RouteResult(RouteStatus.FOUND, tuple(reversed(route)), cost, algorithm)
                break
            next_depth = depth + 1
            tick = departure + next_depth
            if tick >= deadlines.get(cell, inf):
                if trace:
                    trace.event("node_rejected", node=cell, reason="source forecast deadline", arrival_tick=tick,
                                source_deadline=deadlines[cell])
                continue
            neighbors = graph[cell].items()
            if algorithm == Algorithm.DFS:
                neighbors = sorted(neighbors, key=lambda item: self.knowledge._heuristic(item[0], target),
                                   reverse=True)
            for neighbor, weight in neighbors:
                reason = None
                reservation = None
                if neighbor in forbidden:
                    reason = "occupied or blocked"
                elif upward and neighbor[0] < cell[0]:
                    reason = "upward-only route"
                elif tick + 1 >= deadlines.get(neighbor, inf):
                    reason = "target forecast deadline"
                elif owner is not None:
                    reservation = tick > latest or world.table.free(owner, cell, neighbor, tick)
                    if not reservation:
                        reason = "collision reservation"
                if record_edge:
                    record_edge(cell, neighbor, weight, reason, tick, next_depth, reservation)
                if reason:
                    continue
                value = cost + weight
                previous = labels.get(neighbor)
                if previous is None:
                    previous = labels[neighbor] = {}
                    rejected = False
                elif next_depth <= horizon:
                    rejected = next_depth in previous and (not weighted or previous[next_depth] <= value)
                else:
                    # Reservation times are distinct until the last claim. Later, earlier and cheaper
                    # labels dominate later arrivals under monotone deadlines.
                    rejected = False
                    for at, total in previous.items():
                        if horizon < at <= next_depth and (not weighted or total <= value):
                            rejected = True
                            break
                if trace and not trace.detailed:
                    trace.event("relaxation" if weighted else "discovery")
                elif trace:
                    reason = ("same arrival already has an equal or better label" if next_depth <= horizon
                              else "earlier or equal feasible label dominates after reservations") if rejected else None
                    exact_time = weighted and next_depth <= horizon
                    trace.event("relaxation" if weighted else "discovery", source=cell, node=neighbor,
                                depth=next_depth, arrival_tick=tick, current_distance=cost, weight=weight,
                                previous=previous.get(next_depth, inf), candidate=value, accepted=not rejected,
                                result_distance=(previous[next_depth] if rejected else value) if exact_time
                                else (None if rejected else value),
                                reason=reason, parent=None if rejected else cell,
                                formula=("d(v) = min(d(v), d(u) + w(u,v))" if exact_time
                                         else "candidate = d(u) + w(u,v); retain feasible nondominated labels"),
                                labels=tuple(islice(previous.items(), trace.frontier_limit)) if trace.detailed else (),
                                label_count=len(previous))
                if rejected:
                    continue
                if next_depth > horizon and previous:
                    for at in [at for at, total in previous.items()
                               if at >= next_depth and (not weighted or value <= total)]:
                        if trace:
                            trace.event("label_removed", node=neighbor, depth=at, previous=previous[at],
                                        candidate=value, reason="new arrival dominates")
                        del previous[at]
                previous[next_depth] = value
                state = neighbor, next_depth, value
                parents[state] = record
                push(state)
        if trace:
            trace.finish("path found" if result else "planning work budget exhausted" if pending
                         else "frontier exhausted", discovered=len(parents),
                         path=result.path if result else (), cost=result.cost if result else None)
        self._record("Reservation " + algorithm.value if owner else algorithm.value, expanded, begin)
        self._measure(algorithm, expanded, begin, result,
                      "reservation-aware route" if owner else "point-to-point route")
        if result is None and pending:
            self.stats["budget_exhausted"] += 1
            result = RouteResult(RouteStatus.DEFERRED)
        elif result is None:
            result = RouteResult(RouteStatus.BLOCKED if owner else RouteStatus.UNREACHABLE)
        return self._search_result(result, graph_robot, algorithm, "Timed point search", parents)

    def _search_result(self, result, robot, algorithm, kind, parents):
        if robot is None:
            return result
        graph = SearchGraph(self.world.steps, kind, parents, state_labels=True,
                            path=result.path, cost=result.cost if result.path else None)
        self.world.search_graphs.save(robot, algorithm, graph)
        # Route caches can share a currently displayed graph without retaining old graphs.
        return replace(result, graph_ref=ref(graph))

    def query(self, robot, source, target, *, delay=0, blocked=(), algorithm=None, traffic=False,
              upward=False, allow_fallback=True, known_reference=False, purpose="point route", service_access=None):
        recorder = getattr(self.world, "route_tracer", None)
        if recorder is None or not recorder.remaining:
            return self._query(robot, source, target, delay, blocked, algorithm, traffic, upward,
                               allow_fallback, known_reference, service_access)
        with self.inspect(robot, purpose, source, target, executor=(algorithm or self.world.algorithm).value) as trace:
            result = self._query(robot, source, target, delay, blocked, algorithm, traffic, upward,
                                 allow_fallback, known_reference, service_access)
            if trace:
                if getattr(trace, "archive", None):
                    trace.note("route_result", algorithm=result.algorithm.value if result.algorithm else None,
                               path=result.path, path_cost=result.cost, status=result.status.value,
                               original_request=result.provenance)
                trace.adopted(result.algorithm.value if result.algorithm else None, result.path,
                              result.cost, result.status.value)
            return result

    def _query(self, robot, source, target, delay, blocked, algorithm, traffic, upward, allow_fallback,
               known_reference, service_access):
        self.begin()
        world = self.world
        known = self.knowledge
        stats = self.stats
        stats["route_queries"] += 1
        trace = current_trace.get()
        if not known.graph.weakly_connected(source, target):
            if trace:
                trace.reject_route("source and goal lack weak graph connectivity", source=source, node=target)
            return RouteResult(RouteStatus.UNREACHABLE)
        forbidden = self.obstacles(source, blocked, service_access=service_access)
        if target in forbidden:
            if trace:
                trace.reject_route("goal is currently occupied or blocked", source=source, node=target)
            return RouteResult(RouteStatus.BLOCKED)
        owner = robot.id if traffic and (world.table.cells or
                                          getattr(world, "r5", False) and world.table.edges) else None
        choice = algorithm or world.algorithm
        fast_dfs = getattr(world, "r5", False) and choice == Algorithm.DFS and known_reference
        key = (source, target, forbidden, choice, upward)
        if fast_dfs:
            key += ("validated reference",)
        if owner:
            key += (world.steps + delay, known.forecast_revision, world.table.revision, owner)
        use_time_cache = bool(owner) or (world.r4 and bool(known.deadlines))
        if use_time_cache and not owner:
            key += (world.steps + delay, known.forecast_revision)
        cache = self.temporal if use_time_cache else self.paths
        result = cache.get(key)
        graphs = getattr(world, "search_graphs", None) if self.metrics is not None else None
        if result is not None:
            cache.move_to_end(key)
            stats["route_cache_hits"] += 1
            if graphs is not None and result.graph_ref is not None:
                graph = result.graph_ref()
                if graph is not None:
                    graphs.save(robot, choice, graph)
            if trace:
                trace.note("cache_hit", reason="point route cache", cached_algorithm=(
                    result.algorithm.value if result.algorithm else None), path=result.path, status=result.status.value,
                           original_request=result.provenance)
        else:
            search = self._legacy_point if fast_dfs else self._point
            result = search(source, target, forbidden, choice, delay, owner, upward,
                            graph_robot=robot if graphs is not None else None)
            if getattr(trace, "archive", None):
                result = replace(result, provenance=trace.number)
            if result.status != RouteStatus.DEFERRED:
                self.remember(cache, key, result, 320)
        if result.status == RouteStatus.FOUND:
            if self.valid(result.path, forbidden, delay, owner):
                return result
            if owner or not allow_fallback:
                return RouteResult(RouteStatus.BLOCKED)
            tree = self.arrivals(source, blocked=blocked, delay=delay, upward=upward, robot=robot)
            path = tree.route(target)
            if path:
                if getattr(world, "r45", False) and self.metrics is not None:
                    self._fallback(robot, "route", choice, Algorithm.BFS, "selected path failed forecast validation")
                return RouteResult(RouteStatus.FOUND, path, self.path_cost(known.adjacency, path),
                                   Algorithm.BFS, provenance=tree.provenance)
            return RouteResult(RouteStatus.FORECAST if tree.complete else RouteStatus.DEFERRED)
        if getattr(world, "r5", False) and allow_fallback and result.status != RouteStatus.FORECAST and (
                owner is None or result.status != RouteStatus.DEFERRED):
            return self._classify_failure(robot, source, target, forbidden, blocked, choice, delay, owner, upward)
        return result

    def _classify_failure(self, robot, source, target, forbidden, blocked, choice, delay, owner, upward):
        timed = self.arrivals(source, blocked=blocked, delay=delay, upward=upward, robot=robot)
        path = timed.route(target)
        if path:
            if owner is not None and not self.valid(path, forbidden, delay, owner):
                return RouteResult(RouteStatus.BLOCKED)
            self._fallback(robot, "route", choice, Algorithm.BFS, "selected search found no feasible route")
            return RouteResult(RouteStatus.FOUND, path, self.path_cost(self.knowledge.adjacency, path),
                               Algorithm.BFS, provenance=timed.provenance)
        if not timed.complete:
            return RouteResult(RouteStatus.DEFERRED)
        if self.knowledge.deadlines:
            static = self.arrivals(source, blocked=blocked, timed=False, upward=upward, robot=robot)
            if target in static.distances:
                return RouteResult(RouteStatus.FORECAST)
            if not static.complete:
                return RouteResult(RouteStatus.DEFERRED)
        if not forbidden:
            return RouteResult(RouteStatus.UNREACHABLE)
        topology = self.arrivals(source, timed=False, upward=upward, ignore_occupancy=True, robot=robot)
        if target in topology.distances:
            return RouteResult(RouteStatus.BLOCKED)
        return RouteResult(RouteStatus.UNREACHABLE if topology.complete else RouteStatus.DEFERRED)


    def _measure(self, algorithm, expanded, started, result=None, purpose="search"):
        if self.world.search_graphs is not None:
            return
        if self.shared is not None:
            self.shared._measure(algorithm, expanded, started, result, "protected " + purpose)
            return
        if self.metrics is None:
            return
        elapsed = perf_counter_ns() - started
        row = self.executions.setdefault(algorithm.value, dict(calls=0, expanded_nodes=0, elapsed_ns=0,
                                                              paths=0, path_steps=0, path_cost=0.0))
        row["calls"] += 1
        row["expanded_nodes"] += expanded
        row["elapsed_ns"] += elapsed
        if result and result.path:
            row["paths"] += 1
            row["path_steps"] += len(result.path)-1
            row["path_cost"] += result.cost
        self.last_execution = dict(algorithm=algorithm.value, purpose=purpose, expanded_nodes=expanded,
                                   elapsed_ns=elapsed, path_steps=len(result.path)-1 if result else None,
                                   path_cost=result.cost if result else None)

    def _fallback(self, robot, purpose, selected, actual, reason):
        if self.world.search_graphs is not None:
            return
        trace = current_trace.get()
        if trace and trace.robot == robot.id:
            trace.fallback = dict(algorithm=actual.value, selected=selected.value, reason=reason)
        if self.shared is not None:
            self.shared._fallback(robot, purpose, selected, actual, reason)
            return
        self.fallbacks[f"{purpose}: {selected.value} → {actual.value} ({reason})"] += 1
        key = robot.id, purpose
        message = (selected, actual, reason)
        if self.fallback_reports.get(key) != message:
            self.fallback_reports[key] = message
            self.world.log(f"{robot.id} {purpose} fallback from {selected.value} to {actual.value}. {reason}")

    def choose(self, robot, reference, *, purpose, delay=0, blocked=(), upward=False, assess=None,
               reference_algorithm=Algorithm.BFS, reference_provenance=None, service_access=None):
        """Use the operator's point search first for a goal already judged reachable."""
        if len(reference) < 2:
            return tuple(reference)
        recorder = getattr(self.world, "route_tracer", None)
        if recorder is not None and recorder.remaining:
            with self.inspect(robot, purpose, reference[0], reference[-1]) as trace:
                return self._choose(robot, reference, purpose, delay, blocked, upward, assess,
                                    reference_algorithm, trace, reference_provenance, service_access)
        return self._choose(robot, reference, purpose, delay, blocked, upward, assess,
                            reference_algorithm, current_trace.get(), reference_provenance, service_access)

    def _choose(self, robot, reference, purpose, delay, blocked, upward, assess, reference_algorithm, trace,
                reference_provenance, service_access):
        choice = self.world.algorithm
        if trace:
            trace.target = reference[-1]
            trace.note("reference_route", algorithm=reference_algorithm.value, path=tuple(reference),
                       original_request=reference_provenance, reason="precomputed feasible reference route")
        result = self.query(robot, reference[0], reference[-1], delay=delay, blocked=blocked, upward=upward,
                            traffic=True, allow_fallback=False, known_reference=True, service_access=service_access)
        actual = result.algorithm
        path = result.path
        if (getattr(self.world, "r65", False) and path and len(reference) < len(path)
                and (assess is None or assess(reference))):
            # The selected algorithm still runs and retains its search graph.
            # Adopt the shorter feasible reference when a search yields a detour.
            path, actual = tuple(reference), reference_algorithm
            if self.metrics is not None:
                self.stats["shorter_reference_routes"] += 1
        if not path or assess is not None and not assess(path):
            reason = result.status.value if not path else "selected route fails the itinerary safety or energy check"
            if trace:
                trace.reject_route(reason, path, algorithm=choice.value)
            path, actual = tuple(reference), reference_algorithm
            self._fallback(robot, purpose, choice, actual, reason)
        self.track(robot, path, actual, purpose)
        if trace:
            self.inspect_adoption(trace, path, actual)
        return path

    def inspect_adoption(self, trace, path, algorithm):
        if trace and path:
            graph = self.knowledge.adjacency
            if getattr(trace, "live_preview", False):
                trace.path_weights = tuple(graph[a][b] for a, b in zip(path, path[1:]))
                cost = sum(trace.path_weights)
            else:
                cost = self.path_cost(graph, path)
            trace.adopted(algorithm.value, tuple(path), cost, "route adopted")
            self.world.route_tracer.track(trace, path, algorithm.value)

    def track(self, robot, path, algorithm, purpose):
        if self.world.search_graphs is not None or len(path) < 2:
            return
        path = tuple(path)
        ledger = self.shared.applied if self.shared is not None else self.applied
        recorder = getattr(self.world, "route_tracer", None)
        if recorder:
            recorder.invalidate(robot.id)
        ledger[robot.id] = (path, algorithm, purpose,
                                  self.path_cost(self.knowledge.adjacency, path), len(path)-1)

    def moved(self, robot, target):
        """Attribute a physical edge only while the adopted route is still intact."""
        tracked = self.applied.get(robot.id)
        if tracked is None:
            return
        path, algorithm, purpose, cost, steps = tracked
        if tuple(robot.route) != path or target != path[1]:
            self.applied.pop(robot.id, None)
            return
        self.committed[algorithm.value] += 1
        self.last_applied = dict(algorithm=algorithm.value, robot=robot.id, purpose=purpose,
                                 path_steps=steps, path_cost=cost)
        if len(path) > 2:
            self.applied[robot.id] = path[1:], algorithm, purpose, cost, steps
        else:
            self.applied.pop(robot.id, None)
        return algorithm.value

    def summary(self):
        return dict(selected=self.world.algorithm.value, last_execution=self.last_execution,
                    last_applied=self.last_applied, invocations=self.world.metrics.searches,
                    expanded_nodes=self.world.metrics.expanded_nodes, planning_ns=self.world.metrics.search_ns,
                    executions={name: record.copy() for name, record in self.executions.items()},
                    committed_steps=dict(self.committed), fallbacks=dict(self.fallbacks),
                    instrumented_calls={name: row.copy() for name, row in self.world.metrics.by_algorithm.items()})
