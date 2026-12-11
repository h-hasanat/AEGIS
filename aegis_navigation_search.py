"""Graph searches with optional monotone safety deadlines on transitions."""
from enum import Enum
from itertools import islice
from math import inf

from aegis_navigation_structures import HashMap, HashSet, PriorityQueue, Queue, Stack
from aegis_navigation_instrumentation import current_metrics, current_trace


class Algorithm(str, Enum):
    BFS = "BFS"
    DFS = "DFS"
    DIJKSTRA = "Dijkstra"
    ASTAR = "A*"


def _reconstruct(adjacency, parents, state):
    path = []
    while state is not None:
        path.append(state[0])
        state = parents[state]
    path.reverse()
    return path, sum(adjacency[a][b] for a, b in zip(path, path[1:]))


def _entry(state):
    return dict(node=state[0], depth=state[1])


def _weighted_entry(entry):
    priority, sequence, (state, cost) = entry
    return dict(node=state[0], depth=state[1], g=cost, priority=priority, sequence=sequence)


def _unweighted(adjacency, start, goal, pending, allowed):
    if start not in adjacency or goal not in adjacency:
        return [], inf
    trace = current_trace.get()
    lifo = isinstance(pending, Stack)
    if trace:
        trace.start("DFS" if lifo else "BFS", "LIFO" if lifo else "FIFO", start, goal,
                    mode="graph search", restriction=allowed is not None)
    parents = HashMap()
    discovered = HashSet([start])
    initial = (start, 0)
    parents[initial] = None
    pending.push(initial)
    if trace:
        trace.operation(pending, start, 0, True, records=_entry)
    metrics = current_metrics.get()
    while pending:
        state = current, steps = pending.pop()
        if trace:
            parent = parents[state]
            trace.operation(pending, current, steps, False, records=_entry)
            trace.expand(current, steps, parent[0] if parent else None)
        if metrics is not None:
            metrics.expanded_nodes += 1
        if current == goal:
            path, cost = _reconstruct(adjacency, parents, state)
            if trace:
                trace.finish("path found", discovered=len(discovered), path=path, cost=cost)
            return path, cost
        neighbors = adjacency[current]
        if lifo:
            neighbors = reversed(tuple(neighbors))
        for target in neighbors:
            reason = ("already discovered" if target in discovered else
                      "movement callback denied edge" if allowed is not None and not allowed(current, target, steps)
                      else None)
            if trace:
                trace.edge(current, target, adjacency[current][target], reason, depth=steps + 1)
            if reason:
                continue
            next_state = (target, steps + 1)
            discovered.add(target)
            parents[next_state] = state
            pending.push(next_state)
            if trace:
                trace.operation(pending, target, steps + 1, True, records=_entry, parent=current)
    if trace:
        trace.finish("frontier exhausted", discovered=len(discovered))
    return [], inf


def bfs(adjacency, start, goal, allowed=None):
    return _unweighted(adjacency, start, goal, Queue(), allowed)


def dfs(adjacency, start, goal, allowed=None):
    if allowed is None:
        return _unweighted(adjacency, start, goal, Stack(), None)

    # A long DFS branch can reach a cell after its useful departure time.
    # Find earliest feasible layers, then run DFS on edges advancing one layer.
    # With monotone deadlines, a feasible path can always use earliest arrivals.
    layers = multi_source_bfs(adjacency, [start], allowed=allowed, stop_at=goal)
    if goal not in layers:
        return [], inf

    def advances_one_layer(source, target, steps):
        return layers.get(target) == steps + 1 and allowed(source, target, steps)

    return _unweighted(adjacency, start, goal, Stack(), advances_one_layer)


def _weighted(adjacency, start, goal, heuristic, allowed, algorithm):
    if start not in adjacency or goal not in adjacency:
        return [], inf
    trace = current_trace.get()
    if trace:
        trace.start(algorithm.value, "min-heap", start, goal, mode="weighted graph search",
                    heuristic=getattr(heuristic, "__qualname__", None) if algorithm == Algorithm.ASTAR else None,
                    restriction=allowed is not None)
    parents = HashMap()
    labels = HashMap()
    pending = PriorityQueue()
    initial = (start, 0)
    parents[initial] = None
    labels[start] = {0: 0.0}
    estimate = heuristic(start, goal)
    pending.push(estimate, (initial, 0.0))
    formula = "f(n) = g(n) + h(n)" if algorithm == Algorithm.ASTAR else None
    if trace:
        trace.operation(pending, start, 0, True, records=_weighted_entry, g=0.0, h=estimate, f=estimate,
                        formula=formula)
    metrics = current_metrics.get()
    while pending:
        state, cost = pending.pop()
        current, steps = state
        if trace:
            trace.operation(pending, current, steps, False, records=_weighted_entry, g=cost)
        current_key = steps if allowed is not None else 0
        if cost != labels[current].get(current_key):
            if trace:
                trace.event("stale_entry", node=current, depth=steps, g=cost,
                            previous=labels[current].get(current_key))
            continue
        if trace:
            parent = parents[state]
            trace.expand(current, steps, parent[0] if parent else None, g=cost)
        if metrics is not None:
            metrics.expanded_nodes += 1
        if current == goal:
            path, total = _reconstruct(adjacency, parents, state)
            if trace:
                trace.finish("path found", discovered=len(labels), path=path, cost=total)
            return path, total
        for target, weight in adjacency[current].items():
            denied = allowed is not None and not allowed(current, target, steps)
            if trace:
                trace.edge(current, target, weight, "movement callback denied edge" if denied else None,
                           depth=steps + 1)
            if denied:
                continue
            arrival = steps + 1 if allowed is not None else 0
            candidate = cost + weight
            previous = labels.setdefault(target, {})
            # Only an equally early or earlier label can dominate a deadline-feasible path.
            rejected = any(time <= arrival and total <= candidate for time, total in previous.items())
            if trace:
                trace.event("relaxation", node=target, source=current, depth=steps + 1,
                            previous=previous.get(arrival, inf), current_distance=cost, weight=weight,
                            candidate=candidate, accepted=not rejected,
                            value=previous.get(arrival) if rejected else candidate,
                            parent=None if rejected else current,
                            formula="d(v) = min(d(v), d(u) + w(u,v))" if allowed is None else
                            "candidate = d(u) + w(u,v); retain feasible nondominated labels",
                            labels=tuple(islice(previous.items(), trace.frontier_limit)) if trace.detailed else (),
                            label_count=len(previous), reason="existing label dominates" if rejected else None)
            if rejected:
                continue
            dominated = [time for time, total in previous.items() if arrival <= time and candidate <= total]
            for time in dominated:
                if trace:
                    trace.event("label_removed", node=target, depth=time, previous=previous[time],
                                candidate=candidate)
                del previous[time]
            previous[arrival] = candidate
            next_state = (target, steps + 1)
            parents[next_state] = state
            estimate = heuristic(target, goal)
            priority = candidate + estimate
            pending.push(priority, (next_state, candidate))
            if trace:
                trace.operation(pending, target, steps + 1, True, records=_weighted_entry, parent=current,
                                g=candidate, h=estimate, f=priority, formula=formula)
    if trace:
        trace.finish("frontier exhausted", discovered=len(labels))
    return [], inf


def dijkstra(adjacency, start, goal, allowed=None):
    return _weighted(adjacency, start, goal, lambda _node, _goal: 0, allowed, Algorithm.DIJKSTRA)


def astar(adjacency, start, goal, heuristic, allowed=None):
    return _weighted(adjacency, start, goal, heuristic, allowed, Algorithm.ASTAR)


def _node_entry(node):
    return dict(node=node)


def multi_source_bfs(adjacency, sources, *, allowed=None, stop_at=None):
    """Return the minimum outgoing-edge distance from any source to each node."""
    distances = HashMap()
    pending = Queue()
    trace = current_trace.get()
    if trace:
        trace.start("BFS", "FIFO", None, stop_at, mode="multi-source BFS",
                    restriction=allowed is not None)
    for source in sources:
        if source in adjacency and source not in distances:
            distances[source] = 0
            pending.push(source)
            if trace:
                trace.operation(pending, source, 0, True, records=_node_entry)
    metrics = current_metrics.get()
    while pending:
        current = pending.pop()
        if trace:
            trace.operation(pending, current, distances[current], False, records=_node_entry)
            trace.expand(current, distances[current])
        if metrics is not None:
            metrics.expanded_nodes += 1
        if stop_at is not None and current == stop_at:
            break
        distance = distances[current] + 1
        for target in adjacency[current]:
            reason = ("already discovered" if target in distances else
                      "movement callback denied edge" if allowed is not None and not allowed(current, target, distance - 1)
                      else None)
            if trace:
                weight = adjacency[current].get(target) if hasattr(adjacency[current], "get") else None
                trace.edge(current, target, weight, reason, depth=distance)
            if reason is None:
                distances[target] = distance
                pending.push(target)
                if trace:
                    trace.operation(pending, target, distance, True, records=_node_entry, parent=current)
    if trace:
        trace.finish("goal expanded" if stop_at in distances else "frontier exhausted",
                     discovered=len(distances))
    return distances
