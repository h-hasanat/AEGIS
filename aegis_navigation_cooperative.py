"""Time-indexed reservations and deterministic, simultaneous move arbitration."""
from collections import deque

from aegis_navigation_instrumentation import current_trace
from aegis_navigation_structures import PriorityQueue


class ReservationTable:
    def __init__(self):
        self.cells = {}
        self.edges = {}
        self.by_owner = {}
        self.revision = 0

    def free(self, owner, source, target, tick):
        return (self.cells.get((tick, target), owner) == owner
                and self.edges.get((tick, target, source), owner) == owner)

    def claim(self, owner, source, target, tick):
        if not self.free(owner, source, target, tick):
            return False
        cell, edge = (tick, target), (tick, source, target)
        if self.cells.get(cell) == owner and self.edges.get(edge) == owner:
            return True
        self.cells[cell] = self.edges[edge] = owner
        self.by_owner.setdefault(owner, []).append((cell, edge))
        self.revision += 1
        return True

    def claim_group(self, moves, tick):
        destinations = {target for _, _, target in moves}
        transitions = {(a, b) for _, a, b in moves if a != b}
        if (len(destinations) != len(moves) or any((b, a) in transitions for a, b in transitions)
                or any(not self.free(owner, a, b, tick) for owner, a, b in moves)):
            return False
        for owner, source, target in moves:
            self.claim(owner, source, target, tick)
        return True

    def release(self, owner):
        reservations = self.by_owner.pop(owner, ())
        if reservations:
            self.revision += 1
        for cell, edge in reservations:
            if self.cells.get(cell) == owner:
                self.cells.pop(cell)
            if self.edges.get(edge) == owner:
                self.edges.pop(edge)

    def clear(self):
        if self.cells or self.edges:
            self.revision += 1
        self.cells.clear()
        self.edges.clear()
        self.by_owner.clear()


def arbitrate(positions, proposals, priority):
    """Approve distinct destinations and vacancy chains. Reject swaps and blocked chains."""
    occupied = {cell: owner for owner, cell in positions.items()}
    winners, taken = {}, set()
    for owner in priority:
        target = proposals.get(owner, positions[owner])
        if target != positions[owner] and target not in taken:
            winners[owner] = target
            taken.add(target)
    swaps = {owner for owner, target in winners.items()
             if (other := occupied.get(target)) in winners and winners[other] == positions[owner]}
    for owner in swaps:
        del winners[owner]
    changed = True
    while changed:
        blocked = [owner for owner, target in winners.items()
                   if target in occupied and occupied[target] not in winners]
        changed = bool(blocked)
        for owner in blocked:
            del winners[owner]
    return winners


def wait_cycles(positions, proposals, moves):
    """Find directed wait-for cycles in one tick's denied proposals."""
    occupied = {cell: owner for owner, cell in positions.items()}
    waits = {owner: occupied[target] for owner, target in proposals.items()
             if owner not in moves and target != positions[owner] and target in occupied}
    cycles, visited = [], set()
    for owner in waits:
        trail = {}
        while owner in waits and owner not in visited:
            if owner in trail:
                cycles.append(tuple(list(trail)[trail[owner]:]))
                break
            trail[owner] = len(trail)
            owner = waits[owner]
        visited.update(trail)
    return cycles


def local_route(adjacency, start, goal, owner, tick, table, safe, heuristic, horizon=8):
    """Search a bounded (cell, tick) graph. Return progress or a safe waiting prefix."""
    pending = PriorityQueue()
    root = (start, 0)
    estimate = heuristic(start, goal)
    pending.push(estimate, (root, 0.0))
    trace = current_trace.get()
    if trace:
        trace.start("A*", "min-heap", start, goal, mode="bounded reservation recovery",
                    departure=tick, horizon=horizon,
                    heuristic="3 * |floor-floor(goal)| + |row-row(goal)| + |col-col(goal)|")
        trace.operation(pending, start, 0, True, records=_cooperative_heap_entry, g=0.0, h=estimate, f=estimate,
                        formula="f(n) = g(n) + h(n)")
    parents, scores = {root: None}, {root: 0.0}
    best = root
    best_rank = (heuristic(start, goal), 0, 0.0)
    expanded = 0
    while pending:
        state, cost = pending.pop()
        cell, elapsed = state
        if trace:
            trace.operation(pending, cell, elapsed, False, records=_cooperative_heap_entry, g=cost)
        if cost != scores[state]:
            if trace:
                trace.event("stale_entry", node=cell, depth=elapsed, g=cost, previous=scores[state])
            continue
        if trace:
            trace.expand(cell, elapsed, parents[state][0] if parents[state] else None, g=cost, arrival_tick=tick+elapsed)
        expanded += 1
        if cell == goal:
            best = state
            break
        if elapsed >= horizon:
            continue
        edges = adjacency.get(cell, {})
        for target in (*edges, cell):
            arrival = tick + elapsed + 1
            free = table.free(owner, cell, target, arrival)
            weight = edges.get(target, 1.15)
            reason = ("collision reservation" if not free else
                      "forecast deadline" if safe is not None and not safe(cell, target, elapsed) else None)
            if trace:
                trace.edge(cell, target, weight, reason, arrival_tick=arrival, reservation_owner=owner,
                           reservation_allowed=free, depth=elapsed+1)
            if reason:
                continue
            next_state = (target, elapsed + 1)
            next_cost = cost + weight
            previous = scores.get(next_state, float("inf"))
            if trace:
                trace.event("relaxation", node=target, source=cell, depth=elapsed+1, previous=previous,
                            current_distance=cost, weight=weight, candidate=next_cost,
                            value=min(previous, next_cost), accepted=next_cost < previous,
                            formula="d(v) = min(d(v), d(u) + w(u,v))")
            if next_cost >= previous:
                continue
            gap = heuristic(target, goal)
            rank = (gap, elapsed + 1, next_cost)
            if rank < best_rank:
                best_rank, best = rank, next_state
            scores[next_state], parents[next_state] = next_cost, state
            priority = next_cost + gap
            pending.push(priority, (next_state, next_cost))
            if trace:
                trace.operation(pending, target, elapsed+1, True, records=_cooperative_heap_entry,
                                g=next_cost, h=gap, f=priority, parent=cell, formula="f(n) = g(n) + h(n)")
    path = []
    result_cost = scores[best]
    while best is not None:
        path.append(best[0])
        best = parents[best]
    path.reverse()
    if trace:
        trace.finish("goal found" if path[-1] == goal else "bounded progress prefix",
                     discovered=len(scores), path=path, cost=result_cost)
    return path, expanded


def _cooperative_heap_entry(entry):
    priority, sequence, (state, g) = entry
    return dict(priority=priority, sequence=sequence, node=state[0], depth=state[1], g=g)


def yielding_route(adjacency, start, forbidden, safe, limit=6):
    """Find a short side pocket outside a contested corridor."""
    queue = deque([(start, 0)])
    parents = {start: None}
    while queue:
        cell, depth = queue.popleft()
        if depth and len(adjacency[cell]) >= 3:
            path = []
            while cell is not None:
                path.append(cell)
                cell = parents[cell]
            return path[::-1]
        if depth == limit:
            continue
        for target in adjacency.get(cell, {}):
            if target not in forbidden and target not in parents and (safe is None or safe(cell, target, depth)):
                parents[target] = cell
                queue.append((target, depth + 1))
    return []
