"""Cooperative motion: reserve a bounded horizon and commit a collision-free tick."""
from time import perf_counter_ns

from aegis_navigation_cooperative import ReservationTable, arbitrate, local_route, wait_cycles, yielding_route


class FleetCoordination:
    HORIZON = 6
    MAX_YIELDS = 3

    def __init__(self, world):
        self.world = world
        self.table = ReservationTable()
        self.waits = {}
        self.attempts = {}
        self.yields = {}
        self.episodes = set()
        self.last_topology = world.building.structure_revision

    def forget(self, owner):
        self.table.release(owner)
        self.table.release(f"escort:{owner}")
        self.waits.pop(owner, None)
        self.yields.pop(owner, None)
        self.attempts.pop(owner, None)

    def priority(self, robot):
        base = 9 if robot.escorting else 6 if robot.task else 3 if robot.returning else 0
        return (-(base + self.waits.get(robot.id, 0)), robot.id)

    def resolve(self, ready):
        w, now = self.world, self.world.steps + 1
        if self.last_topology != w.building.structure_revision:
            self.attempts.clear()
            self.last_topology = w.building.structure_revision
        for robot in ready:
            if robot.id in self.yields:
                path = self.yields[robot.id]
                if len(path) > 1 and path[0] == robot.position and path[1] in w.building.adjacency.get(robot.position, {}):
                    rule = w.movement_rule()
                    if rule is None or rule(path[0], path[1], 0):
                        robot.route = path
                        continue
                self.yields.pop(robot.id, None)
        positions = {r.id: r.position for r in w.fleet if not r.destroyed}
        priority = [r.id for r in sorted(ready, key=self.priority)]
        proposals = {r.id: r.route[1] for r in ready if len(r.route) > 1}
        if w.optimized:
            for owner, cell in tuple(proposals.items()):
                robot = w.robots_by_id[owner]
                if robot.returning and cell in w.charging.queues and not w.charging.allowed(owner, cell):
                    del proposals[owner]
                    robot.decision = "Waiting for the reserved charging station"
        proposed_exits = {owner: cell for owner, cell in proposals.items() if cell in w.rescue.exit_queues}
        w.rescue.queue_entrances(proposals, priority)
        self._avoid_unsafe_exit_waits(proposed_exits, proposals)
        if w.outdoor:
            self._turn_escorts(proposals)
        moves = self._arbitrate(positions, proposals, priority)
        self._clear_idle_blockers(positions, proposals, moves, priority)
        moves = self._arbitrate(positions, proposals, priority)
        blocked = [owner for owner in priority if owner in proposals and owner not in moves]
        w.metrics.conflicts += len(blocked)
        cycles = {frozenset(cycle) for cycle in wait_cycles(positions, proposals, moves)}
        self._reserve(positions, moves, priority, now)
        for owner in blocked:
            robot = w.robots_by_id[owner]
            count = self.waits.get(owner, 0) + 1
            self.waits[owner] = count
            safe = w.movement_rule()
            dangerous_wait = safe is not None and not safe(robot.position, robot.position, 0)
            if (count < 2 and not dangerous_wait) or not robot.destination or owner in self.yields:
                continue
            started = perf_counter_ns()
            path, expanded = local_route(w.building.adjacency, robot.position, robot.destination, owner,
                                         w.steps, self.table, safe, w.building._heuristic,
                                         horizon=self.HORIZON)
            w.metrics.expanded_nodes += expanded
            w.metrics.record("Cooperative A*", perf_counter_ns() - started, expanded)
            if len(path) <= 1 and dangerous_wait:
                neighbors = [cell for cell in w.building.adjacency[robot.position]
                             if safe(robot.position, cell, 0) and self.table.free(owner, robot.position, cell, now)]
                if neighbors:
                    best = max(neighbors, key=lambda cell: (w.disaster.unsafe_at(cell), cell))
                    path = [robot.position, best]
            if len(path) > 1 and path[1] != robot.position:
                trial = {**proposals, owner: path[1]}
                revised = self._arbitrate(positions, trial, priority)
                if owner in revised and moves.keys() <= revised.keys():
                    proposals, moves = trial, revised
                    robot.route = path
                    robot.route_revision = w.building.revision
                    robot.forecast_revision = w.building.structure_revision
                    robot.decision = "Replanned because another robot reserved the passage"
                    w.metrics.replans += 1
                    self._reserve(positions, moves, priority, now)
        stalled = {frozenset((owner,)) for owner in blocked if self.waits[owner] >= 5 and owner not in moves}
        episodes = cycles | {group for group in stalled if not any(group <= cycle for cycle in cycles)}
        for group in sorted(episodes - self.episodes, key=lambda ids: tuple(sorted(ids))):
            w.metrics.deadlocks += 1
            w.rescue.log(f"Traffic stalled for {', '.join(sorted(group))}")
        self.episodes = episodes
        for group in sorted(episodes, key=lambda ids: tuple(sorted(ids))):
            for owner in sorted(group, key=lambda key: self.priority(w.robots_by_id[key]), reverse=True):
                if owner in moves or owner in self.yields or self.attempts.get(owner, 0) >= self.MAX_YIELDS:
                    continue
                robot = w.robots_by_id[owner]
                occupied = set(positions.values()) | set(moves.values()) | {proposals[owner]}
                path = yielding_route(w.building.adjacency, robot.position, occupied, w.movement_rule())
                self.attempts[owner] = self.attempts.get(owner, 0) + 1
                if len(path) > 1:
                    self.yields[owner] = path
                    robot.decision = "Yielding to clear a traffic deadlock"
                    w.rescue.log(f"{owner} yielding to clear a blocked passage")
                    break
        for owner in moves:
            self.waits.pop(owner, None)
            if owner in self.yields:
                self.yields[owner] = self.yields[owner][1:]
        final = [moves.get(owner, source) for owner, source in positions.items()]
        swaps = {(positions[owner], target) for owner, target in moves.items()}
        if len(set(final)) != len(final) or any((b, a) in swaps for a, b in swaps):
            w.metrics.collisions += 1
            raise RuntimeError("Invalid simultaneous fleet move")
        return moves

    def _followers(self):
        if self.world.outdoor:
            for robot in self.world.robots:
                if robot.escorting and robot.operational and robot.task is not None:
                    task = self.world.tasks[robot.task]
                    if task.position != robot.position:
                        yield robot, task

    def _turn_escorts(self, proposals):
        w = self.world
        allowed = w.movement_rule()
        for robot, task in self._followers():
            if proposals.get(robot.id) != task.position:
                continue
            del proposals[robot.id]
            if (robot.position in w.building.adjacency.get(task.position, {})
                    and (allowed is None or allowed(task.position, robot.position, 0))):
                task.move(robot.position)
                robot.decision = "Paused to turn the escort safely"

    def _arbitrate(self, positions, proposals, priority):
        followers = list(self._followers())
        w = self.world
        if not w.outdoor:
            return arbitrate(positions, proposals, priority)
        allowed = w.movement_rule()
        held = {r.position for r in w.robots if r.operational and r.escorting and r.task is not None
                and w.tasks[r.task].position == r.position}
        extended = positions.copy()
        combined = {owner: target for owner, target in proposals.items() if target not in held
                    and (positions[owner] not in held or allowed is None or allowed(positions[owner], positions[owner], 0))}
        order = list(priority)
        for robot, task in followers:
            follower = f"escort:{robot.id}"
            extended[follower] = task.position
            if robot.id not in combined:
                continue
            if (robot.position not in w.building.adjacency.get(task.position, {})
                    or robot.position in held or (allowed and not allowed(task.position, robot.position, 0))):
                del combined[robot.id]
                continue
            combined[follower] = robot.position
            order.insert(order.index(robot.id) + 1, follower)
        while True:
            moves = arbitrate(extended, combined, order)
            separated = [robot.id for robot, _ in followers if (robot.id in moves) != (f"escort:{robot.id}" in moves)]
            if not separated:
                fleet_moves = {owner: target for owner, target in moves.items() if owner in positions}
                validated = arbitrate(positions, fleet_moves, priority)
                if validated == fleet_moves:
                    return validated
                separated = fleet_moves.keys() - validated.keys()
            for owner in separated:
                combined.pop(owner, None)
                combined.pop(f"escort:{owner}", None)

    def _avoid_unsafe_exit_waits(self, proposed_exits, proposals):
        w = self.world
        safe = w.movement_rule()
        if safe is None:
            return
        occupied = {r.position for r in w.fleet if not r.destroyed}
        for owner, exit_cell in proposed_exits.items():
            robot = w.robots_by_id[owner]
            if owner in proposals or safe(robot.position, robot.position, 0):
                continue
            options = [cell for cell in w.building.adjacency[robot.position] if cell != exit_cell
                       and cell not in occupied and cell not in proposals.values() and safe(robot.position, cell, 0)]
            if options:
                target = max(options, key=lambda cell: (w.disaster.unsafe_at(cell), cell))
                proposals[owner] = target
                robot.route = [robot.position, target]
                robot.decision = "Left the exit queue before forecast danger reached the waiting cell"
                w.metrics.replans += 1

    def _clear_idle_blockers(self, positions, proposals, moves, priority):
        w = self.world
        occupied = {position: owner for owner, position in positions.items()}
        safe = w.movement_rule()
        for owner in priority:
            caller = w.robots_by_id[owner]
            if owner in moves or owner not in proposals or not (caller.task or caller.returning):
                continue
            blocker_id = occupied.get(proposals[owner])
            if blocker_id not in priority or blocker_id in proposals:
                continue
            blocker = w.robots_by_id[blocker_id]
            if blocker.task or blocker.returning or blocker.repair_target:
                continue
            blocked = set(positions.values()) | set(proposals.values()) | set(caller.route[1:6])
            options = [cell for cell in w.building.adjacency[blocker.position] if cell not in blocked
                       and (safe is None or safe(blocker.position, cell, 0))]
            if not options:
                continue
            target = min(options, key=lambda cell: (cell in w.building.corridors, w.building.severity_at(cell), cell))
            proposals[blocker_id] = target
            blocker.route = [blocker.position, target]
            blocker.route_revision = w.building.revision
            blocker.forecast_revision = w.building.structure_revision
            blocker.decision = f"Cleared a passage for {owner}"
            w.metrics.replans += 1

    def _reserve(self, positions, moves, priority, now):
        self.table.clear()
        for owner, source in positions.items():
            target = moves.get(owner, source)
            self.table.claim(owner, source, target, now)
            if owner not in priority:
                for offset in range(1, self.HORIZON + 1):
                    self.table.claim(owner, target, target, now + offset)
        for robot, victim in self._followers():
            owner = f"escort:{robot.id}"
            target = robot.position if robot.id in moves else victim.position
            self.table.claim(owner, victim.position, target, now)
        for owner in priority:
            if owner not in moves:
                continue
            route = self.world.robots_by_id[owner].route
            if len(route) < 2 or route[1] != moves[owner]:
                continue
            for offset, (source, target) in enumerate(zip(route[1:], route[2:]), 1):
                if offset > self.HORIZON or not self.table.claim(owner, source, target, now + offset):
                    break
                if self.world.outdoor and self.world.robots_by_id[owner].escorting:
                    previous = route[offset - 1]
                    self.table.claim(f"escort:{owner}", previous, source, now + offset)
