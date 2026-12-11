"""Wait-for dependencies, bounded yielding, and convoy reservations."""
from collections import defaultdict, deque
from time import perf_counter_ns

from aegis_navigation_cooperative import arbitrate, local_route
from aegis_navigation_search import Algorithm
from aegis_simulation_disasters import Scenario
from aegis_simulation_field_power import edge_energy


def arbitrate_trains(positions, proposals, priority, groups, *, preserve_followers=False):
    if preserve_followers and groups:
        # Inside each moving convoy its followers fill the gaps its own robots or
        # passengers are about to vacate. A competing head cannot take those cells.
        followers = {member for leader, group in groups.items() for member in group if member != leader}
        priority = sorted(priority, key=lambda owner: owner not in followers)
    candidates = dict(proposals)
    while True:
        moves = arbitrate(positions, candidates, priority)
        partial = [group for group in groups.values() if moves.keys() & group and not group <= moves.keys()]
        if not partial:
            return moves
        for group in partial:
            for owner in group:
                candidates.pop(owner, None)


class WaitForGraph:
    def __init__(self, positions, proposals, moves, priority, groups, gates=()):
        leader = {member: head for head, people in groups.items() for member in people}
        occupied = {cell: agent for agent, cell in positions.items()}
        contenders = defaultdict(list)
        for agent in priority:
            if agent in proposals:
                contenders[proposals[agent]].append(agent)
        self.edges = defaultdict(set)
        self.resources = defaultdict(set)
        for agent, target in proposals.items():
            if agent in moves:
                continue
            source = positions[agent]
            head = leader.get(agent, agent)
            self.edges[head]
            blockers = []
            resident = occupied.get(target)
            if resident is not None and (resident not in moves or proposals.get(resident) == source):
                blockers.append(resident)
            winner = next((other for other in contenders[target] if other in moves), None)
            if winner is None:
                winner = contenders[target][0] if contenders[target] else None
            if winner is not None and winner != agent:
                blockers.append(winner)
            kind = "stair" if source[0] != target[0] else "portal" if target in gates or source in gates else "cell"
            for blocker in blockers:
                other = leader.get(blocker, blocker)
                if other != head:
                    self.edges[head].add(other)
                    self.resources[head, other].add((kind, source, target))

    def cycles(self):
        """Tarjan SCCs over waiters; stationary blockers are terminal graph vertices."""
        indices, low, stack, on_stack, cycles = {}, {}, [], set(), set()

        def visit(vertex):
            indices[vertex] = low[vertex] = len(indices)
            stack.append(vertex)
            on_stack.add(vertex)
            for target in sorted(self.edges.get(vertex, ())):
                if target not in indices:
                    visit(target)
                    low[vertex] = min(low[vertex], low[target])
                elif target in on_stack:
                    low[vertex] = min(low[vertex], indices[target])
            if low[vertex] == indices[vertex]:
                component = set()
                while stack:
                    node = stack.pop()
                    on_stack.remove(node)
                    component.add(node)
                    if node == vertex:
                        break
                if len(component) > 1:
                    cycles.add(frozenset(component))

        for vertex in sorted(self.edges):
            if vertex not in indices:
                visit(vertex)
        return cycles


class FieldTraffic:
    MAX_ATTEMPTS = 3
    HORIZON = 5

    def __init__(self, world):
        self.world = world
        self.episodes = {}
        self.recent_positions = defaultdict(lambda: deque(maxlen=6))
        self.stalls = set()
        self.oscillating = set()
        self.last_recovery = {}
        self.stall_attempts = {}
        self.last_step = {}

    def recover(self, ready, positions, proposals, moves, priority, groups):
        world = self.world
        if world.r45:
            moves, proposals = self._clear_stationary_blockers(ready, positions, proposals, moves, priority, groups)
        bases = WaitForGraph(positions, proposals, moves, priority, groups, world.blueprint.entrances)
        cycles = bases.cycles()
        waiting = {r.id for r in ready if r.waits >= 4 and r.id not in moves and r.id in proposals}
        for owner in sorted(waiting - self.stalls):
            kind = "blocked by stationary occupant" if any(x not in proposals for x in bases.edges.get(owner, ())) else "sustained congestion"
            world.stats["sustained_waits"] += 1
            world.log(f"{owner} {kind} at {positions[owner]} toward {proposals[owner]}")
        self.stalls = waiting
        for members in list(self.episodes):
            if members in cycles:
                continue
            episode = self.episodes.pop(members)
            if any(member in moves for member in members):
                world.stats["deadlocks_recovered"] += 1
                world.log("Wait cycle cleared after physical movement by " + ", ".join(sorted(members)))
            elif not any(members & cycle for cycle in cycles):
                world.stats["deadlocks_unresolved"] += 1
        for members in sorted(cycles, key=lambda group: sorted(group)):
            if members in self.episodes:
                continue
            resources = sorted({resource for (a, b), refs in bases.resources.items()
                                if a in members and b in members for resource in refs})
            self.episodes[members] = [0, -5]
            world.metrics.deadlocks += 1
            world.log(f"Circular wait involving {', '.join(sorted(members))} at {resources}")

        oscillations = set()
        for robot in ready:
            if robot.id in moves:
                trace = self.recent_positions[robot.id]
                trace.append(moves[robot.id])
                if len(trace) >= 4 and trace[-1] == trace[-3] and trace[-2] == trace[-4] and trace[-1] != trace[-2]:
                    oscillations.add(robot.id)
                    if robot.id not in self.oscillating:
                        world.stats["livelocks"] += 1
                        world.log(f"{robot.id} repeated opposing moves near {trace[-1]}")
        self.oscillating = oscillations

        issues = list(sorted(cycles, key=lambda group: sorted(group)))
        included = set().union(*cycles)
        issues.extend(frozenset([owner]) for owner in sorted((waiting | oscillations) - included))
        for issue in issues:
            if issue in cycles:
                state = self.episodes[issue]
            else:
                owner = next(iter(issue))
                state = self.stall_attempts.setdefault(owner, [0, -5])
            if state[0] >= self.MAX_ATTEMPTS or world.steps - state[1] < 3:
                continue
            state[0] += 1
            state[1] = world.steps
            robots = [world.robots_by_id[owner] for owner in issue if owner in world.robots_by_id]
            for robot in robots:
                for actor in groups.get(robot.id, {robot.id}):
                    # The current physical arbitration remains authoritative; these are stale intents.
                    world.table.release(actor)
            for robot in sorted(robots, key=lambda r: (bool(r.group), r.task is not None, r.waits, r.id)):
                result = self._yield(robot, positions, proposals, moves, priority, groups,
                                     cooperative=state[0] > 1)
                if result is not None:
                    moves, proposals = result
                    self.last_recovery[robot.id] = world.steps
                    if issue in cycles and issue <= moves.keys():
                        # All members have an approved motion this tick.
                        self.episodes.pop(issue, None)
                        world.stats["deadlocks_recovered"] += 1
                        world.log("Wait cycle physically released by " + ", ".join(sorted(issue)))
                    break
        for owner in set(self.stall_attempts) - waiting - oscillations:
            # Require movement away from the previous alternating pair to renew the retry budget.
            trace = self.recent_positions[owner]
            if owner in moves and len(set(list(trace)[-4:])) > 2:
                self.stall_attempts.pop(owner, None)
        return moves

    def _clear_stationary_blockers(self, ready, positions, proposals, moves, priority, groups):
        """Let an idle unit vacate a doorway before spending more retries on the waiter."""
        w = self.world
        owners = {positions[robot.id]: robot for robot in ready
                  if robot.id not in proposals and robot.task is None and not robot.group
                  and robot.id not in w.service.requests and not robot.recalling
                  and robot.next_step_tick <= w.steps}
        for waiter in sorted(ready, key=lambda robot: (-robot.waits, robot.id)):
            if waiter.waits < 3 or waiter.id in moves:
                continue
            blocker = owners.get(proposals.get(waiter.id))
            if blocker is None or blocker.id in proposals:
                continue
            result = self._yield(blocker, positions, proposals, moves, priority, groups, cooperative=False)
            if result is not None:
                moves, proposals = result
                self.last_recovery[blocker.id] = w.steps
                w.stats["stationary_blocker_yields"] += 1
                w.log(f"{blocker.id} yielded a safe cell for {waiter.id}'s blocked assignment")
        return moves, proposals

    def _yield(self, robot, positions, proposals, moves, priority, groups, *, cooperative):
        world = self.world
        source = robot.position
        original = proposals.get(robot.id)
        protected = getattr(world, "r6", False) and not robot.group
        navigable = world.robot_map if protected else world.knowledge
        observed = navigable.adjacency
        deadline = navigable.movement(world.steps)
        actors = groups.get(robot.id, {robot.id})
        followers = {owner: proposals[owner] for owner in actors if owner != robot.id and owner in proposals}
        if robot.group and len(followers) != len(robot.group):
            return None
        previous = self.recent_positions[robot.id]
        occupied = set(positions.values()) | set(moves.values())
        candidates = [(cell, [source, cell]) for cell in sorted(observed.get(source, ()),
                      key=lambda x: (-len(observed.get(x, ())), x))
                      if cell not in occupied and cell != original and cell not in list(previous)[-2:]]
        recovery_request = None
        recovery_prefix = None
        recorder = getattr(world, "route_tracer", None)
        if cooperative and robot.destination is not None and robot.destination in observed:
            started = perf_counter_ns()
            with world.planner.inspect(robot, "deadlock recovery", source, robot.destination, executor="A*") as trace:
                route, expanded = local_route(observed, source, robot.destination, robot.id, world.steps,
                                              world.table, deadline, world.knowledge._heuristic, horizon=5)
                if trace:
                    recovery_request = trace
                    trace.adopted("A*", tuple(route), trace.phases[-1].get("cost"), "bounded recovery candidate")
                world.metrics.expanded_nodes += expanded
                world.metrics.record("Bounded cooperative A*", perf_counter_ns() - started, expanded)
                if world.r45 and world.algorithm != Algorithm.ASTAR:
                    world.planner._fallback(robot, "traffic recovery", world.algorithm, Algorithm.ASTAR,
                                            "bounded reservation search after repeated waits")
                if len(route) > 1 and route[1] != source:
                    recovery_prefix = route[:2]
                    candidates.append((route[1], recovery_prefix))
        for cell, route in candidates:
            if not world.robot_edge_allowed(source, cell):
                continue
            if (world.r49 and robot.group and not world.air.permitted and cell in world.blueprint.roof_cells):
                continue
            if ((getattr(world, "air", None) and world.air.uses_pad and cell == world.air.pad) or
                    (getattr(world, "service", None) and not world.service.permits(robot.id, cell)) or
                    not (world.physics.link(source, cell, protected_robot=True) if protected
                         else world.physics.link(source, cell)) or
                    (deadline is not None and not deadline(source, cell, 0)) or
                    edge_energy(source, cell, world.physics.severity(cell), len(followers)) > robot.power.usable):
                continue
            trial = {**proposals, robot.id: cell, **followers}
            # A recovery vehicle can give up its old move. Other approved moves are preserved.
            granted = arbitrate_trains(positions, trial, priority, groups,
                                       preserve_followers=getattr(world, "r61", False) and world.scenario == Scenario.EARTHQUAKE)
            if actors <= granted.keys() and moves.keys() <= granted.keys():
                from_search = route is recovery_prefix
                if getattr(world, "r5", False) and robot.group and robot.plan is not None:
                    route = self._convoy_rejoin(robot, route)
                robot.route = route
                recorder = getattr(world, "route_tracer", None)
                if getattr(recorder, "automatic", False):
                    if from_search and recovery_request:
                        recorder.track(recovery_request, route, "A*")
                    else:
                        recorder.invalidate(robot.id)
                robot.route_revision = -1
                world.note(robot, f"Yielded toward {cell} after bounded {'cooperative' if cooperative else 'local'} recovery")
                world.stats["traffic_yields"] += 1
                return granted, trial
        return None

    def _convoy_rejoin(self, robot, yield_route):
        """Retain the destination when a local yield can safely rejoin the old convoy."""
        w = self.world
        head = yield_route[-1]
        people = [w.detected[key] for key in robot.group]
        for index, cell in enumerate(robot.route[1:5], 1):
            if cell != head and cell not in w.knowledge.adjacency.get(head, ()):
                continue
            path = [*yield_route, *robot.route[index + (cell == head):]]
            schedule = w.care._simulate(robot, path, people, 0)
            if (schedule is None or schedule[2] != robot.route[-len(people)-1:-1]):
                continue
            if w.rescue_energy(
                    robot, (robot.position,), path, people, schedule[0], robot.plan.refuge) <= robot.power.usable:
                w.stats["convoy_yields_rejoined"] += 1
                return path
        return yield_route

    def reserve(self, ready, positions, moves):
        world = self.world
        table = world.table
        table.clear()
        for owner, target in moves.items():
            table.claim(owner, positions[owner], target, world.steps + 1)
        for robot in sorted(ready, key=lambda r: (-bool(r.group), -r.waits, r.id)):
            if robot.id not in moves:
                continue
            people = [world.detected[key] for key in robot.group]
            actors = [robot.id, *(p.id for p in people)]
            previous = [moves[owner] for owner in actors]
            speed = 2 if any(p.mobility != "mobile" for p in people) else 1
            offsets = range(2, self.HORIZON + 1)
            path = iter(robot.route[2:])
            for offset in offsets:
                if (offset - 1) % speed:
                    targets = previous
                else:
                    next_cell = next(path, None)
                    if next_cell is None:
                        break
                    targets = [next_cell, *previous[:-1]]
                edges = list(zip(actors, previous, targets))
                if not table.claim_group(edges, world.steps + offset):
                    break
                previous = targets

