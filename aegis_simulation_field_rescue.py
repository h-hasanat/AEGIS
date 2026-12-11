"""Persistent rescue assignments, spatial convoys and refuge selection."""
from collections import deque
from dataclasses import dataclass, field, replace
from math import inf
from time import perf_counter_ns

from aegis_navigation_instrumentation import SearchGraph, current_trace
from aegis_navigation_search import Algorithm
from aegis_navigation_structures import PriorityQueue
from aegis_simulation_disasters import Scenario
from aegis_simulation_evacuation_policy import Destination
from aegis_simulation_field_power import ASSIST_ENERGY
from aegis_simulation_rescue import Bid, VictimState, VictimTask
from aegis_simulation_rescue_explanations import record
from aegis_simulation_scheduling import match, priority


def world_path_valid(world, path):
    planner = world.robot_planner
    return planner.valid(path, planner.obstacles(path[0]))


@dataclass
class FieldVictim(VictimTask):
    position: tuple[int, int, int] | None
    mobility: str = "mobile"
    protected_at: int | None = None
    roof_arrived_at: int | None = None
    boarded_at: int | None = None
    air_delivered_at: int | None = None
    staged_at: int | None = None
    first_safe_floor_at: int | None = None
    detecting_robot: str | None = None
    first_review: int | None = None
    last_review: int | None = None
    last_rescue_progress: int | None = None
    waiting_reason: str = ""
    candidate_reviews: dict = field(default_factory=dict)
    rescue_events: list = field(default_factory=list)
    keep_history: bool = True
    latest_execution_issue: dict | None = None
    last_event_was_assignment: bool = False

    def record(self, tick, event):
        if self.keep_history:
            super().record(tick, event)

    @property
    def responsibility_open(self):
        return self.detected_at is not None and self.evacuated_at is None and self.air_delivered_at is None


@dataclass(frozen=True)
class FieldPlan:
    approach: tuple
    escort: tuple
    exit: tuple
    refuge: bool
    eta: int
    slack: float
    energy: float
    weight: float
    portal: tuple | None = None
    air_eta: int | None = None
    intermediate: bool = False
    escort_algorithm: Algorithm = Algorithm.BFS

    @property
    def destination(self):
        if self.intermediate:
            return Destination.UPPER
        return Destination.ROOF if self.refuge else Destination.GROUND

    def explanation(self):
        safety = "Observed forecast clear" if self.slack == inf else f"{self.slack:.0f} ticks safety slack"
        destination = 'Roof refuge' if self.refuge else f'Ground exit {self.portal}' if self.portal else 'Ground assembly'
        if self.intermediate:
            destination = f"Temporary floor {self.exit[0]+1} refuge"
        if self.air_eta is not None:
            destination = f"Roof pickup / air delivery estimate {self.air_eta} ticks"
        return f"ETA {self.eta} ticks / {safety} / {self.energy:.1f} energy / {destination}"


@dataclass
class EscortPickup:
    key: tuple
    path: tuple
    expires: int


class FieldRescue:
    def __init__(self, world):
        self.world = world
        self.last_review = {}
        self.route_cache = {}
        self.cache_tick = -1
        self.ground_walkers = {}
        self.pickups = {}
        self.pickup_reviews = {}

    def available(self, robot):
        return (robot.operational and not robot.recalling and not robot.withdrawn and robot.task is None)

    def reserved_roof(self, robot):
        return len(self.world.protected) + sum(
            max(1, len(other.group)) for other in self.world.robots if other is not robot
            and other.task is not None and other.plan is not None and other.plan.refuge)

    def destinations(self, refuge, count):
        b = self.world.blueprint
        if refuge:
            r, c = b.height // 2, b.width // 2
            return [(b.roof_zone, (b.floors, row, c + offset)) for row in (r, r - 1, r + 1)
                    for offset in (2, -2, 0)]
        if self.world.r65:
            return [(b.indoor, cell) for cell in self.world.ground_handoffs]
        groups = []
        for opening, zone in b.assembly.items():
            for side in (0, -1, 1):
                for depth in dict.fromkeys((min(7, 3 + count), 7)):
                    goal = b.apron(opening, depth, side)
                    if (zone, goal) not in groups:
                        groups.append((zone, goal))
        return groups

    def ground_path(self, source, portal, blocked, departure, pace, *, physical=False):
        """Find a safe walking route beyond an indoor robot handoff."""
        w = self.world
        base = w.blueprint
        zone = base.assembly[portal]
        outside = {base.apron(portal, depth, side) for depth in range(1, 8) for side in range(-2, 3)}
        pending = deque([(source, 0)])
        parents = {source: None}
        while pending:
            cell, depth = pending.popleft()
            if cell in zone:
                path = []
                while cell is not None:
                    path.append(cell)
                    cell = parents[cell]
                return tuple(reversed(path))
            tick = departure + depth * pace
            for peer in w.knowledge.adjacency.get(cell, ()):
                if peer in parents or peer in blocked or (peer in base.exterior and peer not in outside):
                    continue
                if cell in base.indoor and peer in base.exterior and cell != portal:
                    continue
                if w.safe_until(cell) <= tick or w.safe_until(peer) <= tick + pace:
                    continue
                if physical and not w.physics.link(cell, peer):
                    continue
                parents[peer] = cell
                pending.append((peer, depth + 1))
        return ()

    def ground_moves(self, positions):
        w = self.world
        walkers = {w.detected[key].id for key in self.ground_walkers}
        blocked = {cell for actor, cell in positions.items() if actor not in walkers}
        for key, (portal, due) in tuple(self.ground_walkers.items()):
            if due > w.steps:
                continue
            task = w.detected[key]
            path = self.ground_path(task.position, portal, blocked, w.steps,
                                    1 if task.mobility == "mobile" else 2, physical=True)
            if len(path) > 1:
                yield task.id, path[1]
            elif not path and task.position in w.blueprint.indoor and w.steps >= due + 8:
                self.ground_walkers.pop(key)
                task.state = VictimState.DETECTED
                w.set_waiting(task, "The ground exit became inaccessible during the walk to assembly")

    def ground_moved(self, task):
        w = self.world
        key = next(key for key in self.ground_walkers if w.detected[key] is task)
        portal, _ = self.ground_walkers[key]
        if task.position in w.blueprint.assembly[portal]:
            self.ground_walkers.pop(key)
            task.state, task.evacuated_at = VictimState.EVACUATED_OUTSIDE, w.steps + 1
            w.evacuated.add(key)
        else:
            self.ground_walkers[key] = portal, w.steps + (1 if task.mobility == "mobile" else 2)

    def _simulate(self, robot, route, people, delay, *, prefixes=None):
        w = self.world
        if w.r4:
            return self._simulate_convoy(robot, route, people, delay, prefixes=prefixes)
        positions = [task.position for task in people]
        speed = max(1 if task.mobility == "mobile" else 2 for task in people)
        allowed = w.knowledge.movement(w.steps)
        t, slack = delay, inf
        fleet_waits = 0
        if allowed and any(not allowed(cell, cell, t) for cell in positions):
            return None
        for source, target in zip(route, route[1:]):
            following = [source, *positions[:-1]]
            footprint = [(robot.id, source, target), *((task.id, a, b)
                         for task, a, b in zip(people, positions, following))]
            if target in positions or any(b not in w.knowledge.adjacency.get(a, {}) for _, a, b in footprint[1:]):
                return None
            while any(not w.table.free(owner, a, b, w.steps + t + 1) for owner, a, b in footprint):
                if (fleet_waits >= 5 if w.f4 else t - delay > 4) or (allowed and any(not allowed(a, a, t) for _, a, _ in footprint)):
                    return None
                t += 1
                fleet_waits += 1
            for _, a, b in footprint:
                if allowed and not allowed(a, b, t + speed - 1):
                    return None
                slack = min(slack, w.safe_until(a) - w.steps - t - speed,
                            w.safe_until(b) - w.steps - t - speed - 1)
            positions = following
            t += speed
        return t, slack, positions

    def _simulate_convoy(self, robot, route, people, delay, *, prefixes=None):
        w = self.world
        positions = [task.position for task in people]
        pace = 2 if any(task.mobility != "mobile" for task in people) else 1
        tick = w.steps + delay
        slack = inf
        waited = 0
        trace = current_trace.get()
        graph = w.knowledge.adjacency
        deadline = w.knowledge.deadlines.get
        upward_only = Destination.UPPER in w.destinations
        owners = (robot.id, *(task.id for task in people))
        free = w.table.free
        for source, target in zip(route, route[1:]):
            if prefixes is not None:
                checkpoint = prefixes.get(target)
                if checkpoint is not None:
                    tick, slack, positions, waited, prefixes = checkpoint
                    continue
            if w.r47 and target not in graph.get(source, ()):
                if trace:
                    trace.reject_route("convoy head has no human-safe directed link", route,
                                       source=source, node=target, arrival_tick=tick+pace)
                return None
            following = [source, *positions[:-1]]
            footprint = list(zip(owners, (source, *positions), (target, *following)))
            if target in positions or any(b not in graph.get(a, ()) for _, a, b in footprint):
                if trace:
                    trace.reject_route("convoy footprint overlaps victims or a human link is absent", route,
                                       node=target, arrival_tick=tick+pace, footprint=footprint)
                return None
            if upward_only and any(b[0] < a[0] for _, a, b in footprint):
                if trace:
                    trace.reject_route("convoy footprint would descend on an upward-only route", route,
                                       node=target, arrival_tick=tick+pace)
                return None
            while any(not free(owner, a, b, tick+1) for owner, a, b in footprint):
                if trace:
                    trace.event("reservation_wait", node=target, arrival_tick=tick+1, reservation_allowed=False,
                                waits=waited, footprint=footprint)
                if waited >= 5 or any(deadline(a, inf) <= tick+1 for _, a, _ in footprint):
                    if trace:
                        trace.reject_route("convoy reservation wait exceeds tolerance or departure deadline",
                                           route, node=target, arrival_tick=tick+1, waits=waited)
                    return None
                waited += 1
                tick += 1
            for owner, origin, destination in footprint:
                source_deadline = deadline(origin, inf)
                target_deadline = deadline(destination, inf)
                slack = min(slack, source_deadline-tick, target_deadline-tick-pace)
                if trace:
                    trace.event("convoy_deadline", source=origin, node=destination, departure=tick,
                                arrival_tick=tick+pace, speed=pace, source_deadline=source_deadline,
                                target_deadline=target_deadline, safety_slack=slack, reservation_owner=owner,
                                reservation_allowed=True, human_traversable=True,
                                formula="min(previous slack, source deadline - departure, target deadline - arrival)")
            if slack <= 0:
                if trace:
                    trace.reject_route("convoy violates a human safety deadline", route, node=target,
                                       arrival_tick=tick+pace, safety_slack=slack)
                return None
            positions = following
            tick += pace
            if prefixes is not None:
                children = {}
                prefixes[target] = tick, slack, positions, waited, children
                prefixes = children
        return tick-w.steps, slack, positions

    def evaluate(self, robot, keys, *, active=False):
        w = self.world
        people = [w.detected[key] for key in keys]
        if any(p.position not in w.knowledge.adjacency for p in people):
            return None, "known hazards or obstacles block a victim tile"
        if len(people) > 1 and any(p.mobility != "mobile" for p in people):
            return None, "group requires compatible mobile victims"
        if self.cache_tick != w.steps:
            self.route_cache.clear()
            self.cache_tick = w.steps
        cache_key = (robot.id, robot.position, tuple(keys), tuple(p.position for p in people), active,
                     w.knowledge.graph.revision, self.reserved_roof(robot))
        if cache_key in self.route_cache:
            return self.route_cache[cache_key]
        result = self._evaluate(robot, people, active)
        self.route_cache[cache_key] = result
        return result

    def _evaluate(self, robot, people, active):
        w = self.world
        standing = {p.position for p in w.detected.values()}
        first = people[0].position
        contacts = [robot.position] if active else sorted(
            (p for p in w.knowledge.adjacency[first]
             if p[0] == first[0] and p not in standing),
            key=lambda loc: (w.knowledge._heuristic(robot.position, loc),
                             w.knowledge._heuristic(first, loc), loc))[:2]
        approaches = []
        for contact in contacts:
            path, cost = w.route(robot, robot.position, contact, blocked=standing, algorithm=Algorithm.ASTAR)
            if path:
                approaches.append((path, cost))
        if not approaches:
            return None, "no accessible approach"
        any_route = False
        ground_possible = (active and robot.position in w.blueprint.exterior) or any(gate in w.knowledge.adjacency and
                              w.knowledge.graph.weakly_connected(route[-1], gate) and
                              w.safe_until(gate) > w.steps + len(route) + self.earliest(route[-1], gate)
                              for gate in w.blueprint.exits for route, _ in approaches)
        for refuge in (False, True) if ground_possible else (True,):
            if refuge and (not w.blueprint.hatches or
                           self.reserved_roof(robot) + len(people) > w.config.rooftop_capacity):
                continue
            options = []
            occupied = {p.position for p in people}
            destinations = self.destinations(refuge, len(people))
            for approach, cost in approaches:
                delay = 0 if active else len(approach)
                start = approach[-1]
                successes = {}
                # Candidates from the same contact share the convoy's starting
                # state and reservations. Keep traced reviews fully expanded.
                prefixes = {} if w.r4 and current_trace.get() is None else None
                # Try every ground portal. Within each zone prefer feasible low-cost final positions.
                for zone, goal in destinations:
                    if w.safe_until(goal) <= w.steps + delay + self.earliest(start, goal):
                        continue
                    if goal in standing or successes.get(zone, 0) >= 1:
                        continue
                    if not w.knowledge.graph.weakly_connected(start, goal):
                        continue
                    for algorithm, timed_traffic in ((Algorithm.ASTAR, False), (Algorithm.BFS, False),
                                                     (Algorithm.ASTAR, True)):
                        path, weight = w.route(robot, start, goal, delay=delay, blocked=standing | occupied,
                                               algorithm=algorithm, traffic=timed_traffic)
                        if not path:
                            continue
                        schedule = self._simulate(robot, path, people, delay, prefixes=prefixes)
                        if schedule is None or any(cell not in zone for cell in schedule[2]):
                            continue
                        any_route = True
                        eta, slack, _ = schedule
                        energy = w.rescue_energy(robot, approach, path, people, eta, refuge)
                        if energy <= w.usable_energy(robot):
                            portal = next((a for a, b in zip(path, path[1:]) if a in w.blueprint.exits
                                           and b in w.blueprint.exterior), robot.last_portal)
                            options.append(FieldPlan(tuple(approach), tuple(path), goal, refuge, eta, slack,
                                                     energy, cost + weight, portal))
                            successes[zone] = successes.get(zone, 0) + 1
                            break
                    if (refuge and successes.get(zone, 0) >= 1):
                        break
            if options:
                return min(options, key=lambda plan: (plan.eta + 0.16 * plan.weight
                                                      + 6 / max(1, plan.slack), plan.exit)), ""
        return None, ("insufficient energy for rescue and withdrawal" if any_route
                      else "no ground or rooftop itinerary within known safety and traffic limits")

    @staticmethod
    def earliest(a, b):
        return sum(abs(x - y) for x, y in zip(a, b))

    def _keys(self):
        w = self.world
        waiting = PriorityQueue()
        for key, task in sorted(w.detected.items()):
            if task.owner or key in w.managed_people:
                continue
            if task.position not in w.knowledge.adjacency:
                task.state = VictimState.UNREACHABLE
                continue
            if task.state == VictimState.UNREACHABLE:
                task.state = VictimState.DETECTED
            waiting.push((self.last_review.get(key, -1) // 8, -priority(w, task), task.id), key)
        keys = []
        while waiting and len(keys) < 12:
            key = waiting.pop()
            self.last_review[key] = w.steps
            keys.append(key)
        return keys

    def bidders(self, group, task):
        return group

    def bid_plan(self, robot, key):
        return self.evaluate(robot, [key])[0]

    def assign(self):
        w = self.world
        ready = [r for r in self.world.robots if self.available(r)]
        keys = self._keys()
        if not keys:
            return
        for group in ([r for r in ready if not r.reserve], [r for r in ready if r.reserve]):
            options = []
            for key in keys:
                task = w.detected[key]
                for robot in self.bidders(group, task):
                    plan = self.bid_plan(robot, key)
                    if plan:
                        score = plan.eta + 0.15 * plan.weight + 5 * (task.position[0] not in robot.floors)
                        options.append((key, Bid(robot, score, plan), priority(w, task, plan) - 0.6 * score))
            for key, bid, _ in match(options):
                if self.take(bid.robot, key, bid.plan):
                    keys.remove(key)
        w.backup_recovery(keys)

    def take(self, robot, key, plan):
        w = self.world
        if w.detected[key].owner or (plan.refuge and self.reserved_roof(robot) >= w.config.rooftop_capacity):
            return False
        task = w.detected[key]
        robot.task, robot.plan = key, plan
        robot.route = list(self._approach_path(robot, task, plan) if w.r45 else plan.approach)
        robot.route_revision = w.knowledge.graph.revision
        task.state, task.owner = VictimState.ASSIGNED, robot.id
        if w.r47:
            task.last_rescue_progress = w.steps
        task.first_assignment = task.first_assignment if task.first_assignment is not None else w.steps
        if task.last_assigned_robot and task.last_assigned_robot != robot.id:
            w.metrics.ownership_changes += 1
        task.last_assigned_robot = robot.id
        w.metrics.assignments += 1
        w.release_search(robot, f"Assigned rescue of {task.id}")
        desc = f"Assigned {task.id}, urgency {task.priority}, {plan.explanation()}"
        if plan.refuge and (not w.r43 or Destination.GROUND in w.destinations):
            desc += " after ground routes failed the feasibility checks"
        w.note(robot, desc)
        task.record(w.steps, desc)
        if getattr(w, "r62", False):
            record(task, w.steps, "assigned", desc, robot=robot.id, energy_required=plan.energy,
                   energy_available=w.usable_energy(robot), destination=plan.destination.value)
        return True

    def prepare(self, robot):
        w = self.world
        if robot.group:
            changed = robot.route_revision != w.knowledge.graph.revision
            if w.r4:
                delay = max(0, robot.next_step_tick-w.steps)
                schedule = self._simulate(robot, robot.route, [w.detected[key] for key in robot.group], delay) if len(robot.route) > 1 else None
                still_safe = schedule is not None
                if robot.plan and robot.plan.refuge and (not w.air.enabled or not w.air.pad_available):
                    still_safe = False
                if still_safe:
                    still_safe = w.service.current_escort_energy(robot, eta=schedule[0]) <= robot.power.usable
            else:
                still_safe = (not changed or bool(robot.route and self._simulate(
                    robot, robot.route, [w.detected[key] for key in robot.group], 0)))
                if w.r2 and robot.route:
                    energy = w.service.current_escort_energy(robot)
                    still_safe = still_safe and energy <= robot.power.usable
            if not still_safe or robot.waits >= 6 or not robot.route:
                if w.r65:
                    self._cancel_pickup(robot, "The original escort needs a safe route first")
                plan, reason = self.evaluate(robot, robot.group, active=True)
                if w.f4 and not plan and reason in self.transient:
                    if not still_safe:
                        robot.route = []
                    return True
                while not plan and len(robot.group) > 1:
                    key = robot.group.pop()
                    self.release_one(key, robot, f"split group after replanning: {reason}")
                    plan, reason = self.evaluate(robot, robot.group, active=True)
                    if w.f4 and not plan and reason in self.transient:
                        robot.route = []
                        return True
                if not plan:
                    if w.r2:
                        reason = f"Escort cannot complete safely; preserving handover positions. {reason}"
                    self.release(robot, reason)
                    return False
                self.set_escort(robot, plan)
                if w.r65:
                    self._extend_escort(robot, plan.eta)
            elif w.r65:
                self._extend_escort(robot, schedule[0])
            robot.route_revision = w.knowledge.graph.revision
            return True
        task = w.detected[robot.task]
        if task.position in w.knowledge.adjacency.get(robot.position, {}) and robot.position[0] == task.position[0]:
            solo, reason = self.evaluate(robot, [robot.task], active=True)
            if not solo:
                if w.f4 and reason in self.transient:
                    robot.route = []
                    return True
                self.release(robot, reason)
                return False
            if not w.spend(robot, ASSIST_ENERGY * (2 if task.mobility == "immobile" else 1)):
                return False
            robot.group = [robot.task]
            task.assisted, task.state = True, VictimState.ASSISTED
            if w.r47:
                task.last_rescue_progress = w.steps
            robot.next_step_tick = w.steps + 1
            w.rescued.add(robot.task)
            task.record(w.steps, f"Assisted by {robot.id}")
            self.set_escort(robot, solo)
            self.gather(robot, solo)
            return True
        air_cut = (w.r3 and robot.plan is not None and robot.plan.refuge
                   and (not w.air.enabled or not w.air.pad_available))
        stale = robot.route_revision != w.knowledge.graph.revision or air_cut
        if w.r4 and robot.route:
            stale |= not world_path_valid(w, robot.route)
            stale |= w.safe_until(task.position) <= w.steps+len(robot.route)
        if (w.f4 and not w.r4 and stale and not air_cut and robot.route and world_path_valid(w, robot.route)
                and robot.route[-1] in w.knowledge.adjacency.get(task.position, ())):
            stale = False
            robot.route_revision = w.knowledge.graph.revision
        if (w.r49 and w.scenario == Scenario.EARTHQUAKE and stale and robot.plan
                and robot.waits < 6 and len(robot.route) > 1 and world_path_valid(w, robot.route)
                and robot.route[-1] in w.knowledge.adjacency.get(task.position, ())
                and w.safe_until(task.position) > w.steps + len(robot.route)
                and (schedule := self._simulate(robot, robot.plan.escort, [task], len(robot.route))) is not None
                and w.rescue_energy(robot, robot.route, robot.plan.escort, [task], schedule[0], False)
                + (ASSIST_ENERGY if task.mobility != "mobile" else 0) <= w.usable_energy(robot)):
            # An unrelated map update is not a reason to reset a complete safe itinerary.
            robot.route_revision = w.knowledge.graph.revision
            w.stats["earthquake_approaches_retained"] += 1
            stale = False
        incomplete = not robot.route or w.r47 and len(robot.route) < 2
        if incomplete or stale or robot.waits >= 6:
            plan, reason = self.evaluate(robot, [robot.task])
            if not plan:
                if w.f4 and reason in self.transient:
                    if stale:
                        robot.route = []
                    return True
                self.release(robot, reason)
                return False
            robot.plan = plan
            robot.route = list(self._approach_path(robot, task, plan) if w.r45 else plan.approach)
            if w.r4:
                task.record(w.steps, f"Replanned by {robot.id}. {plan.explanation()}")
            robot.route_revision = w.knowledge.graph.revision
        return True

    def _approach_path(self, robot, task, plan):
        world = self.world
        reference = (self._simulate(robot, plan.escort, [task], len(plan.approach))
                     if world.r48 and self._time_sensitive_route() else None)
        # Compare with the schedule available at this decision. If that path
        # stopped being usable, its old ETA cannot veto a feasible replacement.
        duration = reference[0] if reference is not None else inf if world.r48 else plan.eta

        def acceptable(path):
            schedule = self._simulate(robot, plan.escort, [task], len(path))
            if schedule is None:
                return False
            eta, _, final = schedule
            if self._time_sensitive_route() and eta > duration + 2:
                world.stats["approach_schedule_fallbacks"] += 1
                return False
            required = world.rescue_energy(robot, path, plan.escort, [task], eta, plan.refuge)
            if task.mobility == "immobile":
                required += ASSIST_ENERGY
            trace = current_trace.get()
            if trace:
                trace.note("route_energy", path=path, required_energy=required,
                           usable_energy=world.usable_energy(robot), duration=eta,
                           additional_immobile_assistance=ASSIST_ENERGY if task.mobility == "immobile" else 0)
            return required <= world.usable_energy(robot) and (
                not plan.refuge or world.air.quote(eta, 1, plan.exit, final,
                                                   pace=1 if task.mobility == "mobile" else 2) is not None)

        return world.robot_planner.choose(robot, plan.approach, purpose="victim approach", assess=acceptable)

    def _time_sensitive_route(self):
        w = self.world
        return w.r47 and (w.scenario in (Scenario.FLOOD, Scenario.EARTHQUAKE) or
                          w.scenario == Scenario.FIRE and w.algorithm == Algorithm.DFS)

    def _selected_escort(self, robot, plan):
        world = self.world
        people = [world.detected[key] for key in robot.group]
        delay = max(0, robot.next_step_tick-world.steps)
        if plan.intermediate:
            zone = {cell for cell in world.blueprint.indoor if cell[0] == plan.exit[0]}
        elif plan.refuge:
            zone = world.blueprint.roof_zone
        elif world.r65:
            zone = world.blueprint.indoor
        else:
            zone = next((area for area in world.blueprint.assembly.values() if plan.exit in area), frozenset())
        approved = {}
        # A feasible, scheduled escort is a commitment to its arrival window. A
        # search-selected detour can miss that window even when every edge is open.
        reference = (self._simulate(robot, plan.escort, people, delay)
                     if self._time_sensitive_route() else None)

        def acceptable(path):
            schedule = self._simulate(robot, path, people, delay)
            if schedule is None:
                return False
            eta, slack, final = schedule
            if reference is not None and eta > reference[0] + 2:
                world.stats["escort_schedule_fallbacks"] += 1
                return False
            if any(cell not in zone for cell in final):
                return False
            if world.r65 and plan.portal is not None and not plan.refuge and not plan.intermediate:
                if not all(self.ground_path(cell, plan.portal, {path[-1]}, world.steps + eta,
                                            1 if task.mobility == "mobile" else 2)
                           for cell, task in zip(final, people)):
                    return False
            if plan.intermediate and any(world.safe_until(cell) <= world.steps+eta+4 for cell in final):
                return False
            required = world.rescue_energy(robot, (robot.position,), path, people, eta, plan.refuge)
            trace = current_trace.get()
            if trace:
                trace.note("route_energy", path=path, required_energy=required, usable_energy=world.usable_energy(robot),
                           duration=eta, safety_slack=slack)
            if required > world.usable_energy(robot):
                if trace:
                    trace.reject_route("insufficient usable energy for escort itinerary", path,
                                       required_energy=required, usable_energy=world.usable_energy(robot))
                return False
            pace = 2 if any(person.mobility != "mobile" for person in people) else 1
            air_eta = world.air.quote(eta, len(people), plan.exit, final, pace=pace) if plan.refuge else None
            reference_air = plan.air_eta
            if world.r48 and reference is not None and plan.refuge:
                reference_air = world.air.quote(reference[0], len(people), plan.exit, reference[2], pace=pace)
            if plan.refuge and (air_eta is None or reference is not None
                                and reference_air is not None and air_eta > reference_air + 2):
                return False
            approved.update(eta=eta, slack=slack, energy=required, air_eta=air_eta,
                            weight=world.planner.path_cost(world.knowledge.adjacency, path))
            return True

        blocked = set()
        if world.flood_emergency:
            blocked.add(world.air.pad)
        if Destination.ROOF not in world.destinations:
            blocked.update(world.blueprint.roof_cells)
        path = world.planner.choose(robot, plan.escort, purpose="victim escort", delay=delay, blocked=blocked,
                                    upward=Destination.UPPER in world.destinations, assess=acceptable,
                                    reference_algorithm=plan.escort_algorithm)
        return replace(plan, escort=path, **approved)

    def set_escort(self, robot, plan):
        if self.world.r45:
            plan = self._selected_escort(robot, plan)
        robot.plan, robot.route, robot.escorting = plan, list(plan.escort), True
        robot.route_revision = self.world.knowledge.graph.revision
        robot.state = "ESCORTING"

    def gather(self, robot, solo):
        w = self.world
        if w.r65:
            self._extend_escort(robot, solo.eta)
            return
        lead = w.detected[robot.task]
        if lead.mobility != "mobile":
            return
        original = tuple(robot.group)
        for _ in range(w.config.group_capacity - 1):
            tail = w.detected[robot.group[-1]]
            neighbors = w.knowledge.adjacency.get(tail.position, {})
            candidates = [(key, task) for key, task in w.detected.items() if not task.owner
                          and key not in w.managed_people and task.mobility == "mobile"
                          and task.position in neighbors and task.position[0] == tail.position[0]]
            for key, task in sorted(candidates, key=lambda pair: (-priority(w, pair[1]), pair[1].id)):
                plan, _ = self.evaluate(robot, [*robot.group, key], active=True)
                budget = 2 if lead.priority == 3 else 5
                if (plan and plan.destination == solo.destination and plan.eta <= solo.eta + budget
                        and w.usable_energy(robot) >= ASSIST_ENERGY):
                    w.spend(robot, ASSIST_ENERGY)
                    robot.group.append(key)
                    task.owner, task.assisted, task.state = robot.id, True, VictimState.ESCORTING
                    task.first_assignment = task.first_assignment if task.first_assignment is not None else w.steps
                    if task.last_assigned_robot and task.last_assigned_robot != robot.id:
                        w.metrics.ownership_changes += 1
                    task.last_assigned_robot = robot.id
                    w.metrics.assignments += 1
                    w.rescued.add(key)
                    task.record(w.steps, f"Joined compatible escort with {robot.id}")
                    self.set_escort(robot, plan)
                    break
            else:
                break
        if tuple(robot.group) != original:
            w.stats["groups_formed"] += 1
            w.note(robot, "Formed mobile group " + ", ".join(w.detected[k].id for k in robot.group))

    def _pickup_path(self, robot, task, tail, limit):
        """Find a short, observed human walk to the end of the convoy."""
        w = self.world
        known = w.knowledge
        graph = known.adjacency
        occupied = w.known_people() | {unit.position for unit in w.fleet if not unit.destroyed}
        occupied.discard(task.position)
        if w.air.uses_pad:
            occupied.add(w.air.pad)
        goals = {cell for cell in graph.get(tail, ()) if cell[0] == tail[0] and cell not in occupied
                 and tail in graph[cell]}
        if not goals:
            return ()
        planner = w.planner
        started = perf_counter_ns()
        parents = {task.position: None}
        queue = deque([(task.position, 0)])
        path = ()
        expanded = 0
        while queue and expanded < planner.remaining:
            cell, depth = queue.popleft()
            expanded += 1
            if cell in goals:
                reverse = []
                while cell is not None:
                    reverse.append(cell)
                    cell = parents[cell]
                path = tuple(reversed(reverse))
                break
            if depth == limit or known.safe_until(cell) <= w.steps + depth + 1:
                continue
            for peer in graph.get(cell, ()):
                if (peer not in parents and peer not in occupied and peer[0] == tail[0]
                        and peer in known.cells and peer in w.blueprint.indoor
                        and known.safe_until(peer) > w.steps + depth + 1):
                    parents[peer] = cell
                    queue.append((peer, depth + 1))
        planner._record("Escort pickup BFS", expanded, started)
        if w.search_graphs is not None:
            w.search_graphs.save(robot, Algorithm.BFS, SearchGraph(
                w.steps, "Escort pickup BFS", parents, path=path, cost=len(path) - 1 if path else None))
        return path

    def _cancel_pickup(self, robot, reason):
        pickup = self.pickups.pop(robot.id, None)
        if pickup is not None:
            self.release_one(pickup.key, robot, reason)

    def _pickup_wait_safe(self, robot, ticks):
        w = self.world
        people = [w.detected[key] for key in robot.group]
        delay = max(ticks, robot.next_step_tick - w.steps)
        schedule = self._simulate(robot, robot.route, people, delay)
        return (schedule is not None
                and w.service.current_escort_energy(robot, eta=schedule[0]) + ASSIST_ENERGY
                <= w.usable_energy(robot))

    def _extend_escort(self, robot, eta):
        w = self.world
        if len(robot.group) >= w.config.group_capacity:
            return
        lead = w.detected[robot.task]
        if lead.mobility != "mobile":
            return
        allowance = 2 if lead.priority == 3 else 5
        pickup = self.pickups.get(robot.id)
        if pickup is not None:
            left = len(pickup.path) - 1
            if (left and w.steps + left <= pickup.expires
                    and self._pickup_wait_safe(robot, left)):
                return
            self.pickups.pop(robot.id)
            if left or not self._join_escort(robot, pickup.key, eta, allowance):
                self.release_one(pickup.key, robot, "Unable to join the convoy safely")

        while len(robot.group) < w.config.group_capacity and w.planner.remaining > 0:
            tail = w.detected[robot.group[-1]].position
            room = w.coordinator.room_at.get(tail)
            managed = w.managed_people
            neighbors = w.knowledge.adjacency.get(tail, ())
            candidates = []
            for key, task in w.detected.items():
                if key in managed or key in robot.group or task.mobility != "mobile" or not task.responsibility_open:
                    continue
                place = task.position
                if place is None or place[0] != tail[0]:
                    continue
                near = self.earliest(place, tail)
                if near > 4 or (near > 2 and (room is None or w.coordinator.room_at.get(place) is not room)):
                    continue
                reviewed_tail, review_after = self.pickup_reviews.get((robot.id, key), (None, -1))
                if reviewed_tail == tail and review_after > w.steps:
                    continue
                other = w.robots_by_id.get(task.owner)
                if task.owner and (other is None or other.group or other.task != key):
                    continue
                walking = place not in neighbors or tail not in w.knowledge.adjacency.get(place, ())
                candidates.append((walking, -priority(w, task), near, task.id, key, other))
            joined = False
            for walking, _, distance, _, key, other in sorted(candidates):
                if w.planner.remaining <= 0:
                    break
                self.pickup_reviews[robot.id, key] = tail, w.steps + 6
                task = w.detected[key]
                if not walking:
                    if self._join_escort(robot, key, eta, allowance, other=other):
                        joined = True
                        break
                    continue
                if other is not None and self.earliest(other.position, task.position) <= distance:
                    continue
                path = self._pickup_path(robot, task, tail, min(3, allowance))
                if len(path) < 2 or not self._pickup_wait_safe(robot, len(path) - 1):
                    continue
                if other is not None:
                    self.release(other, f"{task.id} can join the nearby escort with {robot.id}")
                task.owner, task.state = robot.id, VictimState.ASSIGNED
                w.set_waiting(task, f"Walking to join {robot.id}'s nearby escort")
                self.pickups[robot.id] = EscortPickup(key, path, w.steps + len(path))
                return
            if not joined:
                break

    def _join_escort(self, robot, key, eta, allowance, *, other=None):
        w = self.world
        task = w.detected[key]
        tail = w.detected[robot.group[-1]].position
        if tail not in w.knowledge.adjacency.get(task.position, ()) or not w.physics.link(task.position, tail):
            return False
        plan, _ = self.evaluate(robot, [*robot.group, key], active=True)
        if (not plan or plan.destination != robot.plan.destination or plan.eta > eta + allowance
                or w.usable_energy(robot) < plan.energy + ASSIST_ENERGY):
            return False
        if not w.spend(robot, ASSIST_ENERGY):
            return False
        if other is not None:
            self.release(other, f"{task.id} joined the nearby escort with {robot.id}")
        robot.group.append(key)
        task.owner, task.assisted, task.state = robot.id, True, VictimState.ESCORTING
        task.first_assignment = task.first_assignment if task.first_assignment is not None else w.steps
        if task.last_assigned_robot and task.last_assigned_robot != robot.id:
            w.metrics.ownership_changes += 1
        task.last_assigned_robot = robot.id
        task.last_rescue_progress = w.steps
        w.metrics.assignments += 1
        w.rescued.add(key)
        task.record(w.steps, f"Joined compatible escort with {robot.id}")
        self.set_escort(robot, plan)
        w.stats["groups_formed"] += len(robot.group) == 2
        w.note(robot, f"Escorting {len(robot.group)} people together")
        return True

    def pickup_moves(self, positions):
        w = self.world
        occupied = set(positions.values())
        for pickup in self.pickups.values():
            task = w.detected[pickup.key]
            if len(pickup.path) < 2:
                continue
            source, target = pickup.path[:2]
            if (source == task.position and target not in occupied and w.physics.link(source, target)
                    and w.table.free(task.id, source, target, w.steps + 1)
                    and min(w.safe_until(source), w.safe_until(target)) > w.steps + 1):
                yield task.id, target

    def pickup_for(self, task):
        pickup = self.pickups.get(task.owner)
        return pickup if pickup is not None and self.world.detected[pickup.key] is task else None

    def pickup_moved(self, task):
        pickup = self.pickup_for(task)
        if pickup is None:
            return False
        pickup.path = pickup.path[1:]
        return True

    def release_one(self, key, robot, reason):
        task = self.world.detected[key]
        if getattr(self.world, "r62", False):
            code = ("awaiting_physical_recovery" if "Temporary refuge reached" in reason else
                    "escort_interrupted" if key in robot.group else "approach_interrupted")
            record(task, self.world.steps, code, reason, robot=robot.id, position=task.position)
        task.owner, task.recovery, task.state = None, True, VictimState.DETECTED
        if self.world.r46:
            self.world.set_waiting(task,reason)
        task.record(self.world.steps, f"Released at {task.position} by {robot.id}. {reason}")
        self.world.log(f"{task.id} released by {robot.id} for reassignment. {reason}")

    def release(self, robot, reason):
        self._cancel_pickup(robot, reason)
        for key in robot.group or ([robot.task] if robot.task is not None else []):
            self.release_one(key, robot, reason)
        robot.group, robot.task, robot.escorting, robot.plan, robot.route = [], None, False, None, []
        robot.state = "RECALL" if robot.recalling else "SEARCH READY"

    def finish(self, robot):
        w, plan = self.world, robot.plan
        if not robot.group or not plan or robot.position != plan.exit:
            return
        if w.r43 and plan.destination not in w.destinations:
            self.release(robot, "Destination is unavailable for this disaster")
            return
        if plan.intermediate:
            if all(w.detected[key].position in w.blueprint.indoor
                   and w.detected[key].position[0] == plan.exit[0] for key in robot.group):
                for key in robot.group:
                    w.detected[key].staged_at = w.steps + 1
                self.release(robot, f"Temporary refuge reached on floor {plan.exit[0]+1}; awaiting upward route")
            return
        if w.r65 and not plan.refuge and plan.portal is not None:
            w.stats["successful_handoffs"] += 1
            w.stats["group_victims_handed_off"] += len(robot.group) if len(robot.group) > 1 else 0
            for key in robot.group:
                task = w.detected[key]
                task.owner, task.state, task.exit_used = None, VictimState.WALKING_OUT, plan.portal
                self.ground_walkers[key] = plan.portal, w.steps + 1
            robot.group, robot.task, robot.escorting, robot.plan, robot.route = [], None, False, None, []
            robot.state = "SEARCH READY"
            return
        zone = w.blueprint.roof_zone if plan.refuge else next(
            (area for area in w.blueprint.assembly.values() if plan.exit in area), frozenset())
        if any(w.detected[key].position not in zone for key in robot.group):
            return
        w.stats["successful_escort_trips"] += 1
        w.stats["group_victims_delivered"] += len(robot.group) if len(robot.group) > 1 else 0
        for key in robot.group:
            task = w.detected[key]
            task.owner = None
            if plan.refuge and w.r3:
                w.air.accept(key)
            elif plan.refuge:
                task.state, task.protected_at = VictimState.PROTECTED_AT_ROOFTOP, w.steps + 1
                w.protected.add(key)
            else:
                task.state, task.evacuated_at = VictimState.EVACUATED_OUTSIDE, w.steps + 1
                w.evacuated.add(key)
            task.exit_used = None if plan.refuge else (robot.last_portal or plan.portal)
            task.record(w.steps + 1, task.state.value)
            w.log(f"{robot.id} delivered {task.id} to {'rooftop refuge' if plan.refuge else 'outdoor assembly'} at {task.position}")
        robot.group, robot.task, robot.escorting, robot.plan, robot.route = [], None, False, None, []
        robot.state = "RECALL" if robot.recalling else "SEARCH READY"

