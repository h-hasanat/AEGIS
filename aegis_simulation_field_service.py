"""Finite exterior service, queue scheduling and observed egress planning."""
from collections import deque
from dataclasses import dataclass, field
from math import ceil, inf
from time import perf_counter_ns

from aegis_navigation_instrumentation import current_actor, current_trace
from aegis_navigation_field_planner import _arrival_entry
from aegis_navigation_search import Algorithm
from aegis_simulation_field_power import SENSOR_ENERGY, WAIT_ENERGY, edge_energy

IDLE_DRAW = SENSOR_ENERGY + WAIT_ENERGY
EPSILON = 1e-7


@dataclass
class ChargeRequest:
    holding: tuple
    requested_at: int
    target: float
    reason: str
    urgency: int
    dock: tuple | None = None
    phase: str = "RETURNING TO CHARGE"
    arrival: int | None = None
    energy_received: float = 0.0


@dataclass
class ServiceRecord:
    visits: int = 0
    completed: int = 0
    duration: int = 0
    queued: int = 0
    last_ready: int = -1000
    reason: str = ""
    history: list = field(default_factory=list)


@dataclass
class IndexedEgress:
    cells: tuple
    numbers: dict
    parents: list

    def path(self, source):
        node = self.numbers.get(source)
        if node is None or self.parents[node] == -2:
            return ()
        result = []
        while node != -1:
            result.append(self.cells[node])
            node = self.parents[node]
        return result


class ExteriorService:
    """One powered depot with independently reserved one-robot slots."""

    def __init__(self, world, *, predictive):
        self.world, self.predictive = world, predictive
        self.rate = world.config.charging_rate
        base = world.blueprint
        pads = {robot.home for robot in world.fleet}
        approach = {base.apron(g, d, side) for g in base.entrances for d in (1, 2) for side in range(-3, 4)}
        candidates = base.exterior - base.ground - pads - approach
        gate = base.entrances[0]
        preferred = base.apron(gate, 4, 4)
        n = world.config.charging_slots
        waiting = max(4, min(16, len(world.fleet)))
        if world.r65:
            # Keep the dock and its waiting bays inside, clear of doors, stairs
            # and the space reserved for ground evacuation handoffs.
            ground = {cell for cell in base.indoor if cell[0] == 0}
            vertical = {a for a, _ in base.vertical}
            landings = set(base.exits) | set(world.ground_handoffs)
            for handoff in tuple(landings):
                landings.update(base.adjacency[handoff].keys() & ground)
            candidates = ground - set(base.doors) - vertical - landings - world.building.corridors
            layout = sorted(candidates, key=lambda c: (
                min(world.knowledge._heuristic(c, entry) for entry in base.entrances), c))
            if len(layout) < n + waiting:
                layout.extend(sorted(ground - vertical - landings - set(base.doors) - candidates))
            parking = ground - vertical - landings - set(base.doors)
        else:
            layout = sorted(candidates, key=lambda c: (world.knowledge._heuristic(c, preferred), c))
            parking = base.exterior - base.ground - approach
        if len(layout) < n + waiting:
            raise ValueError("The exterior base lacks free ground cells for charging and holding.")
        self.slots = dict.fromkeys(layout[:n], True)
        self.holding = tuple(layout[n:n+waiting])
        self.parking = frozenset(parking - set(self.slots) - set(self.holding))
        self.requests = {}
        self.records = {unit.id: ServiceRecord() for unit in world.fleet}
        self.revision = 0
        self.egress_cache = {}
        self.egress_origins = {}
        self.egress_incoming_revision = None
        self.egress_incoming = {}
        self.egress_index_revision = None
        self.egress_index = None
        self.unfit_work = {}

    @property
    def reserved(self):
        return {req.dock: owner for owner, req in self.requests.items() if req.dock is not None}

    def blocked_cells(self, access=None):
        blocked = set(self.slots)
        blocked.update(req.holding for req in self.requests.values())
        if access == "planning":
            blocked.difference_update(self.holding)
            blocked.difference_update(cell for cell, online in self.slots.items() if online)
        elif access in self.requests:
            own = self.requests[access]
            blocked.discard(own.holding)
            blocked.discard(own.dock)
        return blocked

    def permits(self, owner, target):
        req = self.requests.get(owner)
        if target in self.slots:
            return bool(self.slots[target] and req and req.dock == target)
        return all(item.holding != target or key == owner for key, item in self.requests.items())

    def set_available(self, slot, available):
        if slot not in self.slots:
            raise ValueError("Unknown exterior charging slot.")
        available = bool(available)
        if self.slots[slot] == available:
            return
        self.slots[slot] = available
        self.revision += 1
        w = self.world
        w.log(f"External dock {self.label(slot)} {'available' if available else 'unavailable'}")
        for owner, req in list(self.requests.items()):
            if not any(self.slots.values()) or req.dock == slot and not available:
                robot = w.robots_by_id[owner]
                if any(self.slots.values()) and robot.position != slot:
                    req.dock = None
                    robot.route = []
                    w.table.release(owner)
                else:
                    self.release(robot, "External charging supply unavailable")

    def label(self, slot):
        return f"D{list(self.slots).index(slot)+1}"

    def route_energy(self, path, followers=0, *, pace=1):
        w = self.world
        return sum(edge_energy(a, b, w.knowledge.cells[b].severity if b in w.knowledge.cells else 0, followers)
                   + IDLE_DRAW * pace for a, b in zip(path, path[1:]))

    def _egress_tree(self, goals, forbidden):
        """Share a directed, reverse breadth-first egress tree across room and rescue candidates."""
        w = self.world
        actor = current_actor.get()
        if actor is not None:
            with w.robot_planner.inspect(actor[0], "egress energy review", executor="BFS", independent=True):
                return self._search_egress(goals, forbidden)
        return self._search_egress(goals, forbidden)

    def _search_egress(self, goals, forbidden):
        w, planner = self.world, self.world.robot_planner
        trace = current_trace.get()
        planner.begin()
        key = (w.robot_map.graph.revision, frozenset(goals), forbidden)
        if key in self.egress_cache:
            if trace:
                trace.note("cache_hit", cached_algorithm="BFS", reason="reverse egress tree",
                           original_request=self.egress_origins.get(key))
            return self.egress_cache[key]
        graph = w.robot_map.adjacency
        # A budget-deferred reverse search will stay deferred until the next simulation tick.
        if planner.remaining <= 0:
            if trace:
                trace.reject_route("search budget exhausted before egress search")
            return None
        start = perf_counter_ns()
        if w.r65 and trace is None:
            direction, expanded, pending = self._indexed_egress(goals, forbidden, graph, key[0])
        else:
            direction, expanded, pending = self._traced_egress(goals, forbidden, graph, key[0], trace)
        planner._record("Shared egress BFS", expanded, start)
        if pending:
            w.stats["budget_exhausted"] += 1
            return None
        if len(self.egress_cache) >= 12:
            self.egress_cache.clear()
            self.egress_origins.clear()
        self.egress_cache[key] = direction
        if getattr(trace, "archive", None):
            self.egress_origins[key] = trace.number
        return direction

    def _indexed_egress(self, goals, forbidden, graph, revision):
        planner = self.world.robot_planner
        cells, numbers, _, _, _ = planner.prepare_arrival_index()
        if self.egress_index_revision != revision:
            incoming = [[] for _ in cells]
            for origin, links in graph.items():
                number = numbers[origin]
                for target in links:
                    incoming[numbers[target]].append(number)
            self.egress_index = incoming
            self.egress_index_revision = revision
        incoming = self.egress_index
        visited = planner.arrival_mask(forbidden, numbers)
        discovered = [numbers[goal] for goal in sorted(goals) if goal in graph and goal not in forbidden]
        parents = [-2] * len(cells)
        for root in discovered:
            visited[root] = 1
            parents[root] = -1
        capacity = ceil(planner.remaining)
        head = 0
        for head, node in enumerate(discovered, 1):
            if head > capacity:
                head -= 1
                break
            for peer in incoming[node]:
                if not visited[peer]:
                    visited[peer] = 1
                    parents[peer] = node
                    discovered.append(peer)
        pending = head < len(discovered)
        direction = None if pending else IndexedEgress(cells, numbers, parents)
        return direction, head, pending

    def _traced_egress(self, goals, forbidden, graph, revision, trace):
        planner = self.world.robot_planner
        if self.egress_incoming_revision != revision:
            incoming = {}
            for origin, links in graph.items():
                for target in links:
                    incoming.setdefault(target, []).append(origin)
            self.egress_incoming = incoming
            self.egress_incoming_revision = revision
        direction = {goal: None for goal in sorted(goals) if goal in graph and goal not in forbidden}
        pending = deque(direction)
        if trace:
            trace.start("BFS", "FIFO", None, None, mode="reverse egress from safe zone", goals=tuple(direction))
            depth = dict.fromkeys(direction, 0)
            pending.clear()
            for goal in direction:
                pending.append(goal)
                trace.operation(pending, goal, 0, True, records=_arrival_entry)
        expanded = 0
        while pending and expanded < planner.remaining:
            cell = pending.popleft()
            expanded += 1
            if trace:
                trace.operation(pending, cell, depth[cell], False, records=_arrival_entry)
                trace.expand(cell, depth[cell], direction[cell])
            for origin in self.egress_incoming.get(cell, ()):
                if origin in forbidden:
                    continue
                if trace:
                    trace.edge(cell, origin, graph[origin][cell], "already discovered" if origin in direction else None,
                               reverse_edge=True, depth=depth[cell]+1)
                if origin not in direction:
                    direction[origin] = cell
                    pending.append(origin)
                    if trace:
                        depth[origin] = depth[cell] + 1
                        trace.operation(pending, origin, depth[origin], True, records=_arrival_entry, parent=cell)
        if trace:
            trace.finish("budget exhausted" if pending else "egress tree complete", discovered=len(direction))
        return direction, expanded, bool(pending)

    @staticmethod
    def _egress_path(direction, source):
        if isinstance(direction, IndexedEgress):
            return direction.path(source)
        if direction is None or source not in direction:
            return ()
        path = [source]
        while direction[source] is not None:
            source = direction[source]
            path.append(source)
        return path

    def egress(self, source, delay=0, *, charge_only=False, prefer_service=True, allow_roof=True, max_energy=inf):
        """Return a forecast-validated egress that fits the optional energy budget."""
        if max_energy < 0:
            return inf, ()
        w = self.world
        station = set(self.holding) if any(self.slots.values()) else set()
        safe_ground = self.parking
        roof = w.blueprint.roof_zone if allow_roof else frozenset()
        if roof and w.robot_map.deadlines:
            roof = {cell for cell in roof if w.robot_map.safe_until(cell) > w.steps + delay + 10}
        if source in self.parking and not charge_only and (not station or not prefer_service):
            return 0.0, (source,)
        blocked = set(self.slots)
        outside = source in w.blueprint.exterior
        if outside and not w.r65:
            blocked.update(w.blueprint.indoor | w.blueprint.roof_cells)
        forbidden = w.robot_planner.obstacles(source, blocked, service_access="planning")
        deferred = False
        zones = (station,) if charge_only else ((station,) if prefer_service else ()) + (safe_ground, roof)
        for goals in zones:
            if not goals:
                continue
            direction = self._egress_tree(goals, forbidden)
            if direction is None:
                deferred = True
                continue
            path = self._egress_path(direction, source)
            if path and w.robot_planner.valid(path, forbidden, delay=delay):
                cell = path[-1]
                if cell in roof and cell not in station and w.robot_map.safe_until(cell) <= w.steps + delay + len(path) + 10:
                    continue
                cost = self.route_energy(path)
                if cost <= max_energy:
                    return cost, tuple(path)
        if source in self.parking and not charge_only:
            return 0.0, (source,)
        if (not outside or w.r65) and not deferred:
            tree = w.robot_planner.arrivals(source, blocked=blocked, delay=delay, service_access="planning")
            for goals in zones:
                viable = [c for c in goals & tree.distances.keys()
                          if c not in roof or w.robot_map.safe_until(c) > w.steps + delay + tree.distances[c] + 10]
                if viable:
                    path = tree.route(min(viable, key=lambda c: (tree.distances[c],c)))
                    cost = self.route_energy(path)
                    if cost <= max_energy:
                        return cost, path
            deferred = not tree.complete
        return (None, ()) if deferred else (inf, ())

    def destination_energy(self, cell, delay, refuge, remaining):
        w = self.world
        margin = w.config.energy_safety_margin
        if refuge:
            if cell not in w.blueprint.roof_zone or w.safe_until(cell) <= w.steps+delay+10:
                return inf
            if w.r3:
                ground, _ = self.egress(cell, delay, allow_roof=False, prefer_service=False)
                if ground is not None and ground+margin <= remaining:
                    return ground+margin
            return margin
        charge, _ = self.egress(cell, delay, charge_only=True)
        if charge is not None and charge + margin <= remaining:
            return charge + margin
        parking, _ = self.egress(cell, delay, prefer_service=False)
        return margin + (parking if parking is not None else inf)

    def shelter_if_no_ground_return(self, robot):
        w = self.world
        if robot.position not in w.blueprint.roof_zone or robot.id in self.requests:
            return False
        ground, _ = self.egress(robot.position, allow_roof=False, prefer_service=False)
        local_report = w.knowledge.cells.get(robot.position)
        if w.r4 and local_report and local_report.severity:
            return False
        if ground is None or ground <= robot.power.usable or w.safe_until(robot.position) <= w.steps+10:
            return False
        w.request_recall(robot, "No forecast-safe exterior route within usable energy")
        robot.route = []
        robot.sheltered, robot.state = True, "ROOFTOP REFUGE"
        w.note(robot, "Sheltered on rooftop; no feasible exterior withdrawal")
        return True

    def current_escort_energy(self, robot, *, eta=None):
        pace = 2 if any(self.world.detected[key].mobility != "mobile" for key in robot.group) else 1
        delay = (len(robot.route)-1)*pace
        refuge = robot.plan.refuge if robot.plan else robot.route[-1] in self.world.blueprint.roof_zone
        travel = self.route_energy(robot.route, len(robot.group), pace=pace)
        if eta is not None:
            travel += max(0, eta-delay) * IDLE_DRAW
            delay = eta
        return travel + self.destination_energy(robot.route[-1], delay, refuge, robot.power.usable-travel)

    def expected_wait(self):
        online = sum(self.slots.values())
        if not online:
            return inf
        work = sum(self._remaining_ticks(self.world.robots_by_id[owner], req)
                   for owner, req in self.requests.items())
        return ceil(work / online) + 2 * bool(self.requests)

    def _remaining_ticks(self, robot, req):
        battery = robot.power
        remaining = max(0, req.target - battery.after_service, battery.protected_primary - battery.primary + 0.5)
        return max(1, ceil(remaining / max(0.5, self.rate - IDLE_DRAW)))

    def request(self, robot, reason, required=0, urgency=0):
        w = self.world
        if (robot.id in self.requests or robot.task is not None or robot.group or not robot.operational
                or robot.withdrawn or robot.sheltered or robot.recalling or (robot.reserve and not robot.deployed)
                or not any(self.slots.values())):
            return False
        active = [r for r in w.robots if r.operational and not r.recalling and not r.withdrawn and not r.sheltered]
        if len(self.requests) >= max(1, (len(active)+1)//2):
            return False
        occupied = {r.position for r in w.fleet if not r.destroyed and r is not robot}
        used = {req.holding for req in self.requests.values()}
        choices = set(self.holding) - occupied - used
        if not choices:
            return False
        blocked = used | self.slots.keys()
        if robot.position in w.blueprint.exterior and not w.r65:
            blocked |= w.blueprint.indoor | w.blueprint.roof_cells
        tree = w.robot_planner.arrivals(robot.position, service_access="planning", blocked=blocked,
                                       robot=robot, purpose="charging")
        goals = choices & tree.distances.keys()
        if not goals:
            return False
        goal = min(goals, key=lambda cell: (tree.distances[cell], cell))
        route = tree.route(goal)
        waiting = self.expected_wait()
        forbidden = w.robot_planner.obstacles(goal, service_access="planning")
        online = {slot for slot, available in self.slots.items() if available}
        departures = self._egress_tree(online, forbidden)
        dock_path = self._egress_path(departures, goal)
        if not dock_path:
            return False
        needed = self.route_energy(route) + self.route_energy(dock_path) + IDLE_DRAW * (waiting + 3)
        if needed > robot.power.usable:
            return False
        battery = robot.power
        level = battery.usable_capacity * w.config.charge_resume_percent / 100
        resumption = required + self.route_energy(route) + self.route_energy(dock_path) if required else 0
        target = min(battery.usable_capacity, max(level, resumption))
        if target <= battery.after_service + .25 and battery.active == "primary":
            return False
        if w.steps - self.records[robot.id].last_ready < 4:
            return False
        req = ChargeRequest(goal, w.steps, target, reason, urgency)
        self.requests[robot.id] = req
        self.records[robot.id].reason = reason
        self.revision += 1
        w.release_search(robot, f"Returning for {'indoor' if w.r65 else 'external'} charging. {reason}")
        w.table.release(robot.id)
        if w.r65:
            route = w.robot_planner.choose(robot, route, purpose="charging", service_access=robot.id,
                                           assess=lambda plan: self.route_energy(plan) <= robot.power.usable)
        robot.route = list(route)
        recorder = getattr(w, "route_tracer", None)
        if getattr(recorder, "automatic", False):
            recorder.adopt_tree(robot, tree, route)
        robot.state = req.phase
        w.note(robot, f"{req.phase.capitalize()}. {reason}; holding {goal}")
        return True

    def release(self, robot, reason, *, complete=False):
        req = self.requests.pop(robot.id, None)
        if req is None:
            return
        w = self.world
        self.revision += 1
        w.table.release(robot.id)
        robot.route = []
        record = self.records[robot.id]
        if w.search_graphs is None:
            record.history.append(dict(requested=req.requested_at, docked=req.arrival, ended=w.steps,
                                       dock=req.dock, received=req.energy_received, reason=reason, completed=complete,
                                       primary=robot.power.primary,reserve=robot.power.reserve))
        if complete:
            robot.power.restart_primary()
            record.completed += 1
            record.last_ready = w.steps
            robot.battery = robot.power.percentages[0 if robot.power.active == "primary" else 1]
            robot.state = "CHARGE READY"
        else:
            robot.state = "CHARGE UNAVAILABLE"
        w.note(robot, reason)

    def _priority(self, robot, req):
        w = self.world
        missing = 1 - robot.power.usable / robot.power.usable_capacity
        return (-(w.steps-req.requested_at + 4*missing + 2*req.urgency), req.requested_at, robot.id)

    def _schedule(self):
        w = self.world
        occupied = {r.position for r in w.fleet if not r.destroyed} | w.known_people()
        queued = sorted(((w.robots_by_id[owner], req) for owner, req in self.requests.items()
                         if req.dock is None and w.robots_by_id[owner].position == req.holding),
                        key=lambda entry: self._priority(*entry))
        reserved = self.reserved
        for slot, online in self.slots.items():
            if not online or slot in occupied or slot in reserved:
                continue
            for index, (robot, req) in enumerate(queued):
                blocked = (occupied - {robot.position}) | (self.slots.keys() - {slot})
                if not w.r65:
                    blocked |= w.blueprint.indoor | w.blueprint.roof_cells
                blocked.update(item.holding for item in self.requests.values() if item is not req)
                tree = w.robot_planner.arrivals(robot.position, service_access="planning", blocked=blocked,
                                       robot=robot, purpose="charging")
                route = tree.route(slot)
                if not route or self.route_energy(route) + IDLE_DRAW > robot.power.usable:
                    continue
                req.dock = slot
                req.phase = "MOVING TO DOCK"
                if w.r65:
                    route = w.robot_planner.choose(robot, route, purpose="charging", blocked=blocked,
                                                   service_access=robot.id,
                                                   assess=lambda path: self.route_energy(path) + IDLE_DRAW <= robot.power.usable)
                robot.route = list(route)
                recorder = getattr(w, "route_tracer", None)
                if getattr(recorder, "automatic", False):
                    recorder.adopt_tree(robot, tree, route)
                robot.state = req.phase
                self.revision += 1
                w.note(robot, f"Reserved charging dock {self.label(slot)} after queueing")
                queued.pop(index)
                break

    def tick(self):
        w = self.world
        if not w.running or w.terminated:
            return
        for owner, req in list(self.requests.items()):
            robot = w.robots_by_id[owner]
            record = self.records[owner]
            if not robot.operational or robot.withdrawn or robot.recalling or robot.sheltered:
                self.release(robot, "Charging reservation released after withdrawal or failure")
                continue
            if req.dock == robot.position and self.slots.get(req.dock, False):
                if req.arrival is None:
                    req.arrival = w.steps
                    record.visits += 1
                    w.stats["charging_visits"] += 1
                    w.note(robot, f"Charging at powered dock {self.label(req.dock)}")
                req.phase = robot.state = "CHARGING"
                robot.route = []
                record.duration += 1
                req.energy_received += robot.power.receive_external(self.rate)
                battery = robot.power
                ready = battery.after_service + IDLE_DRAW >= req.target
                reserve_low = battery.active == "reserve" and battery.reserve <= IDLE_DRAW + EPSILON
                primary_restart = battery.primary - battery.protected_primary
                protected_ready = reserve_low and primary_restart >= min(1, battery.usable_capacity/4)
                if primary_restart > EPSILON and (ready or protected_ready):
                    robot.next_step_tick = max(robot.next_step_tick, w.steps+1)
                    reason = ("Partial service restored usable primary for safe undocking"
                              if protected_ready and not ready else "External service complete; available for assignment")
                    self.release(robot, f"{self.label(req.dock)}. {reason}", complete=True)
                continue
            if req.dock is None and robot.position == req.holding:
                req.phase = robot.state = "QUEUED FOR CHARGE"
                record.queued += 1
                w.stats["charge_queue_ticks"] += 1
            if not any(self.slots.values()):
                self.release(robot, "No powered charging slot remains")
        self._schedule()

    def move(self, robot):
        req = self.requests.get(robot.id)
        if req is None:
            return False
        w = self.world
        goal = req.dock if req.dock is not None else req.holding
        if robot.position == goal:
            robot.route = []
            robot.state = req.phase
            return True
        blocked = (w.blueprint.indoor | w.blueprint.roof_cells
                   if robot.position in w.blueprint.exterior and not w.r65 else ())
        obstacles = w.robot_planner.obstacles(robot.position, blocked, service_access=robot.id)
        if (len(robot.route) > 1 and robot.route[-1] == goal and robot.waits < 4
                and w.robot_planner.valid(robot.route, obstacles)):
            return True
        tracer = getattr(w, "route_tracer", None)
        if tracer is not None and tracer.matches(robot.id, "charging", "BFS"):
            with w.robot_planner.inspect(robot, "charging", target=goal, executor="BFS"):
                return self._charge_route(robot, req, goal, blocked)
        return self._charge_route(robot, req, goal, blocked)

    def _charge_route(self, robot, req, goal, blocked):
        w = self.world
        trace = current_trace.get()
        tree = w.robot_planner.arrivals(robot.position, blocked=blocked, service_access=robot.id)
        path = tree.route(goal)
        if not path:
            if trace:
                trace.reject_route("charging destination unreachable" if tree.complete else
                                   "planning work budget exhausted", node=goal)
            robot.route = []
            if tree.complete:
                self.release(robot, "Charging destination unreachable under observed conditions")
                return False
            return True
        required = self.route_energy(path) + IDLE_DRAW
        if trace:
            trace.note("route_energy", path=path, required_energy=required, usable_energy=robot.power.usable,
                       formula="route_energy + idle_draw", idle_draw=IDLE_DRAW)
        if required > robot.power.usable:
            if trace:
                trace.reject_route("insufficient usable energy for charging destination", path,
                                   required_energy=required, usable_energy=robot.power.usable)
            self.release(robot, "Insufficient energy for the reserved charging destination")
            return False
        if w.r65:
            path = w.robot_planner.choose(robot, path, purpose="charging", service_access=robot.id,
                                          assess=lambda route: self.route_energy(route) + IDLE_DRAW <= robot.power.usable)
        robot.route = list(path)
        w.robot_planner.inspect_adoption(trace, path, Algorithm.BFS)
        robot.state = req.phase
        return True

    def room_blocked(self, robot, room):
        w = self.world
        stamp = self.unfit_work.get((robot.id, room.name))
        if stamp is None:
            return False
        until, structure, charged = stamp
        return (w.steps < until and structure == w.knowledge.structural_revision
                and charged == self.records[robot.id].last_ready)

    def review_search(self, robot, path, *, room=None):
        w = self.world
        if len(path) < 2:
            return True
        ground = path[-1] in w.blueprint.exterior
        inspect = min(7, 1 + ceil(len(room.remaining)/13)) if room is not None else 1
        goal, delay = path[-1], len(path)-1+inspect
        exit_cost, exit_route = self.egress(goal, delay)
        if exit_cost is None:
            robot.route = []
            w.coordinator.deferred.add(robot.id)
            w.coordinator.pause(robot)
            w.note(robot, "Energy review deferred by the current planning budget")
            return False
        # Outside travel may stop at a safe exterior cell even if the power supply is unavailable.
        if ground and exit_cost == inf:
            exit_cost = 0
        work_cost = self.route_energy(path) + inspect * (0.45+IDLE_DRAW)
        margin = w.config.energy_safety_margin
        needed = work_cost + exit_cost + margin
        if needed > robot.power.usable:
            label = room.name if room is not None else "assigned travel"
            if w.r41 and exit_route and (w.r42 or exit_route[-1] in self.holding):
                # A valid return route can still exceed the remaining energy.
                limits = {"max_energy": robot.power.usable-work_cost-margin} if w.r42 else {}
                safe_cost, safe_route = self.egress(goal, delay, prefer_service=False, **limits)
                if safe_cost is not None and safe_route and work_cost+safe_cost+margin <= robot.power.usable:
                    w.stats["inspection_safe_egress_fallbacks"] += 1
                    if w.r42 and safe_route[-1] in w.blueprint.roof_zone:
                        w.stats["inspection_refuge_egress"] += 1
                    w.note(robot, f"Continued {label} with safe egress to {safe_route[-1]} within energy budget")
                    return True
            can_gain = needed != inf and needed <= robot.power.usable_capacity
            if not can_gain or not self.request(robot, f"Energy margin insufficient for {label} and withdrawal",
                                                required=needed, urgency=1):
                robot.route = []
                w.coordinator.pause(robot)
                if room is not None:
                    self.unfit_work[robot.id, room.name] = (w.steps+12, w.knowledge.structural_revision,
                                                           self.records[robot.id].last_ready)
                    if room.owner == robot.id:
                        room.owner = None
                        w.stats["room_tasks_released"] += 1
                if exit_cost != inf and needed > robot.power.usable and robot.power.usable < 4:
                    w.request_recall(robot, "Insufficient usable energy for work; attempting safe withdrawal")
                else:
                    w.note(robot, f"Deferred {label}; no energy-safe complete itinerary")
            return False
        return True

    def proactive(self, robot):
        w = self.world
        if robot.task is not None or robot.group or w.steps - self.records[robot.id].last_ready < 4:
            return False
        usable, capacity = robot.power.usable, robot.power.usable_capacity
        if usable > (0.48 if self.predictive else 0.26) * capacity:
            return False
        if self.predictive:
            exit_cost, _ = self.egress(robot.position, charge_only=True)
            anticipated = max(4, .19*capacity)
            if exit_cost is None or exit_cost == inf:
                return False
            if exit_cost + anticipated + w.config.energy_safety_margin < usable:
                return False
        return self.request(robot, "Predicted service margin reached" if self.predictive else "Fixed charge threshold reached")

    def view(self, robot):
        req = self.requests.get(robot.id)
        if req is None:
            return {}
        sorted_queue = sorted(((self.world.robots_by_id[r], task) for r,task in self.requests.items()
                               if task.dock is None and self.world.robots_by_id[r].position == task.holding),
                              key=lambda item: self._priority(*item))
        positions = {r.id: i for i,(r,_) in enumerate(sorted_queue,1)}
        return dict(state=req.phase, slot=self.label(req.dock) if req.dock is not None else None,
                    holding=req.holding, queue_position=positions.get(robot.id), travel=max(0,len(robot.route)-1),
                    estimated_wait=self.expected_wait() if req.dock is None and any(self.slots.values()) else 0,
                    charge_ticks=self._remaining_ticks(robot, req), target_usable=req.target, reason=req.reason)
