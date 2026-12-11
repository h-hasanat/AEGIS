"""Tick-scheduled air evacuation with a physical roof door and one aircraft."""
from collections import deque
from dataclasses import dataclass, field
from math import inf

from aegis_navigation_structures import PriorityQueue
from aegis_simulation_evacuation_policy import Destination
from aegis_simulation_rescue import VictimState
from aegis_simulation_rescue_explanations import record


@dataclass
class AirTrip:
    dispatched: int
    arrival: int | None = None
    departed: int | None = None
    delivered: int | None = None
    passengers: list = field(default_factory=list)
    returned: int | None = None
    departure_reason: str | None = None


PREPOSITION_LEAD = 4
PREPOSITION_GRACE = 9
BOARDING_STALL_TICKS = 3


class HelicopterService:
    """Only the pad beacon and explicitly reported roof passengers enter the service."""

    def __init__(self, world):
        self.world = world
        self.pad = world.blueprint.boarding_cell
        self.permitted = not world.r43 or Destination.ROOF in world.destinations
        self.enabled = self.permitted and world.config.helicopter_enabled
        self.pad_available = False
        self.pad_report_tick = None
        self.state = "IDLE AT SAFE BASE" if self.enabled else "UNAVAILABLE"
        self.events = PriorityQueue()
        self.next_tick = None
        self.next_event = None
        self.epoch = 0
        self.revision = 0
        self.state_tick = 0
        self.waiting = {}
        self.onboard = set()
        self.walker = None
        self.walk_not_before = 0
        self.boarded_waits = []
        self.delivery_ticks = {}
        self.trips = []
        self.trip = None
        self.board_until = None
        self.waiting_for_batch = False
        self.batch_stamp = None
        self.partial_since = None
        self.skipped = set()
        self.denied_stamp = None
        self.prepositioned = False
        self.preposition_until = None
        self.preposition_attempts = set()
        self.walk_blocked_since = None
        self.clearance_request = None
        self.quote_epoch = None
        self.quote_cache = {}
        self._roof_walk_key = None
        self._roof_walk_steps = {}
        self.air_destination = (0, world.blueprint.height + 12, world.blueprint.width // 2)

    @property
    def capacity(self):
        return self.world.config.helicopter_capacity

    @property
    def uses_pad(self):
        return self.state in {"BOARDING", "DEPARTING"}

    @property
    def progressing(self):
        if self.next_tick is not None or self.state == "BOARDING":
            return True
        return bool(self.world.r4 and self.enabled and self.pad_available and self.waiting
                    and self.state == "IDLE AT SAFE BASE" and self._stamp() != self.denied_stamp)

    def _state(self, name, message=None):
        if name != "BOARDING":
            self.waiting_for_batch = False
            self.partial_since = None
        self.state, self.state_tick = name, self.world.steps
        self.revision += 1
        self.world.log(message or f"Aircraft {name.lower()}")

    def _schedule(self, kind, ticks):
        due = self.world.steps + ticks
        self.next_event, self.next_tick = kind, due
        self.events.push(due, (self.epoch, kind))

    def _cancel_schedule(self):
        self.events = PriorityQueue()
        self.epoch += 1
        self.next_event = self.next_tick = None

    def _stamp(self):
        w = self.world
        if w.flood_emergency or w.r48:
            roof = w.blueprint.roof_cells
            return (self.pad_available, self.enabled,
                    tuple((key, w.detected[key].position) for key in sorted(self.waiting)),
                    frozenset((cell, observation.blocked, observation.severity)
                              for cell, observation in w.knowledge.cells.items()
                              if cell in roof and (observation.blocked or observation.severity)),
                    self._boarding_obstacles(None) & roof)
        return (w.knowledge.observation_revision, self.pad_available, self.enabled,
                tuple((key, w.detected[key].position) for key in sorted(self.waiting)))

    def observe_pad(self):
        """An external beacon surveys the designated boarding tile only."""
        w = self.world
        ready = self.pad is not None and w.physics.open(self.pad)
        self.pad_report_tick = w.steps
        if self.pad is not None:
            w.knowledge.observe(self.pad, w.steps, w.physics.blocked(self.pad), w.physics.severity(self.pad))
        if ready != self.pad_available:
            self.pad_available = ready
            self.revision += 1
            w.log(f"Boarding-area beacon reports {'available' if ready else 'unavailable'}")

    def set_enabled(self, enabled):
        enabled = self.permitted and enabled
        enabled = bool(enabled)
        if self.enabled == enabled:
            return
        self.enabled = enabled
        self.revision += 1
        w = self.world
        w.log(f"Helicopter service {'enabled' if enabled else 'suspended'}")
        if not enabled and self.state in {"DISPATCHED", "APPROACHING", "BOARDING"}:
            self._interrupt("Helicopter service suspended")
        elif self.state in {"IDLE AT SAFE BASE", "UNAVAILABLE"}:
            self._state("IDLE AT SAFE BASE" if enabled else "UNAVAILABLE")

    def accept(self, key):
        """An escort reports a person who physically reached the roof waiting area."""
        if not self.permitted:
            return
        w = self.world
        task = w.detected[key]
        if task.position not in w.blueprint.roof_zone:
            raise ValueError("The aircraft accepts reports from the rooftop refuge.")
        if key in self.waiting:
            return
        self.waiting[key] = w.steps + 1
        w.protected.add(key)
        task.state = VictimState.WAITING_ROOF
        task.roof_arrived_at = task.protected_at = w.steps + 1
        task.record(w.steps + 1, "Awaiting aircraft at the rooftop refuge")
        self.revision += 1

    def lose_refuge(self, key):
        self.waiting.pop(key, None)
        self.skipped.discard(key)
        if self.walker == key:
            self.walker = None
            if self.next_event == "board":
                self._cancel_schedule()
        self.revision += 1

    def order(self):
        w = self.world
        return sorted(self.waiting, key=lambda key: (
            -(8 * w.detected[key].priority + w.steps - self.waiting[key]),
            self.waiting[key], w.detected[key].id))

    def _walk_path(self, origin, blocked=(), *, start=None, pace=1):
        w = self.world
        departing = {origin: None}
        deadline = w.knowledge.deadlines.get
        if start is not None and deadline(origin, inf) <= start:
            return ()
        roof = w.blueprint.roof_cells
        known = w.knowledge.adjacency
        if w.r65 and not blocked and origin in roof and self.pad in roof:
            path = self._shortest_roof_walk(origin, roof, known)
            if not path or start is None or all(
                    min(deadline(a, inf), deadline(b, inf)) > start + step * pace
                    for step, (a, b) in enumerate(zip(path, path[1:]), 1)):
                return path
        pending = deque([(origin, 0)])
        while pending:
            cell, depth = pending.popleft()
            if cell == self.pad:
                path = []
                while cell is not None:
                    path.append(cell)
                    cell = departing[cell]
                return tuple(reversed(path))
            arrival = start + (depth + 1) * pace if start is not None else None
            if arrival is not None and deadline(cell, inf) <= arrival:
                continue
            for target in known.get(cell, ()):
                if target in roof and target not in blocked and target not in departing:
                    if arrival is not None and deadline(target, inf) <= arrival:
                        continue
                    departing[target] = cell
                    pending.append((target, depth+1))
        return ()

    def _shortest_roof_walk(self, origin, roof, known):
        key = self.world.knowledge.structural_revision, self.pad
        if self._roof_walk_key != key:
            incoming = {}
            for cell in roof:
                for peer in known.get(cell, ()):
                    if peer in roof:
                        incoming.setdefault(peer, []).append(cell)
            distances = {self.pad: 0}
            pending = deque([self.pad])
            while pending:
                cell = pending.popleft()
                depth = distances[cell] + 1
                for peer in incoming.get(cell, ()):
                    if peer not in distances:
                        distances[peer] = depth
                        pending.append(peer)
            self._roof_walk_steps = distances
            self._roof_walk_key = key
        distances = self._roof_walk_steps
        if origin not in distances:
            return ()
        path = [origin]
        for depth in range(distances[origin] - 1, -1, -1):
            # Original outgoing-neighbor order resolves equal-length walks.
            path.append(next(peer for peer in known[path[-1]] if distances.get(peer) == depth))
        return tuple(path)

    def quote(self, eta, count, refuge, final=None, *, pace=1):
        """Bounded completion estimate based on the broadcast and the observed roof graph."""
        w, c = self.world, self.world.config
        if not self.enabled or not self.pad_available:
            return None
        if w.r4:
            return self.quote_passengers(eta, final or (refuge,), pace)
        path = self._walk_path(refuge)
        if not path:
            return None
        now = w.steps
        remaining = max(0, (self.next_tick or now) - now)
        tail = c.helicopter_outbound_ticks + c.helicopter_delivery_ticks + c.helicopter_return_ticks
        if self.state in {"DISPATCHED", "APPROACHING", "BOARDING", "DEPARTING"}:
            remaining += tail
        elif self.state == "IN TRANSIT":
            remaining += c.helicopter_delivery_ticks + c.helicopter_return_ticks
        elif self.state == "DELIVERING":
            remaining += c.helicopter_return_ticks
        leg = c.helicopter_arrival_ticks + c.helicopter_outbound_ticks + c.helicopter_delivery_ticks
        queue = len(self.waiting)
        trips_ahead = (queue + count - 1) // self.capacity
        cycle = leg + c.helicopter_return_ticks + self.capacity * (c.helicopter_board_ticks + 4)
        board_at = max(eta, remaining) + c.helicopter_arrival_ticks + trips_ahead * cycle
        slots = board_at + (len(path)-1) * 2 + min(count, self.capacity) * c.helicopter_board_ticks
        delivery = slots + 1 + c.helicopter_outbound_ticks + c.helicopter_delivery_ticks
        checked = set(path)
        checked.update(final or ())
        if now + delivery >= w.tick_limit or any(w.safe_until(cell) <= now + slots for cell in checked):
            return None
        return delivery

    def quote_passengers(self, eta, positions, pace):
        w, c = self.world, self.world.config
        if w.flood_emergency or w.r46:
            epoch = (w.steps, w.knowledge.graph.revision, w.knowledge.forecast_revision, self.revision)
            if self.quote_epoch != epoch:
                self.quote_epoch = epoch
                self.quote_cache.clear()
            key = eta, tuple(positions), pace
            if key not in self.quote_cache:
                if len(self.quote_cache) >= 256:
                    self.quote_cache.clear()
                self.quote_cache[key] = self._emergency_quote(eta, positions, pace)
            return self.quote_cache[key]
        # Check each proposed waiting position against its own walk to the door.
        # Seats already queued and the current phase get a finite turnaround allowance.
        tail = 1+c.helicopter_outbound_ticks+c.helicopter_delivery_ticks
        cycle = tail+c.helicopter_return_ticks+c.helicopter_arrival_ticks
        free_after = max(0, (self.next_tick or w.steps)-w.steps)
        if self.state in {"DISPATCHED", "APPROACHING", "BOARDING", "DEPARTING"}:
            free_after += tail+c.helicopter_return_ticks
        elif self.state == "IN TRANSIT":
            free_after += c.helicopter_delivery_ticks+c.helicopter_return_ticks
        elif self.state == "DELIVERING":
            free_after += c.helicopter_return_ticks
        time = max(eta, free_after)+c.helicopter_arrival_ticks
        queued = len(self.waiting)
        time += queued*(c.helicopter_board_ticks+2) + queued//self.capacity*cycle
        for index, origin in enumerate(positions):
            if index and (index+queued) % self.capacity == 0:
                time += cycle
            path = self._walk_path(origin)
            if not path or any(w.safe_until(cell) <= w.steps+time+step*pace
                               for step, cell in enumerate(path)):
                return None
            time += (len(path)-1)*pace+c.helicopter_board_ticks
            if w.safe_until(self.pad) <= w.steps+time:
                return None
        return time+tail if w.steps+time+tail < w.tick_limit else None

    def _emergency_quote(self, eta, positions, pace):
        """Estimate landing and per-passenger board times on the reported roof graph."""
        w, c = self.world, self.world.config
        now = w.steps
        tail = 1 + c.helicopter_outbound_ticks + c.helicopter_delivery_ticks
        cycle = tail + c.helicopter_return_ticks + c.helicopter_arrival_ticks
        until_event = max(0, (self.next_tick or now) - now)
        seats = len(self.onboard)
        match self.state:
            case "IDLE AT SAFE BASE":
                landing = c.helicopter_arrival_ticks
            case "DISPATCHED":
                landing = until_event + c.helicopter_arrival_ticks - 1
            case "APPROACHING" | "BOARDING":
                landing = until_event
            case "DEPARTING":
                landing = until_event + cycle - 1
            case "IN TRANSIT":
                landing = until_event + c.helicopter_delivery_ticks + c.helicopter_return_ticks + c.helicopter_arrival_ticks
            case "DELIVERING":
                landing = until_event + c.helicopter_return_ticks + c.helicopter_arrival_ticks
            case "RETURNING":
                landing = until_event + c.helicopter_arrival_ticks
            case _:
                return None
        if self.state not in {"DISPATCHED", "APPROACHING", "BOARDING"}:
            seats = 0
        # Queue already reported at the refuge. Occupancy is rechecked during each actual movement.
        time = landing
        for key in self.order():
            task = w.detected[key]
            if seats >= self.capacity:
                time += cycle
                seats = 0
            walk = self._walk_path(task.position, start=now+time, pace=1 if task.mobility == "mobile" else 2)
            if walk:
                time += (len(walk)-1)*(1 if task.mobility == "mobile" else 2) + c.helicopter_board_ticks
                seats += 1
        remaining = w.expected_victims - len(w.completed_people)
        batch_can_depart = not w.r48 or seats >= self.capacity or remaining < self.capacity
        if seats and eta > time and batch_can_depart:
            # A flight can depart before a later escort reaches the roof only
            # if the known queue can fill it or a final partial batch is possible.
            time += cycle
            seats = 0
        time = max(time, eta)
        for origin in positions:
            if seats >= self.capacity:
                time += cycle
                seats = 0
            path = self._walk_path(origin, start=now+time, pace=pace)
            if not path:
                return None
            time += (len(path)-1)*pace + c.helicopter_board_ticks
            if w.safe_until(self.pad) <= now+time:
                return None
            seats += 1
        return time+tail if w.r46 or now+time+tail < w.tick_limit else None

    def _boarding_obstacles(self, origin):
        w = self.world
        return (w.known_people() | {r.position for r in w.fleet if not r.destroyed}) - {origin}

    def _ready_path(self, key):
        w = self.world
        task = w.detected[key]
        return self._walk_path(task.position, self._boarding_obstacles(task.position), start=w.steps,
                               pace=1 if task.mobility == "mobile" else 2)

    def request_boarding_clearance(self):
        """Identify an idle robot on a known passenger path before blocking dispatch."""
        self.clearance_request = None
        w = self.world
        if not (w.r62 and self.enabled and self.pad_available and self.waiting):
            return
        idle = {r.position: r for r in w.robots
                if r.operational and r.task is None and r.id not in w.service.requests
                and r.position in w.blueprint.roof_cells and not r.recalling}
        if not idle or any(self._ready_path(key) for key in self.order()):
            return
        fixed = {r.position for r in w.fleet if not r.destroyed and r.position not in idle}
        for key in self.order():
            task = w.detected[key]
            path = self._walk_path(task.position, (w.known_people() | fixed) - {task.position},
                                   start=w.steps, pace=1 if task.mobility == "mobile" else 2)
            for cell in path[1:]:
                if cell in idle:
                    self.clearance_request = idle[cell].id, frozenset(path)
                    record(task, w.steps, "traffic_obstruction", "An idle robot occupies the known boarding path",
                           robot=idle[cell].id, target=cell)
                    return

    def clear_boarding_path(self, robot):
        request = self.clearance_request
        if request is None or request[0] != robot.id or robot.task is not None:
            return False
        w = self.world
        taken = {r.position for r in w.fleet if not r.destroyed} | w.known_people()
        targets = (cell for cell in w.robot_map.adjacency.get(robot.position, ())
                   if cell in w.blueprint.roof_cells and cell not in taken and cell not in request[1]
                   and cell != self.pad and w.physics.link(robot.position, cell, protected_robot=True)
                   and w.service.permits(robot.id, cell))
        target = min(targets, default=None, key=lambda cell: (cell in w.blueprint.roof_zone, cell))
        if target is None:
            return False
        robot.route = [robot.position, target]
        w.note(robot, "Clearing the aircraft boarding path")
        w.stats["boarding_robot_clearances"] += 1
        return True

    def _begin_trip(self, *, predictive=False):
        w = self.world
        self.trip = AirTrip(w.steps)
        self.trips.append(self.trip)
        self.prepositioned, self.preposition_until = predictive, None
        self._state("DISPATCHED", "Aircraft prepositioning for an assigned rooftop escort" if predictive else None)
        if predictive:
            w.stats["flood_predictive_dispatches"] += 1
        self._schedule("approach", 1)

    def inbound_reports(self):
        """Estimated refuge arrival from current assigned routes and known passengers."""
        w = self.world
        reports = []
        for robot in w.robots:
            plan = robot.plan
            if not (robot.operational and robot.task is not None and plan and plan.refuge and robot.route):
                continue
            people = [w.detected[key] for key in robot.group or (robot.task,)]
            delay = max(0, robot.next_step_tick - w.steps)
            if not robot.group:
                if robot.recalling:
                    continue
                delay += len(robot.route)
            pace = max(1 if person.mobility == "mobile" else 2 for person in people)
            route = robot.route if robot.group else plan.escort
            schedule = w.care._simulate(robot, route, people, delay)
            if schedule is None:
                continue
            eta, _, positions = schedule
            reports.extend((eta, person.id, position, 1 if person.mobility == "mobile" else 2)
                           for person, position in zip(people, positions))
        return sorted(reports)

    def _hold_final_partial(self):
        """Keep the final flight for a proved nearby transfer when its door can stay open."""
        w, c = self.world, self.world.config
        if self.partial_since is None:
            self.partial_since = w.steps
        return_window = c.helicopter_return_ticks + c.helicopter_arrival_ticks
        latest = min(self.partial_since + return_window, self.board_until, w.safe_until(self.pad) - 2)
        if w.steps >= latest:
            return False
        for eta, _, position, pace in self.inbound_reports():
            start = w.steps + eta
            if start >= latest:
                break
            path = self._walk_path(position, start=start, pace=pace)
            if path and start + (len(path)-1)*pace + c.helicopter_board_ticks <= latest:
                return True
        return False

    def preposition(self):
        """Use reports from active teams already assigned to a physically planned roof route."""
        w, c = self.world, self.world.config
        if (self.state != "IDLE AT SAFE BASE" or not self.enabled or not self.pad_available
                or self.waiting or w.safe_until(self.pad) <= w.steps + c.helicopter_arrival_ticks):
            return
        for robot in w.robots:
            plan = robot.plan
            if not (robot.operational and not robot.recalling and robot.task is not None
                    and plan is not None and plan.refuge and len(robot.route) > 1):
                continue
            people = robot.group or [robot.task]
            pace = 1 if all(w.detected[key].mobility == "mobile" for key in people) else 2
            eta = (len(robot.route)-1)*pace if robot.group else len(robot.route)+(len(plan.escort)-1)*pace
            if eta <= c.helicopter_arrival_ticks + PREPOSITION_LEAD and any(
                    key not in self.preposition_attempts for key in people):
                self.preposition_attempts.update(people)
                self._begin_trip(predictive=True)
                return

    def _interrupt(self, reason):
        w = self.world
        self._cancel_schedule()
        self.preposition_until = self.walk_blocked_since = None
        if self.walker is not None:
            key, self.walker = self.walker, None
            if key in self.waiting:
                task = w.detected[key]
                task.state = VictimState.WAITING_ROOF
                task.record(w.steps, f"Boarding interrupted at {task.position}. {reason}")
        w.log(reason)
        if self.onboard:
            if w.r48:
                self._depart(f"Safety exception: {reason}")
            else:
                self._depart()
        else:
            self.trip = None
            self.denied_stamp = self._stamp()
            self._state("RETURNING" if self.enabled else "UNAVAILABLE")
            if self.enabled:
                self._schedule("return", w.config.helicopter_return_ticks)

    def _ship_boarded(self):
        w = self.world
        key, self.walker = self.walker, None
        if key not in self.waiting:
            return
        task = w.detected[key]
        if task.position != self.pad or not self.pad_available or len(self.onboard) >= self.capacity:
            self.walker = key
            self._interrupt("Boarding interrupted; pad cannot accept a passenger")
            return
        self.boarded_waits.append(w.steps - self.waiting.pop(key))
        w.protected.remove(key)
        task.boarded_at = w.steps
        task.state = VictimState.ONBOARD_AIR
        task.move(None)
        task.record(w.steps, "Boarded through the rooftop helicopter door")
        self.onboard.add(key)
        self.trip.passengers.append(task.id)
        self.revision += 1
        w.log(f"{task.id} boarded the aircraft ({len(self.onboard)}/{self.capacity})")

    def _depart(self, reason=None):
        if self.world.r48:
            self.trip.departure_reason = reason
        message = f"Aircraft departing with {len(self.onboard)} passengers"
        self._state("DEPARTING", f"{message}. {reason}" if reason else message)
        self.trip.departed = self.world.steps
        self._schedule("depart", 1)

    def _deliver(self):
        w = self.world
        _, row, col = self.air_destination
        for key in sorted(self.onboard):
            task = w.detected[key]
            task.move((0, row, col + len(w.air_evacuated)))
            task.state, task.air_delivered_at = VictimState.EVACUATED_AIR, w.steps
            task.evacuated_at = w.steps
            task.record(w.steps, "Air delivery completed at external safe base")
            self.delivery_ticks[key] = w.steps
            w.air_evacuated.add(key)
            w.log(f"{task.id} delivered by air at the external safe base")
        self.onboard.clear()
        self.trip.delivered = w.steps
        if w.r48 and w.rescue_complete:
            self.trip = None
            self._state("IDLE AT SAFE BASE" if self.enabled else "UNAVAILABLE")
        else:
            self._state("RETURNING")
            self._schedule("return", w.config.helicopter_return_ticks)

    def _event(self, kind):
        w, c = self.world, self.world.config
        if kind == "approach":
            self._state("APPROACHING")
            self._schedule("land", c.helicopter_arrival_ticks - 1)
        elif kind == "land":
            if not self.enabled or not self.pad_available:
                self._interrupt("Aircraft approach cancelled because the boarding area is unavailable")
            else:
                self.trip.arrival = w.steps
                if self.prepositioned:
                    self.preposition_until = w.steps + PREPOSITION_GRACE
                self.board_until = w.steps + self.capacity * (c.helicopter_board_ticks + 18)
                self.skipped.clear()
                self._state("BOARDING")
        elif kind == "board":
            self._ship_boarded()
        elif kind == "depart":
            self._state("IN TRANSIT")
            self._schedule("destination", c.helicopter_outbound_ticks)
        elif kind == "destination":
            self._state("DELIVERING")
            self._schedule("delivery", c.helicopter_delivery_ticks)
        elif kind == "delivery":
            self._deliver()
        elif kind == "return":
            if self.world.r48 and self.trip is not None:
                self.trip.returned = w.steps
            self.trip = None
            self._state("IDLE AT SAFE BASE" if self.enabled else "UNAVAILABLE")

    def tick(self):
        w = self.world
        if not w.running or w.terminated:
            return
        self.observe_pad()
        if getattr(w, "r62", False):
            self.request_boarding_clearance()
        if self.state == "BOARDING" and (not self.enabled or not self.pad_available):
            self._interrupt("Boarding interrupted by boarding-area beacon or service outage")
        if self.next_tick is not None and self.next_tick <= w.steps:
            epoch, kind = self.events.pop()
            self.next_tick = self.next_event = None
            if epoch == self.epoch:
                self._event(kind)
        if self.state in {"IDLE AT SAFE BASE", "UNAVAILABLE"} and self.enabled and self.pad_available:
            if self.waiting and self._stamp() != self.denied_stamp:
                if not w.flood_emergency or any(self._ready_path(key) for key in self.order()):
                    self._begin_trip()
        if self.state == "BOARDING":
            self._review_boarding()

    def _review_boarding(self):
        w = self.world
        if w.r48:
            if self.waiting_for_batch and self.skipped:
                stamp = self._stamp()
                if self.batch_stamp != stamp:
                    self.skipped.clear()
                    self.batch_stamp = stamp
            if len(self.onboard) == self.capacity:
                self._depart("Full batch boarded")
                return
            if self.onboard and w.safe_until(self.pad) <= w.steps + 2:
                self._interrupt("Observed roof forecast requires departure before the pad closes")
                return
            if w.steps >= self.board_until and not self.onboard:
                self._interrupt("Boarding window expired without passengers")
                return
        elif w.steps >= self.board_until:
            self._interrupt("Boarding window expired")
            return
        if w.flood_emergency and self.walker is not None and self.walk_blocked_since is not None:
            if w.steps - self.walk_blocked_since >= BOARDING_STALL_TICKS:
                key, self.walker = self.walker, None
                task = w.detected[key]
                task.state = VictimState.WAITING_ROOF
                task.record(w.steps, "Boarding paused after a blocked approach; rooftop queue retained")
                self.skipped.add(key)
                self.walk_blocked_since = None
                w.stats["flood_boarding_stall_releases"] += 1
        if self.walker is None and len(self.onboard) < self.capacity:
            for key in self.order():
                task = w.detected[key]
                if key in self.skipped:
                    continue
                path = (self._ready_path(key) if w.flood_emergency else
                        self._walk_path(task.position, w.known_people()-{task.position}))
                if path:
                    self.walker = key
                    self.walk_not_before = w.steps
                    self.walk_blocked_since = None
                    task.state = VictimState.BOARDING_AIR
                    task.record(w.steps, "Called forward to the rooftop boarding door")
                    break
        if self.walker is None:
            if self.onboard:
                if not w.r48:
                    self._depart()
                else:
                    # This public count includes undiscovered people. Their coordinates
                    # and their true reachability are never used to authorize departure.
                    remaining = w.expected_victims - len(w.completed_people)
                    final_batch = remaining < self.capacity
                    if final_batch and not (w.r49 and self._hold_final_partial()):
                        self._depart("Final partial batch")
                    elif w.r61 and w.steps >= self.board_until:
                        self._depart("Safety exception: Maximum incident-site boarding dwell elapsed")
                    elif not self.waiting_for_batch:
                        self.waiting_for_batch = True
                        self.batch_stamp = self._stamp()
                        reason = "nearby final passengers expected" if final_batch else "full batch still possible"
                        w.log(f"Aircraft holding {len(self.onboard)}/{self.capacity}; {reason}")
            elif self.preposition_until is None or w.steps >= self.preposition_until:
                self._interrupt("Aircraft left without a reachable rooftop passenger")
        else:
            self.waiting_for_batch = False
            if self.next_event is None and w.detected[self.walker].position == self.pad:
                self._schedule("board", w.config.helicopter_board_ticks)

    def walking_proposal(self):
        w = self.world
        if self.state != "BOARDING" or self.walker is None or self.next_event or w.steps < self.walk_not_before:
            return None
        task = w.detected[self.walker]
        blocked = w.known_people() - {task.position}
        blocked.update(r.position for r in w.fleet if not r.destroyed and r.position != task.position)
        path = self._ready_path(self.walker) if w.flood_emergency else self._walk_path(task.position, blocked)
        if len(path) <= 1:
            self._wait_for_boarding_route()
            return None
        target = path[1]
        if not w.physics.link(task.position, target):
            w.knowledge.observe(target, w.steps, w.physics.blocked(target), w.physics.severity(target))
            task.state = VictimState.WAITING_ROOF
            task.record(w.steps, f"Boarding path obstructed at {target}")
            if getattr(w, "r62", False):
                code = "no_human_safe_route" if w.physics.link(task.position, target, protected_robot=True) else "structural_obstruction"
                record(task, w.steps, code, "Physical boarding move rejected", target=target)
            self.skipped.add(self.walker)
            self.walker = None
            return None
        hold = 1 if task.mobility == "mobile" else 2
        if w.r4 and w.safe_until(target) <= w.steps+hold:
            task.state = VictimState.WAITING_ROOF
            task.record(w.steps, f"Boarding path forecast unsafe at {target}")
            if getattr(w, "r62", False):
                record(task, w.steps, "hazard_deadline", "Observed deadline prevents boarding movement",
                       target=target, deadline=w.safe_until(target))
            self.skipped.add(self.walker)
            self.walker = None
            return None
        if not w.table.free(task.id, task.position, target, w.steps + 1):
            self._wait_for_boarding_route()
            return None
        self._wait_for_boarding_route()
        return task.id, target

    def _wait_for_boarding_route(self):
        if self.world.flood_emergency and self.walk_blocked_since is None:
            self.walk_blocked_since = self.world.steps

    def moved(self, task):
        self.walk_blocked_since = None
        self.walk_not_before = self.world.steps + (1 if task.mobility == "mobile" else 2)
        task.record(self.world.steps + 1, f"Walked to boarding cell {task.position}")

    def view(self):
        result = dict(state=self.state, enabled=self.enabled, pad=self.pad, pad_available=self.pad_available,
                    pad_report_tick=self.pad_report_tick, capacity=self.capacity,
                    waiting=len(self.waiting)-(self.walker is not None), boarding=int(self.walker is not None),
                    onboard=len(self.onboard), next_event=self.next_event, next_tick=self.next_tick,
                    destination=self.air_destination)
        if self.world.r48:
            result.update(completed_trips=sum(trip.delivered is not None for trip in self.trips),
                          holding_for_batch=self.waiting_for_batch,
                          departure_reason=self.trip.departure_reason if self.trip is not None else None,
                          returning=self.state == "RETURNING")
        return result
