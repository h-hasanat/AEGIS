"""Designated floor work and physical inspection for the R1 policy."""
from collections import Counter
from dataclasses import dataclass, field
from math import inf

from aegis_navigation_instrumentation import current_trace
from aegis_navigation_search import multi_source_bfs
from aegis_simulation_building import UNSAFE_SEVERITY
from aegis_simulation_field_map import ProtectedNavigation, RoomGraph
from aegis_simulation_field_work import RoomSearch, RoomState


@dataclass
class RoomInspection(RoomSearch):
    first_entry: int | None = None
    interior_scan: int | None = None
    last_search_entry: int | None = None
    pending: int = 0
    accessibility: str = "unverified"
    reinspection_reason: str | None = None
    last_update: int | None = None
    last_search_tick: int | None = None
    remaining: set = field(default_factory=set)

    @property
    def needs_entry(self):
        return self.interior_scan is None or self.interior_scan < self.since


class R1Coordinator:
    """Share task ownership, committed entries and evidence across the fleet."""

    def __init__(self, world):
        self.world = world
        self.floors = self
        self.graph = RoomGraph(world.blueprint)
        self.rooms = {r.name: RoomInspection(r.name, r.floor, world.blueprint.room_cells[r.name])
                      for r in world.blueprint.rooms if world.r45 or world.blueprint.room_cells[r.name]}
        self.permanently_inaccessible = set()
        self.access_probes = {}
        self.search_epoch = None
        self.room_approaches = {}
        if world.r45:
            reachable = multi_source_bfs(world.blueprint.adjacency, world.blueprint.entrances)
            self.permanently_inaccessible = {room.name for room in self.rooms.values()
                                             if not room.cells & reachable.keys()}
            self.room_approaches = {room.name: tuple((cell, neighbor) for cell in sorted(room.cells)
                                                     for neighbor in world.blueprint.adjacency[cell]
                                                     if neighbor not in room.cells)
                                    for room in self.rooms.values()}
        self.room_at = {cell: room for room in self.rooms.values() for cell in room.cells}
        self.common = world.blueprint.indoor - self.room_at.keys()
        self.claims = {}
        self.frontiers = {}
        self.idle_epoch = None
        self.idle_since = None
        self.idle = set()
        self.deferred = set()
        self.designated_arrival = {}
        self.no_frontier = {}
        self.frontier_counts = {}
        self.access_key = None
        self.structural_access = {}
        self.allocate_rooms()
        self.initial_tasks = {robot.id: tuple(room.name for room in self.rooms.values() if room.owner == robot.id)
                              for robot in world.robots}

    def allocate_rooms(self):
        world = self.world
        workloads = Counter()
        for room in sorted(self.rooms.values(), key=lambda item: (item.floor, -len(item.cells), item.name)):
            robot = min(world.robots, key=lambda unit: (room.floor not in unit.floors, workloads[unit.id], unit.id))
            room.owner = robot.id
            workloads[robot.id] += len(room.cells)
            if room.floor not in robot.floors:
                world.log(f"{room.name} assigned to {robot.id}; this floor has no designated primary")

    def reinspection(self, cell, tick, reason=None):
        room = self.room_at.get(cell)
        if room is None or room.first_entry is None or (room.since == tick and room.reinspection_reason):
            return
        room.since = tick
        room.reinspection_reason = reason or f"Observed change at {cell}"
        self.world.log(f"{room.name} requires reinspection. {room.reinspection_reason}")

    def moved(self, robot, source, target):
        if target[0] in robot.floors and target in self.world.blueprint.indoor:
            if robot.id not in self.designated_arrival:
                self.designated_arrival[robot.id] = self.world.steps
                self.world.log(f"{robot.id} physically reached designated floor {target[0]+1}")
        room = self.room_at.get(target)
        if room is None or self.room_at.get(source) is room:
            return
        w = self.world
        if room.first_entry is None:
            room.first_entry = w.steps
            w.stats["rooms_entered"] += 1
            w.log(f"{robot.id} entered {room.name} through {source}")
        if self.claims.get(robot.id) != room.name or robot.task is not None or robot.recalling:
            w.stats["room_transits"] += 1
            return
        if self.world.traffic.last_recovery.get(robot.id) == w.steps:
            w.stats["recovery_room_entries"] += 1
            return
        if room.last_search_entry is not None and room.since <= room.last_search_entry:
            # A later sweep can legitimately reach a different unverified corner.
            if w.r11 and room.needs_entry:
                w.stats["targeted_search_reentries"] += 1
                w.log(f"{robot.id} reentered {room.name} to complete the required interior scan")
            elif self.frontiers.get(robot.id) not in room.remaining:
                w.stats["duplicate_searches"] += 1
                w.log(f"{robot.id} reentered {room.name} with no remaining target on its route")
            else:
                w.stats["targeted_search_reentries"] += 1
                w.log(f"{robot.id} reentered {room.name} to inspect unverified cell {self.frontiers[robot.id]}")
        if room.last_search_entry is not None and room.since > room.last_search_entry:
            w.stats["reinspection_entries"] += 1
            w.log(f"{robot.id} reentered {room.name} to inspect changed conditions")
        room.last_search_entry = w.steps

    def scanned(self, robot, tick):
        room = self.room_at.get(robot.position)
        if room is not None and room.first_entry is not None:
            room.interior_scan = tick
            if self.claims.get(robot.id) == room.name and robot.task is None and not robot.recalling:
                room.last_search_tick = tick

    def pause(self, robot, reason=None):
        self.frontiers.pop(robot.id, None)
        self.access_probes.pop(robot.id, None)
        name = self.claims.pop(robot.id, None)
        if reason and name is not None:
            self.world.log(f"{robot.id} paused {name}. {reason}")

    def release(self, robot, reason=None):
        self.pause(robot, reason)
        for room in self.rooms.values():
            if room.owner == robot.id:
                room.owner = None
                self.world.stats["room_tasks_released"] += 1

    def refresh(self, known, robots, tasks, rescued, now):
        w = self.world
        positions = tuple(r.position for r in robots if r.operational and r.position in known.adjacency)
        positions = positions or w.blueprint.entrances
        if w.r6 and current_trace.get() is None:
            components = known.graph.weak_component_labels() if any(
                cell in known.adjacency for cell in positions) else {}
            groups = frozenset(components[cell] for cell in positions if cell in components)
            access_key = known.structural_revision, groups
            if access_key != self.access_key:
                self.access_key = access_key
                group_at = components.get
                self.structural_access = {
                    room.name: any(group_at(cell) in groups for cell in room.cells)
                    for room in self.rooms.values()
                }
        else:
            self.refresh_structural_access(known, positions)
        waiting = Counter()
        assigned = set()
        for key, victim in tasks.items():
            if key in rescued:
                continue
            # The task's original cell becomes public at detection. Preserve its room obligation
            # through an escort or a release in a different corridor or room.
            names = {self.room_at[cell].name for cell in (key, victim.position) if cell in self.room_at}
            waiting.update(names)
            if victim.owner:
                assigned.update(names)
        for room in self.rooms.values():
            room.pending = waiting[room.name]
            self.update_coverage(room, known)
            room.accessibility = "possible" if self.structural_access[room.name] else "inaccessible"
            if w.r45 and room.name in self.permanently_inaccessible:
                room.accessibility = "confirmed inaccessible"
                room.state = RoomState.CONFIRMED_INACCESSIBLE
            elif not room.needs_entry and not room.remaining and not room.pending:
                room.state = RoomState.CLEARED
                room.reinspection_reason = None
                if self.claims.get(room.owner) == room.name:
                    self.pause(w.robots_by_id[room.owner])
                room.owner = None
            elif w.r45 and room.accessibility == "inaccessible":
                room.state = RoomState.CURRENTLY_INACCESSIBLE
            elif room.pending:
                room.state = RoomState.RESCUE_IN_PROGRESS if room.name in assigned else RoomState.VICTIM_DETECTED
            elif room.accessibility == "inaccessible":
                room.state = RoomState.CURRENTLY_INACCESSIBLE
            elif room.reinspection_reason:
                room.state = RoomState.REINSPECTION_REQUIRED
            elif room.first_entry is not None or room.verified:
                room.state = RoomState.SEARCHING
            else:
                room.state = RoomState.ASSIGNED if room.owner else RoomState.UNEXPLORED

    def refresh_structural_access(self, known, positions):
        if self.world.r6:
            positions = tuple(sorted({cell for cell in positions if cell in known.adjacency
                                      and not known.graph.weakly_connected(positions[0], cell)} | {positions[0]}))
        access_key = known.structural_revision, positions
        if access_key != self.access_key:
            self.access_key = access_key
            self.structural_access = {room.name: any(
                known.graph.weakly_connected(origin, cell)
                for cell in room.cells if cell in known.adjacency for origin in positions
            ) for room in self.rooms.values()}

    @staticmethod
    def update_coverage(room, known):
        room.remaining = {cell for cell in room.cells if (
            (report := known.cells.get(cell)) is None or report.tick < room.since
            or report.blocked or not isinstance(known, ProtectedNavigation) and report.severity >= UNSAFE_SEVERITY
        )}
        room.verified = len(room.cells) - len(room.remaining)

    def can_search(self, robot, room):
        return room.owner in (robot.id, None)

    def search_tier(self, robot, room):
        return (0 if room.owner == robot.id else 1) + 2 * (room.floor not in robot.floors)

    def take_room(self, robot, room):
        if room.owner is None:
            room.owner = robot.id
            self.world.stats["room_tasks_reassigned"] += 1
            self.world.log(f"{robot.id} accepted unfinished search of {room.name}")

    def begin(self):
        self.idle.clear()
        self.deferred.clear()

    def _still_needed(self, robot, goal):
        if robot.id in self.access_probes:
            watched, stamped = self.access_probes[robot.id]
            return self.world.knowledge.cells[watched].tick == stamped
        room = self.rooms.get(self.claims.get(robot.id))
        if room is not None:
            return room.owner == robot.id and (room.needs_entry or goal in room.remaining)
        report = self.world.knowledge.cells.get(goal) if goal is not None else None
        return goal is not None and (report is None or self.search_epoch is not None and report.tick < self.search_epoch)

    def scout(self, robot):
        w = self.world
        known = w.robot_map
        goal = self.frontiers.get(robot.id)
        if (goal is not None and self._still_needed(robot, goal) and len(robot.route) > 1
                and robot.route[-1] == goal and robot.waits < 4
                and w.robot_planner.valid(robot.route, w.robot_planner.obstacles(robot.position))):
            return
        self.pause(robot)
        robot.route = []
        other = set(self.frontiers.values())
        signature = (robot.position, known.graph.revision, known.forecast_revision, known.observation_revision,
                     w.robot_planner.obstacles(robot.position), frozenset(other),
                     tuple((r.owner, r.verified, r.since, r.needs_entry) for r in self.rooms.values()))
        if w.r45:
            signature += (tuple((other.id, other.waits >= 5, other.operational, other.task is not None,
                                 other.id in w.service.requests) for other in w.robots),
                          w.steps//8 if any(room.state == RoomState.CURRENTLY_INACCESSIBLE
                                           for room in self.rooms.values()) else None)
        if w.r46:
            signature += (tuple((room.name,w.steps-room.last_update >= 16) for room in self.rooms.values()),)
        if self.no_frontier.get(robot.id) == signature:
            self.idle.add(robot.id)
            return
        self.no_frontier.pop(robot.id, None)
        tree = w.robot_planner.arrivals(robot.position, robot=robot, purpose="room search")
        best = best_key = None
        min_tier = inf
        releasable = []
        distances = tree.distances
        deadline = w.knowledge.deadlines.get
        adjacency = known.adjacency
        now = w.steps
        for room in self.rooms.values():
            if (room.state in (RoomState.CLEARED, RoomState.CONFIRMED_INACCESSIBLE)
                    or room.accessibility == "inaccessible" and not w.r45
                    or not self.can_search(robot, room)):
                continue
            candidates = room.cells if room.needs_entry else room.remaining
            viable = (candidates & distances.keys()) - other - {robot.position}
            if not viable:
                if room.owner == robot.id and candidates:
                    releasable.append(room)
                continue
            # Prefer own designated work. Share remote work only if no closer role is feasible.
            tier = self.search_tier(robot, room)
            min_tier = min(min_tier, tier)
            remaining = room.remaining
            stamp = self.frontier_counts.get(room.name)
            if stamp is None or stamp[0] != known.graph.revision or stamp[1] is not remaining:
                stamp = self.frontier_counts[room.name] = (known.graph.revision, remaining, {})
            uncertainty_at = stamp[2]
            for cell in viable:
                eta = distances[cell]
                slack = deadline(cell, inf) - now - eta
                uncertainty = uncertainty_at.get(cell)
                if uncertainty is None:
                    uncertainty = sum(peer in remaining for peer in adjacency[cell])
                    uncertainty_at[cell] = uncertainty
                if w.flood_emergency:
                    pressure = max(0, min(18, 28 - slack))
                    # Preserve a buffer on a tight approach while preferring a reachable low-floor room.
                    tight_penalty = 0 if w.r6 else .9 * max(0, 12 - slack)
                    cost = eta + 6*tier + 4*room.floor - .45*pressure + tight_penalty - .5*uncertainty
                    key = cost, eta, cell
                else:
                    risk = .4 * max(0, 10 - slack)
                    cost = eta - .5 * uncertainty + (risk if w.r4 else -risk)
                    key = tier, cost, eta, cell
                if best_key is None or key < best_key:
                    best_key, best = key, (eta, cell, room)
        if not tree.complete and (best is None or not (w.flood_emergency or w.r45) and min_tier > 0):
            self.deferred.add(robot.id)
            w.stats["deferred_scouts"] += 1
            w.note(robot, "Search deferred by the current planning budget")
            return
        if tree.complete:
            for room in releasable:
                room.owner = None
                w.stats["room_tasks_released"] += 1
                w.log(f"{robot.id} released {room.name}; no forecast-safe search target from current position")
        if best is not None:
            # Emergency search can use another floor team's feasible frontier before water arrives.
            eta, goal, room = best
            self.take_room(robot, room)
            self.claims[robot.id] = room.name
            if w.r45:
                room.last_search_tick = w.steps
            duty = "Enter and inspect" if room.needs_entry else "Reinspect" if room.reinspection_reason else "Inspect"
            w.note(robot, f"{duty} {room.name}; {len(room.remaining)} uncertain cells; {eta} moves")
        else:
            common = self.common - known.cells.keys()
            if self.search_epoch is not None and len(w.detected) < w.expected_victims:
                common |= {cell for cell in self.common & known.cells.keys()
                           if known.cells[cell].tick < self.search_epoch}
            viable = (common & tree.distances.keys()) - other - {robot.position}
            if viable:
                goal = min(viable, key=lambda cell: (
                    5*cell[0] + tree.distances[cell] if w.flood_emergency else cell[0] not in robot.floors,
                    tree.distances[cell], cell))
                w.note(robot, f"Verify common-area cell {goal}")
            else:
                goal = self._access_probe(robot, tree, other) if w.r45 else None
                if goal is None:
                    self.idle.add(robot.id)
                    if not releasable:
                        self.no_frontier[robot.id] = signature
                    return
        self.frontiers[robot.id] = goal
        # A cached weighted result is accepted only after revalidation and within a small detour.
        fallback = tree.route(goal)
        if w.r45:
            chosen = w.robot_planner.choose(robot, fallback,
                                      purpose="room search" if best is not None else "common-area search",
                                      reference_provenance=tree.provenance,
                                      assess=lambda path: (
                                          (not (w.r47 and w.flood_emergency) or len(path) <= len(fallback) + 4)
                                          and w.service.route_energy(path) + w.config.energy_safety_margin
                                          <= w.usable_energy(robot)))
            robot.route = list(chosen)
        else:
            result = w.robot_planner.query(robot, robot.position, goal)
            robot.route = list(result.path if result.path and len(result.path) <= len(fallback) + 4 else fallback)
        robot.route_revision = known.graph.revision

    def _access_probe(self, robot, tree, occupied_goals):
        """Reobserve stale blocked doors from a reachable neighbor on the outside."""
        w = self.world
        known = w.knowledge
        options = []
        for room in self.rooms.values():
            if room.state != RoomState.CURRENTLY_INACCESSIBLE:
                continue
            for door, approach in self.room_approaches[room.name]:
                report = known.cells.get(door)
                if (report is None or not report.blocked or report.severity >= UNSAFE_SEVERITY
                        or w.steps-report.tick < 8 or approach in occupied_goals or approach == robot.position
                        or approach not in tree.distances):
                    continue
                options.append((tree.distances[approach], report.tick, door, approach, room.name))
        if not options:
            return None
        _, stamped, door, approach, name = min(options)
        self.access_probes[robot.id] = (door, stamped)
        w.note(robot, f"Rechecking observed access to {name} from {approach}")
        w.stats["door_rechecks"] += 1
        return approach

    def active_room_searches(self):
        w = self.world
        return {name for robot_id, name in self.claims.items()
                     if (robot := w.robots_by_id[robot_id]).operational and robot.task is None
                     and not robot.recalling and not robot.withdrawn and robot_id not in w.service.requests}

    def room_summary(self):
        searching = self.active_room_searches()
        rooms = self.rooms.values()
        confirmed = sum(room.state == RoomState.CONFIRMED_INACCESSIBLE for room in rooms)
        temporary = sum(room.state == RoomState.CURRENTLY_INACCESSIBLE for room in rooms)
        return dict(total=len(rooms), entered=sum(room.first_entry is not None for room in rooms),
                    searching=len(searching), cleared=sum(room.state == RoomState.CLEARED for room in rooms),
                    unsearched=sum(room.interior_scan is None for room in rooms),
                    inaccessible=confirmed+temporary, temporarily_inaccessible=temporary,
                    **(dict(fully_inspected=sum(not room.needs_entry and not room.remaining for room in rooms),
                            awaiting_access=confirmed+temporary) if self.world.r6 else {}),
                    confirmed_inaccessible=confirmed,
                    reinspection=sum(bool(room.reinspection_reason) and room.state != RoomState.CLEARED for room in rooms),
                    unverified=sum(room.needs_entry or bool(room.remaining) for room in rooms))

    def exhausted(self, active, progress):
        w = self.world
        eligible = {robot.id for robot in active if not robot.recalling}
        # Any current rescue, unfinished search, or deferred work keeps the mission open.
        if not eligible or eligible - self.idle or self.deferred or any(r.task is not None for r in active):
            self.idle_since = None
            return False
        epoch = (w.knowledge.structural_revision, w.knowledge.forecast_revision, progress,
                 tuple(sorted(eligible)), w.table.revision if w.table.cells else None)
        if self.idle_since is None or epoch != self.idle_epoch:
            self.idle_epoch, self.idle_since = epoch, w.steps
        return w.steps - self.idle_since >= 15

