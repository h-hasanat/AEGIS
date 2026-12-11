"""R1.1 floor teams, staged exterior intake and finite backup recovery."""
from collections import Counter, deque
from dataclasses import dataclass

from aegis_simulation_building import UNSAFE_SEVERITY
from aegis_simulation_field_f4 import F4Rescue
from aegis_simulation_field_r1 import R1Coordinator
from aegis_simulation_field_work import RoomState, floor_order
from aegis_simulation_scheduling import priority


@dataclass(frozen=True)
class FloorFleet:
    primaries: tuple
    backups: tuple
    pads: tuple


def floor_fleet(blueprint, settings):
    floors = blueprint.floors
    if settings.fleet_profile == "teams":
        primaries = floor_order([3] * floors)
        backups = floor_order([settings.backups_per_floor] * floors)
    else:
        primaries = [i % floors for i in range(settings.primary)]
        count = settings.backups if settings.backups is not None else min(3, floors)
        backups = [i % floors for i in range(count)]
    if not blueprint.entrances:
        raise ValueError("Place a ground-floor entrance before staging the fleet.")
    try:
        pads = blueprint.deployment(len(primaries) + len(backups))
    except ValueError as error:
        raise ValueError(f"External staging requires {len(primaries) + len(backups)} distinct pads "
                         f"for {len(primaries)} primaries and {len(backups)} backups.") from error
    return FloorFleet(tuple(primaries), tuple(backups), tuple(pads))


def floor_distances(adjacency, source):
    """Blueprint-only shortest travel estimates within a single occupied floor."""
    distances = {source: 0}
    pending = deque([source])
    while pending:
        cell = pending.popleft()
        for neighbor in adjacency[cell]:
            if neighbor[0] == source[0] and neighbor not in distances:
                distances[neighbor] = distances[cell] + 1
                pending.append(neighbor)
    return distances


class FloorTeamCoordinator(R1Coordinator):
    def __init__(self, world):
        super().__init__(world)
        self.dirty = set(self.rooms)
        self.room_signatures = {}
        self.relief_since = {}
        self.failed_rooms = {}
        self.intake_goals = {}
        self.intake_retry = {}
        self.backup_review_since = {}
        self.backup_grace = None
        self.entrance_for = {}
        self.admit_at = {}
        queue = Counter()
        for unit in world.robots:
            gate = min(world.blueprint.entrances,
                       key=lambda g: (world.knowledge._heuristic(unit.home, world.blueprint.apron(g, 1)), g))
            self.entrance_for[unit.id] = gate
            self.admit_at[unit.id] = 2 * queue[gate]
            queue[gate] += 1
            if self.admit_at[unit.id]:
                unit.state = "QUEUED"

    def allocate_rooms(self):
        w = self.world
        base = w.blueprint
        anchors = {}
        for room in self.rooms.values():
            if not room.cells:
                continue
            boundary = {cell for cell in room.cells if any(p not in room.cells for p in base.adjacency[cell])}
            center = tuple(sum(cell[i] for cell in room.cells) // len(room.cells) for i in range(3))
            anchors[room.name] = min(boundary or room.cells, key=lambda cell: (
                cell not in base.doors, w.knowledge._heuristic(cell, center), cell))
        maps = {name: floor_distances(base.adjacency, anchor) for name, anchor in anchors.items()}
        loads = Counter()
        previous = {}
        gates = {floor: tuple(sorted(base.entrances if floor == 0 else
                        {b for a, b in base.vertical if b[0] == floor and a[0] < floor}))
                 for floor in range(base.floors)}
        for room in sorted((r for r in self.rooms.values() if r.name in anchors),
                           key=lambda r: (r.floor, -len(r.cells), anchors[r.name])):
            team = [unit for unit in w.robots if room.floor in unit.floors] or w.robots

            def travel(unit):
                anchor = previous.get(unit.id)
                entry = gates[room.floor]
                points = (anchor,) if anchor is not None and anchor[0] == room.floor else entry
                return min((maps[room.name].get(p, base.width + base.height) for p in points), default=0)

            unit = min(team, key=lambda r: (loads[r.id] + .35 * travel(r), r.id))
            loads[unit.id] += 3 + len(room.cells) / 7 + .35 * travel(unit)
            previous[unit.id] = anchors[room.name]
            room.owner = unit.id
            if room.floor not in unit.floors:
                w.log(f"{room.name} assigned to {unit.id}; experimental fleet has no designated primary on that floor")

    def observed(self, cell, previous, current):
        room = self.room_at.get(cell)
        if room is None:
            return
        if (previous is None or previous.blocked != current.blocked
                or not self.world.r6 and (previous.severity >= UNSAFE_SEVERITY) != (current.severity >= UNSAFE_SEVERITY)
                or previous.tick < room.since <= current.tick):
            self.dirty.add(room.name)

    def reinspection(self, cell, tick, reason=None):
        super().reinspection(cell, tick, reason)
        if (room := self.room_at.get(cell)) is not None:
            self.dirty.add(room.name)

    def update_coverage(self, room, known):
        if room.name in self.dirty:
            super().update_coverage(room, known)
            self.dirty.discard(room.name)
            self.world.stats["room_coverage_updates"] += 1

    def refresh(self, known, robots, tasks, rescued, now):
        super().refresh(known, robots, tasks, rescued, now)
        self.update_room_timestamps(now)

    def update_room_timestamps(self, now):
        for room in self.rooms.values():
            signature = (room.owner, room.first_entry, room.needs_entry, room.verified,
                         room.accessibility, room.state, room.pending, room.reinspection_reason)
            previous = self.room_signatures.get(room.name)
            if previous != signature:
                self.room_signatures[room.name] = signature
                room.last_update = now
                recorder = getattr(self.world, "route_tracer", None)
                if getattr(recorder, "automatic", False):
                    if room.owner and (previous is None or room.owner != previous[0]):
                        recorder.log(now, f"{room.name} assigned to {room.owner}")
                    if not room.needs_entry and not room.remaining and (previous is None or
                                                                        previous[2] or previous[3] != room.verified):
                        recorder.log(now, f"{room.name} fully inspected")

    def release(self, robot, reason=None):
        w = self.world
        self.intake_goals.pop(robot.id, None)
        self.intake_retry.pop(robot.id, None)
        rescue = robot.task is not None and reason and reason.startswith("Assigned rescue")
        charging = w.r4 and reason and reason.startswith("Returning for external charging")
        if not robot.recalling and (rescue or charging):
            self.pause(robot, reason)
            self.relief_since[robot.id] = w.steps
            return
        super().release(robot, reason)
        self.relief_since.pop(robot.id, None)

    def on_primary_failure(self, robot):
        if not robot.reserve:
            for room in self.rooms.values():
                if room.owner == robot.id and room.state != RoomState.CLEARED:
                    self.failed_rooms[room.name] = self.world.steps

    def can_search(self, robot, room):
        if self.world.r2 and self.world.service.room_blocked(robot, room):
            return False
        if super().can_search(robot, room):
            return True
        w = self.world
        owner = w.robots_by_id[room.owner]
        paused = self.relief_since.get(owner.id)
        serving = w.r4 and owner.id in w.service.requests
        if w.r45:
            if not owner.operational or owner.withdrawn or owner.sheltered or owner.recalling:
                return True
            if self.claims.get(owner.id) == room.name:
                if w.r46 and robot.position[0] == room.floor and w.steps-room.last_update >= 16:
                    # Movement alone is not inspection progress. A nearer floor teammate
                    # may bid for a stale claim; scout still proves a safe physical route.
                    nearest=lambda unit: min(w.care.earliest(unit.position,cell) for cell in room.cells)
                    if nearest(robot) < nearest(owner):
                        return True
                return owner.waits >= 5 and robot.position[0] == room.floor
            else:
                age = w.steps - (room.last_search_tick or 0)
                if owner.task is not None or serving:
                    return age >= (3 if room.floor in robot.floors else 6)
                return age >= (8 if room.floor in robot.floors else 14)
        if paused is None or (owner.task is None and not serving):
            return False
        elapsed = w.steps - paused
        if room.floor in robot.floors:
            return elapsed >= 8
        return elapsed >= 16 and not any(room.floor in r.floors and w.care.available(r) for r in w.robots)

    def take_room(self, robot, room):
        owner = room.owner
        super().take_room(robot, room)
        if owner not in (None, robot.id):
            room.owner = robot.id
            self.world.stats["room_tasks_reassigned"] += 1
            if self.world.r45:
                previous = self.world.robots_by_id[owner]
                if self.claims.get(owner) == room.name:
                    self.pause(previous)
                    previous.route = []
                self.world.log(f"{robot.id} took over unfinished {room.name} from {owner}")
            elif self.world.r4 and owner in self.world.service.requests:
                self.world.log(f"{robot.id} took over {room.name} while {owner} is recharging")
            else:
                self.world.log(f"{robot.id} took over {room.name} while {owner} is handling a rescue")
        self.failed_rooms.pop(room.name, None)

    def search_tier(self, robot, room):
        base = super().search_tier(robot, room)
        return base if room.owner in (None, robot.id) else base + 1

    def queued(self, robot):
        return not robot.entered and self.world.steps < self.admit_at.get(robot.id, 0)

    def intake(self, robot):
        """Stage primaries on actual exterior pads and route them to occupied floors."""
        w = self.world
        if robot.reserve or robot.id in self.designated_arrival:
            return False
        if self.queued(robot):
            robot.route = []
            robot.state = "QUEUED"
            return True
        known = w.robot_map
        goal = self.intake_goals.get(robot.id)
        if (len(robot.route) > 1 and goal == robot.route[-1] and robot.waits < 4
                and w.robot_planner.valid(robot.route, w.robot_planner.obstacles(robot.position))):
            return True
        stamp = (robot.position, known.graph.revision, known.forecast_revision,
                 w.robot_planner.obstacles(robot.position))
        if self.intake_retry.get(robot.id) == stamp:
            return False
        tree = w.robot_planner.arrivals(robot.position, robot=robot, purpose="floor intake")
        floor = next(iter(robot.floors))
        if not robot.entered and robot.position in w.blueprint.exterior:
            preferred = self.entrance_for[robot.id]
            allowed = [preferred] if preferred in tree.distances else [
                g for g in w.blueprint.entrances if g in tree.distances]
        else:
            allowed = [cell for cell in tree.distances if cell[0] == floor
                       and cell in w.blueprint.indoor and cell != robot.position]
        if not allowed:
            self.intake_goals.pop(robot.id, None)
            if not tree.complete:
                self.deferred.add(robot.id)
                w.note(robot, f"Floor {floor+1} intake route deferred by planning budget")
                return True
            self.intake_retry[robot.id] = stamp
            w.note(robot, f"No current safe route to designated floor {floor+1}; reviewing reachable duties")
            return False
        goal = min(allowed, key=lambda cell: (tree.distances[cell], cell in self.room_at, cell))
        fallback = tree.route(goal)
        if w.r45:
            fallback = w.robot_planner.choose(robot, fallback, purpose="floor intake",
                                        reference_provenance=tree.provenance, assess=lambda path: (
                                            (not (w.r49 and w.flood_emergency) or len(path) <= len(fallback) + 2)
                                            and w.service.route_energy(path) + w.config.energy_safety_margin
                                            <= w.usable_energy(robot)))
        elif robot.waits >= 4:
            alternative = w.robot_planner.query(robot, robot.position, goal, traffic=True)
            if alternative.path and len(alternative.path) <= len(fallback) + 5:
                fallback = alternative.path
        self.intake_goals[robot.id] = goal
        robot.route = list(fallback)
        robot.route_revision = known.graph.revision
        w.note(robot, f"Ground intake to designated floor {floor+1}")
        return True

    def waiting_backups(self):
        return [r for r in self.world.reserves if r.operational and not r.deployed]

    def dispatch(self, robot, reason):
        w = self.world
        robot.deployed = True
        robot.deployment_reason = reason
        gate = next((cell for cell in robot.route if cell in w.blueprint.entrances), None)
        if gate is not None:
            self.entrance_for[robot.id] = gate
        w.robots.append(robot)
        w.stats["backup_deployments"] += 1
        w.note(robot, reason)

    def recover_victims(self, keys):
        w = self.world
        for key in sorted(keys, key=lambda k: (-priority(w, w.detected[k]), w.detected[k].id)):
            backups = self.waiting_backups()
            if not backups:
                break
            task = w.detected[key]
            floor = task.position[0]
            deadline = w.safe_until(task.position)
            candidates = [r for r in w.robots if not r.reserve and r.operational
                          and not r.withdrawn and not r.recalling]
            first = self.backup_review_since.setdefault(key, w.steps)
            # A nearly finished escort may free a primary within the same bounded review.
            nearing_delivery = any(r.group and 0 < len(r.route) <= 5 and
                                   w.steps + len(r.route) + w.knowledge._heuristic(r.position, task.position) + 6 < deadline
                                   and w.knowledge.graph.weakly_connected(r.position, task.position)
                                   for r in candidates)
            reviews = dict(w.care.primary_reviews.get(key, {}))
            for robot in w.care.bidders(candidates, task):
                if robot.id not in reviews and w.care.available(robot):
                    plan, reason = w.care.evaluate(robot, [key])
                    reviews[robot.id] = (robot, plan, reason)
            if any(plan and not robot.task for robot, plan, _ in reviews.values()):
                continue
            temporary = any(reason in w.care.transient for _, _, reason in reviews.values())
            if (temporary or nearing_delivery) and w.steps - first < 6 and deadline > w.steps + 10:
                continue
            for tier in (True, False):
                feasible = []
                for robot in backups:
                    if (floor in robot.floors) != tier:
                        continue
                    plan, _ = w.care.evaluate(robot, [key])
                    if plan:
                        feasible.append((plan.eta + .15 * plan.weight, robot.id, robot, plan))
                if feasible:
                    _, _, robot, plan = min(feasible)
                    if w.care.take(robot, key, plan):
                        support = "Designated backup" if tier else "Alternate backup"
                        self.dispatch(robot, f"{support} deployed for {task.id}; no available primary itinerary")
                    break

    def recover_rooms(self):
        """Consider a finite exterior replacement only for lost, feasible unfinished work."""
        w = self.world
        backups = self.waiting_backups()
        if not backups:
            return
        eligible_rooms = []
        if w.r45:
            if not any(r.operational and not (r.recalling or r.withdrawn or r.sheltered) for r in w.robots):
                for room in w.rooms.values():
                    if room.state not in (RoomState.CLEARED, RoomState.CONFIRMED_INACCESSIBLE):
                        room.owner = None
                        self.failed_rooms.setdefault(room.name, w.steps-6)
        for name, lost_tick in list(self.failed_rooms.items()):
            room = self.rooms[name]
            if room.owner or room.state == RoomState.CLEARED or not (room.needs_entry or room.remaining):
                self.failed_rooms.pop(name)
            elif w.steps - lost_tick >= 6 and room.accessibility != "inaccessible":
                eligible_rooms.append((room, lost_tick))
        for room, lost_tick in eligible_rooms[:2]:
            self.failed_rooms[room.name] = self.failed_rooms.pop(room.name)
            eligible = [r for r in w.robots if not r.reserve and r.operational and not r.withdrawn and not r.recalling]
            eligible.sort(key=lambda r: (room.floor not in r.floors, r.id))
            if any(r.task is not None and room.floor in r.floors for r in eligible):
                if w.steps - lost_tick < 12:
                    continue
            targets = room.cells if room.needs_entry else room.remaining
            defer = False
            for robot in eligible:
                if not w.care.available(robot):
                    continue
                tree = w.robot_planner.arrivals(robot.position, robot=robot, purpose="backup deployment")
                if targets & tree.distances.keys():
                    defer = True
                    break
                if not tree.complete and w.steps - lost_tick < 12:
                    defer = True
                    break
            if defer:
                continue
            for robot in sorted(backups, key=lambda r: (room.floor not in r.floors, r.id)):
                tree = w.robot_planner.arrivals(robot.position, robot=robot, purpose="backup deployment")
                available = targets & tree.distances.keys()
                if not available:
                    continue
                goal = min(available, key=lambda c: (tree.distances[c], c))
                path = tree.route(goal)
                margin = w.config.energy_safety_margin if w.r2 else 4
                if 2 * w._withdrawal_energy(path) + margin > robot.power.usable:
                    continue
                self.take_room(robot, room)
                self.claims[robot.id] = room.name
                self.frontiers[robot.id] = goal
                if w.r45:
                    path = w.robot_planner.choose(robot, path, purpose="backup room inspection",
                                                assess=lambda route: 2*w._withdrawal_energy(route)+margin <= robot.power.usable)
                robot.route = list(path)
                self.dispatch(robot, f"Backup deployed to inspect {room.name} after primary failure")
                return

    def allow_recovery(self):
        w = self.world
        remaining = any(not person.owner and key not in w.managed_people
                        for key, person in w.detected.items())
        rooms_need_backup = w.r45 and any(room.state not in (RoomState.CLEARED, RoomState.CONFIRMED_INACCESSIBLE)
                                           for room in w.rooms.values())
        if not self.waiting_backups() or not (remaining or self.failed_rooms or rooms_need_backup):
            return False
        if self.backup_grace is None:
            self.backup_grace = w.steps
        return w.steps - self.backup_grace < 15

    def floor_summary(self, floor):
        w = self.world
        designated = [r for r in w.fleet if floor in r.floors]
        physical = [r for r in w.fleet if not r.destroyed and r.position[0] == floor
                    and r.position not in w.blueprint.exterior]
        victims = {k for k in w.detected if k[0] == floor}
        return dict(floor=floor, primaries=sum(not r.reserve for r in designated), present=len(physical),
                    escorting_away=sum(bool(r.group) and r not in physical for r in designated),
                    backups=sum(r.reserve for r in designated),
                    standby=sum(r.reserve and r.operational and not r.deployed for r in designated),
                    detected=len(victims), ground=len(victims & w.evacuated), rooftop=len(victims & w.protected),
                    air=len(victims & w.air_evacuated), unresolved=len(victims - w.completed_people))


class FloorTeamRescue(F4Rescue):
    def __init__(self, world):
        super().__init__(world)
        self.primary_reviews = {}

    def available(self, robot):
        w = self.world
        return (super().available(robot) and not w.coordinator.queued(robot)
                and (not w.r2 or not robot.sheltered and robot.id not in w.service.requests))

    def assign(self):
        self.primary_reviews.clear()
        super().assign()

    def bidders(self, group, task):
        floor = task.position[0]
        return sorted(group, key=lambda r: (floor not in r.floors,
                      self.world.knowledge._heuristic(r.position, task.position), r.id))

    def bid_plan(self, robot, key):
        plan, reason = self.evaluate(robot, [key])
        if not robot.reserve:
            self.primary_reviews.setdefault(key, {})[robot.id] = (robot, plan, reason)
        return plan
