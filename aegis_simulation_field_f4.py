"""F4 room coordination and feasibility-first matching inputs."""
from math import inf

from aegis_navigation_instrumentation import current_trace, planning_actor
from aegis_navigation_field_planner import RouteStatus
from aegis_navigation_search import Algorithm
from aegis_simulation_evacuation_policy import Destination
from aegis_simulation_disasters import Scenario
from aegis_simulation_field_power import ASSIST_ENERGY
from aegis_simulation_field_rescue import FieldPlan, FieldRescue
from aegis_simulation_field_work import FloorCoordinator, RoomState


class F4Coordinator:
    def __init__(self, world):
        self.world = world
        self.floors = FloorCoordinator(world.blueprint)
        self.frontiers = {}

    def release(self, robot):
        self.frontiers.pop(robot.id, None)
        self.floors.release(robot)

    def scout(self, robot):
        world, known = self.world, self.world.knowledge
        name = self.floors.claims.get(robot.id)
        current = self.floors.rooms.get(name)
        if current is not None and current.state == RoomState.CLEARED:
            self.release(robot)
            current = None
        forbidden = world.planner.obstacles(robot.position)
        goal = self.frontiers.get(robot.id)
        useful = goal is not None and (goal not in known.cells or
                                        (current is not None and known.cells[goal].tick < current.since))
        if (useful and robot.route and goal == robot.route[-1] and robot.waits < 4
                and world.planner.valid(robot.route, forbidden)):
            return

        arrivals = world.planner.arrivals(robot.position)
        if not arrivals.complete and len(arrivals.distances) <= 1:
            world.stats["deferred_scouts"] += 1
            return
        self.frontiers.pop(robot.id, None)
        other_goals = {cell for owner, cell in self.frontiers.items()
                       if owner != robot.id and world.care.available(world.robots_by_id[owner])}
        region_distances = self.floors.distances(robot.position, world.hierarchical)
        room_owners = self.floors.graph.owner
        options = []
        claimed_cells = set()
        for room in self.floors.rooms.values():
            if room.owner not in (None, robot.id):
                claimed_cells.update(room.cells)
                continue
            if room.state == RoomState.CLEARED:
                continue
            candidates = [cell for cell in room.cells if cell in arrivals.distances and cell != robot.position
                          and cell not in other_goals and
                          (cell not in known.cells or known.cells[cell].tick < room.since)]
            for cell in candidates:
                distance = arrivals.distances[cell]
                rdist = region_distances.get(room_owners.get(cell), 0) if world.hierarchical else 0
                slack = known.safe_until(cell) - world.steps - distance
                urgency = max(0, 12 - slack) * .65
                unseen_neighbors = sum(n not in known.cells for n in known.adjacency[cell])
                score = (distance + .6 * rdist - urgency - 1.25 * unseen_neighbors
                         + (0 if room.floor in robot.floors else 5) - (2 if room is current else 0))
                options.append((score, distance, cell, room))
        # Every retained goal is an actual unverified cell. Common cells are equally required.
        room_options = {cell for _, _, cell, _ in options}
        for cell in world.blueprint.indoor - known.cells.keys() - claimed_cells - other_goals - room_options:
            if cell == robot.position or cell not in arrivals.distances:
                continue
            distance = arrivals.distances[cell]
            options.append((distance + 3, distance, cell, None))
        if not options:
            if not arrivals.complete:
                world.stats["deferred_scouts"] += 1
            self.release(robot)
            robot.route = []
            return
        _, distance, destination, room = min(options, key=lambda row: row[:3])
        if room is not None:
            if self.floors.claim(robot, room):
                if room.floor not in robot.floors:
                    previous = sorted(robot.floors)
                    robot.floors = {room.floor}
                    world.log(f"{robot.id} redistributed unfinished search from {previous} to floor {room.floor+1}")
                world.note(robot, f"Search {room.name}: {len(room.cells)-room.verified} cells need verification; "
                                 f"observed safe route {distance} moves")
        else:
            self.floors.release(robot)
            world.note(robot, f"Verify shared frontier at {destination}; {distance} observed reachable moves")
        self.frontiers[robot.id] = destination
        result = world.planner.query(robot, robot.position, destination)
        route = result.path if result.path and len(result.path) <= distance + 6 else arrivals.route(destination)
        robot.route = list(route)
        robot.route_revision = known.graph.revision


class F4Rescue(FieldRescue):
    transient = {RouteStatus.DEFERRED.value, RouteStatus.BLOCKED.value}

    def __init__(self, world):
        super().__init__(world)
        self.last_rejection = {}
        self.review_detail = {}
        self.cached_review_detail = {}
        self._upper_zone_revision = None
        self._upper_zones = {}

    def evaluate(self, robot, keys, *, active=False):
        world = self.world
        recorder = getattr(world, "route_tracer", None)
        if not getattr(recorder, "automatic", False):
            return self._review_itinerary(robot, keys, active)
        first = world.detected[keys[0]] if keys else None
        objective = "victim escort feasibility" if active else "victim approach feasibility"
        with planning_actor(world, robot, objective, victim=first.id if first else None):
            with world.planner.inspect(robot, objective, target=first.position if first else None,
                                       independent=True) as trace:
                plan, reason = self._review_itinerary(robot, keys, active)
                if trace and plan is not None:
                    trace.note("itinerary", path=plan.escort, approach=plan.approach, destination=plan.exit,
                               required_energy=plan.energy, usable_energy=world.usable_energy(robot),
                               estimated_rescue_duration=plan.eta, arrival_tick=world.steps+plan.eta,
                               safety_slack=plan.slack, human_traversable=True, weight=plan.weight)
                    trace.adopted(None, (), None, "itinerary feasible")
                elif trace:
                    trace.reject_route(reason or "No itinerary established", human_traversable=None)
                    trace.adopted(None, (), None, reason or "No itinerary established")
                return plan, reason

    def _review_itinerary(self, robot, keys, active):
        world = self.world
        people = [world.detected[key] for key in keys]
        explained = getattr(world, "r62", False)
        self.review_detail = {}
        if not people or any(person.position not in world.knowledge.adjacency for person in people):
            if explained and people:
                if any(person.position not in world.robot_map.adjacency for person in people):
                    return None, "Observed victim cell is structurally obstructed"
                return None, "Observed victim cell is unsafe for a human convoy"
            return None, RouteStatus.UNREACHABLE.value
        if len(people) > 1 and any(person.mobility != "mobile" for person in people):
            return None, "group requires compatible mobile victims"
        if self.cache_tick != world.steps:
            self.route_cache.clear()
            self.cached_review_detail.clear()
            self.cached_review_request = {}
            self.cache_tick = world.steps
        cache_key = (robot.id, robot.position, tuple(keys), tuple((p.position, p.mobility) for p in people),
                     active, world.knowledge.graph.revision, world.knowledge.forecast_revision,
                     world.table.revision, world.usable_energy(robot), self.reserved_roof(robot),
                     frozenset(world.known_people()), world.service.revision if world.r2 else None,
                     world.air.revision if world.r3 else None)
        if cache_key in self.route_cache:
            world.stats["itinerary_cache_hits"] += 1
            self.review_detail = self.cached_review_detail.get(cache_key, {}).copy()
            trace = current_trace.get()
            if getattr(trace, "archive", None):
                trace.note("cache_hit", reason="same-tick feasibility review",
                           original_request=getattr(self, "cached_review_request", {}).get(cache_key))
            return self.route_cache[cache_key]
        if world.r46 and world.planner.remaining <= 0:
            return None, RouteStatus.DEFERRED.value
        with planning_actor(world, robot, "victim escort" if active else "victim approach",
                            victim=people[0].id):
            result = self._evaluate(robot, people, active)
        if result[1] not in self.transient:
            self.route_cache[cache_key] = result
            if explained:
                self.cached_review_detail[cache_key] = self.review_detail.copy()
            trace = current_trace.get()
            if getattr(trace, "archive", None):
                self.cached_review_request[cache_key] = trace.number
        key = robot.id, people[0].id
        if result[1] and self.last_rejection.get(key) != result[1]:
            self.last_rejection[key] = result[1]
            world.log(f"{robot.id} evaluated {people[0].id}. {result[1].capitalize()}")
        elif not result[1]:
            self.last_rejection.pop(key, None)
        return result

    def _evaluate(self, robot, people, active):
        world, planner = self.world, self.world.planner
        known = world.knowledge
        explained = getattr(world, "r62", False)
        covered = world.known_people()
        first = people[0].position
        adjacent = world.r46 and robot.position in known.adjacency[first] and robot.position[0] == first[0]
        if active or adjacent:
            approaches = [(robot.position,)]
            pending = False
        else:
            contacts = [p for p in known.adjacency[first] if p[0] == first[0] and p not in covered]
            tree = world.robot_planner.arrivals(robot.position, blocked=covered,
                                               goals=contacts if world.r65 and world.flood_emergency else None)
            approaches = [tree.route(point) for point in contacts if point in tree.distances]
            approaches.sort(key=lambda path: (len(path), path[-1]))
            pending = not tree.complete
            if not approaches:
                if pending:
                    return None, RouteStatus.DEFERRED.value
                if explained:
                    return None, "No accessible robot contact cell was found"
                return None, (RouteStatus.FORECAST if known.deadlines else RouteStatus.UNREACHABLE).value
        energy = world.usable_energy(robot)
        speed = max(1 if task.mobility == "mobile" else 2 for task in people)
        delayed_by_traffic = False
        energy_shortfall = False
        hazard_deadline = False
        air_rejection = None
        destinations = world.destinations or (Destination.GROUND, Destination.ROOF)
        upward = Destination.UPPER in destinations
        escort_blocked = covered | world.blueprint.roof_cells if world.r43 and not world.air.permitted else covered
        if world.flood_emergency:
            # Aircraft may arrive while the convoy is still moving. Keep the boarding tile free in advance.
            escort_blocked = escort_blocked | {world.air.pad}
        complete_options = []
        for destination in destinations:
            refuge = destination == Destination.ROOF
            intermediate = destination == Destination.UPPER
            if refuge:
                if pending and not world.r46:
                    return None, RouteStatus.DEFERRED.value
                if delayed_by_traffic and not world.r4:
                    return None, RouteStatus.BLOCKED.value
                if world.r3 and (not world.air.enabled or not world.air.pad_available):
                    air_rejection = ("Aircraft service unavailable" if not world.air.enabled else
                                     "Boarding pad reported unavailable")
                    continue
                if not world.blueprint.hatches or self.reserved_roof(robot) + len(people) > world.config.rooftop_capacity:
                    air_rejection = "No usable rooftop access or refuge capacity was observed"
                    continue
                if world.r46 and complete_options:
                    lower_bound = min(self.earliest(first, goal) for _, goal in self.destinations(True,len(people)))
                    lower_bound += world.config.helicopter_board_ticks + world.config.helicopter_outbound_ticks + world.config.helicopter_delivery_ticks
                    if min(plan.eta for plan in complete_options) <= lower_bound:
                        continue
            options = []
            targets = () if intermediate else self.destinations(refuge, len(people))
            for index, approach in enumerate(approaches[:4] if world.r5 else approaches[:3] if world.r46 else approaches):
                if index >= 3 and (options or planner.remaining <= 0):
                    pending |= not options
                    break
                start = approach[-1]
                delay = 0 if active else len(approach)
                if world.r4:
                    delay = (max(int(not robot.group), robot.next_step_tick-world.steps) if active
                             else len(approach))
                    if world.safe_until(first) <= world.steps+delay:
                        hazard_deadline = True
                        continue
                goals = None
                if not intermediate:
                    if world.r65:
                        goals = {goal for _, goal in targets if goal not in covered
                                 and known.graph.weakly_connected(start, goal)
                                 and .45 * (len(approach)-1 + self.earliest(start, goal)) < energy}
                        if not goals:
                            continue
                    elif not any(goal not in covered and known.graph.weakly_connected(start, goal)
                                 and .45 * (len(approach)-1 + self.earliest(start, goal)) < energy
                                 for _, goal in targets):
                        continue
                tree = planner.arrivals(start, blocked=escort_blocked, delay=delay, speed=speed, upward=upward,
                                        robot=robot, purpose="victim escort", goals=goals)
                pending |= not tree.complete
                choices = self._upper_targets(tree, first[0], len(people)) if intermediate else targets
                # The same convoy, departure and reservation state serve all
                # candidates from this approach. Full traces retain each replay.
                prefixes = {} if world.r65 and current_trace.get() is None else None
                for zone, goal in choices:
                    if goals is not None and goal not in goals:
                        continue
                    path = tree.route(goal)
                    if len(path) < 2:
                        continue
                    # A valid final convoy position must lie inside the selected zone.
                    if len(path) > len(people) and not all(point in zone for point in path[-len(people)-1:-1]):
                        continue
                    lower_energy = .45 * (len(path)+len(approach)-2)
                    if lower_energy > energy:
                        if explained:
                            energy_shortfall = True
                            self.review_detail["energy_lower_bound"] = min(
                                self.review_detail.get("energy_lower_bound", inf), lower_energy)
                        continue
                    path_algorithm = Algorithm.BFS
                    schedule = self._simulate(robot, path, people, delay, prefixes=prefixes)
                    if schedule is None:
                        alternative = planner.query(robot, start, goal, delay=delay, blocked=escort_blocked,
                                                      algorithm=world.algorithm if world.r45 else Algorithm.ASTAR,
                                                      traffic=True, upward=upward, purpose="victim escort alternative")
                        if alternative.status == RouteStatus.DEFERRED:
                            pending = True
                        elif alternative.status == RouteStatus.FORECAST:
                            hazard_deadline = True
                        if alternative.path and alternative.path != path:
                            path = alternative.path
                            path_algorithm = alternative.algorithm or Algorithm.ASTAR
                            schedule = self._simulate(robot, path, people, delay, prefixes=prefixes)
                    if schedule is None:
                        # Separate failed timing/reservations from a broken physical following chain.
                        if all(task.position not in path[1:] for task in people):
                            delayed_by_traffic |= any(world.table.free(robot.id, a, b,
                                world.steps + delay + (i+1)*speed) is False
                                for i, (a,b) in enumerate(zip(path,path[1:])))
                        continue
                    eta, slack, final = schedule
                    if not all(point in zone for point in final):
                        continue
                    portal = world.ground_handoffs.get(goal) if world.r65 and not refuge and not intermediate else None
                    if portal is not None:
                        foot = [self.ground_path(cell, portal, {goal}, world.steps + eta, speed) for cell in final]
                        if not all(foot):
                            continue
                    if intermediate and any(world.safe_until(point) <= world.steps+eta+4 for point in final):
                        continue
                    air_eta = None
                    if world.r3 and refuge:
                        air_eta = world.air.quote(eta, len(people), goal, final, pace=speed)
                        if air_eta is None:
                            air_rejection = "No safe aircraft boarding itinerary found"
                            continue
                    required = world.rescue_energy(robot, approach, path, people, eta, refuge)
                    if not active and people[0].mobility == "immobile":
                        required += ASSIST_ENERGY
                    if required <= energy:
                        portal = portal or next((a for a, b in zip(path,path[1:]) if a in world.blueprint.exits
                                                and b in world.blueprint.exterior), robot.last_portal)
                        weight = planner.path_cost(world.robot_map.adjacency, approach) + planner.path_cost(known.adjacency, path)
                        options.append(FieldPlan(tuple(approach), tuple(path), goal, refuge, eta, slack, required,
                                                 weight, portal, air_eta, intermediate, path_algorithm))
                    else:
                        energy_shortfall = True
                        if explained:
                            self.review_detail["energy_required"] = min(
                                self.review_detail.get("energy_required", inf), required)
            if options:
                if world.r46 and world.scenario != Scenario.CLEAR and Destination.GROUND in destinations:
                    complete_options.extend(options)
                    continue
                if world.flood_emergency:
                    if intermediate:
                        return min(options, key=lambda p: (p.eta, -p.slack, p.weight, p.exit)), ""
                    if refuge:
                        return min(options, key=lambda p: (p.air_eta, p.eta, -p.slack, p.exit)), ""
                return min(options, key=lambda p: (p.eta + .12*p.weight + 8/max(1, p.slack), p.exit)), ""
        if complete_options:
            return min(complete_options,key=lambda plan: (
                (plan.air_eta if plan.refuge else plan.eta)+6/max(1,plan.slack),plan.energy,plan.exit)), ""
        if pending:
            return None, RouteStatus.DEFERRED.value
        if world.r2 and energy_shortfall and not delayed_by_traffic:
            return None, "insufficient usable energy for complete rescue and safe withdrawal"
        if explained and not delayed_by_traffic:
            if hazard_deadline:
                return None, "Observed hazard deadline precedes feasible contact or convoy travel"
            if air_rejection:
                return None, air_rejection
            return None, "No human-safe complete convoy itinerary found"
        return None, ("no safe complete itinerary with the available energy, follower clearances and refuge slots"
                      if not delayed_by_traffic else RouteStatus.BLOCKED.value)



    def _upper_targets(self, tree, victim_floor, count):
        """Use observed indoor cells above the victim as physical handover positions."""
        world = self.world
        revision = world.knowledge.observation_revision
        if revision != self._upper_zone_revision:
            zones = [set() for _ in range(world.roof_floor)]
            for cell in world.knowledge.cells.keys() & world.blueprint.indoor:
                zones[cell[0]].add(cell)
            self._upper_zones = tuple(map(frozenset, zones))
            self._upper_zone_revision = revision
        targets = []
        trace = current_trace.get()
        record_path = getattr(trace, "archive", None) is not None or tree.recorder is not None
        for floor in range(victim_floor+1, world.roof_floor):
            zone = self._upper_zones[floor]
            goals = sorted(zone & tree.distances.keys(), key=lambda cell: (tree.distances[cell], cell))
            added = 0
            for goal in goals:
                if record_path:
                    path = tree.route(goal)
                    inside = len(path) > count and all(cell in zone for cell in path[-count-1:-1])
                else:
                    cell = goal
                    for _ in range(count):
                        cell = tree.parents[cell]
                        if cell not in zone:
                            inside = False
                            break
                    else:
                        inside = True
                if inside:
                    targets.append((zone, goal))
                    added += 1
                    if added == 12:
                        break
        return targets
