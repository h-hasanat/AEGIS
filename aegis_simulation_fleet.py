"""Live floor-aware mission state shared by the engine, renderer and exports."""
from dataclasses import dataclass, field, replace
import math
from random import Random

from aegis_navigation_search import Algorithm
from aegis_navigation_instrumentation import NavigationMetrics, current_metrics
from aegis_simulation_building import Location, MultiFloorBuilding
from aegis_simulation_charging import ChargingStations
from aegis_simulation_coordination import FleetCoordination
from aegis_simulation_decision import DecisionPlanner, F1DecisionPlanner, RescuePlan
from aegis_simulation_disasters import Disaster, Scenario
from aegis_simulation_exploration import FrontierSurvey
from aegis_simulation_mission_config import MissionConfig
from aegis_simulation_rescue import MOVE_ENERGY, RescueCoordinator
from aegis_simulation_workload import initial_responsibilities, rebalance, rebalance_frontiers


@dataclass(eq=False)
class Robot:
    home: Location
    position: Location
    battery: float = 100.0
    distance: int = 0
    returning: bool = False
    state: str = "STANDBY"
    route: list[Location] = field(default_factory=list)
    route_revision: int = -1
    forecast_revision: int = -1
    surveyed: set[Location] = field(default_factory=set)
    id: str = ""
    reserve: bool = False
    deployed: bool = False
    task: Location | None = None
    escorting: bool = False
    repair_target: str | None = None
    disabled_since: int | None = None
    destroyed: bool = False
    last_known: Location | None = None
    floors: set[int] = field(default_factory=set)
    initial_floors: frozenset[int] = field(default_factory=frozenset)
    decision: str = "Ready for deployment"
    blocked_goals: set[Location] = field(default_factory=set)
    goal_epoch: tuple = ()
    plan: RescuePlan | None = None
    rescue_retries: int = 0

    @property
    def operational(self):
        return not self.destroyed and self.disabled_since is None

    @property
    def destination(self):
        return self.route[-1] if self.route else None


class FloorScans:
    """Shared cells observed by floor-local range scans."""

    def __init__(self):
        self.cells = set()
        self.updates = 0

    def known_cells(self):
        return len(self.cells)

    def scan(self, position, building):
        floor, row, col = position
        rays = []
        self.cells.add(position)
        for ray_index in range(32):
            angle = math.tau * ray_index / 32
            dr, dc = math.sin(angle), math.cos(angle)
            ray = [position]
            hit = False
            for half_step in range(1, 15):
                cell = (floor, row + round(half_step * dr / 2),
                        col + round(half_step * dc / 2))
                if cell == ray[-1]:
                    continue
                if not building.in_bounds(cell):
                    break
                ray.append(cell)
                if not building.traversable(cell):
                    hit = True
                    break
            self.cells.update(ray)
            rays.append((ray, hit))
        self.updates += 1
        return rays


class BuildingMission:
    """Advance each robot by at most one validated building edge per tick."""

    def __init__(self, building=None, *, seed=7, survivors=None,
                 algorithm=Algorithm.ASTAR, scenario=Scenario.CLEAR, config=None, predictive=True,
                 policy=None, outdoor=False, custom=None):
        if custom is not None:
            custom.validate()
            config, building = custom.config, custom.building()
        self.building = building if building is not None else MultiFloorBuilding(config.building if config else None)
        b = self.building
        if config is None:
            config = MissionConfig(b.width, b.height, b.floor_count, algorithm=algorithm, scenario=scenario, seed=seed)
        elif config.building != b.config:
            raise ValueError("Mission settings must match the building dimensions.")
        self.config = config
        self.seed = config.seed
        self.algorithm = config.algorithm
        self.scenario = config.scenario
        self.policy = policy or ("intelligent" if predictive else "nearest")
        self.predictive = self.policy != "nearest"
        self.f1 = self.policy == "f1"
        self.optimized = self.policy in {"optimized", "f1"}
        self.outdoor = outdoor
        self.custom = custom
        self._initial_survivors = None if survivors is None else frozenset(survivors)
        self.generate()

    def generate(self):
        b = self.building
        sources = self.custom.sources(self.scenario) if self.custom is not None else None
        damage = self.custom.layers["Damage"] if self.custom is not None else None
        self.disaster = Disaster(b, self.scenario, severity=self.config.severity, sources=sources, damage_sites=damage)
        self.structural_deadlines, self.shaft_deadlines = self.disaster.structural_forecast()
        if self.custom is not None:
            homes, candidates = self.custom.homes(), set(self.custom.layers["Victim"])
        else:
            homes, candidates = self.config.placements(b, self._initial_survivors)
        self.robots = [Robot(home, home, id=f"R{index+1}")
                       for index, home in enumerate(homes[:self.config.primary])]
        self.reserves = [Robot(home, home, id=f"B{index+1}", reserve=True)
                         for index, home in enumerate(homes[self.config.primary:])]
        self.robots_by_id = {r.id: r for r in [*self.robots, *self.reserves]}
        self.survey_points = self._survey_points()
        rng = Random(self.seed)
        if self.custom is not None:
            self.survivors = candidates
        elif self._initial_survivors is not None:
            self.survivors = set(self._initial_survivors)
        elif self.config.people is None and all(sum(cell in candidates for cell in points) >= 2
                                               for points in self.survey_points.values()):
            self.survivors = {cell for points in self.survey_points.values()
                              for cell in rng.sample([point for point in points if point in candidates], 2)}
        else:
            self.survivors = set(rng.sample(sorted(candidates), self.config.people_count))
        self.running = self.complete = False
        self.terminated = False
        self.outcome = "Standby"
        self.expected_victims = self.config.people_count if self._initial_survivors is None else len(self.survivors)
        self.last_progress_at = 0
        self.battery_depletions = 0
        self.metrics = NavigationMetrics()
        self.coordination = FleetCoordination(self)
        self.charging = ChargingStations(b)
        self.planner = F1DecisionPlanner(self) if self.f1 else DecisionPlanner(self)
        self.survey = FrontierSurvey(self) if self.f1 else None
        self.workload_state = ()
        self.status = "Ready for deployment"
        self.steps = self.hazard_events = 0
        self.found = set()
        self.rescued = set()
        self.evacuated = set()
        self.rescue = RescueCoordinator(self, rng)
        self.rescue.log(f"{self.scenario.value} mission ready with seed {self.seed}")
        self.triage = {key: ("STABLE", "URGENT", "CRITICAL")[task.priority - 1]
                       for key, task in self.rescue.tasks.items()}
        self.detection_confidence = {}
        self.occupancy = FloorScans()
        self.lidar_scans = []
        self._observe()
        initial_responsibilities(self)
        if self.custom is not None:
            for robot in self.robots:
                robot.floors = {robot.home[0]}
            covered = set.union(*(r.floors for r in self.robots))
            for floor in set(range(b.floor_count)) - covered:
                min(self.robots, key=lambda r: (abs(r.home[0] - floor) + len(r.floors), r.id)).floors.add(floor)
        for robot in self.robots:
            robot.initial_floors = frozenset(robot.floors)
            floors = ", ".join(str(f + 1) for f in sorted(robot.floors))
            robot.decision = f"Responsible for floor {floors}"
            self.rescue.log(f"{robot.id} {robot.decision.lower()}")
        for robot in self.reserves:
            robot.initial_floors = frozenset(robot.floors)
            robot.decision = f"Standby station on floor {robot.home[0] + 1}"

    def movement_rule(self):
        base = self.disaster.movement_rule() if self.predictive else None
        if not self.optimized or not (self.structural_deadlines or self.shaft_deadlines):
            return base
        tick = self.steps
        building = self.building

        def allowed(source, target, delay):
            end = tick + delay + 1
            if end >= self.safe_until(source) or end + 1 >= self.safe_until(target):
                return False
            if source[0] != target[0]:
                for shaft, landings in building.stair_landings.items():
                    if landings.get(source[0]) == source[1:] and landings.get(target[0]) == target[1:]:
                        return end < self.shaft_deadlines.get(shaft, float("inf"))
            return True

        return allowed

    def safe_until(self, cell):
        hazard = self.disaster.unsafe_at(cell)
        return min(hazard, self.structural_deadlines.get(cell, float("inf"))) if self.optimized else hazard

    def parked_cells(self):
        return {r.position for r in self.fleet if not r.destroyed and
                (r.disabled_since is not None or (r.reserve and not r.deployed))}

    def floor_progress(self, floor):
        return (floor, sum(cell[0] == floor for cell in self.found),
                sum(cell[0] == floor for cell in self.evacuated))

    @property
    def fleet(self):
        return self.robots_by_id.values()

    @property
    def tasks(self):
        return self.rescue.tasks

    @property
    def events(self):
        return self.rescue.events

    def fleet_counts(self):
        active = [r for r in self.robots if r.operational]
        return {
            "primary": self.config.primary,
            "active": len(active) if self.steps or self.running else 0,
            "idle": sum(r.state in {"IDLE", "STANDBY"} for r in active),
            "assigned": sum(r.task is not None for r in active),
            "disabled": sum(r.disabled_since is not None for r in self.fleet),
            "destroyed": sum(r.destroyed for r in self.fleet),
            "backups_available": sum(not r.deployed and r.operational for r in self.reserves),
            "backups_deployed": sum(r.deployed for r in self.reserves),
        }

    def _survey_points(self):
        points = {floor: [] for floor in range(self.building.floor_count)}
        for room in self.building.rooms:
            point = (room.floor, (room.top + room.bottom) // 2,
                     (room.left + room.right) // 2)
            points[room.floor].append(point)
        return points

    @property
    def robot_positions(self):
        return [robot.position for robot in self.robots]

    @property
    def robot_homes(self):
        return [robot.home for robot in self.robots]

    @property
    def robot_steps(self):
        return [robot.distance for robot in self.robots]

    @property
    def robot_battery(self):
        return [robot.battery for robot in self.robots]

    @property
    def robot_returning(self):
        return [robot.returning for robot in self.robots]

    @property
    def robot_failure_ticks(self):
        return [int(not robot.operational) for robot in self.robots]

    @property
    def distance(self):
        return sum(self.robot_steps)

    @property
    def visible(self):
        return self.occupancy.cells

    @property
    def map_cell_count(self):
        b = self.building
        return b.width * b.height * b.floor_count

    @property
    def hazard_levels(self):
        return self.building.active_hazards

    @property
    def hazards(self):
        return self.hazard_levels.keys()

    @property
    def known_hazards(self):
        return self.hazards & self.visible

    @property
    def communication_links(self):
        active = [robot for robot in self.robots if robot.operational]
        return sum(first.position[0] == second.position[0] and
                   sum(abs(a - b) for a, b in zip(first.position, second.position)) <= 8
                   for index, first in enumerate(active)
                   for second in active[index + 1:])

    def _observe(self):
        self.lidar_scans = [self.occupancy.scan(robot.position, self.building)
                           if robot.operational and self.building.traversable(robot.position) else []
                           for robot in self.robots]
        self.found.update(self.survivors & self.visible)
        self.rescue.detect()

    def _goals(self, robot, index):
        position = robot.position

        def distance_to(cell):
            return sum(abs(a - b) for a, b in zip(position, cell))

        if robot.returning:
            if self.optimized:
                route = self.planner.charger_route(robot.position, owner=robot.id)
                if route:
                    station = route[-1]
                    self.charging.request(robot.id, station)
                    if self.charging.allowed(robot.id, station):
                        yield station
                    else:
                        # Queue behind the dock so its current head can reach the physical tile.
                        building = self.building
                        yield from sorted((cell for cell in building.adjacency[station]
                                           if cell not in building.charging_stations and cell not in building.exits),
                                          key=lambda cell: (cell in building.corridors, distance_to(cell), cell))
                else:
                    self.charging.release(robot.id)
                return
            yield from sorted(self.building.charging_stations, key=lambda cell: (distance_to(cell), cell))
            return
        if position in self.building.exits:
            yield from self.building.adjacency.get(position, {})
        if self.predictive and self.expected_victims and len(self.found) == self.expected_victims:
            # Keep idle units out of the through-corridors while escorts finish.
            b = self.building
            if (position not in b.corridors and position not in b.exits
                    and position not in b.charging_stations and position not in b.doors):
                yield position
                return
            quiet = (cell for cell in b.adjacency if cell[0] == position[0] and cell not in b.corridors
                     and cell not in b.doors and cell not in b.exits and b.severity_at(cell) == 0)
            yield from sorted(quiet, key=lambda cell: (distance_to(cell), cell))[:12]
            return
        if self.f1:
            yield from self.survey.choices(robot)
            return
        floors = self.building.floor_count
        order = [(index + 1 + offset) % floors for offset in range(floors)]
        order.sort(key=lambda floor: floor not in robot.floors)
        for floor in order:
            points = self.survey_points[floor]
            start = (2 * index) % len(points)
            candidates = points[start:] + points[:start]
            if self.optimized:
                def visit_order(cell):
                    b = self.building
                    unseen = sum(other not in self.visible for other in b.adjacency.get(cell, {}))
                    slack = self.safe_until(cell) - self.steps - distance_to(cell)
                    return (slack < 5, min(slack, 120) / 7 + distance_to(cell) - unseen * 2)
                candidates = sorted(candidates, key=visit_order)
            for cell in candidates:
                if cell not in robot.surveyed:
                    yield cell
        if len(self.found) < self.expected_victims:
            for cell in sorted(self.building.adjacency.keys() - self.visible,
                               key=lambda cell: (distance_to(cell), cell)):
                yield cell

    def _route(self, robot, index):
        b = self.building
        allowed = self.movement_rule()
        parked = frozenset(self.parked_cells())
        epoch = (robot.position, b.revision, b.structure_revision, self.algorithm, parked)
        if robot.goal_epoch != epoch:
            robot.goal_epoch = epoch
            robot.blocked_goals.clear()
        for goal in self._goals(robot, index):
            if goal in robot.blocked_goals or goal in parked:
                continue
            if robot.destination == goal and self._route_is_current(robot, allowed):
                return robot.route
            route, _ = self.rescue.route(robot.position, goal, self.algorithm)
            if route:
                if self.f1 and self.rescue.available(robot) and len(self.found) < self.expected_victims:
                    self.survey.goals[robot.id] = goal
                robot.route_revision = b.revision
                robot.forecast_revision = b.structure_revision
                return route
            robot.blocked_goals.add(goal)
        return []

    def _route_is_current(self, robot, allowed):
        b = self.building
        return (robot.route and robot.route[0] == robot.position and robot.route_revision == b.revision
                and robot.forecast_revision == b.structure_revision
                and not self.parked_cells().intersection(robot.route[1:])
                and (allowed is None or all(allowed(a, target, steps)
                                            for steps, (a, target) in enumerate(zip(robot.route, robot.route[1:])))))

    def set_algorithm(self, algorithm):
        self.algorithm = Algorithm(algorithm)
        self.config = replace(self.config, algorithm=self.algorithm)
        self.invalidate_routes()

    def set_scenario(self, scenario):
        self.scenario = Scenario(scenario)
        self.config = replace(self.config, scenario=self.scenario)
        self.generate()

    def invalidate_routes(self):
        for robot in self.robots:
            robot.route = []
            robot.blocked_goals.clear()
        self.coordination.table.clear()
        self.coordination.yields.clear()
        self.rescue.reviewed.clear()

    def _assigned_route(self, robot, index):
        r = self.rescue
        if robot.task is not None:
            task = self.tasks[robot.task]
            current = self._route_is_current(robot, self.movement_rule())
            steps = len(robot.route) - 1
            if self.optimized:
                leg_target = robot.plan.exit if robot.escorting and robot.plan else task.position
                if (current and robot.destination == leg_target and steps * MOVE_ENERGY <= robot.battery
                        and not self.coordination.waits.get(robot.id)):
                    robot.rescue_retries = 0
                    return robot.route
                plan, reason = self.planner.plan(robot, task, escorting=robot.escorting)
                if plan is not None:
                    robot.rescue_retries = 0
                    robot.plan = plan
                    robot.route_revision = self.building.revision
                    robot.forecast_revision = self.building.structure_revision
                    return list(plan.escort if robot.escorting else plan.approach)
                robot.decision = reason
                allowed = self.movement_rule()
                if (self.f1 and self.coordination.waits.get(robot.id) and robot.rescue_retries < 2
                        and not reason.startswith("Insufficient")
                        and (allowed is None or allowed(robot.position, robot.position, 0))):
                    robot.rescue_retries += 1
                    return robot.route if current else []
                if not robot.escorting and reason.startswith("Insufficient"):
                    robot.returning = bool(self.planner.charger_route(robot.position, owner=robot.id))
                r.release(robot, reason if self.f1 else None)
                return self._route(robot, index)
            if robot.escorting:
                if current and robot.destination in self.building.exits and steps * MOVE_ENERGY <= robot.battery:
                    return robot.route
                path, _ = r.escort_route(robot.position, robot.battery, self.algorithm)
            else:
                if current and robot.destination == task.position:
                    remaining = robot.battery - steps * MOVE_ENERGY
                    if remaining >= 0:
                        if not self.coordination.waits.get(robot.id):
                            return robot.route
                        exit_path, _ = r.escort_route(task.position, remaining, delay=steps)
                        if exit_path:
                            return robot.route
                path, _ = r.approach_route(robot, task.position, self.algorithm)
            if path:
                robot.route_revision = self.building.revision
                robot.forecast_revision = self.building.structure_revision
                return path
            robot.decision = "No feasible approach or evacuation route after replanning"
            if not robot.escorting and robot.battery <= 35:
                robot.returning = True
                robot.decision = "Returned to charging after checking rescue battery budget"
            r.release(robot)
        elif robot.repair_target is not None:
            path, _ = r.repair_route(robot, self.robots_by_id[robot.repair_target])
            if path:
                robot.route_revision = self.building.revision
                robot.forecast_revision = self.building.structure_revision
                return path
            r.release(robot)
        return self._route(robot, index)

    def _prepare_robot(self, robot, index):
        b = self.building
        if not robot.operational:
            return False
        if self.outdoor and robot.escorting:
            victim = self.tasks[robot.task]
            if victim.position != robot.position and robot.position not in b.adjacency.get(victim.position, {}):
                robot.decision = "Escort interrupted by an unsafe or disconnected following tile"
                self.rescue.release(robot, robot.decision if self.f1 else None)
        if self.outdoor and robot.escorting and robot.position in b.exits and b.traversable(robot.position):
            robot.state = "EXIT QUEUE"
            return False
        if robot.task is None and robot.repair_target is None:
            robot.returning = robot.returning or robot.battery <= 25
            if self.optimized and not robot.returning and robot.battery < 45:
                charge = self.planner.charger_route(robot.position, owner=robot.id)
                robot.returning = bool(charge and robot.battery <= self.config.reserve_energy + (len(charge) - 1) * MOVE_ENERGY + 16)
        if robot.returning and robot.position in b.charging_stations:
            if self.optimized:
                self.charging.request(robot.id, robot.position)
                if not self.charging.allowed(robot.id, robot.position):
                    robot.state = "CHARGE QUEUE"
                    robot.route = self._route(robot, index)
                    return len(robot.route) > 1
            if self.charging.begin(robot.id):
                self.rescue.log(f"{robot.id} started charging at {robot.position}")
            robot.battery = min(100.0, robot.battery + 10)
            robot.returning = robot.battery < 100
            robot.state, robot.route = "CHARGING", []
            robot.decision = "Charging at a reachable station"
            if not robot.returning:
                self.charging.release(robot.id)
            return False
        before = robot.route
        robot.route = self._assigned_route(robot, index)
        if before and robot.route is not before and robot.route != before:
            self.metrics.replans += 1
        if len(robot.route) < 2:
            rule = self.movement_rule()
            if rule is not None and not rule(robot.position, robot.position, 0):
                options = [cell for cell in b.adjacency[robot.position] if rule(robot.position, cell, 0)]
                if options:
                    target = max(options, key=lambda cell: (self.disaster.unsafe_at(cell), -b.severity_at(cell), cell))
                    robot.route = [robot.position, target]
                    robot.decision = "Leaving a tile before forecast danger arrives"
        return True

    def _commit_robot(self, robot, target):
        previous = robot.position
        moved = target is not None
        if moved:
            self.metrics.path_cost += self.building.adjacency[robot.position][target]
            robot.position = target
            robot.route = robot.route[1:] if len(robot.route) > 1 and robot.route[1] == target else []
            robot.distance += 1
            robot.battery = max(0.0, robot.battery - MOVE_ENERGY)
            moved = True
        robot.state = ("ESCORTING" if robot.escorting else "RESCUING" if robot.task is not None else
                       "RECOVERING" if robot.repair_target is not None else "RETURNING" if robot.returning else
                       "EXPLORING" if moved else "IDLE")
        if robot.position in self.survey_points[robot.position[0]]:
            if robot.position not in robot.surveyed:
                self.coordination.attempts.pop(robot.id, None)
                robot.surveyed.add(robot.position)
        self.rescue.reached(robot, moved, previous)
        if robot.repair_target is not None:
            self.rescue.try_repair(robot)

    def multi_tick(self):
        if not self.running or self.complete or self.terminated:
            return
        context = current_metrics.set(self.metrics)
        try:
            self._tick()
        finally:
            current_metrics.reset(context)

    def _tick(self):
        rescue = self.rescue
        for task in self.tasks.values():
            task.previous_position = task.position
        self.outcome = "Mission ongoing"
        progress_before = (len(self.found), len(self.evacuated), len(self.visible))
        rescue.assess_damage()
        rescue.detect()
        if self.f1:
            workload_state = (self.building.structure_revision, len(self.found),
                              tuple((r.operational, r.returning, r.task) for r in self.robots if not r.reserve))
            if self.steps and (self.steps % 10 == 0 or self.workload_state != workload_state):
                rebalance_frontiers(self)
            self.workload_state = workload_state
        elif self.predictive and self.steps and self.steps % 20 == 0:
            rebalance(self)
        rescue.assign()
        rescue.assign_repairs()
        ready = [robot for index, robot in enumerate(self.robots) if self._prepare_robot(robot, index)]
        moves = self.coordination.resolve(ready)
        for robot in ready:
            if rescue.available(robot) and len(robot.route) > 1 and len(self.found) < self.expected_victims:
                self.metrics.exploration_ticks += 1
            self._commit_robot(robot, moves.get(robot.id))
        self.steps += 1
        self.disaster.advance()
        self.hazard_events = self.disaster.events
        rescue.assess_damage()
        rescue.service_exits()
        self._observe()
        if progress_before != (len(self.found), len(self.evacuated), len(self.visible)) or any(r.task for r in ready if r.id in moves):
            self.last_progress_at = self.steps
        if self.expected_victims and len(self.evacuated) == self.expected_victims and self.evacuated == self.survivors:
            self.complete = True
            self.running = False
            self.status = "All victims evacuated"
            self.outcome = self.status
            rescue.log(self.status)
        elif self.expected_victims and all(not r.operational for r in self.fleet):
            self.terminate("Mission terminated: no operational fleet resources")
        elif self.expected_victims and (not any(self.building.traversable(cell) for cell in self.building.exits)
                                        or (self.found == self.survivors and rescue.no_pending_route())
                                        or self.steps - self.last_progress_at >= 30):
            self.outcome = "Mission incomplete with unresolved victims"

    def terminate(self, reason="Mission terminated with unresolved victims"):
        self.outcome = self.status = reason
        self.running = False
        self.terminated = True
        self.rescue.log(reason)
