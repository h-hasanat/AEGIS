"""Live AEGIS mission. The mission, floor and robot layers share observations."""
from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from functools import cache
from math import inf
from random import Random
from types import SimpleNamespace
from time import perf_counter_ns

from aegis_navigation_cooperative import ReservationTable, wait_cycles
from aegis_navigation_instrumentation import NavigationMetrics, current_metrics, current_trace, planning_actor
from aegis_navigation_field_planner import FieldPlanner
from aegis_navigation_field_traffic import FieldTraffic, arbitrate_trains
from aegis_navigation_search import Algorithm, astar, bfs, dfs, dijkstra
from aegis_simulation_building import MultiFloorBuilding, UNSAFE_SEVERITY
from aegis_simulation_site_recovery import SiteRecovery
from aegis_simulation_rescue_explanations import explain, record
from aegis_simulation_hydraulics import water_severity
from aegis_simulation_disasters import FLOOD_RISE, Disaster, Scenario
from aegis_simulation_evacuation_policy import destinations_for
from aegis_simulation_field_f4 import F4Coordinator, F4Rescue
from aegis_simulation_field_map import Blueprint, DiscoveredField, PhysicalField, scan
from aegis_simulation_field_r1 import R1Coordinator
from aegis_simulation_field_r11 import FloorTeamCoordinator, FloorTeamRescue, floor_fleet
from aegis_simulation_flood_emergency import FloodEmergencyRescue
from aegis_simulation_rescue_first import RescueFirst
from aegis_simulation_field_service import ExteriorService
from aegis_simulation_air_evacuation import HelicopterService
from aegis_simulation_field_roof import RooftopField
from aegis_simulation_field_power import ASSIST_ENERGY, SENSOR_ENERGY, WAIT_ENERGY, DualBattery, edge_energy
from aegis_simulation_field_rescue import FieldRescue, FieldVictim
from aegis_simulation_field_work import FloorCoordinator, RoomState, floor_order, recommendation
from aegis_simulation_fleet import Robot
from aegis_simulation_mission_config import MIN_PASSENGER_SEATS, MissionConfig
from aegis_simulation_rescue import FleetEvent, VictimState


class _MissionBuilding(MultiFloorBuilding):
    """Reuse unaffected weighted edges when only incident levels change."""

    def set_disaster_severity(self, levels):
        previous = self.disaster_severity
        if levels == previous:
            return
        topology = self.spread_adjacency
        affected = {cell for cell in previous.keys() | levels.keys()
                    if cell in topology and previous.get(cell, 0) != levels.get(cell, 0)}
        # Structural edges in the generated building are bidirectional. A
        # changed cell affects both its own traversability and edges entering it.
        sources = affected | {source for cell in affected for source in topology[cell]}
        self.disaster_severity = levels
        if not sources:
            return
        adjacency = self.adjacency
        severity_at = cache(self.severity_at)
        replacements = {}
        topology_changed = vertices_changed = False
        for source in sources:
            before = adjacency.get(source)
            after = None
            if severity_at(source) < UNSAFE_SEVERITY:
                after = {
                    target: self._edge_cost(target, 3.0 if source[0] != target[0] else 1.0)
                    for target in topology[source] if severity_at(target) < UNSAFE_SEVERITY
                }
            if before == after:
                continue
            replacements[source] = after
            if before is None or after is None:
                vertices_changed = topology_changed = True
            elif before.keys() != after.keys():
                topology_changed = True
        if not replacements:
            return
        if vertices_changed:
            updated = {}
            for source in topology:
                edges = replacements.get(source, adjacency.get(source))
                if edges is not None:
                    updated[source] = edges
        else:
            updated = adjacency | replacements
        self.graph.replace(updated, topology_changed=topology_changed)


@dataclass(eq=False)
class FieldRobot(Robot):
    group: list = field(default_factory=list)
    recalling: bool = False
    withdrawn: bool = False
    entered: bool = False
    waits: int = 0
    next_step_tick: int = 0
    power: DualBattery | None = None
    last_portal: tuple | None = None
    ground_entry_at: int | None = None
    deployment_reason: str | None = None
    failure_reason: str | None = None
    sheltered: bool = False
    route_block: dict | None = None


class RouteView(Mapping):
    """Cheap adjacency view for stationary robots and known pedestrians."""
    def __init__(self, graph, forbidden):
        self.graph, self.forbidden = graph, forbidden

    def __getitem__(self, source):
        if source in self.forbidden:
            raise KeyError(source)
        return {target: cost for target, cost in self.graph[source].items() if target not in self.forbidden}

    def __iter__(self):
        return iter(self.graph.keys() - self.forbidden)

    def __len__(self):
        return len(self.graph.keys() - self.forbidden)


class MissionCoordinator:
    def __init__(self, mission):
        self.world = mission
        self.floors = FloorCoordinator(mission.blueprint)
        self.frontiers = {}

    def scout(self, robot):
        world, known = self.world, self.world.knowledge
        if robot.route and robot.route_revision == known.graph.revision and robot.waits < 5:
            return
        robot.route = []
        for room, points in self.floors.choices(robot, known, world.hierarchical):
            for point in points:
                path, _ = world.route(robot, robot.position, point)
                if len(path) > 1:
                    if self.floors.claim(robot, room):
                        world.note(robot, f"Assigned search of {room.name}")
                    robot.route = path
                    robot.route_revision = known.graph.revision
                    return
        self.floors.release(robot)
        # Shared frontier work covers corridors and isolated corners after room assignments.
        other = {cell for owner, cell in self.frontiers.items()
                 if owner != robot.id and self.world.care.available(self.world.robots_by_id[owner])}
        unseen = (world.blueprint.indoor - world.visible) & known.adjacency.keys()
        targets = sorted(unseen - other, key=lambda cell: (
            known._heuristic(robot.position, cell) - sum(n in unseen for n in known.adjacency[cell]), cell))
        for goal in targets[:18]:
            path, _ = world.route(robot, robot.position, goal)
            if len(path) > 1:
                self.frontiers[robot.id] = goal
                robot.route = path
                robot.route_revision = known.graph.revision
                return
        self.frontiers.pop(robot.id, None)


class RevisedMission:
    """Physical execution is the only consumer of undiscovered incident information."""

    revised = True
    outdoor = True

    def __init__(self, building=None, *, config=None, custom=None, survivors=None, policy="hierarchical",
                 tick_limit=None, completion_mode=None, scenario_profile="original", search_graphs=None):
        if custom is not None:
            custom.validate()
        self.custom = custom
        self.config = config or (custom.config if custom is not None else MissionConfig())
        self.policy = policy
        self.search_graphs = search_graphs
        self.r65 = policy == "r65"
        self.r62 = self.r65 or policy == "r62"
        self.r61 = self.r62 or policy == "r61"
        self.r6 = self.r61 or policy == "r6"
        self._visibility_epoch = None
        self._visibility = {}
        self.r5 = self.r6 or policy == "r5"
        self.r49 = self.r5 or policy == "r49"
        self.r48 = self.r49 or policy == "r48"
        self.r47 = self.r48 or policy == "r47"
        if completion_mode is None:
            completion_mode = "combined" if self.r6 else "historical"
        if (completion_mode not in ("historical", "rescue", "combined")
                or (completion_mode == "rescue" and not self.r48)
                or (completion_mode == "combined") != self.r6):
            raise ValueError("Completion mode is incompatible with the mission policy.")
        if scenario_profile not in ("original", "recoverable") or scenario_profile != "original" and not self.r6:
            raise ValueError("Recoverable incidents require R6.")
        if self.r65 and scenario_profile != "original":
            raise ValueError("R6.5 uses a single standard incident.")
        self.scenario_profile = "standard" if self.r65 else scenario_profile
        self.completion_mode = completion_mode
        self._awaiting_stamp = None
        self._rescue_milestones = set()
        self._maximum_coverage = 0
        self.r46 = self.r47 or policy == "r46"
        self.r45 = self.r46 or policy == "r45"
        self.r44 = self.r45 or policy == "r44"
        if self.r45 and self.config.fleet_profile != "teams":
            self.config = replace(self.config, fleet_profile="teams")
        self.r43 = self.r44 or policy == "r43"
        self.r42 = self.r43 or policy == "r42"
        if self.r43 and self.config.helicopter_capacity < MIN_PASSENGER_SEATS:
            self.config = replace(self.config, helicopter_capacity=MIN_PASSENGER_SEATS)
        self.destinations = destinations_for(self.config.scenario) if self.r43 else ()
        self.deployed = False
        self.r41 = self.r42 or policy == "r41"
        self.r4 = self.r41 or policy == "r4"
        self.r3 = self.r4 or policy == "r3"
        self.r2 = self.r3 or policy in {"r2", "r2-simple"}
        self.r11 = policy == "r11" or self.r2
        self.r1 = policy == "r1" or self.r11
        self.f4 = policy == "f4" or self.r1
        self.service = None
        self.air = None
        self.end_reason = None
        self.tick_limit = (float("inf") if self.r6 else 360) if tick_limit is None else tick_limit
        self.suspended = False
        self.stop_kind = None
        self._useful_stamp = None
        self._useful_tick = 0
        self._last_physical_move = 0
        self._last_progress = 0
        self._progress = ()
        self._route_cache = {}
        self._route_epoch = None
        self._closing = False
        self.hierarchical = policy == "hierarchical" or self.f4
        self.algorithm, self.scenario = self.config.algorithm, self.config.scenario
        self.flood_emergency = self.r44 and self.scenario == Scenario.FLOOD
        self.seed = self.config.seed
        self.building = building or (custom.building() if custom else _MissionBuilding(self.config.building))
        self.building.charging_stations.clear()
        self.blueprint = Blueprint(self.building, air_layout=self.r3)
        self.ground_handoffs = {}
        if self.r65:
            base = self.blueprint
            for gate in base.entrances:
                interior = base.adjacency[gate].keys() & base.indoor
                for approach in sorted(interior):
                    for cell in sorted(base.adjacency[approach].keys() & base.indoor):
                        if cell not in base.exits and cell not in interior:
                            self.ground_handoffs.setdefault(cell, gate)
        flood_rise = FLOOD_RISE[self.config.severity-1] if self.r43 else None
        hydraulic = self.r62 and self.scenario == Scenario.FLOOD
        self.knowledge = DiscoveredField(self.blueprint, self.scenario, rising_flood=self.r3, roof_forecast=self.r4,
                                         hatch_only_fire=self.r43, flood_rise=flood_rise, protected_robots=self.r6,
                                         hydraulic=hydraulic, incremental_graph=self.r65)
        self.robot_map = self.knowledge.protected or self.knowledge
        damage = custom.layers["Damage"] if custom else None
        roof_damage = (damage & self.blueprint.roof_cells) if damage is not None and self.r3 else None
        if roof_damage is not None:
            damage = damage - roof_damage
        self.disaster = Disaster(self.building, self.scenario, severity=self.config.severity,
                                 sources=custom.sources(self.scenario) if custom else None,
                                 damage_sites=damage, rising_flood=self.r3, flood_rise=flood_rise,
                                 flood_source_exclusions=(custom.layers["Victim"] if custom else survivors or ()),
                                 hydraulic=hydraulic, standard=self.r65)
        self.physics = (RooftopField(self.building, self.blueprint, self.disaster, roof_damage,
                                     hatch_only_fire=self.r43, drainage=scenario_profile == "recoverable",
                                     standard=self.r65)
                        if self.r3 else PhysicalField(self.building, self.blueprint, self.disaster))
        self.hydraulics = self.physics.hydraulics if hydraulic else None
        self.site_recovery = SiteRecovery(self) if scenario_profile == "recoverable" and not hydraulic else None
        self._pump_event_count = 0
        self._noticed_flood_floors = {0} if hydraulic and self.hydraulics.first_wet else set()
        self._noticed_depth_band = 0
        self._noticed_fire_floors = set()
        self.operator_closed_doors = set()
        self.roof_floor = self.blueprint.floors
        self.display_floors = self.roof_floor + 1
        fleet = floor_fleet(self.blueprint, self.config) if self.r11 else None
        if fleet:
            primary = len(fleet.primaries)
            pads = fleet.pads
            self.sizing = tuple(fleet.primaries.count(floor) for floor in range(self.blueprint.floors))
        else:
            fleet_cap = self.config.primary if self.r1 else 12
            self.sizing = recommendation(self.blueprint, self.config.rooms_per_robot, fleet_cap)
            primary = sum(self.sizing) if self.config.automatic_fleet else self.config.primary
            capacity = min(12, 8 * len(self.blueprint.entrances))
            if not 1 <= primary <= capacity:
                raise ValueError(f"Primary fleet requires 1–{capacity} units for the available entrances.")
            backup_total = self.config.backups if self.config.backups is not None else min(3, self.blueprint.floors)
            pads = self.blueprint.deployment(primary + backup_total)
        self.robots = [FieldRobot(pad, pad, id=f"R{i+1}") for i, pad in enumerate(pads[:primary])]
        self.reserves = [FieldRobot(pad, pad, id=f"B{i+1}", reserve=True) for i, pad in enumerate(pads[primary:])]
        self.robots_by_id = {unit.id: unit for unit in (*self.robots, *self.reserves)}
        for robot in self.robots_by_id.values():
            robot.power = DualBattery(self.config.primary_capacity, self.config.reserve_capacity, self.config.switch_threshold)
        initial = floor_order(list(self.sizing)) or list(range(self.blueprint.floors))
        for i, robot in enumerate(self.robots):
            robot.floors = {initial[i % len(initial)]}
            robot.initial_floors = frozenset(robot.floors)
        if fleet:
            for robot, floor in zip(self.reserves, fleet.backups):
                robot.floors = {floor}
                robot.initial_floors = frozenset(robot.floors)
        rng = Random(self.seed)
        if custom:
            survivors = custom.layers["Victim"]
        elif survivors is None:
            pool = self.blueprint.indoor - set(self.blueprint.entrances) - self.disaster.origins.keys()
            if self.config.people_count > len(pool):
                raise ValueError("The layout has insufficient valid victim cells.")
            survivors = rng.sample(sorted(pool), self.config.people_count)
        self.survivors = frozenset(survivors)
        self.expected_victims = len(self.survivors)
        self.tasks = {cell: FieldVictim(f"V{i+1}", cell, rng.choice((1, 2, 2, 3)),
                                       mobility=rng.choices(("mobile", "limited", "immobile"), (80, 15, 5))[0],
                                       keep_history=search_graphs is None)
                      for i, cell in enumerate(sorted(self.survivors))}
        self.detected = {}
        self.found, self.rescued, self.evacuated, self.protected = set(), set(), set(), set()
        self.air_evacuated = set()
        self.running = self.complete = self.terminated = False
        self.steps = self.hazard_events = 0
        self.outcome = self.status = "Ready for deployment"
        self.events = []
        self.metrics = NavigationMetrics()
        self.stats = Counter()
        self.table = ReservationTable()
        self.lidar_scans = []
        self.occupancy = SimpleNamespace(known_cells=lambda: len(self.knowledge.cells), updates=0)
        if self.r11:
            self.coordinator = FloorTeamCoordinator(self)
            self.knowledge.on_observation = self.coordinator.observed
        elif self.r1:
            self.coordinator = R1Coordinator(self)
        else:
            self.coordinator = F4Coordinator(self) if self.f4 else MissionCoordinator(self)
        self.rooms = self.coordinator.floors.rooms
        self.triage = {cell: ("STABLE", "URGENT", "CRITICAL")[task.priority - 1]
                       for cell, task in self.tasks.items()}
        self.detection_confidence = {}
        self.rescue = self
        if self.r46:
            self.care = RescueFirst(self)
        elif self.flood_emergency:
            self.care = FloodEmergencyRescue(self)
        elif self.r11:
            self.care = FloorTeamRescue(self)
        else:
            self.care = F4Rescue(self) if self.f4 else FieldRescue(self)
        if self.f4:
            self.planner = FieldPlanner(self)
            self.robot_planner = (FieldPlanner(self, knowledge=self.robot_map, shared=self.planner)
                                  if self.r6 else self.planner)
            self.traffic = FieldTraffic(self)
        if self.r2:
            self.service = ExteriorService(self, predictive=policy != "r2-simple")
        if self.r3:
            self.air = HelicopterService(self)
            self.air.observe_pad()
            self.knowledge.refresh(0)
            self.air.observe_pad()
            self.knowledge.refresh(0)
        self._episodes = set()
        self._room_status = {}
        self._dispatch_stamp = None
        self.terminal_work = None
        for robot in self.robots:
            self.note(robot, f"Deployment pad assigned to floor {next(iter(robot.floors))+1}")
        self.coordinator.floors.refresh(self.robot_map, self.robots, {}, set(), self.steps)

    @property
    def fleet(self):
        return list(self.robots_by_id.values())

    @property
    def visible(self):
        return self.knowledge.cells.keys()

    @property
    def map_cell_count(self):
        return len(self.blueprint.indoor)

    @property
    def distance(self):
        return sum(robot.distance for robot in self.robots)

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
    def robot_failure_ticks(self):
        return [int(not robot.operational) for robot in self.robots]

    @property
    def known_hazards(self):
        return {cell for cell, observation in self.knowledge.cells.items() if observation.severity}

    @property
    def hazards(self):
        return set(self.building.active_hazards) | self.physics.roof_hazard.keys()

    @property
    def hazard_levels(self):
        return self.building.active_hazards | self.physics.roof_hazard

    @property
    def communication_links(self):
        return self.stats["communication_updates"]

    def log(self, message):
        if self.search_graphs is None:
            self.events.append(FleetEvent(self.steps, message))
        recorder = getattr(self, "route_tracer", None)
        if getattr(recorder, "automatic", False):
            recorder.log(self.steps, message)

    def note(self, robot, message):
        if message != robot.decision:
            robot.decision = message
            self.log(f"{robot.id} {message}")

    def invalidate_routes(self):
        self.table.clear()
        self._route_cache.clear()
        for robot in self.robots:
            robot.route_revision = -1

    def toggle_door(self, cell):
        """Change an operator-managed door without removing unrelated structural obstacles."""
        b = self.building
        if not self.r6 or cell not in b.doors:
            raise ValueError("Select an interior door.")
        opening = cell in self.operator_closed_doors
        if cell in b.structural_damage or cell in b.dynamic_obstacles and not opening:
            raise ValueError("That door is blocked by damage or rubble.")
        if not opening and (any(robot.position == cell for robot in self.fleet if not robot.destroyed)
                            or any(task.position == cell for task in self.tasks.values())):
            raise ValueError("That door is occupied.")
        b.set_obstacle(cell, not opening)
        if opening:
            self.operator_closed_doors.remove(cell)
        else:
            self.operator_closed_doors.add(cell)
        old = self.knowledge.cells.get(cell)
        self.knowledge.observe(cell, self.steps, not opening, old.severity if old else 0)
        self.coordinator.reinspection(cell, self.steps, "Operator changed door access")
        self.knowledge.refresh(self.steps)
        self.invalidate_routes()
        self.log(f"Operator {'opened' if opening else 'closed'} door at {cell}")
        self.wake_for_recovery()
        return opening

    def set_algorithm(self, algorithm):
        self.config = replace(self.config, algorithm=algorithm)
        self.algorithm = self.config.algorithm
        for robot in self.robots:
            robot.route_revision = -1
            if self.r45 and robot.task is None and not robot.recalling and robot.id not in self.service.requests:
                robot.route = []
                self.coordinator.intake_retry.pop(robot.id, None)

    def safe_until(self, cell):
        return self.knowledge.safe_until(cell)

    def route(self, robot, source, target, *, delay=0, blocked=(), algorithm=None, traffic=False):
        if self.f4:
            result = self.planner.query(robot, source, target, delay=delay, blocked=blocked,
                                        algorithm=algorithm, traffic=traffic)
            return list(result.path), result.cost
        known = self.knowledge
        parked = {unit.position for unit in self.fleet if not unit.destroyed and
                  (not unit.operational or unit.withdrawn or unit.reserve and not unit.deployed)}
        forbidden = (parked | set(blocked)) - {source}
        if hasattr(self, "detected"):
            forbidden |= self.known_people() - {source}
        movement = known.movement(self.steps)
        def allowed(a, b, elapsed):
            return (b not in forbidden and (movement is None or movement(a, b, delay + elapsed))
                    and (not traffic or self.table.free(robot.id, a, b, self.steps + delay + elapsed + 1)))
        epoch = self.steps, known.graph.revision
        if self._route_epoch != epoch:
            self._route_cache.clear()
            self._route_epoch = epoch
        # Non-traffic routes from one contact point are reusable across candidate robots.
        key = source, target, algorithm or self.algorithm, delay, frozenset(forbidden), robot.id if traffic else None
        if key in self._route_cache:
            return self._route_cache[key]
        if not known.graph.weakly_connected(source, target) or target in forbidden:
            return [], inf
        graph = RouteView(known.adjacency, forbidden) if forbidden else known.adjacency
        choice = algorithm or self.algorithm
        metrics = current_metrics.get()
        begin = perf_counter_ns()
        expanded = metrics.expanded_nodes if metrics else 0
        if choice == Algorithm.ASTAR:
            path, cost = astar(graph, source, target, known._heuristic)
        else:
            search = {Algorithm.BFS: bfs, Algorithm.DFS: dfs, Algorithm.DIJKSTRA: dijkstra}[choice]
            path, cost = search(graph, source, target)
        if metrics:
            metrics.record(choice.value, perf_counter_ns() - begin, metrics.expanded_nodes - expanded)
        if path and (movement or traffic) and any(not allowed(a, b, i) for i, (a, b) in enumerate(zip(path, path[1:]))):
            begin = perf_counter_ns()
            expanded = metrics.expanded_nodes if metrics else 0
            path, cost = bfs(graph, source, target, allowed)
            if metrics:
                metrics.record("Predictive BFS", perf_counter_ns() - begin, metrics.expanded_nodes - expanded)
        self._route_cache[key] = path, cost
        return path, cost

    def prepare_flood_navigation(self):
        """Warm static geometry at standby without sensing or moving the fleet."""
        self.planner.prepare_arrival_index()
        self.robot_planner.prepare_arrival_index()
        if self.hydraulics is not None:
            self.hydraulics.refresh_topology()
        epoch = self.building.structure_revision, frozenset(self.physics.roof_blocked)
        visible = {}
        for robot in self.robots:
            observed, rays = scan(self.physics, robot.position, radius=9, reuse_rays=True)
            visible[robot.position] = sorted(observed), rays
        if epoch == (self.building.structure_revision, frozenset(self.physics.roof_blocked)):
            self._visibility_epoch, self._visibility = epoch, visible

    def sense(self, robot, *, samples=None, published=None):
        samples = self.physics if samples is None else samples
        radius = 9 if self.flood_emergency else 7
        if self.r61:
            # Only ray geometry is reused. Each tick still reads current hazards, people and edge reports.
            epoch = self.building.structure_revision, frozenset(self.physics.roof_blocked)
            if self._visibility_epoch != epoch:
                if self._visibility_epoch is None or self._visibility_epoch[0] != epoch[0]:
                    self._visibility.clear()
                else:
                    self._visibility = {cell: scan for cell, scan in self._visibility.items()
                                        if cell[0] != self.roof_floor}
                self._visibility_epoch = epoch
            observation = self._visibility.get(robot.position)
            if observation is None:
                observed, rays = scan(samples, robot.position, radius=radius, reuse_rays=True)
                observation = sorted(observed), rays
                if len(self._visibility) >= (384 if self.flood_emergency else 192):
                    self._visibility.pop(next(iter(self._visibility)))
                self._visibility[robot.position] = observation
                self.stats["lidar_geometry_misses"] += 1
            else:
                self.stats["lidar_geometry_hits"] += 1
            observed, rays = observation
        else:
            observed, rays = scan(samples, robot.position, radius=radius, reuse_rays=self.r4)
            observed = sorted(observed)
        knowledge = self.knowledge
        topology = knowledge.blueprint
        observation_at, observe = knowledge.cells.get, knowledge.observe
        blocked_at, severity_at = samples.blocked, samples.severity
        depth_at = self.hydraulics.depths.get if self.hydraulics is not None else None
        observe_depth = knowledge.observe_depth
        tick = self.steps
        update = False
        for cell in observed:
            if published is not None:
                if cell in published:
                    continue
                published.add(cell)
            old = observation_at(cell)
            blocked, severity = blocked_at(cell), severity_at(cell)
            changed = observe(cell, tick, blocked, severity)
            if depth_at is not None and not blocked:
                observe_depth(cell, tick, depth_at(cell, 0))
            if changed:
                self.stats["communication_updates"] += 1
                update = True
                if (old is None or old.blocked != blocked or
                        not self.r6 and (old.severity >= 3) != (severity >= 3)):
                    if self.r1:
                        condition = "obstruction" if blocked else "changed passability or hazard"
                        self.coordinator.reinspection(cell, self.steps, f"Observed {condition} at {cell}")
                    else:
                        self.coordinator.floors.reinspection(cell, self.steps)
            # Sensing is the only path from private task coordinates to the dispatcher.
            if cell in self.tasks and cell not in self.detected and not blocked and (self.r62 or severity < 3):
                task = self.tasks[cell]
                task.detected_at = self.steps
                if self.r46:
                    task.detecting_robot = robot.id
                    task.waiting_reason = "Awaiting rescue evaluation"
                task.state = VictimState.DETECTED
                self.detected[cell] = task
                self.found.add(cell)
                self.detection_confidence[cell] = 1.0
                task.record(self.steps, f"Detected by {robot.id}")
                if getattr(getattr(self, "route_tracer", None), "automatic", False):
                    self.log(f"{robot.id} discovered {task.id} in {cell}")
                self.log(f"{robot.id} shared {task.id} at {cell}, urgency {task.priority}")
        for target in topology.adjacency.get(robot.position, ()):
            if (robot.position, target) in topology.vertical:
                usable = self.physics.link(robot.position, target, protected_robot=self.r6)
                if self.knowledge.observe_edge(robot.position, target, self.steps, usable):
                    shaft = topology.vertical[robot.position, target]
                    self.stats["communication_updates"] += 1
                    self.log(f"{robot.id} shared {'open' if usable else 'blocked'} staircase {shaft} at {robot.position}")
        if update:
            self.log(f"{robot.id} shared changed terrain or hazard observations")
        if self.r1:
            self.coordinator.scanned(robot, self.steps)
        self.occupancy.updates += 1
        return rays

    def survey(self):
        # Incident physics does not advance during the survey. Overlapping
        # scans share identical cell readings on the fleet map in that tick.
        samples = SimpleNamespace(blocked=cache(self.physics.blocked), severity=cache(self.physics.severity))
        published = set() if self.r65 else None
        self.lidar_scans = [self.sense(robot, samples=samples, published=published)
                            if robot.operational and not robot.withdrawn
                            and (not self.r4 or not robot.sheltered or self.usable_energy(robot) >= SENSOR_ENERGY)
                            else [] for robot in self.robots]
        self.knowledge.refresh(self.steps)
        self.coordinator.floors.refresh(self.robot_map, self.robots, self.detected, self.completed_people,
                                        self.steps)
        if self.search_graphs is None:
            for name, room in self.rooms.items():
                if self._room_status.get(name) != room.state and room.state in (
                        RoomState.CLEARED, RoomState.CURRENTLY_INACCESSIBLE, RoomState.REINSPECTION_REQUIRED):
                    self.log(f"{name} shared status {room.state.value.lower().replace('_', ' ')}")
            self._room_status = {name: room.state for name, room in self.rooms.items()}

    def accounting(self):
        return {state.value: sum(task.state == state for task in self.tasks.values()) for state in VictimState}

    def victim_summary(self):
        deployed = self.deployed or self.running or self.steps > 0
        total = self.expected_victims if deployed or self.r48 else 0
        found = len(self.found) if deployed else 0
        ground, air = (len(self.evacuated), len(self.air_evacuated)) if deployed else (0, 0)
        escorting = sum(key not in self.completed_people and self.detected[key].owner == robot.id
                        for robot in self.robots if robot.operational and robot.escorting for key in robot.group
                        if self.detected[key].state in (VictimState.ASSISTED, VictimState.ESCORTING)) if deployed else 0
        counts = dict(deployed=deployed, total=total, found=found, not_found=total-found,
                      escorting=escorting, ground_evacuated=ground, air_evacuated=air,
                      total_evacuated=ground+air, unresolved=total-ground-air)
        if self.r48:
            pending = self.detected.keys() - self.managed_people
            counts.update(awaiting_rescue=sum(not self.detected[key].owner and self.detected[key].staged_at is None
                                              for key in pending),
                          intermediate_refuge=sum(not self.detected[key].owner and self.detected[key].staged_at is not None
                                                  for key in pending),
                          rooftop_waiting=len(self.air.waiting) - int(self.air.walker is not None),
                          boarding=int(self.air.walker is not None), onboard=len(self.air.onboard),
                          living_unresolved=counts["unresolved"], confirmed_deceased=0)
        return counts

    def set_waiting(self, task, reason):
        if task.waiting_reason != reason:
            task.waiting_reason = reason
            task.record(self.steps, reason)
            self.log(f"{task.id} pending rescue. {reason}")

    def rescue_status(self,task):
        if task.evacuated_at is not None:
            phase = "Air delivered" if task.air_delivered_at is not None else "Ground delivered"
        elif task.position is None:
            phase = "Onboard helicopter"
        elif task.state == VictimState.BOARDING_AIR:
            phase = "Boarding"
        elif task.state == VictimState.WAITING_ROOF:
            phase = "Rooftop waiting"
        elif self.r65 and task.state == VictimState.WALKING_OUT:
            phase = "Walking to assembly"
        elif self.r65 and self.care.pickup_for(task) is not None:
            phase = "Joining escort"
        elif task.owner:
            robot = self.robots_by_id[task.owner]
            phase = "Escorting" if any(self.detected[k] is task for k in robot.group) else "Approaching"
        elif task.staged_at is not None:
            phase = "Intermediate refuge"
        elif task.state == VictimState.UNREACHABLE:
            phase = "Temporarily blocked"
        elif task.detected_at is not None:
            phase = "Awaiting assignment"
        else:
            phase = "Undiscovered"
        reason = task.waiting_reason if phase in ("Awaiting assignment", "Temporarily blocked",
                                                 "Intermediate refuge", "Joining escort") else phase
        status = dict(open=task.responsibility_open, phase=phase, reason=reason,
                      first_review=task.first_review, detecting_robot=task.detecting_robot,
                      candidates=task.candidate_reviews)
        if self.r47 and task.responsibility_open:
            milestone = max(tick for tick in (task.detected_at, task.last_rescue_progress,
                                              task.roof_arrived_at, task.boarded_at) if tick is not None)
            owner = self.robots_by_id.get(task.owner)
            strategy = phase
            if phase in ("Awaiting assignment", "Temporarily blocked", "Intermediate refuge"):
                strategy = "Review on changed observations, fleet availability or periodic retry"
            elif phase == "Approaching":
                strategy = "Replan or transfer stalled approach to a feasible available robot"
            status.update(owner=task.owner, since_detection=self.steps - task.detected_at,
                          since_progress=self.steps - milestone,
                          alternate_candidates=[unit.id for unit in self.robots
                                                if unit is not owner and self.care.available(unit)],
                          route_steps=max(len(owner.route) - 1, 0) if owner else None,
                          recovery_strategy=strategy)
        return status

    def rescue_explanation(self, task):
        return explain(self, task, self.rescue_status(task))

    def rescue_counts(self):
        counts = Counter(self.rescue_status(task)["phase"] for task in self.detected.values())
        return dict(counts)

    def robot_activity(self):
        counts = Counter()
        for robot in self.fleet:
            phase = ("Destroyed" if robot.destroyed else "Disabled" if not robot.operational else
                     "Withdrawn" if robot.withdrawn else "Sheltering" if robot.sheltered else
                     "Stranded" if robot.state == "STRANDED" else "Charging" if robot.state == "CHARGING" else
                     "Waiting" if robot.id in self.service.requests else
                     "Escorting" if robot.group else "Approaching victim" if robot.task is not None else
                     "Searching" if robot.id in self.coordinator.claims or robot.id in self.coordinator.frontiers else "Waiting" if robot.route else "Idle")
            counts[phase] += 1
        return dict(counts)

    def continue_mission(self,limit=None):
        if self.complete or self.terminated:
            return
        if limit is not None:
            if limit <= self.steps:
                raise ValueError("Continuation limit must exceed the current tick.")
            self.tick_limit=limit
        elif self.steps >= self.tick_limit:
            self.tick_limit=float("inf")
        if self.r49 and self.stop_kind in {"blocked", "awaiting access"}:
            self._dispatch_stamp = None
            self.coordinator.no_frontier.clear()
            self.coordinator.intake_retry.clear()
        self.suspended=False
        self._useful_tick=self.steps
        self.stop_kind=None
        self.running=True
        self.status = "Mission running after continuation"
        if self.r48:
            self.end_reason = None
            self.outcome = self.status
        self.log(self.status)

    def flood_status(self, *, inspect=False):
        """Mission-control summary. Robot planning consumes the observation graph directly."""
        if not (self.deployed or self.running or self.steps):
            return dict(level=0, threatened_floors=[])
        wet = ({**self.building.disaster_severity, **self.physics.roof_water} if inspect else
               {cell: report.severity for cell, report in self.knowledge.cells.items() if report.severity})
        threatened = {cell[0] for cell in wet}
        threatened.update(cell[0] for cell, deadline in self.knowledge.deadlines.items()
                          if deadline <= self.steps + 12)
        return dict(level=max(wet.values(), default=0), threatened_floors=sorted(threatened))

    def actual_flood_water(self):
        """Operator visualization. This map is never used by the fleet's planner."""
        if self.scenario != Scenario.FLOOD:
            return {}
        return {**self.building.disaster_severity, **self.physics.roof_water} if self.r3 else self.building.disaster_severity

    def flood_display(self, water):
        floors = {cell[0] for cell in water}
        horizon = self.steps + 12
        threatened = floors | {cell[0] for cell, deadline in self.knowledge.deadlines.items()
                               if self.steps < deadline <= horizon}
        return dict(level=max(water.values(), default=0), wet_floors=sorted(floors),
                    threatened_floors=sorted(threatened), wet_cells=len(water),
                    roof_wet=sum(cell[0] == self.roof_floor for cell in water))

    def fleet_counts(self):
        fleet = self.fleet
        if self.r46:
            counts = self.robot_activity()
            result = dict(primary=sum(not r.reserve for r in fleet),
                          active=sum(r.operational and not (r.withdrawn or r.sheltered or r.recalling)
                                     and r.state != "STRANDED" and (not r.reserve or r.deployed) for r in fleet),
                          idle=counts.get("Idle",0),assigned=sum(r.task is not None for r in self.robots),
                          disabled=counts.get("Disabled",0),destroyed=counts.get("Destroyed",0),
                          backups_available=sum(r.operational and not r.deployed for r in self.reserves),
                          backups_deployed=sum(r.deployed for r in self.reserves),
                          withdrawn=counts.get("Withdrawn",0))
            return result
        return dict(primary=sum(not r.reserve for r in fleet), active=sum(r.operational and not r.withdrawn and not r.sheltered
                    and (not r.reserve or r.deployed) for r in fleet), idle=sum(r.operational and not r.task for r in self.robots),
                    assigned=sum(bool(r.task) for r in self.robots), disabled=sum(r.disabled_since is not None for r in fleet),
                    destroyed=sum(r.destroyed for r in fleet), backups_available=sum(r.operational and not r.deployed
                    for r in self.reserves), backups_deployed=sum(r.deployed for r in self.reserves),
                    withdrawn=sum(r.withdrawn for r in fleet))

    def floor_progress(self, floor):
        return floor, sum(cell[0] == floor for cell in self.found), sum(cell[0] == floor for cell in self.completed_people)

    @property
    def covered_cells(self):
        return len(self.blueprint.indoor.intersection(self.visible))

    @property
    def clearance(self):
        return Counter(room.state.value for room in self.rooms.values())

    def terminate(self, reason):
        self.running, self.terminated = False, True
        self.status = self.outcome = reason
        self.log(reason)

    def usable_energy(self, robot):
        return robot.power.usable

    def rescue_energy(self, robot, approach, escort, people, eta, refuge):
        known = self.knowledge.cells
        def cost(path, count):
            return sum(edge_energy(a, b, known[b].severity if b in known else 0, count)
                       for a, b in zip(path, path[1:]))
        travel = cost(approach, 0) + cost(escort, len(people))
        # Escort goals already place the robot in the same exterior/refuge zone.
        # Retain an additional withdrawal margin for the last steps or a safe turn.
        if self.r2:
            itinerary = travel + ASSIST_ENERGY * len(people) + eta * (WAIT_ENERGY + SENSOR_ENERGY)
            post_trip = self.service.destination_energy(escort[-1], eta, refuge, robot.power.usable-itinerary)
            trace = current_trace.get()
            if trace:
                trace.event("itinerary_energy", required_energy=itinerary+post_trip, travel_energy=travel,
                            assistance_energy=ASSIST_ENERGY * len(people), duration=eta,
                            per_tick_energy=WAIT_ENERGY + SENSOR_ENERGY, post_trip_energy=post_trip,
                            usable_energy=robot.power.usable,
                            formula="travel + assistance + duration * per_tick_energy + post_trip_energy")
            return itinerary + post_trip
        return travel + ASSIST_ENERGY * len(people) + eta * (WAIT_ENERGY + SENSOR_ENERGY) + (4 if refuge else 2)

    def spend(self, robot, cost):
        if cost > robot.power.usable + 1e-7:
            self.stats["battery_failures"] += 1
            self.fail(robot, "usable primary and reserve energy exhausted")
            return False
        if robot.power.consume(cost):
            self.stats["reserve_activations"] += 1
            message = ("Primary reached its protected threshold. Reserve active until powered service"
                       if self.r2 else "Switched irreversibly to reserve battery. Rechecking the current itinerary")
            self.note(robot, message)
            robot.route_revision = -1
            if self.r1:
                self.coordinator.pause(robot, "Reserve battery activated; reviewing route")
            elif self.f4:
                self.release_search(robot)
        robot.battery = robot.power.percentages[0 if robot.power.active == "primary" else 1]
        return True

    def release_search(self, robot, reason=None):
        if self.r1:
            self.coordinator.release(robot, reason)
        elif self.f4:
            self.coordinator.release(robot)
        else:
            self.coordinator.floors.release(robot)

    def fail(self, robot, reason, *, permanent=False):
        if robot.destroyed or (robot.disabled_since is not None and not permanent):
            return
        if self.r11:
            self.coordinator.on_primary_failure(robot)
        if self.r2:
            self.service.release(robot, "Charging request cancelled because robot cannot operate")
            robot.sheltered = False
            robot.failure_reason = reason
            self.stats["loss: " + reason] += int(permanent)
        self.care.release(robot, reason)
        self.release_search(robot, f"Reallocate search after {reason}")
        self.table.release(robot.id)
        robot.last_known = robot.position
        robot.destroyed = permanent
        robot.disabled_since = None if permanent else self.steps
        robot.state = "DESTROYED" if permanent else "DISABLED"
        self.note(robot, f"{robot.state} at {robot.position}. {reason}")

    def assess_exposure(self):
        for robot in self.robots:
            if robot.destroyed:
                continue
            cell = robot.position
            robot_open = self.physics.structurally_open(cell) if self.r6 else self.physics.open(cell)
            if robot.sheltered:
                if robot_open:
                    continue
                robot.sheltered = False
                self.note(robot, "Previously reached rooftop refuge is no longer safe")
            if robot.withdrawn and robot_open:
                continue
            if robot.withdrawn:
                robot.withdrawn = False
                self.request_recall(robot, "Previously reached refuge became unsafe")
            if self.physics.blocked(cell):
                self.fail(robot, "physical blockage or collapse", permanent=True)
            elif not self.r6 and self.physics.severity(cell) >= 3:
                submerged = self.scenario == Scenario.FLOOD
                permanent = not submerged or (robot.disabled_since is not None and
                                               self.steps - robot.disabled_since >= 12)
                self.fail(robot, "flood exposure" if submerged else "fire or smoke exposure", permanent=permanent)

    def backup_recovery(self, keys):
        if self.r11:
            self.coordinator.recover_victims(keys)
            return
        primaries = [r for r in self.robots if not r.reserve and r.operational and not r.withdrawn and not r.recalling]
        backups = [r for r in self.reserves if not r.deployed and r.operational]
        if not backups:
            return
        for key in keys:
            task = self.detected[key]
            deadline = self.safe_until(task.position)
            # Keep an immediately finishing primary eligible where known time and connectivity allow.
            if any(r.task and r.plan and r.escorting and 0 < len(r.route) <= 7
                   and self.knowledge.graph.weakly_connected(r.position, task.position)
                   and self.steps + len(r.route) + self.knowledge._heuristic(r.position, task.position) + 6 < deadline
                   and r.power.usable > 14 for r in primaries):
                continue
            primary_reviews = [self.care.evaluate(robot, [key]) for robot in primaries
                               if self.care.available(robot)] if self.f4 else ()
            if self.f4:
                if any(plan or reason in self.care.transient for plan, reason in primary_reviews):
                    continue
            elif any(self.care.available(r) and self.care.evaluate(r, [key])[0] for r in primaries):
                continue
            options = [(plan.eta + 0.15 * plan.weight, r.id, r, plan) for r in backups
                       if (plan := self.care.evaluate(r, [key])[0]) is not None]
            if options:
                _, _, robot, plan = min(options)
                if self.care.take(robot, key, plan):
                    robot.deployed = True
                    self.robots.append(robot)
                    backups.remove(robot)
                    self.stats["backup_deployments"] += 1
                    self.note(robot, f"Dispatched from external deployment for {task.id}; no eligible primary itinerary")
            if not backups:
                break

    def request_recall(self, robot, reason):
        if not robot.recalling:
            if self.r2:
                self.service.release(robot, "Charging request cancelled for emergency withdrawal")
            robot.recalling = True
            self.stats["emergency_recalls"] += 1
            self.note(robot, f"Recall requested. {reason}")
            self.release_search(robot, "Emergency recall")

    def withdrawal(self, robot):
        recorder = getattr(self, "route_tracer", None)
        if recorder is not None and recorder.matches(robot.id, "withdrawal", "BFS"):
            with self.robot_planner.inspect(robot, "withdrawal", executor="BFS"):
                return self._withdrawal(robot)
        return self._withdrawal(robot)

    def _withdrawal(self, robot):
        w = self.robot_map
        outside = self.service.parking if self.r2 else self.blueprint.exterior
        if robot.position in outside or (
                not self.r2 and robot.position in self.blueprint.roof_zone
                and w.safe_until(robot.position) > self.steps + 10):
            if not robot.withdrawn:
                robot.withdrawn, robot.route = True, []
                robot.state = "WITHDRAWN"
                self.note(robot, "Parked in the indoor staging area" if self.r65 else
                          "Reached safe exterior" if robot.position in self.blueprint.exterior
                          else "Reached modeled rooftop refuge")
            return
        if self.f4:
            if (robot.route and robot.state == "RECALL" and robot.waits < 5
                    and self.robot_planner.valid(robot.route, self.robot_planner.obstacles(robot.position))
                    and self._withdrawal_energy(robot.route) <= robot.power.usable):
                return
            trace = current_trace.get()
            tree = self.robot_planner.arrivals(robot.position)
            robot.route = []
            robot.state = "RECALL"
            robot.route_revision = w.graph.revision
            roof = self.blueprint.roof_zone
            if self.r4 and robot.position in self.blueprint.roof_cells:
                roof = self.blueprint.roof_cells
            for refuge, zone in ((False, outside), (True, roof)):
                options = []
                for goal in zone & tree.distances.keys():
                    eta = tree.distances[goal]
                    dwell = 10
                    if self.r4 and refuge:
                        dwell = 1 if robot.position in self.blueprint.roof_cells else 8
                    slack = w.safe_until(goal) - self.steps - eta
                    if slack <= dwell:
                        if trace:
                            trace.reject_route("withdrawal destination fails dwell safety", tree.route(goal),
                                               node=goal, arrival_tick=self.steps + eta,
                                               target_deadline=w.safe_until(goal), safety_slack=slack, dwell=dwell)
                        continue
                    path = tree.route(goal)
                    energy = self._withdrawal_energy(path)
                    if trace:
                        trace.event("route_energy", node=goal, required_energy=energy,
                                    usable_energy=robot.power.usable, arrival_tick=self.steps + eta,
                                    target_deadline=w.safe_until(goal), safety_slack=slack,
                                    formula="sum(edge_energy + wait_draw + sensor_draw)",
                                    wait_draw=WAIT_ENERGY, sensor_draw=SENSOR_ENERGY)
                        if energy > robot.power.usable:
                            trace.reject_route("insufficient usable energy for withdrawal", path,
                                               required_energy=energy, usable_energy=robot.power.usable)
                    if energy <= robot.power.usable:
                        priority = eta
                        if self.r4 and refuge:
                            priority = (-min(slack, self.tick_limit-self.steps), eta, goal not in self.blueprint.roof_zone)
                        options.append((priority, energy, goal, path))
                if options:
                    _, energy, goal, path = min(options)
                    if self.r2 and refuge and goal == robot.position:
                        report = self.knowledge.cells.get(goal)
                        if self.r4 and not self.r6 and report and report.severity:
                            robot.state = "STRANDED"
                            self.note(robot, "No safer forecast-safe relocation from current rooftop position")
                            return
                        robot.sheltered, robot.state = True, "ROOFTOP REFUGE"
                        self.note(robot, "Sheltered on rooftop; no feasible exterior withdrawal")
                        return
                    if self.r65:
                        path = self.robot_planner.choose(robot, path, purpose="withdrawal",
                                                         assess=lambda route: self._withdrawal_energy(route) <= robot.power.usable)
                    robot.route = list(path)
                    self.robot_planner.inspect_adoption(trace, path, Algorithm.BFS)
                    self.note(robot, f"Withdrawing to {goal} with {energy:.1f} estimated energy")
                    return
                if not tree.complete:
                    self.note(robot, "Withdrawal search deferred by current planning budget")
                    return
            if self.r2:
                robot.state = "STRANDED"
            self.note(robot, "Awaiting a forecast-safe withdrawal route within usable energy")
            return
        if robot.route and robot.route_revision == w.graph.revision and robot.state == "RECALL" and robot.waits < 5:
            return
        goals = [self.blueprint.apron(gate, 2, 1) for gate in self.blueprint.entrances]
        ground = [(len(path), cost, path) for target in goals
                  if (result := self.route(robot, robot.position, target, blocked=self.known_people()))[0]
                  for path, cost in [result]]
        roof = []
        if not ground:
            for target in sorted(self.blueprint.roof_zone, key=lambda c: (w._heuristic(robot.position, c), c))[:4]:
                path, cost = self.route(robot, robot.position, target, blocked=self.known_people())
                if path and w.safe_until(target) > self.steps + len(path) + 10:
                    roof.append((len(path), cost, path))
        robot.route = min(ground or roof)[2] if ground or roof else []
        robot.route_revision, robot.state = w.graph.revision, "RECALL"
        if not robot.route:
            self.note(robot, "Awaiting a feasible withdrawal route")

    def review_shelter(self, robot):
        observation = self.knowledge.cells.get(robot.position)
        threatened = self.robot_map.safe_until(robot.position) <= min(self.tick_limit, self.steps+10)
        if robot.sheltered and (threatened or (observation and observation.severity)):
            robot.sheltered = False
            self.stats["shelter_relocations"] += 1
            self.note(robot, "Observed hazard threatens rooftop shelter; reviewing physical retreat")

    def _withdrawal_energy(self, path):
        observed = self.knowledge.cells
        return sum(edge_energy(a, b, observed[b].severity if b in observed else 0) +
                   WAIT_ENERGY + SENSOR_ENERGY for a, b in zip(path, path[1:]))

    def known_people(self):
        return {task.position for task in self.detected.values() if task.position is not None}

    def _escape_risk(self, robot):
        if robot.position in self.blueprint.exterior:
            return None
        w = self.robot_map
        if not self.r6 and self.safe_until(robot.position) <= self.steps + 8:
            return "Observed forecast threatens the current position"
        portals = list(self.blueprint.entrances) + list(self.blueprint.hatches)
        viable = [w._heuristic(robot.position, gate) for gate in portals
                  if w.graph.weakly_connected(robot.position, gate)]
        if not viable:
            return None if self.r6 else "Discovered structural changes isolate the current area"
        floor = robot.position[0]
        if not self.r6 and floor > 0 and floor < self.roof_floor:
            nearby_links = [(a, b) for a, b in self.blueprint.vertical if a[0] == floor
                            and b in w.adjacency.get(a, {}) and w.graph.weakly_connected(robot.position, a)]
            if nearby_links and all(min(self.safe_until(a), self.safe_until(b)) <=
                                    self.steps + w._heuristic(robot.position, a) + 5 for a, b in nearby_links):
                return "Observed hazards threaten all known staircase approaches"
        lower_bound = min(viable)
        if not self.r2 and robot.power.usable <= lower_bound * 0.6 + 7:
            return "Usable energy is approaching the withdrawal budget"
        return None

    def _choose(self, robot):
        threat = self._escape_risk(robot)
        if threat:
            self.request_recall(robot, threat)
        if robot.task is not None:
            if self.care.prepare(robot):
                return
        if self.r3 and not self.r6 and robot.task is None and self.service.shelter_if_no_ground_return(robot):
            return
        if robot.recalling or self._closing:
            self.request_recall(robot, "Search and rescue are finishing")
            self.withdrawal(robot)
            return
        if self.r62 and self.flood_emergency and self.air.clear_boarding_path(robot):
            return
        if self.r2:
            if self.service.move(robot) or self.service.proactive(robot):
                return
            if self.r11 and self.coordinator.intake(robot):
                self.service.review_search(robot, robot.route)
                return
            self.coordinator.scout(robot)
            room = self.rooms.get(self.coordinator.claims.get(robot.id))
            self.service.review_search(robot, robot.route, room=room)
            return
        if self.r11 and self.coordinator.intake(robot):
            return
        self.coordinator.scout(robot)

    def check_refuge(self):
        for key in sorted(self.protected):
            task = self.detected[key]
            if not self.physics.open(task.position):
                self.protected.remove(key)
                if self.r3:
                    self.air.lose_refuge(key)
                task.state, task.protected_at, task.exit_used = VictimState.DETECTED, None, None
                task.recovery = True
                self.knowledge.observe(task.position, self.steps, self.physics.blocked(task.position),
                                       self.physics.severity(task.position))
                task.record(self.steps, "Refuge distress report. Protection lost")
                self.log(f"Refuge distress report from {task.id} at {task.position}. Protection lost")

    def record_move_hold(self, robot, code, detail, **evidence):
        target = evidence.get("target")
        if self.r65 and target is not None:
            previous = robot.route_block
            if not previous or (previous["source"], previous["target"], previous["reason"]) != (
                    robot.position, target, detail):
                robot.route_block = dict(robot=robot.id, tick=self.steps + 1, source=robot.position,
                                         target=target, code=code, reason=detail)
        tracer = getattr(self, "route_tracer", None)
        if tracer is not None:
            tracer.held(robot, self.steps + 1, code, detail, **evidence)
        if self.r62 and robot.task is not None:
            for key in robot.group or (robot.task,):
                record(self.detected[key], self.steps, code, detail, robot=robot.id, **evidence)

    def blockage_reason(self, cell, source=None):
        """Describe a physical blockage for the operator without changing robot knowledge."""
        b = self.building
        shaft = self.blueprint.vertical.get((source, cell)) if source is not None else None
        if shaft in b.closed_staircases:
            return "Staircase damaged" if shaft in b.damaged_stairs else "Staircase closed"
        if cell in b.closed_exits:
            return "Exit closed"
        if cell in b.structural_damage or cell in self.physics.roof_blocked:
            return "Structural damage or rubble blocks the cell"
        if cell in b.dynamic_obstacles:
            return "Door closed" if cell in self.blueprint.doors else "Obstacle blocks the cell"
        if cell in b.static_blocked:
            return "Wall blocks the cell"
        if self.physics.severity(cell) >= UNSAFE_SEVERITY:
            return {Scenario.FIRE: "Fire or smoke blocks human travel",
                    Scenario.FLOOD: "Water depth blocks human travel"}.get(
                        self.scenario, "Hazard blocks human travel")
        return None

    def _moves(self, ready):
        positions = {r.id: r.position for r in self.fleet if not r.destroyed}
        positions.update({task.id: task.position for task in self.tasks.values() if task.position is not None})
        candidates, groups, priority = {}, {}, []
        ranked = sorted(ready, key=lambda r: (-int(bool(r.group)) * 4 - r.waits, r.id))
        for robot in ranked:
            priority.append(robot.id)
            if len(robot.route) < 2 or robot.next_step_tick > self.steps or robot.id in self.care.pickups:
                continue
            target = robot.route[1]
            if not self.robot_edge_allowed(robot.position, target):
                self.record_move_hold(robot, "indoor_boundary", "Robot must stay inside after entry", target=target)
                robot.route = []
                continue
            if self.r3 and self.air.uses_pad and target == self.air.pad:
                self.record_move_hold(robot, "traffic_obstruction", "Aircraft currently occupies the boarding pad", target=target)
                continue
            if self.r2 and not self.service.permits(robot.id, target):
                if self.r65:
                    self.record_move_hold(robot, "service_reservation", "Charging dock or holding cell reserved",
                                          target=target)
                continue
            if not self.physics.link(robot.position, target, protected_robot=self.r6 and not robot.group):
                if self.r62 and (self.r65 or robot.task is not None):
                    connected = self.physics.link(robot.position, target, protected_robot=True)
                    self.record_move_hold(robot, "no_human_safe_route" if connected else "structural_obstruction",
                                          self.blockage_reason(target, robot.position) or
                                          self.blockage_reason(robot.position) or "Physical link is impassable", target=target)
                # An attempted adjacent move is a legitimate contact observation.
                terrain = self.knowledge.observe(target, self.steps, self.physics.blocked(target), self.physics.severity(target))
                link = (self.knowledge.observe_edge(robot.position, target, self.steps, False)
                        if not self.r6 or not self.physics.link(robot.position, target, protected_robot=True)
                        else False)
                if self.f4 and (terrain or link):
                    self.stats["physical_blocks"] += 1
                    if self.r1 and terrain:
                        self.coordinator.reinspection(target, self.steps, f"Observed obstruction during move to {target}")
                    self.note(robot, f"Physical move blocked from {robot.position} toward {target}; shared observation")
                continue
            followers = [self.detected[key] for key in robot.group]
            hold = 2 if any(task.mobility != "mobile" for task in followers) else 1
            if self.r4 and (not self.r6 or robot.group) and self.safe_until(target) <= self.steps+hold:
                self.stats["forecast_move_holds"] += 1
                self.record_move_hold(robot, "hazard_deadline", "Observed deadline prevents the next convoy move",
                                      target=target, deadline=self.safe_until(target))
                continue
            cost = edge_energy(robot.position, target, self.physics.severity(target), len(followers))
            if cost > robot.power.usable + 1e-7:
                if self.r65:
                    self.record_move_hold(robot, "insufficient_energy", "Insufficient battery for next movement",
                                          target=target, required_energy=cost, usable_energy=robot.power.usable)
                self.stats["battery_failures"] += 1
                self.fail(robot, "usable primary and reserve energy exhausted")
                continue
            train = [(robot.id, target)]
            previous = robot.position
            for task in followers:
                if not self.physics.link(task.position, previous):
                    if self.r62:
                        connected = self.physics.link(task.position, previous, protected_robot=True)
                        self.record_move_hold(robot, "no_human_safe_route" if connected else "structural_obstruction",
                                              self.blockage_reason(previous, task.position) or
                                              self.blockage_reason(task.position) or
                                              "The victim cannot safely follow this link", target=previous)
                    if self.r4:
                        self.knowledge.observe(previous, self.steps, self.physics.blocked(previous), self.physics.severity(previous))
                        if not self.r6 or not self.physics.link(task.position, previous, protected_robot=True):
                            self.knowledge.observe_edge(task.position, previous, self.steps, False)
                    break
                if self.r4 and self.safe_until(previous) <= self.steps+hold:
                    self.stats["forecast_move_holds"] += 1
                    if self.r65:
                        self.record_move_hold(robot, "hazard_deadline", "Hazard forecast blocks the follower",
                                              target=previous)
                    break
                train.append((task.id, previous))
                previous = task.position
            else:
                candidates.update(train)
                priority.extend(owner for owner, _ in train[1:])
                groups[robot.id] = {owner for owner, _ in train}
        if self.r3 and (passenger := self.air.walking_proposal()):
            owner, target = passenger
            candidates[owner] = target
            priority.append(owner)
        if self.r65:
            for owner, target in self.care.pickup_moves(positions):
                candidates[owner] = target
                priority.append(owner)
            for owner, target in self.care.ground_moves(positions):
                candidates[owner] = target
                priority.insert(0, owner)
        moves = arbitrate_trains(positions, candidates, priority, groups, preserve_followers=self.r61 and self.scenario == Scenario.EARTHQUAKE)
        if self.r62 and self.flood_emergency and len(groups) >= 2:
            alternative = arbitrate_trains(positions, candidates, priority, groups, preserve_followers=True)
            if len(alternative) > len(moves) and moves.keys() <= alternative.keys():
                moves = alternative
                self.stats["additional_convoy_moves"] += 1
        self.metrics.conflicts += len(candidates.keys() - moves.keys())
        if self.f4:
            moves = self.traffic.recover(ready, positions, candidates, moves, priority, groups)
            if self.r62:
                for robot in ready:
                    if robot.id in candidates and robot.id not in moves:
                        self.record_move_hold(robot, "traffic_obstruction",
                                              "Collision arbitration denied the proposed physical move",
                                              target=candidates[robot.id])
        else:
            cycles = {frozenset(c) for c in wait_cycles(positions, candidates, moves)}
            cycles.update(frozenset((r.id,)) for r in ready if r.waits >= 5 and r.id in candidates and r.id not in moves)
            for cycle in sorted(cycles - self._episodes, key=lambda group: sorted(group)):
                self.log("Traffic wait or deadlock involving " + ", ".join(sorted(cycle)))
            self.metrics.deadlocks += len(cycles - self._episodes)
            self._episodes = cycles
        final = [moves.get(owner, pos) for owner, pos in positions.items()]
        directed = {(positions[owner], dest) for owner, dest in moves.items()}
        if len(set(final)) != len(final) or any((b, a) in directed for a, b in directed):
            self.metrics.collisions += 1
            raise RuntimeError("Invalid simultaneous movement")
        if self.f4:
            self.traffic.reserve(ready, positions, moves)
            return moves
        self.table.clear()
        for owner, target in moves.items():
            self.table.claim(owner, positions[owner], target, self.steps + 1)
        for robot in ready:
            if robot.id in moves:
                for offset, (a, b) in enumerate(zip(robot.route[1:5], robot.route[2:6]), 2):
                    if not self.table.claim(robot.id, a, b, self.steps + offset):
                        break
        return moves

    def robot_edge_allowed(self, source, target):
        return not self.r65 or source in self.blueprint.exterior or target not in self.blueprint.exterior

    def _commit(self, ready, moves):
        if self.r65 and moves:
            self._last_physical_move = self.steps + 1
        for task in self.tasks.values():
            task.previous_position = task.position
            if task.id in moves:
                task.move(moves[task.id])
                if self.r47:
                    task.last_rescue_progress = self.steps + 1
                if self.flood_emergency and task.position[0] > task.previous_position[0] and task.first_safe_floor_at is None:
                    task.first_safe_floor_at = self.steps + 1
                    task.record(self.steps + 1, f"Reached higher safe floor {task.position[0]+1}")
                if self.r3 and task.state == VictimState.BOARDING_AIR:
                    self.air.moved(task)
                elif self.r65 and task.state == VictimState.WALKING_OUT:
                    self.care.ground_moved(task)
                elif not self.r65 or not self.care.pickup_moved(task):
                    task.state = VictimState.ESCORTING
        for robot in ready:
            target = moves.get(robot.id)
            if target is None:
                robot.waits += (bool(robot.route) and (not self.f4 or robot.next_step_tick <= self.steps)
                                and not (self.r65 and robot.id in self.care.pickups))
                if not robot.withdrawn and robot.operational:
                    self.spend(robot, WAIT_ENERGY)
                continue
            severity, people = self.physics.severity(target), len(robot.group)
            energy = edge_energy(robot.position, target, severity, people)
            tracer = getattr(self, "route_tracer", None)
            observing = tracer is not None and tracer.observing(robot.id)
            before = robot.power.usable if observing else None
            self.spend(robot, energy)
            robot.waits = 0
            if self.r65:
                robot.route_block = None
            robot.distance += 1
            if robot.position in self.blueprint.exits and target in self.blueprint.exterior:
                robot.last_portal = robot.position
            if self.r1:
                self.coordinator.moved(robot, robot.position, target)
            applied = self.planner.moved(robot, target) if self.r45 else None
            if observing:
                a, b = robot.position, target
                tracer.moved(robot, b, self.steps + 1, dict(
                    source=a, target=b, required_energy=energy, usable_before=before,
                    usable_after=robot.power.usable, severity=severity, people=people,
                    vertical=a[0] != b[0], arrival_tick=self.steps + 1,
                    formula="0.45 + 0.30 * vertical + 0.12 * severity + 0.15 * people",
                    robot_traversable=self.physics.link(a, b, protected_robot=self.r6),
                    human_traversable=self.physics.link(a, b),
                ), applied)
            old_floor = robot.position[0]
            if self.search_graphs is not None:
                self.search_graphs.moved(robot.id, self.steps + 1, robot.position, target)
            robot.position = target
            robot.route = robot.route[1:]
            if self.r65 and target[0] != old_floor:
                self.log(f"{robot.id} entered floor {target[0]+1}")
            if self.r47 and robot.task is not None and not robot.group:
                self.detected[robot.task].last_rescue_progress = self.steps + 1
            if not robot.entered and target in self.blueprint.entrances:
                robot.entered = True
                if self.r1:
                    robot.ground_entry_at = self.steps
                self.note(robot, f"Entered through {target}")
            if robot.group:
                robot.state = "ESCORTING"
                if any(self.detected[key].mobility != "mobile" for key in robot.group):
                    robot.next_step_tick = self.steps + 2
                self.care.finish(robot)
            elif self.r2 and robot.id in self.service.requests:
                robot.state = self.service.requests[robot.id].phase
            else:
                robot.state = ("RECALL" if robot.recalling else "APPROACHING" if robot.task is not None else "SEARCHING")

    @property
    def completed_people(self):
        return self.evacuated | (self.air_evacuated if self.r3 else self.protected)

    @property
    def managed_people(self):
        walking = self.care.ground_walkers.keys() if self.r65 else set()
        return self.completed_people | self.protected | (self.air.onboard if self.r3 else set()) | walking

    @property
    def rescue_complete(self):
        return len(self.completed_people) == self.expected_victims

    @property
    def clearance_complete(self):
        rooms_done = all(room.state == RoomState.CLEARED for room in self.rooms.values())
        if self.r61:
            # The physical intervention can invalidate inspection after the room status pass.
            return rooms_done and all(not room.needs_entry and not room.remaining for room in self.rooms.values())
        return rooms_done and (self.r6 or self.covered_cells == self.map_cell_count)

    def robot_outcomes(self):
        units = [robot for robot in self.fleet if not robot.reserve or robot.deployed]
        safe = sum(robot.operational and self.physics.open(robot.position) and
                   (robot.position in self.blueprint.exterior or self.r65 and robot.withdrawn or robot.sheltered and
                    robot.position in self.blueprint.roof_zone) for robot in units)
        return dict(required=len(units), safe=safe, unresolved=len(units)-safe,
                    destroyed=sum(robot.destroyed for robot in units),
                    disabled=sum(robot.disabled_since is not None for robot in units))

    @property
    def mission_state(self):
        if self.r6:
            if self.complete:
                return "MISSION SUCCESS"
            if self.stop_kind == "cancelled":
                return "CANCELLED"
            if self.stop_kind == "awaiting access":
                return "AWAITING RECOVERY"
            if self.running and self.rescue_complete:
                return "SEARCHING REMAINING ROOMS"
            if self.running and len(self.detected) == self.expected_victims:
                return "EVACUATING REMAINING VICTIMS"
        if self.complete:
            return ("RESCUE SUCCESS" if self.completion_mode == "rescue" and self.expected_victims
                    else "COMPLETE")
        if self.stop_kind == "benchmark horizon":
            return "BENCHMARK CUTOFF"
        if self.terminated or self.suspended:
            return "BLOCKED / INCOMPLETE"
        if self.running:
            return "RUNNING"
        return "PAUSED" if self.deployed else "STANDBY"

    def _suspend(self, kind, reason):
        self.running, self.suspended = False, True
        self.stop_kind = kind
        self.end_reason = self.status = self.outcome = reason
        self.log(reason)

    def _access_stamp(self):
        return (self.building.structure_revision, self.service.revision, self.air.enabled,
                self.robot_map.structural_revision, len(self.detected),
                tuple((robot.id, robot.operational) for robot in self.fleet),
                self.hydraulics.machine.revision if self.hydraulics else None)

    def wake_for_recovery(self):
        if self.stop_kind == "awaiting access" and self._awaiting_stamp != self._access_stamp():
            self.continue_mission()

    def cancel(self):
        if self.r6 and not self.complete and not self.terminated:
            self.stop_kind = "cancelled"
            self.end_reason = "Operator stopped the mission. Unfinished work retained."
            self.suspended = False
            self.terminate(self.end_reason)

    def _rescue_completion(self):
        """Finalize physical objectives, or retain their unfinished state for recovery."""
        room_objective = not self.r6 or self.clearance_complete
        completed = self.completed_people
        if (len(completed) == self.expected_victims and room_objective and
                (not self.r6 or len(self.detected) == self.expected_victims and not self.air.onboard)):
            self.complete = True
            self.stop_kind = "success" if self.r6 else "rescue success"
            self.end_reason = ("All victims discovered and delivered. All required rooms inspected."
                               if self.r6 else "All configured victims delivered to final safety")
            self.terminate(self.end_reason)
            return
        if self.steps >= self.tick_limit:
            self._suspend("benchmark horizon", "Benchmark horizon reached; unfinished state retained")
            return

        # Replanning, an empty aircraft trip and repeated physical backtracking
        # cannot restart this clock. New search evidence or custody progress can.
        milestones = set()
        for key, task in self.detected.items():
            milestones.add((key, "detected"))
            milestones.update((key, phase) for phase, reached in (
                ("contact", task.assisted), ("upper floor", task.first_safe_floor_at is not None),
                ("intermediate refuge", task.staged_at is not None), ("roof", task.roof_arrived_at is not None),
                ("boarded", task.boarded_at is not None), ("delivered", key in completed)
            ) if reached)
            if task.position is not None and task.assisted and key not in completed:
                milestones.add((key, task.position))
        milestones.update((name, "entered") for name, room in self.rooms.items() if room.first_entry is not None)
        if self.r6:
            milestones.update((name, "observed", cell) for name, room in self.rooms.items()
                              for cell in room.cells - room.remaining)
            milestones.update((name, "inspected") for name, room in self.rooms.items()
                              if not room.needs_entry and not room.remaining)
        coverage = self.covered_cells
        if milestones - self._rescue_milestones or coverage > self._maximum_coverage:
            self._rescue_milestones.update(milestones)
            self._maximum_coverage = max(coverage, self._maximum_coverage)
            self._useful_tick = self.steps

        if self.r65:
            self._check_standard_stall(completed)
            return

        flying = bool(self.air.onboard and self.air.next_event in ("depart", "destination", "delivery"))
        if self.r6:
            flying = self.air.next_event in {"approach", "land", "board", "depart", "destination", "delivery", "return"}
            if self.r61 and self.air.onboard and self.air.state == "BOARDING":
                flying |= self.steps <= self.air.board_until
            if (flying or (any(self.service.slots.values()) and self.service.requests)
                    or self.site_recovery is not None and self.site_recovery.pending
                    or self.hydraulics is not None and self.hydraulics.recovering):
                return
        if self.steps - self._useful_tick >= 120 and not flying:
            if self.r6:
                self._awaiting_stamp = self._access_stamp()
                incomplete = self.expected_victims - len(completed)
                rooms = sum(room.needs_entry or bool(room.remaining) for room in self.rooms.values())
                reason = "Awaiting access, power, or a feasible rescue. Resume to retry."
                if self.r62:
                    if self.hydraulics and self.hydraulics.machine.state.value == "Failed":
                        reason = "Drainage pump failed. Restore pumping or open another human-safe route."
                    else:
                        needs = Counter(self.rescue_explanation(task)["next_action"] for task in self.detected.values()
                                        if task.responsibility_open)
                        if needs:
                            reason = next((action for action, _ in needs.most_common() if action), reason)
                        elif rooms:
                            reason = "Physical access to the remaining rooms is required."
                self._suspend("awaiting access", f"{incomplete} living unresolved, {rooms} rooms unfinished. {reason}")
                return
            unresolved = self.expected_victims - len(completed)
            message = f"{unresolved} living unresolved; no new search or rescue progress for 120 ticks"
            if self.air.onboard and self.air.waiting_for_batch:
                message += "; aircraft holding for a full batch"
            self._suspend("blocked", message + ". Resume to review new opportunities.")

    def _check_standard_stall(self, completed):
        idle = self.steps - self._useful_tick
        stationary = self.steps - self._last_physical_move
        if idle < 120 and (idle < 32 or stationary < 32):
            return

        # Only an operation that can physically progress can postpone the
        # stationary deadline. Changing hazards and replans do not reset it.
        carrying = bool((self.air.onboard or self.air.waiting) and self.air.next_tick is not None
                        and self.air.next_tick >= self.steps
                        or self.air.onboard and self.air.state == "BOARDING"
                        and self.air.board_until is not None and self.steps <= self.air.board_until)
        charging = any(self.service.slots.get(request.dock, False)
                       and self.robots_by_id[owner].position == request.dock
                       and self.robots_by_id[owner].operational
                       for owner, request in self.service.requests.items())
        if idle < 180 and (carrying or charging):
            return

        rooms = sum(room.needs_entry or bool(room.remaining) for room in self.rooms.values())
        victims = self.expected_victims - len(completed)
        details = Counter(self.rescue_explanation(task)["detail"] for task in self.detected.values()
                          if task.responsibility_open)
        stops = sorted((r.route_block for r in self.fleet if r.route_block), key=lambda item: -item["tick"])
        if stops:
            stop = stops[0]
            floor, row, col = stop["target"]
            level = ("Exterior" if stop["target"] in self.blueprint.exterior else
                     "Rooftop" if floor == self.roof_floor else f"F{floor + 1}")
            blocker = f"{stop['robot']} stopped at {level} R{row+1} C{col+1}. {stop['reason']}."
        else:
            if self.blueprint.entrances and all(gate in self.building.closed_exits for gate in self.blueprint.entrances):
                blocker = "Every ground entrance is closed."
            else:
                blocker = (details.most_common(1)[0][0] if details else
                           "The fleet could not reach or inspect the remaining area.")
        self.stop_kind = "blocked"
        self.end_reason = (f"No movement or rescue progress for {min(idle, stationary)} ticks. "
                           if stationary >= 32 and idle < 120 else f"No new search or rescue progress for {idle} ticks. ")
        self.end_reason += (
                           f"{victims} people undelivered, {rooms} rooms unfinished. {blocker}")
        self.terminal_work = dict(uncleared_rooms=rooms, undelivered_victims=victims, blockers=stops)
        self.terminate(self.end_reason)

    def _systematic_completion(self):
        outcomes = self.robot_outcomes()
        rooms_done, victims_done = self.clearance_complete, self.rescue_complete
        self._closing = rooms_done and victims_done
        active = [robot for robot in self.robots if robot.operational and not robot.withdrawn and not robot.sheltered]
        if active:
            self.coordinator.backup_grace = None
        transport = self.air.progressing
        if self._closing and not outcomes["unresolved"] and not transport:
            reason = "Victims delivered, required rooms cleared, and deployed robots safe"
            self.complete = True
        elif self.steps >= self.tick_limit:
            if self.r46:
                self.suspended = True
                self.running = False
                self.stop_kind = "benchmark horizon"
                self.end_reason = "Benchmark horizon reached; unfinished state retained"
                self.status = self.outcome = self.end_reason
                self.log(self.end_reason)
                return
            reason = "Mission tick limit reached"
        elif not active and not transport and not self.coordinator.allow_recovery():
            reason = "No active robots or remaining finite backup recovery"
        else:
            if self.r46 and self.tick_limit == float("inf"):
                stamp = (len(self.found),len(self.completed_people),self.covered_cells,
                         tuple((name,room.verified,room.first_entry) for name,room in self.rooms.items()),
                         len(self.air.trips),len(self.air.onboard))
                if stamp != self._useful_stamp:
                    self._useful_stamp,self._useful_tick = stamp,self.steps
                if self.steps-self._useful_tick >= 120:
                    self.running = False
                    self.suspended = True
                    self.stop_kind = "progress watchdog"
                    self.end_reason = self.status = self.outcome = "No useful progress for 120 ticks; state retained for review"
                    self.log(self.status)
            return
        rooms = self.coordinator.room_summary()
        self.terminal_work = dict(uncleared_rooms=rooms["total"]-rooms["cleared"],
                                  undelivered_victims=self.expected_victims-len(self.completed_people),
                                  unsafe_or_unrecovered_robots=outcomes["unresolved"],
                                  inaccessible_rooms=rooms["inaccessible"],
                                  unverified_rooms=rooms["unverified"])
        self.end_reason = reason
        unfinished = self.terminal_work
        result = ("Mission complete" if self.complete else
                  f"Mission incomplete / {unfinished['uncleared_rooms']} uncleared rooms / "
                  f"{unfinished['undelivered_victims']} undelivered victims / "
                  f"{unfinished['unsafe_or_unrecovered_robots']} robots without a safe outcome")
        self.stats["deadlocks_unresolved"] += len(self.traffic.episodes)
        self.traffic.episodes.clear()
        for owner in tuple(self.service.requests):
            self.service.release(self.robots_by_id[owner], "Mission ended; charging reservation released")
        self.stop_kind = "success" if self.complete else "blocked"
        self.terminate(f"{result} / {reason}")

    def evaluate_completion(self):
        if self.r6 or self.completion_mode == "rescue" and self.expected_victims:
            self._rescue_completion()
            return
        if self.r45:
            self._systematic_completion()
            return
        progress = (self.covered_cells, len(self.detected), len(self.evacuated), len(self.protected),
                    len(self.rescued), self.clearance[RoomState.CLEARED.value])
        if self.r1:
            progress += (self.stats["rooms_entered"],)
        if self.r3:
            progress += (len(self.air_evacuated), len(self.air.onboard))
        if progress != self._progress:
            self._progress, self._last_progress = progress, self.steps
        active = [r for r in self.robots if r.operational and not r.withdrawn and not r.sheltered]
        objectives_met = self.rescue_complete and self.clearance_complete
        if self.r11 and active:
            self.coordinator.backup_grace = None
        if self.r1:
            if objectives_met:
                self._closing = True
                self.end_reason = "Rescue and inspection objectives satisfied"
            elif not active and self.r3 and self.air.progressing and self.steps < self.tick_limit:
                self._closing = False
                self.end_reason = "Air transport in progress"
            elif not active:
                waiting = self.r11 and self.coordinator.allow_recovery() and self.steps < self.tick_limit
                self._closing = not waiting
                self.end_reason = "Reviewing finite exterior backup recovery" if waiting else (
                    "No active robots remain" if not self.end_reason or self.end_reason.startswith(("Reviewing", "Air transport"))
                    else self.end_reason)
            elif (not self.r3 or not self.air.progressing) and self.coordinator.exhausted(active, progress):
                self._closing = True
                self.end_reason = "Observed search and rescue opportunities exhausted"
            elif self._closing and self.end_reason == "Rescue and inspection objectives satisfied":
                self._closing = False
                self.end_reason = None
        else:
            if self._closing and not objectives_met:
                self._closing = False
            if objectives_met or not active or (not self.f4 and self.steps - self._last_progress >= 42):
                self._closing = True
        transport_active = self.r3 and self.air.progressing
        if self.steps >= self.tick_limit or (not transport_active and self._closing and
                                            (not active or self.steps-self._last_progress >= 72)):
            self.complete = objectives_met
            result = "Rescue complete" if self.rescue_complete else "Rescue incomplete"
            result += " / Building cleared" if self.clearance_complete else " / Building clearance incomplete"
            if self.r1:
                if self.steps >= self.tick_limit:
                    self.end_reason = "Mission tick limit reached"
                elif active:
                    self.end_reason = "Withdrawal time limit reached"
                result += f" / {self.end_reason}"
            if self.f4:
                self.stats["deadlocks_unresolved"] += len(self.traffic.episodes)
                self.traffic.episodes.clear()
            if self.r2:
                for owner in tuple(self.service.requests):
                    self.service.release(self.robots_by_id[owner], "Mission ended; charging reservation released")
            self.terminate(result)

    def _notify_water(self):
        water = self.hydraulics.depths
        wet_floors = {cell[0] for cell in water}
        for floor in sorted(wet_floors - self._noticed_flood_floors):
            level = "roof" if floor == self.roof_floor else f"F{floor + 1}"
            self.log(f"Water reached {level} through a connected physical route")
        self._noticed_flood_floors |= wet_floors
        peak = max(water.values(), default=0)
        band = peak // 50
        if band > self._noticed_depth_band:
            self.log(f"Water level increased to {peak} mm at the deepest measured cell")
        self._noticed_depth_band = band

    def _notify_incident(self):
        if self.hydraulics is not None:
            self._notify_water()
        elif self.scenario == Scenario.FIRE:
            floors = {cell[0] for cell in self.building.disaster_severity}
            if self.physics.roof_hazard:
                floors.add(self.roof_floor)
            for floor in sorted(floors - self._noticed_fire_floors):
                self.log("Fire or smoke reached the rooftop hatch" if floor == self.roof_floor else
                         f"Fire reached F{floor + 1}")
            self._noticed_fire_floors.update(floors)
        elif self.scenario == Scenario.EARTHQUAKE:
            onset, strength = self.disaster.shaking()
            if onset == self.disaster.tick:
                self.log("Main shock detected" if strength == 1.0 else
                         "Aftershock detected. Recheck damaged routes and stair access.")

    def multi_tick(self):
        if self.r6:
            self.wake_for_recovery()
        if not self.running or self.terminated or self.complete:
            return
        self.deployed = True
        context = current_metrics.set(self.metrics)
        try:
            self.assess_exposure()
            self.check_refuge()
            if self.r3:
                self.air.tick()
            if self.r2:
                self.service.tick()
            for robot in self.robots:
                if robot.operational and not robot.withdrawn and (not robot.sheltered or
                        self.r4 and robot.power.usable >= SENSOR_ENERGY):
                    self.spend(robot, SENSOR_ENERGY)
            self.survey()
            if self.r4:
                for robot in self.robots:
                    self.review_shelter(robot)
            stamp = (len(self.detected), self.knowledge.structural_revision,
                     tuple((r.id, r.task, r.operational, r.recalling, r.withdrawn) for r in self.robots))
            if self.f4:
                self.planner.begin()
            if self.r1:
                self.coordinator.begin()
            if self.flood_emergency or self.r46:
                stamp = self.care.signature()
            interval = 3 if self.f4 else 4
            repeat_each_tick = not self.r47 or self.scenario == Scenario.FIRE or (
                self.scenario == Scenario.FLOOD and not self.r48)
            pending_retry = self.r46 and repeat_each_tick and not self.r6 and self.care.has_pending()
            review = self.steps % interval == 0 or stamp != self._dispatch_stamp or pending_retry
            if not self._closing and review:
                self._dispatch_stamp = stamp
                if self.f4:
                    rescues_get_extra = self.r46 and not (self.r47 and self.flood_emergency)
                    retained = self.planner.remaining // (3 if rescues_get_extra else 2)
                    self.planner.remaining -= retained
                    try:
                        if not self.flood_emergency or self.care.has_pending():
                            self.care.assign()
                        elif self.r61:
                            # An empty unassigned queue can still contain a stalled owned approach.
                            self.care.review_stalled_approach()
                        if self.r11 and (not self.flood_emergency or self.steps % interval == 0):
                            self.coordinator.recover_rooms()
                    finally:
                        self.planner.remaining += retained
                else:
                    self.care.assign()
            ready = [r for r in self.robots if r.operational and not r.withdrawn and not r.sheltered]
            if self.f4 and ready:
                first = self.steps % len(ready)
                ready = sorted(ready[first:] + ready[:first], key=lambda r: (not r.group, r.task is None))
            for robot in ready:
                objective = ("victim escort" if robot.group else "victim approach" if robot.task else
                             "exterior deployment" if robot.position in self.blueprint.exterior else "room search")
                with planning_actor(self, robot, objective):
                    self._choose(robot)
            if self.flood_emergency or self.r46 and self.air.permitted:
                self.air.preposition()
            self._commit(ready, self._moves(ready))
            if self.r11:
                self.coordinator.update_room_timestamps(self.steps)
            self.steps += 1
            if self.site_recovery is not None:
                self.site_recovery.advance()
            else:
                self.physics.advance()
            if self.r65 and self.search_graphs is None:
                self._notify_incident()
            if self.hydraulics is not None and not self.r65:
                # Metered drain channels can report the depth where they actually drew water.
                # Keep structural reports and all victim discovery under the usual sensors.
                updates = 0
                for cell, depth in self.hydraulics.drained_readings.items():
                    report = self.knowledge.cells.get(cell)
                    level = water_severity(depth)
                    if report is not None and not report.blocked and level < report.severity:
                        self.knowledge.observe(cell, self.steps, False, level)
                        self.knowledge.observe_depth(cell, self.steps, depth)
                        updates += 1
                if updates:
                    self.knowledge.refresh(self.steps)
                    self.stats["drainage_depth_reports"] += updates
                events = self.hydraulics.machine.events
                for event in events[self._pump_event_count:]:
                    self.log(f"Drainage {event['state'].lower()}. {event['reason']}")
                self._pump_event_count = len(events)
            self.hazard_events = self.disaster.events
            self.assess_exposure()
            self.check_refuge()
            self.evaluate_completion()
        finally:
            current_metrics.reset(context)

