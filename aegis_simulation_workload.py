"""Allocate floor responsibilities from observed work and building topology."""
from aegis_navigation_structures import PriorityQueue


def floor_workload(world):
    areas = [0] * world.building.floor_count
    hazards = [0] * len(areas)
    known = [0] * len(areas)
    for cell in world.building.adjacency:
        areas[cell[0]] += cell not in world.visible
    for cell, severity in world.building.active_hazards.items():
        hazards[cell[0]] += severity
    for key in world.found - world.evacuated:
        task = world.tasks[key]
        known[task.position[0]] += task.priority
    return [1 + area / 35 + victims * 4 + risk / 45
            for area, victims, risk in zip(areas, known, hazards)]


def initial_responsibilities(world):
    """Give each floor coverage before distributing extra robots by estimated workload."""
    count = world.building.floor_count
    robots = world.robots
    loads = floor_workload(world)
    order = [*range(1, count), 0]
    covered = [0] * count
    for index, robot in enumerate(robots):
        if index < count:
            floor = order[index]
        else:
            floor = max(range(count), key=lambda f: (loads[f] / (covered[f] + 1) - abs(robot.position[0] - f), -f))
        robot.floors = {floor}
        covered[floor] += 1
    for floor in order[len(robots):]:
        candidates = PriorityQueue()
        for index, robot in enumerate(robots):
            distance = min(abs(other - floor) for other in robot.floors)
            candidates.push((sum(loads[other] for other in robot.floors) + distance, index), robot)
        candidates.pop().floors.add(floor)
    for reserve in world.reserves:
        reserve.floors = {reserve.home[0]}


def rebalance(world):
    """Add coverage when a floor loses its crew, or direct idle units to a heavy floor."""
    loads = floor_workload(world)
    active = [r for r in world.robots if r.operational and not r.reserve]
    if not active:
        return
    coverage = [sum(floor in r.floors for r in active) for floor in range(len(loads))]
    idle = [r for r in active if r.task is None and not r.returning]
    for floor in sorted(range(len(loads)), key=lambda f: (-loads[f], f)):
        if not idle or (coverage[floor] and loads[floor] / coverage[floor] < 14):
            continue
        feasible = [r for r in idle if floor not in r.floors and any(
            world.building.graph.weakly_connected(r.position, point) for point in world.survey_points[floor])]
        if feasible:
            robot = min(feasible, key=lambda r: (abs(r.position[0] - floor) + len(r.floors), r.id))
            robot.floors.add(floor)
            coverage[floor] += 1
            idle.remove(robot)
            robot.decision = f"Added floor {floor + 1} to cover observed workload"
            world.rescue.log(f"{robot.id} {robot.decision.lower()}")


def rebalance_frontiers(world):
    """Give reachable unfinished floors coverage when a primary becomes free."""
    candidates = [r for r in world.robots if not r.reserve and world.rescue.available(r)]
    if not candidates:
        return
    floors = range(world.building.floor_count)
    unseen = [0] * len(floors)
    waiting = [0] * len(floors)
    for cell in world.building.adjacency.keys() - world.visible:
        unseen[cell[0]] += 1
    for key in world.found - world.evacuated:
        task = world.tasks[key]
        if task.owner is None and task.exit_used is None and world.building.traversable(task.position):
            waiting[task.position[0]] += task.priority
    coverage = [sum(floor in robot.floors for robot in candidates) for floor in floors]
    claimed = set()
    for robot in candidates:
        reachable = world.survey.distance(robot.position, world.parked_cells())
        travel = {}
        for cell, ticks in reachable.items():
            if cell not in world.visible:
                travel.setdefault(cell[0], ticks)
        available = [floor for floor in travel if floor not in robot.floors and floor not in claimed and
                     (not coverage[floor] or waiting[floor] >= 4)]
        if not available:
            continue
        load = lambda floor: (unseen[floor] / 25 + 2 * waiting[floor]) / max(1, coverage[floor])
        own = max((load(floor) for floor in robot.floors if floor in travel), default=0)
        target = max(available, key=lambda floor: (load(floor) - 0.24 * travel[floor], -floor))
        if load(target) - 0.24 * travel[target] <= own + 3:
            continue
        kept = {floor for floor in robot.floors if unseen[floor] and floor in travel}
        robot.floors = kept | {target}
        coverage[target] += 1
        claimed.add(target)
        world.survey.goals.pop(robot.id, None)
        robot.decision = f"Added floor {target + 1}: {unseen[target]} unobserved cells, waiting triage load {waiting[target]}"
        world.rescue.log(f"{robot.id} {robot.decision}")
