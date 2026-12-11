"""Validated mission settings and deterministic, nonoverlapping spawn pools."""
from dataclasses import dataclass

from aegis_navigation_search import Algorithm
from aegis_simulation_building import BuildingConfig
from aegis_simulation_disasters import Scenario


MIN_PASSENGER_SEATS = 5


@dataclass(frozen=True)
class MissionConfig:
    width: int = 25
    height: int = 18
    floors: int = 3
    people: int | None = None
    primary: int = 3
    backups: int | None = None
    scenario: Scenario = Scenario.FIRE
    algorithm: Algorithm = Algorithm.ASTAR
    severity: int = 2
    speed: int = 1
    seed: int = 7
    reserve_energy: int = 5
    automatic_fleet: bool = False
    rooms_per_robot: int = 3
    primary_capacity: int = 90
    reserve_capacity: int = 40
    switch_threshold: int = 10
    group_capacity: int = 4
    rooftop_capacity: int = 12
    fleet_profile: str = "teams"
    backups_per_floor: int = 1
    charging_slots: int = 2
    charging_rate: int = 4
    charge_resume_percent: int = 65
    energy_safety_margin: int = 4
    helicopter_enabled: bool = True
    helicopter_capacity: int = 3
    helicopter_arrival_ticks: int = 6
    helicopter_board_ticks: int = 2
    helicopter_outbound_ticks: int = 8
    helicopter_delivery_ticks: int = 2
    helicopter_return_ticks: int = 6

    def __post_init__(self):
        for label, value, low, high in (
            ("Width", self.width, 12, 32), ("Height", self.height, 12, 32),
            ("Floors", self.floors, 1, 5), ("Primary robots", self.primary, 1, 12),
            ("Backup robots", self.backup_count, 0, 12), ("People", self.people_count, 0, 5120),
            ("Disaster severity", self.severity, 1, 3), ("Simulation speed", self.speed, 1, 5),
            ("Random seed", self.seed, 0, 2**32 - 1),
            ("Battery reserve", self.reserve_energy, 0, 30),
            ("Rooms per robot", self.rooms_per_robot, 1, 12),
            ("Primary battery capacity", self.primary_capacity, 1, 300),
            ("Reserve battery capacity", self.reserve_capacity, 1, 300),
            ("Reserve switch threshold", self.switch_threshold, 0, 40),
            ("Group capacity", self.group_capacity, 1, 4),
            ("Rooftop capacity", self.rooftop_capacity, 1, 24),
        ):
            if type(value) is not int or not low <= value <= high:
                raise ValueError(f"{label} must be a whole number from {low} to {high}.")
        if self.fleet_profile not in ("teams", "manual"):
            raise ValueError("Fleet profile must be Floor teams or Experimental manual.")
        if type(self.backups_per_floor) is not int or not 0 <= self.backups_per_floor <= 3:
            raise ValueError("Backups per floor must be a whole number from 0 to 3.")
        for label, value, minimum, maximum in (
            ("Charging slots", self.charging_slots, 1, 4),
            ("Charging rate", self.charging_rate, 1, 30),
            ("Charge resume percent", self.charge_resume_percent, 35, 100),
            ("Energy safety margin", self.energy_safety_margin, 1, 25),
            ("Helicopter capacity", self.helicopter_capacity, 1, 12),
            ("Helicopter arrival", self.helicopter_arrival_ticks, 2, 60),
            ("Helicopter boarding", self.helicopter_board_ticks, 1, 20),
            ("Helicopter outbound travel", self.helicopter_outbound_ticks, 1, 60),
            ("Helicopter delivery", self.helicopter_delivery_ticks, 1, 30),
            ("Helicopter return", self.helicopter_return_ticks, 1, 60),
        ):
            if type(value) is not int or not minimum <= value <= maximum:
                raise ValueError(f"{label} must be a whole number from {minimum} to {maximum}.")
        if type(self.helicopter_enabled) is not bool:
            raise ValueError("Helicopter availability requires a boolean setting.")
        if type(self.automatic_fleet) is not bool:
            raise ValueError("Automatic fleet sizing requires a boolean setting")
        object.__setattr__(self, "algorithm", Algorithm(self.algorithm))
        object.__setattr__(self, "scenario", Scenario(self.scenario))

    @property
    def backup_count(self):
        return max(self.floors, self.primary) if self.backups is None else self.backups

    @property
    def people_count(self):
        return self.floors * 2 if self.people is None else self.people

    @property
    def building(self):
        return BuildingConfig(self.width, self.height, self.floors)

    def placements(self, building, people_override=None):
        stairs = {(floor, *cell) for landings in building.stair_landings.values()
                  for floor, cell in landings.items()}
        base = (building.corridors & building.adjacency.keys()) - stairs
        center = building.width // 2
        sort_key = lambda cell: (cell[1] != building.corridor_row, abs(cell[2] - center), -cell[2])
        ground = sorted((cell for cell in base if cell[0] == 0), key=sort_key)
        total = self.primary + self.backup_count
        if self.primary > len(ground) or total > len(base):
            raise ValueError(f"The ground-floor base and floor stations have insufficient capacity for {total} robots.")
        if people_override is not None:
            # Scenario fixtures exercise deployment from the ground entrance.
            homes = ground[:self.primary]
        else:
            homes = []
            floor_order = [*range(1, self.floors), 0]
            for index in range(self.primary):
                floor = floor_order[index % self.floors]
                available = [cell for cell in base - set(homes) if cell[0] == floor]
                if not available:
                    available = list(base - set(homes))
                homes.append(min(available, key=sort_key))
        room_centers = {(r.floor, (r.top + r.bottom) // 2, (r.left + r.right) // 2) for r in building.rooms}
        parking = (building.adjacency.keys() - building.corridors - building.doors - room_centers
                   - stairs - building.exits - building.charging_stations - building.active_hazards.keys())
        pools = {floor: sorted((cell for cell in parking if cell[0] == floor), key=lambda cell: (
            min(cell[1] - 1, building.height - 2 - cell[1]), cell[2] == center,
            abs(cell[2] - center), len(building.adjacency[cell]), cell)) for floor in range(self.floors)}
        for index in range(self.backup_count):
            for offset in range(self.floors):
                floor = (index + offset) % self.floors
                if pools[floor]:
                    homes.append(pools[floor].pop(0))
                    break
            else:
                raise ValueError("There are not enough valid floor standby stations for the backup fleet.")
        candidates = (building.adjacency.keys() - set(homes) - stairs - building.exits
                      - building.charging_stations - building.hazard_severity.keys()
                      - building.disaster_severity.keys())
        if people_override is None and self.people_count > len(candidates):
            raise ValueError(f"Requested {self.people_count} people. Only {len(candidates)} valid victim positions are available.")
        return homes, candidates
