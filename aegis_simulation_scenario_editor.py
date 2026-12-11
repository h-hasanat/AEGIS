"""Versioned scenario documents and undoable, floor-aware editing."""
from dataclasses import asdict
import json
from pathlib import Path

from aegis_navigation_structures import Stack
from aegis_simulation_building import MultiFloorBuilding
from aegis_simulation_disasters import Scenario
from aegis_simulation_mission_config import MissionConfig


TOOLS = ("Victim", "Primary", "Backup", "Standby", "Charger", "Fire", "Damage", "Flood",
         "Wall", "Rubble", "Exit", "Stair")
ENTITIES = ("Victim", "Primary", "Backup")


class ScenarioDraft:
    def __init__(self, config, layers=None):
        self.config = config
        self.layers = {name: set((layers or {}).get(name, ())) for name in TOOLS}
        self.undo_stack = Stack()
        self.redo_stack = Stack()

    @classmethod
    def from_mission(cls, mission):
        b = mission.building
        layers = {"Victim": mission.survivors,
                  "Primary": [r.home for r in mission.robots if not r.reserve],
                  "Backup": [r.home for r in mission.reserves], "Standby": [r.home for r in mission.reserves],
                  "Charger": b.charging_stations, "Wall": b.static_blocked, "Rubble": b.dynamic_obstacles,
                  "Exit": b.exits - b.closed_exits,
                  "Stair": [(floor, *landings[floor]) for shaft, landings in b.stair_landings.items()
                            if shaft not in b.closed_staircases
                            for floor in landings if floor + 1 in landings]}
        if mission.scenario.value in {"Fire", "Flood"}:
            layers[mission.scenario.value] = [cell for cell, tick in mission.disaster.origins.items() if tick == 0]
        elif mission.scenario == Scenario.EARTHQUAKE:
            layers["Damage"] = mission.disaster.structural_forecast()[0]
        return cls(mission.config, layers)

    def snapshot(self):
        return {layer: cells.copy() for layer, cells in self.layers.items()}

    def undo(self):
        if self.undo_stack:
            self.redo_stack.push(self.snapshot())
            self.layers = self.undo_stack.pop()
            return True
        return False

    def redo(self):
        if self.redo_stack:
            self.undo_stack.push(self.snapshot())
            self.layers = self.redo_stack.pop()
            return True
        return False

    def edit(self, tool, cell, *, remove=False, move_from=None):
        if tool not in TOOLS:
            raise ValueError("Select an editor tool")
        previous = self.snapshot()
        cells = self.layers[tool]
        if remove or move_from is not None:
            origin = cell if remove else move_from
            if origin not in cells:
                raise ValueError(f"No {tool.lower()} at that tile")
            if tool == "Standby" and origin in self.layers["Backup"] and remove:
                raise ValueError("Move or remove the backup before deleting its standby station")
            cells.remove(origin)
            if tool == "Standby" and origin in self.layers["Backup"]:
                self.layers["Backup"].remove(origin)
                self.layers["Backup"].add(cell)
        if not remove:
            cells.add(cell)
            if tool == "Backup":
                self.layers["Standby"].add(cell)
            elif tool == "Exit":
                self.layers["Wall"].discard(cell)
        try:
            self.validate(require_counts=False)
        except ValueError:
            self.layers = previous
            raise
        if previous != self.layers:
            self.undo_stack.push(previous)
            self.redo_stack = Stack()

    def validate(self, *, require_counts=True):
        c, layers = self.config, self.layers
        if require_counts:
            for tool, expected in (("Victim", c.people_count), ("Primary", c.primary), ("Backup", c.backup_count)):
                if len(layers[tool]) != expected:
                    raise ValueError(f"Place {expected} {tool.lower()} units. Currently placed: {len(layers[tool])}.")
            if not layers["Exit"]:
                raise ValueError("Place at least one ground-floor emergency exit")
            if not layers["Charger"]:
                raise ValueError("Place at least one charging station before deploying")
        occupied = set()
        for tool in TOOLS:
            for cell in layers[tool]:
                f, r, col = cell
                if not (0 <= f < c.floors and 0 <= r < c.height and 0 <= col < c.width):
                    raise ValueError(f"{tool} outside the building")
                if tool == "Stair" and f == c.floors - 1:
                    raise ValueError("A staircase needs a floor above its lower landing")
                if tool == "Exit" and (f != 0 or (r in (0, c.height - 1)) == (col in (0, c.width - 1))):
                    raise ValueError("An exit must be on a ground-floor exterior edge away from corners")
                if tool not in {"Wall", "Exit"} and (r in (0, c.height - 1) or col in (0, c.width - 1)):
                    raise ValueError(f"Place {tool.lower()} inside the building")
            if tool in ENTITIES:
                if occupied & layers[tool]:
                    raise ValueError("Victims and robot starting positions cannot overlap")
                occupied.update(layers[tool])
        obstructions = layers["Wall"] | layers["Rubble"]
        if layers["Wall"] & layers["Rubble"]:
            raise ValueError("A tile cannot be both a wall and rubble")
        stations = layers["Standby"] | layers["Charger"] | layers["Exit"]
        stair_ends = layers["Stair"] | {(f + 1, r, col) for f, r, col in layers["Stair"]}
        if obstructions & (occupied | stations | stair_ends | layers["Fire"] | layers["Flood"] | layers["Damage"]):
            raise ValueError("A wall or rubble blocks a placement or landing")
        if (layers["Standby"] & (layers["Charger"] | layers["Primary"] | layers["Victim"] | stair_ends)
                or layers["Victim"] & (layers["Charger"] | stair_ends)
                or layers["Charger"] & stair_ends):
            raise ValueError("Keep victims, landings and station types on distinct tiles")
        if not layers["Backup"] <= layers["Standby"]:
            raise ValueError("Every backup needs a standby station")
        if occupied & (layers["Fire"] | layers["Flood"]):
            raise ValueError("An initial hazard source cannot contain an occupant")

    def homes(self):
        return sorted(self.layers["Primary"]) + sorted(self.layers["Backup"])

    def sources(self, scenario):
        if scenario.value in {"Fire", "Flood"}:
            return sorted(self.layers[scenario.value])
        return None

    def building(self):
        self.validate(require_counts=False)
        b = MultiFloorBuilding(self.config.building)
        b.exits = self.layers["Exit"].copy()
        perimeter = {(floor, row, col) for floor in range(b.floor_count) for row in range(b.height)
                     for col in range(b.width) if row in (0, b.height - 1) or col in (0, b.width - 1)}
        b.static_blocked = (self.layers["Wall"] | perimeter) - b.exits
        b.walkable = {(floor, row, col) for floor in range(b.floor_count) for row in range(b.height)
                      for col in range(b.width)} - b.static_blocked
        b.doors.intersection_update(b.walkable)
        b.corridors.intersection_update(b.walkable)
        b.charging_stations = self.layers["Charger"].copy()
        b.dynamic_obstacles = self.layers["Rubble"].copy()
        b.stair_landings = {f"STAIR_{index+1}": {f: (r, col), f + 1: (r, col)}
                            for index, (f, r, col) in enumerate(sorted(self.layers["Stair"]))}
        b.staircase_ids = tuple(b.stair_landings)
        b.rebuild_graph()
        return b

    def save(self, path):
        self.validate(require_counts=False)
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        data = {"version": 1, "config": asdict(self.config),
                "layers": {name: sorted(cells) for name, cells in self.layers.items()}}
        temporary = path.with_suffix(path.suffix + ".tmp")
        temporary.write_text(json.dumps(data, indent=2), encoding="utf-8")
        temporary.replace(path)

    @classmethod
    def load(cls, path):
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        if not isinstance(data, dict) or data.get("version") != 1 or not isinstance(data.get("layers"), dict):
            raise ValueError("Unrecognized scenario JSON format")
        if not isinstance(data.get("config"), dict) or set(data["layers"]) - set(TOOLS):
            raise ValueError("Invalid scenario settings or editor layers")
        config = MissionConfig(**data["config"])
        layers = {}
        for name, positions in data["layers"].items():
            if not isinstance(positions, list) or any(not isinstance(cell, list) or len(cell) != 3
                    or any(type(i) is not int for i in cell) for cell in positions):
                raise ValueError(f"Invalid {name.lower()} coordinates")
            layers[name] = [tuple(cell) for cell in positions]
            if len(set(layers[name])) != len(positions):
                raise ValueError(f"Duplicate {name.lower()} coordinates")
        draft = cls(config, layers)
        draft.validate(require_counts=False)
        return draft
