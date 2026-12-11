"""Field scenario editor with backward-compatible layout and settings migration."""
from dataclasses import asdict
import json
from pathlib import Path

from aegis_simulation_building import MultiFloorBuilding
from aegis_simulation_field_map import Blueprint
from aegis_simulation_mission_config import MissionConfig
from aegis_simulation_scenario_editor import ScenarioDraft

FIELD_TOOLS = ("Victim", "Fire", "Damage", "Flood", "Wall", "Rubble", "Exit", "Stair", "Roof hatch")
LEGACY_LAYERS = {"Primary", "Backup", "Standby", "Charger"}


R2_SETTINGS = {"charging_slots", "charging_rate", "charge_resume_percent", "energy_safety_margin"}

AIR_SETTINGS = {name for name in MissionConfig.__dataclass_fields__ if name.startswith("helicopter_")}


class FieldDraft(ScenarioDraft):
    def __init__(self, config, layers=None):
        super().__init__(config)
        self.layers = {name: set((layers or {}).get(name, ())) for name in FIELD_TOOLS}
        self.migrated = False
        self.schema_version = 2

    @classmethod
    def from_mission(cls, mission):
        old = ScenarioDraft.from_mission(mission)
        b = mission.building
        # Keep the original portals and stair links, even after live closures.
        old.layers["Exit"] = b.exits.copy()
        old.layers["Stair"] = {(f, *landings[f]) for landings in b.stair_landings.values()
                               for f in landings if f + 1 in landings}
        old.layers["Roof hatch"] = getattr(b, "roof_access", ())
        draft = cls(mission.config, old.layers)
        if getattr(mission, "r3", False):
            draft.schema_version = 4
            draft.layers["Roof hatch"] = set(mission.blueprint.hatches.values())
            if mission.custom:
                draft.layers["Damage"].update(mission.custom.layers["Damage"])
        elif getattr(mission, "r2", False):
            draft.schema_version = 3
        return draft

    def edit(self, tool, cell, *, remove=False, move_from=None):
        if tool not in FIELD_TOOLS:
            raise ValueError("Select a layout tool")
        previous = self.snapshot()
        cells = self.layers[tool]
        if remove or move_from is not None:
            origin = cell if remove else move_from
            if origin not in cells:
                raise ValueError(f"No {tool.lower()} at that tile")
            cells.remove(origin)
        if not remove:
            cells.add(cell)
            if tool == "Exit":
                self.layers["Wall"].discard(cell)
        try:
            self.validate(require_counts=False)
        except ValueError:
            self.layers = previous
            raise
        if previous != self.layers:
            self.undo_stack.push(previous)
            self.redo_stack = type(self.redo_stack)()

    def validate(self, *, require_counts=True):
        c, layer = self.config, self.layers
        if require_counts:
            if len(layer["Victim"]) != c.people_count:
                raise ValueError(f"Place exactly {c.people_count} victims before deploying")
            if not layer["Exit"]:
                raise ValueError("Place at least one ground-floor entrance and exit")
        for name, cells in layer.items():
            for f, r, col in cells:
                if self.schema_version >= 4 and name == "Damage" and f == c.floors:
                    if 0 < r < c.height - 1 and 0 < col < c.width - 1:
                        continue
                if not (0 <= f < c.floors and 0 <= r < c.height and 0 <= col < c.width):
                    raise ValueError(f"{name} outside the building")
                horizontal = r in (0, c.height - 1)
                vertical = col in (0, c.width - 1)
                if name == "Exit":
                    if f != 0 or horizontal == vertical:
                        raise ValueError("An entrance and exit must be on a ground-floor edge away from corners")
                elif name != "Wall" and (horizontal or vertical):
                    raise ValueError(f"Place {name.lower()} inside the building")
                if name == "Stair" and f + 1 >= c.floors:
                    raise ValueError("A stair connects this floor to the one above. Use Roof hatch for roof access")
                if name == "Roof hatch" and f + 1 != c.floors:
                    raise ValueError("Place a roof hatch on the top occupied floor")
        obstruction = layer["Wall"] | layer["Rubble"]
        stair_ends = layer["Stair"] | {(f + 1, r, col) for f, r, col in layer["Stair"]}
        if layer["Wall"] & layer["Rubble"] or obstruction & (
                stair_ends | layer["Roof hatch"] | layer["Victim"] | layer["Exit"] |
                layer["Fire"] | layer["Flood"] | layer["Damage"]):
            raise ValueError("A wall or rubble overlaps a placement, portal or landing")
        if layer["Victim"] & (layer["Fire"] | layer["Flood"]):
            raise ValueError("Victims cannot start at a hazard source")

    def building(self):
        self.validate(require_counts=False)
        b = MultiFloorBuilding(self.config.building)
        l = self.layers
        b.exits = l["Exit"].copy()
        all_cells = {(f, r, c) for f in range(b.floor_count) for r in range(b.height) for c in range(b.width)}
        border = {(f, r, c) for f, r, c in all_cells
                  if r in (0, b.height - 1) or c in (0, b.width - 1)}
        b.static_blocked = (l["Wall"] | border) - b.exits
        b.walkable = all_cells - b.static_blocked
        b.doors.intersection_update(b.walkable)
        b.corridors.intersection_update(b.walkable)
        b.charging_stations.clear()
        b.dynamic_obstacles = l["Rubble"].copy()
        b.stair_landings = {f"STAIR_{i+1}": {f: (r, c), f+1: (r, c)}
                            for i, (f, r, c) in enumerate(sorted(l["Stair"]))}
        b.staircase_ids = tuple(b.stair_landings)
        b.roof_access = frozenset(l["Roof hatch"])
        b.explicit_roof_access = self.schema_version >= 4
        b.rebuild_graph()
        return b

    def upgrade_roof_layout(self):
        if self.schema_version < 4:
            self.layers["Roof hatch"] = set(Blueprint(self.building()).hatches.values())
            self.schema_version = 4

    def save(self, path, *, version=None):
        self.validate(require_counts=False)
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        config = asdict(self.config)
        config.pop("reserve_energy")
        version = self.schema_version if version is None else version
        if version not in (2, 3, 4):
            raise ValueError("Unsupported field scenario version for saving.")
        if version < 4:
            if any(f == self.config.floors for f, _, _ in self.layers["Damage"]):
                raise ValueError("Rooftop damage requires scenario version 4.")
            for name in AIR_SETTINGS:
                config.pop(name, None)
        if version == 2:
            for name in R2_SETTINGS:
                config.pop(name, None)
        layers = {name: sorted(cells) for name, cells in self.layers.items()}
        if version == 4 and self.schema_version < 4:
            layers["Roof hatch"] = sorted(Blueprint(self.building()).hatches.values())
        data = {"version": version, "config": config, "layers": layers}
        temporary = path.with_suffix(path.suffix + ".tmp")
        temporary.write_text(json.dumps(data, indent=2), encoding="utf-8")
        temporary.replace(path)

    @classmethod
    def load(cls, path):
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        if (not isinstance(data, dict) or type(data.get("version")) is not int
                or data["version"] not in (1, 2, 3, 4) or not isinstance(data.get("config"), dict)):
            raise ValueError("Unsupported scenario document")
        layers = data.get("layers")
        if not isinstance(layers, dict):
            raise ValueError("Missing scenario layers")
        old = data["version"] == 1
        if set(layers) - (set(FIELD_TOOLS) | (LEGACY_LAYERS if old else set())):
            raise ValueError("Unknown scenario layers")
        config = dict(data["config"])
        config.pop("reserve_energy", None)
        if "fleet_profile" not in config and config.get("automatic_fleet") is False:
            config["fleet_profile"] = "manual"
        settings = MissionConfig(**config)
        parsed = {}
        for name, rows in layers.items():
            if name in LEGACY_LAYERS:
                continue
            if not isinstance(rows, list) or any(not isinstance(c, list) or len(c) != 3
                    or any(type(value) is not int for value in c) for c in rows):
                raise ValueError(f"Invalid {name.lower()} coordinates")
            parsed[name] = {tuple(cell) for cell in rows}
            if len(parsed[name]) != len(rows):
                raise ValueError(f"Duplicate {name.lower()} coordinates")
        draft = cls(settings, parsed)
        draft.migrated = old
        draft.schema_version = max(2, data["version"])
        draft.validate(require_counts=False)
        return draft

