"""Native Raylib mission control for the floor-aware building simulation."""
from concurrent.futures import ThreadPoolExecutor
from copy import copy
import gc
from dataclasses import dataclass, replace
from colorsys import hsv_to_rgb
import math
import os
import sys
from pathlib import Path
import time

import raylib as rl

from aegis_analytics_metrics import mission_snapshot
from aegis_navigation_search import Algorithm
from aegis_services_exporter import export_mission, field_room_counts
from aegis_simulation_building import MultiFloorBuilding, UNSAFE_SEVERITY
from aegis_simulation_disasters import Scenario
from aegis_simulation_fleet import BuildingMission
from aegis_simulation_field_editor import FIELD_TOOLS, FieldDraft
from aegis_simulation_field_map import Blueprint
from aegis_simulation_field_mission import RevisedMission
from aegis_simulation_hydraulics import FLOOR_HEIGHT_MM, UNSAFE_MM
from aegis_navigation_field_planner import FieldPlanner
from aegis_navigation_instrumentation import SearchGraphs
from aegis_simulation_field_r11 import floor_fleet
from aegis_simulation_field_work import RoomState, recommendation
from aegis_simulation_mission_config import MIN_PASSENGER_SEATS, MissionConfig
from aegis_simulation_rescue import VictimState
from aegis_simulation_scenario_editor import ScenarioDraft, TOOLS
from aegis_ui_algorithm_inspector import AlgorithmInspector, SavedReportInspector, SearchGraphInspector
from aegis_ui_route_report import export_route_report, recorded_calculation
from aegis_ui_scenery import FireSprites, WallBatches
from aegis_ui_branding import draw_logo, install_window_icon
from aegis_ui_control_help import control_help
from aegis_ui_flood_view import DEPTH_KEY, FORECAST, LEGEND, WATER_RIM, flood_tile_style
from aegis_ui_isometric import BuildingCamera, ViewMode, smoothstep
from aegis_ui_interior import SPRITES as INTERIOR_SPRITES
from aegis_ui_interior import (
    CUT_HEIGHT, EDGE_HEIGHT, STAIR_HEIGHT, STAIR_LIGHT, STAIR_WARNING, WALL_HEIGHT,
    draw_fixture, lighting_plan, room_fixtures, sprite_padding, sprite_scale, stair_asset, wall_axis,
)
from aegis_ui_layout import Layout, Rect, wrap_text
from aegis_ui_live_search import LiveSearchPanel
from aegis_ui_map_labels import LabelLayout, MapLabel, arrange_labels, nearest_anchor

W, H = 1440, 900
BG = (11, 18, 32, 255)
PANEL = (21, 33, 49, 255)
PANEL2 = (30, 45, 64, 255)
LINE = (43, 64, 87, 255)
WHITE = (241, 245, 250, 255)
MUTED = (168, 184, 202, 255)
BLUE = (96, 165, 250, 255)
CYAN = (35, 211, 193, 255)
TEAL = (100, 224, 184, 255)
AMBER = (244, 182, 87, 255)
RED = (240, 100, 100, 255)
ACTIVE_ROUTE = (123, 221, 114, 255)
UNKNOWN = (23, 34, 54, 255)
CONCRETE = (185, 196, 206, 255)
RUBBLE = (161, 88, 69, 255)
DOOR_FRAMES = ((148, 163, 174, 255), (145, 163, 176, 255))
DOOR_HEIGHT = 50
CUTAWAY_WALL_HEIGHT = EDGE_HEIGHT
ROBOT_COLORS = [(96, 185, 255, 255), (193, 151, 255, 255), (86, 229, 187, 255),
                (255, 155, 95, 255), (255, 137, 194, 255), (225, 218, 104, 255)]
ROBOT_COLORS.extend((*[round(channel * 255) for channel in hsv_to_rgb(index * 0.618034 % 1, 0.52, 0.96)], 255)
                    for index in range(18))
HEAT_COLORS = {
    Scenario.FIRE: ((246, 156, 62), (214, 79, 39), (144, 37, 32)),
    Scenario.FLOOD: ((67, 158, 181), (32, 105, 161), (29, 51, 134)),
}
FIELD_DECK_SHADER = b"""#version 330
in vec2 fragTexCoord;
uniform sampler2D texture0;
uniform float sceneTime;
uniform float gridOpacity;
uniform vec2 waterLevel;
uniform vec4 wetBounds;
uniform float deckInset;
out vec4 finalColor;

bool forecastRim(vec4 rim) {
    return rim.a > 0.98 && rim.r > rim.b + 0.25;
}

vec3 reflectWater(vec3 color, vec2 point) {
    float wave = sin(1.1 * point.x + 1.6 * point.y - 3.8 * sceneTime);
    float ripple = sin(2.8 * point.x - 1.3 * point.y - 2.5 * sceneTime);
    float reflection = smoothstep(0.52, 0.92, wave * 0.53 + ripple * 0.30 + 0.22);
    return color * (1.0 + wave * 0.075) + vec3(0.11, 0.19, 0.22) * reflection;
}

void main() {
    ivec2 size = textureSize(texture0, 0);
    int width = size.x / 4;
    ivec2 extent = ivec2(width, size.y);
    vec2 position = fragTexCoord * vec2(extent);
    vec2 footprint = max(fwidth(position), vec2(0.001));
    ivec2 waterOffset = ivec2(width * 2, 0);
    if (waterLevel.x > 0.0
            && all(greaterThanEqual(position + waterLevel.x, wetBounds.xy))
            && all(lessThan(position, wetBounds.zw))) {
        // Cast through the visible height of the water. Adjacent wet tiles
        // form one surface, rising above the slab as the hydraulic depth grows.
        for (int slice = 8; slice > 0; --slice) {
            float fraction = float(slice) / 8.0;
            vec2 point = position + vec2(waterLevel.x * fraction);
            ivec2 cell = ivec2(floor(point));
            if (any(lessThan(cell, ivec2(0))) || any(greaterThanEqual(cell, extent))) continue;
            float depth = texelFetch(texture0, cell + ivec2(width * 3, 0), 0).r;
            if (depth < waterLevel.y * (fraction - 0.06)) continue;
            vec2 uv = (clamp(point, vec2(0.5), vec2(extent) - 0.5) + vec2(waterOffset)) / vec2(size);
            vec4 water = texture(texture0, uv);
            float separation = clamp((depth / waterLevel.y - fraction) * 2.8, 0.0, 1.0);
            vec3 color = reflectWater(water.rgb / max(water.a, 0.001), point);
            finalColor = vec4(mix(color + vec3(0.025, 0.065, 0.075), color * 0.61, separation), 1.0);
            return;
        }
    }
    vec2 lower = vec2(deckInset);
    vec2 upper = vec2(extent) - lower;
    vec2 outerEdge = min(position - lower, upper - position) / footprint;
    float coverage = clamp(min(outerEdge.x, outerEdge.y) + 0.5, 0.0, 1.0);
    if (coverage == 0.0) discard;
    // Keep geometry coverage smooth at the original framebuffer resolution.
    // Cell lookups still read the actual model tile, including along the roof.
    position = clamp(position, lower + 0.001, upper - 0.001);
    ivec2 tile = ivec2(floor(position));
    vec4 fill = texelFetch(texture0, tile, 0);
    if (fill.a == 0.0) discard;
    vec4 rim = texelFetch(texture0, tile + ivec2(width, 0), 0);
    bool wet = texelFetch(texture0, tile + waterOffset, 0).a > 0.0;
    vec2 inside = fract(position);
    vec2 distanceToEdge = min(inside, 1.0 - inside) / footprint;
    float edge = 1.0 - smoothstep(0.10, 0.85, min(distanceToEdge.x, distanceToEdge.y));

    bool forecast = forecastRim(rim);
    float farGrid = 1.0 - smoothstep(0.15, 0.39, max(footprint.x, footprint.y));
    float lineAlpha = wet ? 0.0 : rim.a * edge * gridOpacity * farGrid * 0.62;
    if (wet) {
        // Filter depth colors together across wet cells. Renormalizing the
        // filtered coverage keeps adjacent dry pixels out of the water color.
        vec2 point = clamp(position, vec2(0.5), vec2(width, size.y) - 0.5);
        vec4 surface = texture(texture0, (point + vec2(waterOffset)) / vec2(size));
        fill.rgb = reflectWater(surface.rgb / max(surface.a, 0.001), position);
    } else {
        float lighting = 1.06 - 0.12 * dot(position / vec2(extent), vec2(0.4, 0.6));
        fill.rgb *= lighting;
    }
    if (edge > 0.0 && (wet || forecast)) {
        vec2 outward = mix(vec2(-1.0), vec2(1.0), step(vec2(0.5), inside));
        ivec2 along = distanceToEdge.x < distanceToEdge.y ? ivec2(outward.x, 0) : ivec2(0, outward.y);
        ivec2 neighbor = tile + along;
        bool onDeck = all(greaterThanEqual(neighbor, ivec2(0))) && all(lessThan(neighbor, ivec2(width, size.y)));
        if (wet && (!onDeck || texelFetch(texture0, neighbor + waterOffset, 0).a == 0.0)) {
            fill.rgb += vec3(0.12, 0.20, 0.26) * edge * mix(0.48, 1.0, farGrid);
        }
        if (forecast) {
            bool forecastNext = onDeck && forecastRim(texelFetch(texture0, neighbor + ivec2(width, 0), 0));
            lineAlpha = forecastNext ? 0.0 : edge * 0.78;
        }
    }
    float alpha = lineAlpha + fill.a * (1.0 - lineAlpha);
    finalColor = vec4((mix(fill.rgb * fill.a, rim.rgb, lineAlpha)) / alpha, alpha * coverage);
}
"""
PAD_RING = tuple((math.cos(math.tau * index / 20), math.sin(math.tau * index / 20))
                 for index in range(20))
FIELD_MOTION_SHADER = b"""#version 330
in vec2 fragTexCoord;
uniform sampler2D texture0;
uniform sampler2D motionFrame;
uniform vec2 motionTime;
out vec4 finalColor;

void main() {
    vec4 from = texture(texture0, fragTexCoord);
    vec4 to = texture(motionFrame, fragTexCoord);
    vec3 color = mix(from.rgb, to.rgb, motionTime.x);
    vec3 change = to.rgb - from.rgb;
    // Only already animated material responds between committed frames.
    // Keep walls, labels, and the controls at their captured positions.
    float blue = smoothstep(0.12, 0.27, min(from.b - from.r, to.b - to.r));
    float warm = smoothstep(0.20, 0.46, min(from.r - from.b, to.r - to.b));
    float effect = max(blue, warm);
    float wave = sin(motionTime.y * 6.0 + fragTexCoord.x * 44.0 + fragTexCoord.y * 36.0);
    color += clamp(change, vec3(-0.10), vec3(0.10)) * (effect * 0.55 * wave);
    finalColor = vec4(color, from.a);
}
"""


def c(rgb, alpha=255):
    return (int(rgb[0]), int(rgb[1]), int(rgb[2]), int(alpha))


@dataclass(frozen=True)
class FieldFrame:
    world: object
    floors: tuple
    actors: tuple
    service_tiles: tuple
    routes: tuple
    lidar: tuple
    depths: dict
    roof: int
    air: object
    deliveries: int
    steps: int


def _prefer_window_thread():
    if sys.platform != "win32":
        return None
    from ctypes import WinDLL, c_int, c_void_p

    kernel = WinDLL("kernel32", use_last_error=True)
    kernel.GetCurrentThread.restype = c_void_p
    kernel.GetThreadPriority.argtypes = [c_void_p]
    kernel.SetThreadPriority.argtypes = [c_void_p, c_int]
    thread = kernel.GetCurrentThread()
    previous = kernel.GetThreadPriority(thread)
    # Raise only the normal-priority presentation thread. The worker keeps its
    # ordinary priority, and the caller restores the original when the window closes.
    if previous == 0 and kernel.SetThreadPriority(thread, 2):
        return kernel.SetThreadPriority, thread, previous
    return None


def _use_game_scheduler():
    """Keep the active Windows frame loop eligible to run at its deadline."""
    from ctypes import WinDLL, byref, c_int, c_uint, c_void_p, c_wchar_p, POINTER

    try:
        media = WinDLL("avrt")
        join = media.AvSetMmThreadCharacteristicsW
        join.argtypes = [c_wchar_p, POINTER(c_uint)]
        join.restype = c_void_p
        priority = media.AvSetMmThreadPriority
        priority.argtypes = [c_void_p, c_int]
        leave = media.AvRevertMmThreadCharacteristics
        leave.argtypes = [c_void_p]
    except (AttributeError, OSError):
        return None
    handle = join("Games", byref(c_uint()))
    if handle:
        priority(handle, 1)  # AVRT_PRIORITY_HIGH
        return leave, handle
    return None


def _prefer_game_process():
    """Keep the mission worker responsive when other desktop processes are busy."""
    from ctypes import WinDLL, c_uint, c_void_p

    kernel = WinDLL("kernel32")
    kernel.GetCurrentProcess.restype = c_void_p
    kernel.GetPriorityClass.argtypes = [c_void_p]
    kernel.GetPriorityClass.restype = c_uint
    kernel.SetPriorityClass.argtypes = [c_void_p, c_uint]
    process = kernel.GetCurrentProcess()
    normal, above_normal = 0x20, 0x8000
    if kernel.GetPriorityClass(process) == normal and kernel.SetPriorityClass(process, above_normal):
        return kernel.SetPriorityClass, process, normal
    return None


class RaylibApp:
    def __init__(self, *, policy="r65", scenario_profile="original", history_directory=Path("mission_history")):
        self.policy = policy
        self.r65 = policy == "r65"
        self._composited_window = self.r65 and sys.platform == "win32"
        self._frame_deadline = None
        self._last_present = None
        self._frame_seconds = 1 / 60
        self._windows_presenter = None
        self._presentation_target = None
        self._presentation_source = 0
        self._scene_revision = 0
        self.r62 = self.r65 or policy == "r62"
        self.graph_directory = Path(history_directory)
        self._tick_runner = None
        self._tick_job = None
        self._prepared_flood_world = None
        self._live_gc_deferred = False
        self._queued_tick = None
        self._frozen_frame = None
        self._frame_ready = False
        self._snapshot_canvas = None
        self._snapshot_pan = (0.0, 0.0)
        self._snapshot_drag = None
        self._field_frame = None
        self._motion_frame = None
        self._motion_shader = None
        self._motion_uniforms = ()
        self._motion_start = None
        self._motion_direct = False
        self._map_effects = None
        self._deferred_keys = set()
        self._deferred_click = None
        self._deferred_wheel = 0.0
        self._frame_pointer = None
        self._paint_stamp = None
        self._paint_time = -math.inf
        self._paint_anim_t = 0.0
        self._paint_view = None
        self._paint_pointer = None
        self._paint_search_version = -1
        self._live_capture = None
        self._dashboard_pending = False
        self._text_measure_cache = {}
        self._hydraulic_cache_key = None
        self._hydraulic_cache = None
        self.r61 = self.r62 or policy == "r61"
        self.tile_geometry_stamp = None
        self.tile_geometry = {}
        self.tile_outlines = {}
        self._deck_shader = None
        self._map_stroke = None
        self._deck_uniforms = ()
        self._deck_textures = {}
        self._deck_state = None
        self._site_surfaces = ()
        self._site_markings = ()
        self._refuge_edges = ()
        self._interiors = {}
        self._sconces, self._light_spill = {}, {}
        self._stair_reveals, self._wall_axes = set(), {}
        self._render_geometry_key = None
        self._route_overlay_stamp = None
        self._route_overlays = ()
        self._deck_layers = {}
        self._deck_stamps = {}
        self._flood_deck_request = None
        self._flood_deck_ready = None
        self._flood_deck_builder = None
        self._cell_projection = {}
        self.block_sprites = {}
        self.robot_sprites = {}
        self.fire_sprites = None
        self.wall_batches = None
        self.tile_order = None
        self.tile_dimensions = None
        self.scenario_profile = scenario_profile
        self.door_mode = False
        self.air_mode = policy in ("r3", "r4", "r41", "r42", "r43", "r44", "r45", "r46", "r47", "r48", "r49", "r5", "r6", "r61", "r62", "r65")
        self.charge_mode = self.air_mode or policy in ("r2", "r2-simple")
        self.team_mode = policy == "r11" or self.charge_mode
        self.field_mode = policy in ("hierarchical", "flat", "f4", "r1") or self.team_mode
        self.world = self.new_world(MissionConfig(automatic_fleet=self.field_mode))
        self.algorithm_inspector = None
        self.live_search = LiveSearchPanel()
        self.sizing_cache = {}
        self.draft = None
        self.editor_preview = None
        self.editor_tool = 0
        self.editor_action = "Place"
        self.editor_selection = None
        self.scenario_slot = 1
        self.scenario_directory = Path(__file__).resolve().parent
        self.inspect_truth = False
        self.robot_inspection = None
        self.selected_route_robot = None
        self.victim_inspection = None
        self.victim_scroll = 0
        self.selected_floor = 0
        self.show_map_tools = False
        self.show_map_legend = True
        self.control_menu = None
        self._menu_just_opened = False
        self.drawing_menu = False
        self._notification_line = (None, "")
        self.layout = Layout(W, H, canvas_top=174 if self.r65 else 238, operations=self.r65)
        self.camera = BuildingCamera(wide_overview=self.r65)
        if self.r65:
            self.view.tile_width, self.view.tile_height = 40.0, 12.0
        self.font = self.title_font = None
        self.owned_fonts = []
        self.exit_requested = False
        self.fullscreen_requested = False
        self.windowed_size = (W, H)
        self.screen_size = (W, H)
        self.render_size = (W, H)
        self.pixel_ratio = (1.0, 1.0)
        self.show_sidebar = False
        self.hovered_help = None
        self.previous_help = None
        self.help_since = 0
        self.sidebar_scroll = 0
        self.dashboard_tab = "Fleet"
        self.drawing_sidebar = False
        self.sidebar_row_clip = None
        self.field_labels = []
        self._label_live = {}
        self.field_label_layout = None
        self._label_layout_key = None
        self._label_arranged_at = -math.inf
        self._refreshing_decks = False
        self._overview_labels_pending = False
        self.setup = None
        self.setup_focus = None
        self.setup_error = ""
        self.drawing_setup = False
        self.preview_planner = None
        self.building_route = ((), math.inf)
        self.preview_revision = None
        self.preview_next_tick = 0
        self.refresh_building_route()
        self.edit_mode = False
        self.fit_building()
        self.speed = 1
        self.interval = 0.22
        self.accumulator = 0.0
        self.deployed_world = None
        self.step_requested = None
        self.elapsed = 0.0
        self.prev_positions = list(self.world.robot_positions)
        self.anim_t = 1.0
        self.show_paths = True
        self.show_map_labels = True
        self.show_lidar = not self.r65
        self.show_fog = True
        self.show_heatmap = True
        self.message = "Ready for deployment"
        self.message_color = TEAL
        self.message_until = 0.0
        self.dragging = False
        self.drag_pos = None

    def new_world(self, config=None, *, building=None, custom=None):
        if self.field_mode:
            return RevisedMission(building, config=config, custom=custom, policy=self.policy,
                                  tick_limit=float("inf") if self.policy in ("r46", "r47", "r48", "r49", "r5", "r6", "r61", "r62", "r65") else 360,
                                  completion_mode=("combined" if self.policy in ("r6", "r61", "r62", "r65")
                                                   else "rescue" if self.policy in ("r48", "r49", "r5") else "historical"),
                                  scenario_profile=self.scenario_profile,
                                  search_graphs=SearchGraphs() if self.r65 else None)
        return BuildingMission(building, config=config, custom=custom, policy=self.policy, outdoor=True)

    @property
    def floor_count(self):
        if self.field_mode and self.draft is None:
            return self.world.display_floors
        return self.building.floor_count + int(self.air_mode and self.draft is not None)

    @property
    def editor_tools(self):
        return FIELD_TOOLS if self.field_mode else TOOLS

    @property
    def draft_class(self):
        return FieldDraft if self.field_mode else ScenarioDraft

    @property
    def building(self):
        return self.editor_preview if self.editor_preview is not None else self.world.building

    def load_fonts(self):
        system = Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts"
        for primary, alternate in (("segoeui.ttf", "arial.ttf"), ("segoeuib.ttf", "arialbd.ttf")):
            font = rl.GetFontDefault()
            for name in (primary, alternate):
                path = system / name
                if path.is_file():
                    candidate = rl.LoadFontEx(os.fsencode(path), 52, rl.ffi.NULL, 0)
                    if candidate.texture.id and candidate.texture.id != font.texture.id:
                        font = candidate
                        self.owned_fonts.append(font)
                        rl.GenTextureMipmaps(rl.ffi.addressof(font, "texture"))
                        rl.SetTextureFilter(font.texture, rl.TEXTURE_FILTER_TRILINEAR)
                        break
            if primary == "segoeui.ttf":
                self.font = font
            else:
                self.title_font = font if font.texture.id != rl.GetFontDefault().texture.id else self.font

    def text_bounds(self, value, size, bold=False):
        font = (
            self.title_font if bold else self.font
        ) or rl.GetFontDefault()

        value = str(value)
        key = (font.texture.id, value, size, bold)

        cached = self._text_measure_cache.get(key)
        if cached is not None:
            return cached

        bounds = rl.MeasureTextEx(
            font, value.encode("utf-8"), size, 0.2
        )
        result = (bounds.x, bounds.y)

        if len(self._text_measure_cache) >= 4096:
            self._text_measure_cache.clear()

        self._text_measure_cache[key] = result
        return result

    def measure(self, value, size, bold=False):
        width, _ = self.text_bounds(value, size, bold)
        return width

    def txt(self, value, x, y, size=15, color=WHITE, *, bold=False, width=None):
        font = (self.title_font if bold else self.font) or rl.GetFontDefault()
        lines = [str(value)] if width is None else wrap_text(value, width, lambda s: self.measure(s, size, bold))
        scale = self.layout.scale
        x = round(x * scale) / scale
        for index, line in enumerate(lines):
            top = round((y + index * (size + 4)) * scale) / scale
            rl.DrawTextEx(font, line.encode(), (x, top), size, 0.2, color)
        return len(lines) * (size + 4)

    def mouse_point(self):
        mouse = rl.GetMousePosition()
        return self.layout.logical_point(mouse.x * self.pixel_ratio[0], mouse.y * self.pixel_ratio[1])

    def open_algorithm_inspector(self, robot=None, *, calculations=False):
        inspector = SearchGraphInspector if self.r65 else AlgorithmInspector
        if not isinstance(self.algorithm_inspector, inspector) or self.algorithm_inspector.world is not self.world:
            if isinstance(self.algorithm_inspector, SavedReportInspector):
                self.algorithm_inspector.close()
            self.algorithm_inspector = inspector(self.world)
        if self.r65:
            self.algorithm_inspector.algorithm = self.world.algorithm
            self.algorithm_inspector.calculations = calculations
            self.algorithm_inspector.floor = self.selected_floor
            self.algorithm_inspector.move = None
            if robot is not None:
                self.algorithm_inspector.robot = self.world.fleet.index(robot)
        self.algorithm_inspector.open = True

    def open_saved_reports(self):
        if isinstance(self.algorithm_inspector, SavedReportInspector) and self.algorithm_inspector.open:
            return
        if self.algorithm_inspector is not None:
            self.algorithm_inspector.close()
        self.algorithm_inspector = SavedReportInspector(self.world, self.graph_directory)

    def toggle_live_search(self, robot=None):
        review = self.algorithm_inspector is not None and self.algorithm_inspector.open
        if review:
            self.algorithm_inspector.close()
        self.live_search.visible = review or robot is not None or not self.live_search.visible
        if robot is not None:
            self.live_search.select(robot, self.elapsed)

    def pointer(self):
        if (self.setup is not None or self.robot_inspection is not None or self.victim_inspection is not None
                or self.algorithm_inspector and self.algorithm_inspector.open) and not self.drawing_setup:
            return -100, -100
        point = self._deferred_click or self._frame_pointer or self.mouse_point()
        if (self.layout.compact and (self.show_sidebar or self.live_search.visible)
                and not self.drawing_sidebar and not self.drawing_setup
                and self.compact_sidebar().contains(point)):
            return -100, -100
        if self.sidebar_row_clip is not None and not self.sidebar_row_clip.contains(point):
            return -100, -100
        return point

    def compact_sidebar(self):
        return Rect(self.layout.width - 422, 76, 406, self.layout.map.h)

    def key_pressed(self, key):
        return key in self._deferred_keys or rl.IsKeyPressed(key)

    def left_pressed(self):
        return (self.control_menu is None or self.drawing_menu) and (
            self._deferred_click is not None or rl.IsMouseButtonPressed(rl.MOUSE_BUTTON_LEFT))

    def selector(self, key, label, area, choices):
        if self.button(label, area.x, area.y, area.w, area.h, icon="chevron"):
            self.control_menu = key, area, tuple(choices)
            self._menu_just_opened = True

    def draw_control_menu(self):
        if self.control_menu is None:
            return
        name, anchor, choices = self.control_menu
        width = max(anchor.w, 136)
        height = 36 * len(choices) + 10
        top = anchor.y - height - 4 if name == "speed" else anchor.bottom + 4
        box = Rect(min(anchor.x, self.layout.width - width - 10), top, width, height)
        self.panel(box.x, box.y, box.w, box.h, PANEL, LINE, .10)
        self.drawing_menu = True
        try:
            for index, (label, selected, action) in enumerate(choices):
                if self.button(label, box.x + 5, top + 5 + 36 * index, width - 10, 32, selected):
                    self.control_menu = None
                    action()
                    break
            else:
                if not self._menu_just_opened and self.left_pressed() and not box.contains(self.pointer()):
                    self.control_menu = None
        finally:
            self.drawing_menu = False
            self._menu_just_opened = False

    def wheel_delta(self):
        return self._deferred_wheel + rl.GetMouseWheelMove()

    def hydraulic_snapshot(self, world):
        hydraulic = world.hydraulics
        if hydraulic is None:
            return None

        key = (hydraulic, hydraulic.revision, world.steps)

        if key != self._hydraulic_cache_key:
            self._hydraulic_cache = hydraulic.snapshot()
            self._hydraulic_cache_key = key

        return self._hydraulic_cache

    def scissor(self, rect):
        x, y, w, h = self.layout.pixels(rect)

        # Both the window and the full-size render target use framebuffer pixels.
        rl.rlDrawRenderBatchActive()
        rl.rlEnableScissorTest()
        rl.rlScissor(x, self.render_size[1] - y - h, w, h)

    def panel(self, x, y, w, h, fill=PANEL, border=LINE, radius=0.06):
        rl.DrawRectangleRounded((float(x), float(y), float(w), float(h)), radius, 8, fill)
        stroke = max(1.0, 1.0 / self.layout.scale)
        rl.DrawRectangleRoundedLinesEx((float(x), float(y), float(w), float(h)), radius, 8, stroke, border)

    def button(self, label, x, y, w, h, active=False, accent=BLUE, *,
               enabled=True, hint=None, icon=None, interactive=True):
        in_bounds = interactive and Rect(x, y, w, h).contains(self.pointer())
        hovered = enabled and in_bounds
        if in_bounds:
            self.hovered_help = (hint or control_help(label), x, y + h)
        pressed = hovered and rl.IsMouseButtonDown(0)
        if self.r65:
            if accent == BLUE:
                accent = CYAN
            selected = active and enabled
            fill = (c(tuple(channel * .84 for channel in accent[:3])) if selected and pressed
                    else accent if selected else (38, 67, 78, 255) if pressed or hovered
                    else (24, 35, 47, 255) if not enabled else PANEL2)
            border = (205, 249, 239, 255) if selected else accent if hovered or (enabled and accent == RED) else LINE
            text_color = BG if selected else WHITE if enabled else MUTED
        else:
            fill = ((29, 78, 216, 255) if pressed else (30, 64, 130, 255) if active else
                    (49, 68, 95, 255) if hovered else PANEL2 if enabled else PANEL)
            border = accent if active or hovered else LINE
            text_color = WHITE if enabled else MUTED
        rl.DrawRectangleRounded((float(x), float(y), float(w), float(h)), 0.16, 6, fill)
        stroke = max(1.0, 1.0 / self.layout.scale)
        rl.DrawRectangleRoundedLinesEx((float(x), float(y), float(w), float(h)), 0.16, 6, stroke, border)
        size = 16
        width = self.measure(label, size, active)
        text_x = x + (w - width) / 2
        if self.r65 and icon == "chevron":
            text_x -= 5
            end = x + w - 14
            middle = y + h / 2
            rl.DrawLineEx((end - 4, middle - 2), (end, middle + 2), 1.4, text_color)
            rl.DrawLineEx((end, middle + 2), (end + 4, middle - 2), 1.4, text_color)
        elif self.r65 and icon is not None:
            text_x += 7
            ix, iy = text_x - 14, y + h / 2
            if icon == "play":
                rl.DrawTriangle((ix, iy - 5), (ix, iy + 5), (ix + 7, iy), text_color)
            elif icon == "pause":
                for offset in (0, 4):
                    rl.DrawRectangleRec((ix + offset, iy - 5, 2, 10), text_color)
            else:
                rl.DrawRectangleRec((ix, iy - 4, 8, 8), text_color)
        self.txt(label, text_x, y+(h-size)/2-1, size, text_color, bold=active)
        return hovered and self.left_pressed()

    def draw_tooltip(self):
        tip = self.hovered_help
        now = time.monotonic()
        if tip != self.previous_help:
            self.previous_help, self.help_since = tip, now
        if tip is None or now - self.help_since < 0.6:
            return
        message, left, bottom, *bounds = tip
        view = bounds[0] if bounds else Rect(0, 0, self.layout.width, self.layout.height)
        width = min(330, view.w - 24)
        height = self.wrapped_height(message, 15, width - 21) + 16
        x = min(left, view.right - width - 12)
        y = min(bottom + 5, view.bottom - height - 10)
        if bounds and self.field_label_layout is not None:
            occupied = [item.rect for item in self.field_label_layout.placed]
            if self.field_label_layout.overflow is not None:
                occupied.append(self.field_label_layout.overflow)
            for candidate_x, candidate_y in ((x, y), (x, y - height - 16),
                                              (view.x + 10, y), (view.x + 10, view.bottom - height - 10)):
                box = Rect(max(view.x + 10, candidate_x), max(view.y + 10, candidate_y), width, height)
                if (box.right <= view.right and box.bottom <= view.bottom
                        and not any(box.overlaps(other) for other in occupied)):
                    x, y = box.x, box.y
                    break
            else:
                x, y = max(view.x + 10, x), max(view.y + 10, y)
        self.panel(x, y, width, height, BG, BLUE, 0.13)
        self.txt(message, x + 10, y + 7, 15, WHITE, width=width - 20)

    @property
    def view(self):
        return self.camera.view

    def project(self, cell, floor=0, z=0):
        return self.camera.project(cell, floor, self.building.width, self.building.height, z)

    def building_quad(self, cell, floor):
        x, y = cell
        return [self.project((x, y), floor), self.project((x+1, y), floor),
                self.project((x+1, y+1), floor), self.project((x, y+1), floor)]

    def overview_cell(self, point):
        return self.camera.cell_at(point, self.building.width, self.building.height,
                                   self.camera.floors(self.floor_count, self.selected_floor),
                                   roof=self.building.floor_count if self.air_mode else None)

    def floor_diamond(self, cell, floor, fill, outline=None):
        if self.r61:
            key = floor, cell
            geometry = self.tile_geometry.get(key)
            if geometry is None:
                a, b, c, d = self.building_quad(cell, floor)
                geometry = (rl.ffi.new("Vector2[]", (a, d, c, b)),
                            rl.ffi.new("Vector2[]", (a, b, c, d, a)))
                self.tile_geometry[key] = geometry
            fill_vertices, perimeter = geometry
            rl.DrawTriangleFan(fill_vertices, 4, fill)
            if outline:
                # A line strip uses screen-space width. Adjust opacity to retain a subtle grid at low zoom.
                stroke = self.tile_outlines.get(outline)
                if stroke is None:
                    alpha = round(outline[3] * min(1, self.view.zoom * 1.5))
                    stroke = self.tile_outlines[outline] = (*outline[:3], alpha)
                rl.DrawLineStrip(perimeter, 5, stroke)
            return
        p = self.building_quad(cell, floor)
        rl.DrawTriangle(p[0], p[2], p[1], fill)
        rl.DrawTriangle(p[0], p[3], p[2], fill)
        if outline:
            for i in range(4): rl.DrawLineEx(p[i], p[(i+1) % 4], 0.6*self.view.zoom, outline)

    def _make_building_route(self):
        b = self.building
        start = (b.floor_count-1, b.corridor_row, b.width//2)
        if getattr(self.world, "r1", False):
            world = self.world
            if self.preview_planner is None or self.preview_planner.world is not world:
                self.preview_planner = FieldPlanner(world, work_limit=4000, instrument=False)
            routes = [self.preview_planner.query(world.robots[0], start, point) for point in sorted(b.exits)]
            best = min(routes, key=lambda option: option.cost, default=None)
            return (best.path, best.cost) if best else ([], math.inf)
        planner = self.world.knowledge if self.field_mode else b
        rule = planner.movement(self.world.steps) if self.field_mode else self.world.disaster.movement_rule()
        options = ([self.world.route(self.world.robots[0], start, point) for point in sorted(b.exits)]
                   if self.field_mode else [planner.shortest_path(start, point, self.world.algorithm, allowed=rule)
                                            for point in sorted(b.exits)])
        return min(options, default=([], math.inf), key=lambda route: route[1])

    def refresh_building_route(self):
        if self.r65:
            return
        key = ((self.building, self.world.knowledge.graph.revision, self.world.algorithm) if self.field_mode else
               (self.building, self.building.revision, self.building.structure_revision, self.world.algorithm))
        rule = self.world.knowledge.movement(self.world.steps) if self.field_mode else self.world.disaster.movement_rule()
        route = self.building_route[0]
        if self.r61 and self.world.running and self.preview_revision is not None:
            previous_building, _, previous_algorithm = self.preview_revision
            if (previous_building is self.building and previous_algorithm == self.world.algorithm
                    and self.world.steps < self.preview_next_tick):
                # Validate immediately, but defer replacement of the illustrative route.
                graph = self.world.knowledge.adjacency
                if any(b not in graph.get(a, {}) or rule is not None and not rule(a, b, step)
                       for step, (a, b) in enumerate(zip(route, route[1:]))):
                    self.building_route = ((), math.inf)
                    self.preview_revision = (previous_building, -1, previous_algorithm)
                return
        previous = self.preview_revision
        if key != previous or (rule is not None and any(
                not rule(a, b, step) for step, (a, b) in enumerate(zip(route, route[1:])))):
            self.building_route = self._make_building_route()
            self.preview_revision = key
            self.preview_next_tick = self.world.steps + 4

    def fit_building(self):
        b = self.building
        padding = 84 if self.field_mode and not self.draft else 48 if self.world.outdoor else 32
        if self.r65 and not self.draft and self.camera.mode == ViewMode.FIT:
            padding = 42
        self.camera.fit(self.layout.canvas, b.width, b.height, self.camera.floors(self.floor_count, self.selected_floor),
                        padding=padding)

    def resize_building(self, width=None, height=None, floors=None):
        current = self.world.config
        cfg = replace(current, width=width or current.width, height=height or current.height,
                      floors=floors or current.floors, speed=self.speed)
        try:
            self.start_mission(cfg)
        except ValueError as error:
            self.toast(error)
            return
        self.toast(f"Building configured: {cfg.width} x {cfg.height}, {cfg.floors} floors")

    def start_mission(self, config):
        world = self.new_world(config)
        self.world = world
        self.selected_route_robot = None
        self.draft = self.editor_preview = None
        self.speed = config.speed
        self.sync_motion()
        self.selected_floor = min(self.selected_floor, self.floor_count - 1)
        self.fit_building()
        self.refresh_building_route()
        self.sidebar_scroll = 0

    def load_block_sprites(self):
        """Bake the building shell and interior fixtures into the wall atlas."""
        tile_width, tile_height = self.view.tile_width, self.view.tile_height
        wall = CONCRETE if self.r65 else (108, 125, 146, 255)
        sprites = ([(CUTAWAY_WALL_HEIGHT, wall), (CUT_HEIGHT, wall),
                    (WALL_HEIGHT, wall), (21, RUBBLE)] if self.r65
                   else [(6, wall), (17, wall), (21, RUBBLE)])
        if self.r65:
            sprites.extend((DOOR_HEIGHT, color) for color in DOOR_FRAMES)
            sprites.extend((height, name) for name, height in INTERIOR_SPRITES.items())
        for height, color in sprites:
            extra_x, extra_y = sprite_padding(color)
            px, py = 2 + extra_x, 2 + extra_y
            scale = sprite_scale(color)
            texture = rl.LoadRenderTexture(round(scale * (tile_width + 2*px)),
                                           round(scale * (tile_height + height + 2*py)))
            if not rl.IsRenderTextureValid(texture):
                if texture.id:
                    rl.UnloadRenderTexture(texture)
                continue
            self.block_sprites[height, color] = texture
            rl.BeginTextureMode(texture)
            rl.ClearBackground((0, 0, 0, 0))
            rl.BeginMode2D(((0.0, 0.0), (0.0, 0.0), 0.0, float(scale)))
            top = ((px + tile_width/2, py), (px + tile_width, py + tile_height/2),
                   (px + tile_width/2, py + tile_height), (px, py + tile_height/2))
            base = tuple((x, y + height) for x, y in top)
            if color in INTERIOR_SPRITES:
                draw_fixture(color, base, self.draw_block_faces)
            elif color in DOOR_FRAMES:
                cx, cy = ((base[0][axis] + base[2][axis]) / 2 for axis in (0, 1))
                rl.DrawEllipse(round(cx), round(cy), tile_width * .32, tile_height * .25, (255, 172, 72, 31))
                rl.DrawEllipse(round(cx), round(cy), tile_width * .21, tile_height * .16, (255, 204, 118, 42))
                self.draw_door_frame(base, height, color == DOOR_FRAMES[0], 1)
            else:
                self.draw_block_faces(base, top, color)
            if self.r65 and color == CONCRETE and height == WALL_HEIGHT:
                for a, b in ((1, 2), (3, 2)):
                    start = (top[a][0], top[a][1] + height * .21)
                    end = (top[b][0], top[b][1] + height * .21)
                    rl.DrawLineEx(start, end, 1.2, (199, 200, 190, 205))
                    rl.DrawLineEx((base[a][0], base[a][1] - 2), (base[b][0], base[b][1] - 2),
                                  1.2, (56, 65, 78, 255))
            rl.EndMode2D()
            rl.EndTextureMode()
            rl.SetTextureFilter(texture.texture, rl.TEXTURE_FILTER_BILINEAR)

    def draw_block(self, cell, height=20, color=(100, 113, 126, 255), floor=0, submerged=0):
        sprite = self.block_sprites.get((height, color)) if self.r61 else None
        if sprite is not None:
            x, y = self.project(cell, floor)
            zoom = self.view.zoom
            horizontal_zoom = zoom * self.view.horizontal_scale
            width, length = sprite.texture.width, sprite.texture.height
            scale = sprite_scale(color)
            extra_x, extra_y = sprite_padding(color)
            tint = (190, 220, 229, round(255 * (1 - .45 * min(1, submerged * WALL_HEIGHT / height)))) if submerged else WHITE
            rl.DrawTexturePro(sprite.texture, (0, 0, width, -length),
                              (x - (self.view.tile_width/2 + 2 + extra_x)*horizontal_zoom,
                               y - (height + 2 + extra_y)*zoom,
                               width*horizontal_zoom/scale, length*zoom/scale), (0, 0), 0, tint)
            return
        if color in INTERIOR_SPRITES:
            # The decorative sprite can be omitted if its render texture failed to load.
            return
        base = self.building_quad(cell, floor)
        if color in DOOR_FRAMES:
            zoom = self.view.zoom
            self.draw_door_frame(base, height * zoom, color == DOOR_FRAMES[0], zoom)
            return
        top = [self.project((cell[0]+dx, cell[1]+dy), floor, height)
               for dx, dy in ((0, 0), (1, 0), (1, 1), (0, 1))]
        self.draw_block_faces(base, top, color)

    @staticmethod
    def draw_door_frame(corners, height, along_x, zoom):
        if along_x:
            sides = ((corners[0], corners[3]), (corners[1], corners[2]))
        else:
            sides = ((corners[0], corners[1]), (corners[3], corners[2]))
        left, right = (((a[0] + b[0]) / 2, (a[1] + b[1]) / 2) for a, b in sides)
        if left[0] > right[0]:
            left, right = right, left
        posts = ((left, (left[0], left[1] - height)), (right, (right[0], right[1] - height)))
        threshold = ((left[0], left[1] - zoom), (right[0], right[1] - zoom))
        rl.DrawLineEx(*threshold, max(1, zoom * 3), (144, 161, 166, 255))
        for start, end in (*posts, (posts[0][1], posts[1][1])):
            rl.DrawLineEx(start, end, 4.4 * zoom, (62, 81, 96, 255))
            rl.DrawLineEx((start[0] + zoom, start[1]), (end[0] + zoom, end[1]),
                          1.35 * zoom, (173, 186, 194, 255))
        a, d = posts[0][1], posts[1][1]
        warm_start = (a[0]*.64 + d[0]*.36, a[1]*.64 + d[1]*.36 + zoom)
        warm_end = (a[0]*.36 + d[0]*.64, a[1]*.36 + d[1]*.64 + zoom)
        rl.DrawLineEx(warm_start, warm_end, 1.7 * zoom, (240, 199, 121, 235))

    def load_robot_sprites(self):
        for color in (*ROBOT_COLORS, RED):
            sprite = rl.LoadRenderTexture(72, 72)
            if not rl.IsRenderTextureValid(sprite):
                continue
            self.robot_sprites[color] = sprite
            rl.BeginTextureMode(sprite)
            rl.ClearBackground((0, 0, 0, 0))
            rl.BeginMode2D(((0, 0), (0, 0), 0, 2))
            rl.DrawEllipse(18, 26, 16, 6, (7, 14, 23, 115))
            for center in (8, 27):
                rl.DrawRectangleRounded((center-5, 18, 10, 12), .55, 6, (21, 29, 39, 255))
                rl.DrawCircleV((center, 24), 3.2, (99, 121, 137, 255))
                rl.DrawCircleV((center, 24), 1.4, (41, 57, 70, 255))
            roof = ((18, 9), (32, 14), (18, 20), (4, 14))
            self.draw_block_faces(tuple((x, y + 7) for x, y in roof), roof,
                                  (221, 231, 237, 255), outline=False)
            rl.DrawLineEx((5, 19), (17, 24.5), 2.8, color)
            rl.DrawLineEx((19, 24.5), (31, 19), 2.8, color)
            rl.DrawRectangleRounded((10, 5, 16, 11), .3, 6, (24, 43, 61, 255))
            rl.DrawRectangleRounded((12, 7, 12, 6), .32, 6, (77, 193, 230, 255))
            rl.DrawCircleV((16, 9.5), 1.25, (230, 250, 252, 255))
            rl.DrawCircleV((21, 9.5), 1.25, (230, 250, 252, 255))
            rl.DrawLineEx((18, 6), (18, 2), 1.4, (195, 213, 221, 255))
            rl.DrawCircleV((18, 2), 1.65, (255, 206, 106, 255))
            rl.EndMode2D()
            rl.EndTextureMode()
            rl.SetTextureFilter(sprite.texture, rl.TEXTURE_FILTER_BILINEAR)

    @staticmethod
    def draw_block_faces(base, top, color, *, outline=True):
        # South and east faces are the visible sides of the raised tile.
        south = c((color[0]*.67, color[1]*.69, color[2]*.73))
        east = c((color[0]*.80, color[1]*.81, color[2]*.84))
        rl.DrawTriangle(base[2], top[3], base[3], south)
        rl.DrawTriangle(base[2], top[2], top[3], south)
        rl.DrawTriangle(base[1], top[2], base[2], east)
        rl.DrawTriangle(base[1], top[1], top[2], east)
        rl.DrawTriangle(top[0], top[2], top[1], color)
        rl.DrawTriangle(top[0], top[3], top[2], color)
        if outline:
            for i in range(4):
                rl.DrawLineEx(top[i], top[(i+1)%4], .7, (191, 204, 211, 184))

    def draw_fire(self, cell, floor=0, level=2):
        x, y = self.project((cell[0]+0.5, cell[1]+0.5), floor)
        zoom = self.view.zoom
        if self.fire_sprites and self.fire_sprites.image is not None:
            frame = int(self.elapsed * 16 + cell[0] * 3 + cell[1] * 5) % self.fire_sprites.FRAMES
            self.fire_sprites.draw(x, y, zoom, level, frame)
            return
        phase = self.elapsed*5 + cell[0]*1.7 + cell[1]
        sway = math.sin(phase)
        flame_height = (16 + 4*sway) * zoom
        rl.DrawEllipse(int(x), int(y+2*zoom), 12*zoom, 5*zoom, (244, 79, 48, 85))
        rl.DrawTriangle((x-6*zoom, y), (x+6*zoom, y), (x+3*sway*zoom, y-flame_height),
                        (247, 104, 55, 255))
        rl.DrawTriangle((x-3*zoom, y), (x+4*zoom, y), (x+2*zoom, y-flame_height*.72),
                        (255, 204, 102, 255))
        smoke = 0.5 + 0.5*math.sin(self.elapsed*1.4 + cell[0])
        rl.DrawCircleV((x-5*zoom, y-(20+9*smoke)*zoom), (4+2*smoke)*zoom, (173, 181, 192, 122))
        rl.DrawCircleV((x+3*zoom, y-(26+9*smoke)*zoom), (5+2*smoke)*zoom, (141, 154, 174, 86))

    def draw_victim(self, cell, state, floor=0, label="", walking=False, label_cell=None):
        x, y = self.project((cell[0]+0.5, cell[1]+0.5), floor)
        color = {VictimState.HIDDEN: MUTED, VictimState.ASSISTED: TEAL, VictimState.ESCORTING: BLUE,
                 VictimState.UNREACHABLE: RED, VictimState.EVACUATED: TEAL, VictimState.EVACUATED_OUTSIDE: TEAL,
                 VictimState.PROTECTED_AT_ROOFTOP: TEAL, VictimState.WALKING_OUT: BLUE,
                 VictimState.EXIT_QUEUE: AMBER, VictimState.ASSIGNED: (190, 150, 255, 255)}.get(state, AMBER)
        z = max(0.46 if self.r65 else 0.36, min(1.5, self.view.zoom))
        stride = 2 * math.sin(self.anim_t * math.tau) if walking else 0
        rl.DrawEllipse(int(x), int(y+3*z), 7*z, 3*z, (5, 10, 20, 160))
        rl.DrawCircleV((x, y-15.5*z), 4.15*z, (245, 206, 170, 255))
        rl.DrawRectangleRounded((x-4.9*z, y-11*z, 9.8*z, 10.6*z), 0.35, 4, color)
        if self.r65:
            rl.DrawLineEx((x+1.4*z, y-10*z), (x+1.4*z, y-2*z), 1.55*z, (45, 69, 85, 255))
        for side in (-1, 1):
            rl.DrawLineEx((x+4*z*side, y-10*z), (x+7*z*side, y-4*z+stride*z*side), 2.4*z, color)
            rl.DrawLineEx((x+2*z*side, y-3*z), (x+4*z*side, y+4*z+stride*z*side), 2.8*z,
                          (52, 68, 87, 255) if self.r65 else WHITE)
        if label:
            if self.field_mode and self.draft is None:
                identity = label.split()[0]
                anchor = self.project_cell(label_cell) if self.r65 and label_cell is not None else (x, y)
                self._label_live[identity] = (x, y)
                self.offer_label(identity, anchor, label, color, floor, 2, state.value, short=identity)
            else:
                self.map_labels.append((x, y, label, color))

    def draw_station(self, cell, floor=0):
        x, y = self.project((cell[0]+0.5, cell[1]+0.5), floor)
        rl.DrawCircleV((x, y-4), 10*self.view.zoom, (21, 75, 76, 255))
        rl.DrawCircleLines(int(x), int(y-4), 10*self.view.zoom, TEAL)

    def draw_robot(self, index, cell, floor=0, *, robot=None, labels=True):
        x, y = self.project((cell[0]+0.5, cell[1]+0.5), floor)
        if robot is None:
            robot = self.world.robots[index]
        color = self.robot_color(index) if robot.operational else RED
        if sprite := self.robot_sprites.get(color):
            zoom = max(.33, min(1.5, self.view.zoom))
            if robot.id == self.selected_route_robot:
                rl.DrawEllipse(round(x), round(y+2*zoom), 19*zoom, 8*zoom, (7, 34, 44, 210))
                rl.DrawEllipseLines(round(x), round(y+2*zoom), 18*zoom, 7*zoom, ACTIVE_ROUTE)
            rl.DrawTexturePro(sprite.texture, (0, 0, 72, -72),
                              (x-18*zoom, y-25*zoom, 36*zoom, 36*zoom), (0, 0), 0, WHITE)
            if not robot.operational:
                rl.DrawCircleLines(int(x), int(y-4*zoom), max(4, 16*zoom), RED)
                if robot.destroyed:
                    rl.DrawLineEx((x-6*zoom, y-11*zoom), (x+6*zoom, y+2*zoom), 1.6, WHITE)
            if robot.state == "CHARGING":
                rl.DrawCircleLines(int(x), int(y), (15 + 2*math.sin(self.elapsed*8))*zoom, TEAL)
            elif robot.operational and robot.state != "STANDBY":
                brightness = round(155 + 90 * math.sin(self.elapsed * 8 + index))
                rl.DrawCircleV((x, y - 15*zoom), max(.6, 1.7*zoom), c(color, brightness))
            if labels:
                self.offer_robot_label(robot, (x, y), color)
            return
        bob = math.sin(self.elapsed*8 + index)*1.2*self.view.zoom
        rl.DrawEllipse(int(x), int(y+5), 13*self.view.zoom, 5*self.view.zoom, (0, 0, 0, 100))
        # Procedural rescue chassis, armored shoulders, beacon, and sensor mast.
        rl.DrawRectangleRounded((x-10*self.view.zoom, y-12*self.view.zoom+bob, 20*self.view.zoom, 15*self.view.zoom), 0.23, 5, c(color))
        rl.DrawRectangleRoundedLinesEx((x-10*self.view.zoom, y-12*self.view.zoom+bob, 20*self.view.zoom, 15*self.view.zoom), 0.23, 5, 1, WHITE)
        rl.DrawRectangleRounded((x-7*self.view.zoom, y-8*self.view.zoom+bob, 14*self.view.zoom, 6*self.view.zoom), 0.3, 4, (22, 40, 54, 255))
        rl.DrawCircleV((x, y-14*self.view.zoom+bob), 2.5*self.view.zoom, (255, 211, 104, 255))
        rl.DrawLineEx((x, y-12*self.view.zoom+bob), (x, y-18*self.view.zoom+bob), 1.4*self.view.zoom, c(color))
        rl.DrawCircleV((x, y-19*self.view.zoom+bob), 2*self.view.zoom, c(color, 190))
        rl.DrawCircleV((x-7*self.view.zoom, y+3*self.view.zoom), 3*self.view.zoom, (24, 35, 47, 255))
        rl.DrawCircleV((x+7*self.view.zoom, y+3*self.view.zoom), 3*self.view.zoom, (24, 35, 47, 255))
        if not robot.operational:
            rl.DrawCircleLines(int(x), int(y-4), 17*self.view.zoom, RED)
            rl.DrawLineEx((x-7, y-11), (x+7, y+3), 1.7, WHITE)
            if robot.destroyed:
                rl.DrawLineEx((x-7, y+3), (x+7, y-11), 1.7, WHITE)
        rl.DrawCircleV((x, y-2), 2, WHITE)
        if robot.state == "CHARGING":
            rl.DrawCircleLines(int(x), int(y), (15 + 3 * math.sin(self.elapsed * 8)) * self.view.zoom, TEAL)
        if labels and self.field_mode and self.draft is None:
            self.offer_robot_label(robot, (x, y), color)
        elif labels and self.view.zoom >= 0.18:
            self.map_labels.append((x, y, robot.id, color))

    def offer_robot_label(self, robot, anchor, color):
        unavailable = not robot.operational or robot.state == "STRANDED"
        priority = 0 if self.robot_inspection == robot.id else 1 if unavailable else 3
        self._label_live[robot.id] = anchor
        stable = self.project_cell(robot.position) if self.r65 else anchor
        detail = f"{robot.state}. {self.coordinate(robot.position)}."
        if self.r65 and (obstruction := robot.route_block):
            detail += f" Held at {self.coordinate(obstruction['target'])}. {obstruction['reason']}."
        self.offer_label(robot.id, stable, robot.id, color, robot.position[0], priority, detail)

    def offer_label(self, key, anchor, text, color, floor, priority, detail, *, short=""):
        self.field_labels.append(MapLabel(str(key), anchor, text, color,
                                          2 * priority + (floor != self.selected_floor),
                                          f"{text}. {detail}", short))

    def field_label_viewport(self):
        canvas = self.layout.canvas
        right = (min(canvas.right, self.compact_sidebar().x)
                 if self.layout.compact and self.show_sidebar else canvas.right)
        return Rect(canvas.x, canvas.y, right - canvas.x, canvas.h)

    def draw_field_labels(self, view, obstacles):
        point = self.pointer()
        if not self.show_map_labels:
            self._label_layout_key = None
            self._overview_labels_pending = False
            self.field_label_layout = LabelLayout(view, (), tuple(self.field_labels))
            if help_text := self.field_label_layout.hover_at(point):
                self.hovered_help = (help_text, point[0], point[1], view)
            return
        size = max(14, 12 / self.layout.scale)
        overview = self.r65 and (self.camera.mode == ViewMode.FIT or self.view.zoom < .28)
        label_limit = (7 if overview else 11) if self.r65 else None
        visible = tuple(label for label in self.field_labels if view.contains(label.anchor))
        hover = nearest_anchor(visible, point) if view.contains(point) else None
        candidates = (tuple(label for label in visible if label.priority <= 4 or label is hover)
                      if self.r65 else visible)
        key = (view, size, label_limit, candidates, tuple(obstacles), hover)
        now = time.monotonic()
        postpone = (self.r65 and self.world.running and self._refreshing_decks
                    and self._label_layout_key is not None
                    and key[:3] == self._label_layout_key[:3]
                    and hover == self._label_layout_key[-1]
                    and (overview or now - self._label_arranged_at < .12))
        self._overview_labels_pending = bool(overview and postpone and key != self._label_layout_key)
        if key != self._label_layout_key and not postpone:
            anchors = [Rect(x - 3, y - 3, 6, 6) for item in candidates for x, y in (item.anchor,)]
            self.field_label_layout = arrange_labels(
                candidates, view, lambda text: self.text_bounds(text, size, True),
                obstacles=(*obstacles, *anchors), pointer=hover.anchor if hover else None, indexed=self.r61,
                limit=label_limit, show_overflow=not self.r65)
            self._label_layout_key = key
            self._label_arranged_at = now
        labels = self.field_label_layout
        self.paint_field_labels(labels)
        if help_text := labels.hover_at(point) or (hover.detail if hover is not None else None):
            self.hovered_help = (help_text, point[0], point[1], view)

    def paint_field_labels(self, labels):
        size = max(14, 12 / self.layout.scale)
        for item in labels.placed:
            x, y = self._label_live.get(item.label.key, item.label.anchor)
            box = item.rect
            edge = (max(box.x, min(x, box.right)), max(box.y, min(y, box.bottom)))
            rl.DrawLineEx((x, y), edge, 1.2, c(item.label.color, 175))
        for item in labels.placed:
            box = item.rect
            self.panel(box.x, box.y, box.w, box.h, BG, item.label.color, 0.32)
            self.txt(item.text, box.x + 6, box.y + 4, size, item.label.color, bold=True)
        if labels.overflow is not None:
            box = labels.overflow
            self.panel(box.x, box.y, box.w, box.h, BG, LINE)
            self.txt(f"+{len(labels.omitted)} labels", box.x + 6, box.y + 4, size, MUTED, bold=True)

    def draw_map_labels(self, floor):
        if not self.show_map_labels:
            return
        bounds = self.camera.bounds(self.building.width, self.building.height, floor)
        placed = []
        for x, y, label, color in self.map_labels:
            width = self.measure(label, 13, True) + 10
            top = y - 22 - 16 * self.view.zoom
            for offset in (0, -21, -42, 21):
                box = Rect(x - width / 2, max(bounds.y + 1, top + offset), width, 19)
                if box.bottom <= bounds.bottom and not any(box.overlaps(other) for other in placed):
                    self.panel(box.x, box.y, box.w, box.h, BG, color, 0.4)
                    self.txt(label, box.x + 5, box.y + 1, 13, color, bold=True)
                    placed.append(box)
                    break

    def focus_floor(self, floor):
        self.selected_floor = floor
        if self.camera.mode == ViewMode.SINGLE:
            self.fit_building()

    def _draw_map_controls(self, p):
        if self.r65 and self.draft is None:
            self._draw_operations_toolbar(p)
            return
        x, y = p.x + 14, p.y + 11
        self.panel(p.x, p.y, p.w, p.h, radius=0.02)
        self.txt("Custom scenario editor" if self.draft else "Building view", x, y, 22, bold=True)
        if self.r62 and self.draft is None and self.button("Route report  I" if self.r65 else "Algorithms  I",
                x+146, y, 122, 28, hint=("View search graphs and actual travel on each floor plan." if self.r65 else
                                         "Capture and review a live planning request.")):
            self.open_algorithm_inspector()
        self.txt(f"{self.building.width} x {self.building.height} cells   /   {self.building.floor_count} floors",
                 x + 275, y + 5, 14, MUTED)
        if self.button("HIDE LABELS" if self.show_map_labels else "SHOW LABELS",
                       p.right - 223, y, 120, 28, hint="Toggle map annotations. Objects and hover details stay visible."):
            self.show_map_labels = not self.show_map_labels
        if self.draft is None and self.button("Inspect", p.right - 94, y, 80, 28, self.inspect_truth,
                                             hint="Inspect true victims and damage without informing the fleet (G)."):
            self.inspect_truth = not self.inspect_truth
        for index, mode in enumerate(ViewMode):
            if self.button(mode.value, x + index * 107, y + 31, 102, 32, self.camera.mode == mode):
                self.camera.mode = mode
                self.fit_building()
        if self.button("Reset camera", x + 428, y + 31, 116, 32):
            self.reset_camera()
        if self.button("Gap -", x + 550, y + 31, 59, 32, enabled=self.camera.spacing > 0.5):
            self.camera.spacing -= 0.25
            self.fit_building()
        if self.button("Gap +", x + 615, y + 31, 59, 32, enabled=self.camera.spacing < 2.5):
            self.camera.spacing += 0.25
            self.fit_building()

        y += 71
        for index in range(self.floor_count):
            roof = self.field_mode and index == self.building.floor_count
            label = "Roof" if roof else f"F{index+1}"
            if self.button(label, x + index * (34 if self.field_mode else 41), y, 33 if self.field_mode else 37,
                           32, self.selected_floor == index):
                self.focus_floor(index)
        if self.draft is not None:
            self.draw_editor_controls(x, y)
        else:
            if self.button("Edit tiles", x + 208, y, 82, 32, self.edit_mode, AMBER):
                self.edit_mode = not self.edit_mode or self.door_mode
                self.door_mode = False
            if self.policy in ("r6", "r61", "r62", "r65") and self.button("Doors", x + 532, y, 78, 32, self.door_mode,
                                                    hint="Select an interior door to open or close it"):
                self.door_mode = not self.door_mode
                self.edit_mode = self.door_mode
            for index, (label, axis, change) in enumerate((
                ("W-", "width", -1), ("W+", "width", 1), ("H-", "height", -1), ("H+", "height", 1),
                ("F-", "floors", -1), ("F+", "floors", 1),
            )):
                value = getattr(self.building.config, axis) + change
                low, high = (1, 5) if axis == "floors" else (12, 32)
                if self.button(label, x + 302 + index * 37, y, 33, 32, enabled=low <= value <= high):
                    self.resize_building(**{axis: value})
    
            y += 40
            b = self.building
            for index, stair_id in enumerate(b.staircase_ids[:2]):
                closed = stair_id in b.closed_staircases
                side = ("West" if index == 0 else "East") if self.world.custom is None else f"{index + 1}"
                state = "damaged" if stair_id in b.damaged_stairs else "closed" if closed else "open"
                if self.button(f"{side} stair {state}", x + index * 163, y, 157, 32, closed, RED,
                               enabled=stair_id not in b.damaged_stairs):
                    b.set_stair_blocked(stair_id, not closed)
                    self.world.invalidate_routes()
                    self.refresh_building_route()
            for index, (label, attr) in enumerate((("LiDAR", "show_lidar"), ("Routes", "show_paths"),
                                                   ("Fog", "show_fog"), ("Hazards", "show_heatmap"))):
                if self.button(label, x + 330 + index * 77, y, 72, 32, getattr(self, attr)):
                    setattr(self, attr, not getattr(self, attr))
                    if attr == "show_paths" and self.show_paths:
                        self.refresh_building_route()

    def _draw_operations_toolbar(self, p):
        self.panel(p.x, p.y, p.w, p.h, radius=.025)
        x, y = p.x + 14, p.y + 11
        if self.layout.mission_workspace:
            self.txt("Building", x, y, 22, bold=True)
            self.txt(f"{self.building.width} x {self.building.height}", x + 93, y + 5, 14, MUTED)
            if self.button("All", x + 163, y, 36, 28, self.camera.mode == ViewMode.FIT):
                self.set_map_view(ViewMode.FIT)
            for floor in range(self.floor_count):
                name = "Roof" if floor == self.world.roof_floor else f"F{floor + 1}"
                selected = self.camera.mode == ViewMode.SINGLE and self.selected_floor == floor
                if self.button(name, x + 203 + floor * 39, y, 37, 28, selected):
                    self.camera.mode = ViewMode.SINGLE
                    self.focus_floor(floor)
            views = ("Floor", "Stack", "Cutaway", "Overview")
            modes = tuple(ViewMode)
            self.selector("view", views[modes.index(self.camera.mode)], Rect(p.right - 325, y, 105, 28),
                          ((label, self.camera.mode == mode, lambda mode=mode: self.set_map_view(mode))
                           for mode, label in zip(modes, views)))
            if self.button("Layers", p.right - 212, y, 70, 28, self.show_map_tools):
                self.show_map_tools = not self.show_map_tools
            if self.button("Labels", p.right - 135, y, 65, 28, self.show_map_labels):
                self.show_map_labels = not self.show_map_labels
            if self.button("Fit view", p.right - 63, y, 56, 28):
                self.reset_camera()
            if not self.show_map_tools:
                return
            self.draw_floor_count(p.right - 148, y + 43)
            y += 1
        else:
            self.txt("Building view", x, y, 23, bold=True)
            self.txt(f"{self.building.width} x {self.building.height} cells", x + 162, y + 5, 14, MUTED)
            self.draw_floor_count(p.right - 379, y)
            if self.button("Calculations", p.right - 240, y, 113, 28, self.live_search.visible):
                self.toggle_live_search()
            if self.button("Map tools", p.right - 119, y, 104, 28, self.show_map_tools):
                self.show_map_tools = not self.show_map_tools
            y += 42
            for floor in range(self.floor_count):
                name = "Roof" if floor == self.world.roof_floor else f"F{floor + 1}"
                if self.button(name, x + floor * 42, y, 38, 30, self.selected_floor == floor):
                    self.focus_floor(floor)
            for index, (mode, label) in enumerate(zip(ViewMode, ("Floor", "Stack", "Cutaway", "Overview"))):
                if self.button(label, p.right - 324 + index * 77, y, 74, 30, self.camera.mode == mode):
                    self.set_map_view(mode)

        if self.show_map_tools:
            y += 42
            options = (("Labels", "show_map_labels"), ("LiDAR", "show_lidar"), ("Routes", "show_paths"),
                       ("Fog", "show_fog"), ("Hazards", "show_heatmap"), ("Inspect", "inspect_truth"))
            for index, (label, attr) in enumerate(options):
                if self.button(label, x + index * 77, y, 73, 29, getattr(self, attr)):
                    setattr(self, attr, not getattr(self, attr))
                    if attr == "show_paths" and self.show_paths:
                        self.refresh_building_route()
            if not self.layout.mission_workspace and self.button("Fit camera", p.right - 123, y, 108, 29):
                self.reset_camera()
            if not self.layout.mission_workspace and self.button("Saved reports", x + 462, y, 101, 29):
                self.open_saved_reports()
            y += 35
            if self.button("Edit tiles", x, y, 86, 29, self.edit_mode and not self.door_mode, AMBER):
                self.edit_mode, self.door_mode = not self.edit_mode or self.door_mode, False
            if self.button("Doors", x + 92, y, 67, 29, self.door_mode, AMBER):
                self.door_mode = not self.door_mode
                self.edit_mode = self.door_mode
            for i, shaft in enumerate(self.building.staircase_ids[:2]):
                closed = shaft in self.building.closed_staircases
                damaged = shaft in self.building.damaged_stairs
                name = ("West stair", "East stair")[i]
                state, reason = self.stair_status(shaft, closed, damaged)
                alert = state in {"damaged", "closed", "blocked"}
                if self.button(f"{name} {state}", x + 170 + i * 145, y, 140, 29,
                               alert, RED if alert else BLUE, enabled=not damaged, hint=reason):
                    self.building.set_stair_blocked(shaft, not closed)
                    self.world.invalidate_routes()
                    self.refresh_building_route()
            for i, change in enumerate((-0.25, 0.25)):
                if self.button(("Gap -", "Gap +")[i], p.right - 135 + i * 62, y, 58, 29,
                               enabled=.5 <= self.camera.spacing + change <= 2.5):
                    self.camera.spacing += change
                    self.fit_building()

    def set_map_view(self, mode):
        self.camera.mode = mode
        self.fit_building()

    def draw_floor_count(self, x, y):
        count = self.building.floor_count
        caption = f"{count} {'floor' if count == 1 else 'floors'}"
        self.txt(caption, x + (128 - self.measure(caption, 14)) / 2, y + 5, 14, WHITE)
        for label, offset, change in (("-", 0, -1), ("+", 100, 1)):
            hint = "Remove a floor" if change < 0 else "Add a floor"
            if self.world.custom is not None:
                hint = "Set the floor count in Automatic mode before editing a custom layout."
            if self.button(label, x + offset, y, 28, 28, hint=hint,
                           enabled=self.world.custom is None and 1 <= count + change <= 5):
                if self.world.deployed:
                    self.open_setup()
                    self.setup["floors"] = count + change
                else:
                    self.resize_building(floors=count + change)

    def stair_status(self, shaft, closed, damaged):
        if damaged:
            return "damaged", "The earthquake damaged this staircase."
        if closed:
            return "closed", "Open this staircase."
        w = self.world
        links = [(a, b) for (a, b), name in w.blueprint.vertical.items()
                 if a[0] == self.selected_floor and name == shaft]
        if links and not any(w.physics.link(a, b) for a, b in links):
            reason = w.blockage_reason(links[0][1], links[0][0])
            return "blocked", reason or "This landing has no passable link."
        return "open", "Close this staircase."

    def draw_map(self, part=None):
        p, canvas = self.layout.map, self.layout.canvas
        if part is None:
            self._draw_map_controls(p)
        else:
            rl.DrawRectangleRec((p.x + 2, canvas.bottom, p.w - 4, p.bottom - canvas.bottom - 2), PANEL)
        x = p.x + 14

        canvas = self.layout.canvas
        rl.DrawRectangleRec((canvas.x, canvas.y, canvas.w, canvas.h), BG)
        self.scissor(canvas)
        self.draw_building()
        if self.algorithm_inspector and not self.r65:
            self.algorithm_inspector.overlay(self)
        if self.layout.mission_workspace and self.draft is None:
            self.draw_map_viewport_controls()
        rl.EndScissorMode()
        if self.r65 and self.draft is None:
            self.draw_selected_floor_summary(p, canvas)
            if self.world.hydraulics is not None and not self.hovered_help:
                point = self.pointer()
                if canvas.contains(point):
                    cell = self.overview_cell(point)
                    if cell in self.world.hydraulics.depths:
                        depth = self.world.hydraulics.depths[cell]
                        self.hovered_help = (f"{self.coordinate(cell)} / {depth} mm of water", *point, canvas)
            return
        cost = self.building_route[1]
        cost_label = f"{cost:.1f}" if math.isfinite(cost) else "unreachable"
        details = "Custom layout" if self.draft else "All victims at assembly" if self.world.complete else f"Top-floor exit preview {cost_label}"
        name = f"Floor {self.selected_floor+1}"
        if self.field_mode and self.draft is None:
            cleared = self.world.clearance[RoomState.CLEARED.value]
            details = f"{cleared}/{len(self.world.rooms)} rooms cleared / {len(self.world.evacuated)} ground / {len(self.world.protected)} on roof"
            if self.air_mode:
                details += f" / {len(self.world.air_evacuated)} air delivered"
            if self.selected_floor == self.world.roof_floor:
                name = "Rooftop"
        if self.team_mode and (self.draft is not None or self.world.steps == 0):
            details = self.team_fleet_label(self.draft.config if self.draft else self.world.config)
        world = self.world
        flood_display = (self.draft is None and getattr(world, "r48", False)
                         and world.scenario == Scenario.FLOOD)
        if flood_display:
            snapshot = self.hydraulic_snapshot(world) if self.r62 else None
            if snapshot is not None:
                hydraulic = world.hydraulics
                depth = snapshot["floors_max_depth_mm"].get(self.selected_floor, 0)
                highest_floor = snapshot["highest_wet_floor"]
                highest = ("Roof" if highest_floor == world.roof_floor else
                           f"F{highest_floor + 1}" if highest_floor is not None else "none")
                local_depth = f"{depth:,} mm peak on this floor" if depth else "This floor is dry"
                details = f"Highest wet floor {highest} / {local_depth} / {snapshot['trend']}"
                point = self.pointer()
                if canvas.contains(point) and not self.hovered_help:
                    col, row = (math.floor(v) for v in self.camera.unproject(
                        point, self.selected_floor, self.building.width, self.building.height))
                    cell = self.selected_floor, row, col
                    if cell in hydraulic.depths:
                        amount = hydraulic.depths[cell]
                        self.hovered_help = (f"{self.coordinate(cell)} / actual depth {amount} mm",
                                             point[0], point[1], canvas)
            else:
                water = self.world.flood_display(self.world.actual_flood_water())
                wet = water["wet_floors"]
                highest = ("roof" if wet and wet[-1] == self.world.roof_floor else
                           f"F{wet[-1]+1}" if wet else "none")
                details = f"Water through {highest} / {water['wet_cells']} wet cells"
        elif getattr(self.world, "r43", False) and self.draft is None and self.world.scenario == Scenario.FLOOD:
            if self.world.deployed:
                wet_floors = [cell[0] for cell, report in self.world.knowledge.cells.items() if report.severity]
                if self.inspect_truth:
                    wet_floors = [cell[0] for cell in self.world.building.disaster_severity | self.world.physics.roof_water]
                if wet_floors:
                    highest = max(wet_floors)
                    details = "Water at roof" if highest == self.world.roof_floor else f"Water at floor {highest+1}"
                else:
                    details = "Water unobserved"
            else:
                details = "Ready"
            details += f" / spread every {self.world.disaster.wave_interval} ticks"
        caption = f"{name}   |   {details}"
        self.txt(caption, x, canvas.bottom + 8, 15, MUTED, width=p.right - x - 14)
        legend = {Scenario.CLEAR: "Rubble blocks movement", Scenario.FIRE: "Orange risk / red blocked / tint forecast",
                  Scenario.FLOOD: "Blue risk / dark blue blocked / tint forecast",
                  Scenario.EARTHQUAKE: "Red rubble and X stairs are blocked"}
        if flood_display and not self.r65:
            self.draw_flood_legend(p.right - 14, canvas.bottom + 8, x + self.measure(caption, 15) + 12)
        elif self.show_heatmap and self.draft is None:
            label = legend[self.world.scenario]
            legend_x = p.right - 14 - self.measure(label, 14)
            if x + self.measure(caption, 15) + 16 < legend_x:
                self.txt(label, legend_x, canvas.bottom + 9, 14, MUTED)

    def draw_selected_floor_summary(self, panel, canvas):
        world = self.world
        floor = self.selected_floor
        roof = floor == world.roof_floor
        name = "Roof" if roof else f"F{floor + 1}"
        x, y = panel.x + 13, canvas.bottom
        rl.DrawRectangleRec((canvas.x, y, canvas.w, panel.bottom - y - 2), PANEL)
        rl.DrawRectangleRec((canvas.x, y, canvas.w, 1), LINE)
        self.txt(name, x, y + 5, 13, CYAN, bold=True)
        details = []
        if not roof:
            rooms = [room for room in world.rooms.values() if room.floor == floor]
            if rooms:
                cleared = sum(room.state == RoomState.CLEARED for room in rooms)
                details.append(f"{cleared}/{len(rooms)} rooms cleared")
        flow = self.hydraulic_snapshot(world)
        if flow is not None:
            depth = flow["floors_max_depth_mm"].get(floor, 0)
            details.append(f"Water max {depth:,} mm" if depth else "Dry")
        if details:
            self.txt("  /  ".join(details), x + 60, y + 5, 13, MUTED)

        air = world.air
        if air.pad is not None and (roof or self.camera.mode != ViewMode.SINGLE):
            status = "unavailable" if not air.pad_available else "occupied" if air.uses_pad else "available"
            label = f"Landing pad {status}  /  {self.coordinate(air.pad)}"
            left = panel.right - 13 - self.measure(label, 13)
            self.txt(label, left, y + 5, 13, TEAL if air.pad_available else AMBER)

    def draw_flood_legend(self, right, y, first_x):
        entries = [(name, color, self.measure(name, 13) + 26) for name, color in LEGEND
                   if name != "Forecast rim" or self.show_heatmap]
        x = right - sum(width for _, _, width in entries)
        if x < first_x:
            return
        for name, color, width in entries:
            rl.DrawRectangleRec((x, y + 3, 12, 12), color)
            self.txt(name, x + 16, y, 13, MUTED)
            x += width

    def draw_flood_depth_key(self, canvas, floors, *, inset=12, wet=None):
        if wet is None:
            snapshot = self.hydraulic_snapshot(self.world)
            wet = snapshot["floors_max_depth_mm"] if snapshot is not None else {}
        width = 164
        heights = list(floors)[::-1]
        x, y = canvas.x + inset, canvas.y + inset
        height = 134 + 19 * len(heights) + 17 * self.show_heatmap
        card = Rect(x, y, width, height)
        self.panel(x, y, width, height, BG, LINE, .05)
        self.txt("Water depth", x + 10, y + 7, 17, WHITE, bold=True)
        for index, (label, color) in enumerate(DEPTH_KEY):
            row = y + 34 + index * 17
            rl.DrawRectangleRounded((x + 10, row + 1, 16, 11), .28, 3, color)
            self.txt(label, x + 33, row - 1, 12, MUTED)
        row = y + 105
        self.txt(f"Unsafe for people at {UNSAFE_MM / 1000:.2f} m", x + 10, row, 12, AMBER, width=width - 20)
        if self.show_heatmap:
            row += 17
            rl.DrawRectangleLinesEx((x + 11, row + 2, 13, 9), 1.2, FORECAST)
            self.txt("Forecast boundary", x + 33, row, 12, MUTED)
        row += 19
        rl.DrawLineEx((x + 10, row), (x + width - 10, row), 1, LINE)
        for floor in heights:
            row += 19
            name = "Roof" if floor == self.world.roof_floor else f"F{floor + 1}"
            depth = wet.get(floor, 0)
            amount = (f"{depth / 1000:.2f} m max" if depth >= 100 else
                      f"{depth} mm max" if depth else "Dry")
            color = AMBER if depth >= UNSAFE_MM else WATER_RIM if depth else MUTED
            self.txt(name, x + 10, row - 13, 12, WHITE)
            self.txt(amount, x + 53, row - 13, 12, color)
        return card

    def draw_workspace_rail(self, part):
        rail = self.layout.workspace_rail
        if rail is None:
            return
        report_open = bool(self.algorithm_inspector and self.algorithm_inspector.open)
        if part is None:
            self.panel(rail.x, rail.y, rail.w, rail.h, radius=.08)
            # Route reports own the map input. Navigation remains available alongside them.
            self.drawing_setup = report_open
            try:
                if self.button("Building view", rail.x + 8, rail.y + 8, rail.w - 16, 37, not report_open) and report_open:
                    self.algorithm_inspector.close()
                saved = isinstance(self.algorithm_inspector, SavedReportInspector) and report_open
                if self.button("Route report", rail.x + 8, rail.y + 51, rail.w - 16, 37, report_open and not saved):
                    self.open_algorithm_inspector()
                if self.button("Saved reports", rail.x + 8, rail.y + 94, rail.w - 16, 37, saved):
                    self.open_saved_reports()
            finally:
                self.drawing_setup = False
        y = rail.bottom + 12
        if self.world.hydraulics is not None and self.draft is None:
            key = self.draw_flood_depth_key(Rect(rail.x + 1, y, rail.w, 0), range(self.floor_count), inset=0)
            y = key.bottom + 12
        if part is None and self.draft is None:
            self.panel(rail.x, y, rail.w, 117, PANEL, LINE, .08)
            for index, (color, label) in enumerate(((BLUE, "Rescue robot"), (AMBER, "Person awaiting aid"),
                                                    (TEAL, "Escort route"), (RED, "Blocked passage"))):
                row = y + 15 + index * 24
                x, cy = rail.x + 15, row + 6
                if index == 0:
                    rl.DrawRectangleRounded((x - 5, cy - 4, 10, 8), .36, 4, color)
                    rl.DrawRectangleRec((x - 2, cy - 2, 4, 3), BG)
                elif index == 1:
                    rl.DrawCircleV((x, cy - 3), 2.4, color)
                    rl.DrawRectangleRounded((x - 3, cy, 6, 5), .36, 4, color)
                elif index == 2:
                    rl.DrawLineEx((x - 5, cy), (x + 5, cy), 1.5, color)
                    rl.DrawLineEx((x + 2, cy - 3), (x + 5, cy), 1.5, color)
                    rl.DrawLineEx((x + 2, cy + 3), (x + 5, cy), 1.5, color)
                else:
                    rl.DrawCircleLines(round(x), round(cy), 4.3, color)
                    rl.DrawLineEx((x - 2, cy), (x + 2, cy), 1.4, color)
                self.txt(label, rail.x + 28, row - 1, 13, MUTED)

    def draw_editor_controls(self, x, y):
        if self.button("<", x + 210, y, 31, 32, hint="Previous placement tool"):
            self.editor_tool = (self.editor_tool - 1) % len(self.editor_tools)
            self.editor_selection = None
        self.txt(self.editor_tools[self.editor_tool], x + 250, y + 6, 16, WHITE, bold=True)
        if self.button(">", x + 323, y, 31, 32, hint="Next placement tool"):
            self.editor_tool = (self.editor_tool + 1) % len(self.editor_tools)
            self.editor_selection = None
        for index, action in enumerate(("Place", "Move", "Remove")):
            if self.button(action, x + 363 + index*75, y, 69, 32, self.editor_action == action,
                           hint=f"{action} an item with the selected placement tool"):
                self.editor_action = action
                self.editor_selection = None
        y += 40
        for index, (name, operation) in enumerate((("Undo", self.draft.undo), ("Redo", self.draft.redo))):
            if self.button(name, x + index*66, y, 61, 32) and operation():
                self.editor_selection = None
                self.update_editor_preview()
        if self.button(f"Slot {self.scenario_slot}", x + 132, y, 64, 32, hint="Choose one of three local JSON save slots"):
            self.scenario_slot = self.scenario_slot % 3 + 1
        if self.button("Save", x + 201, y, 54, 32):
            self.editor_file()
        if self.button("Load", x + 260, y, 54, 32):
            self.editor_file(loading=True)
        if self.button("Deploy", x + 322, y, 74, 32, active=True):
            self.deploy_custom()
        if self.draft:
            d = self.draft
            counts = f"Victims {len(d.layers['Victim'])}/{d.config.people_count}"
            if self.field_mode:
                counts += f"   Portals {len(d.layers['Exit'])}"
            else:
                counts += f"   R {len(d.layers['Primary'])}/{d.config.primary}   B {len(d.layers['Backup'])}/{d.config.backup_count}"
            self.txt(counts, x + 406, y + 8, 14, MUTED)

    def _build_field_deck(self, floor, water):
        builder = self._field_deck_tiles(floor, water)
        try:
            while True:
                next(builder)
        except StopIteration as done:
            return done.value

    def _field_deck_tiles(self, floor, water, *, sliced=False):
        w, b = self.world, self.building
        width = b.width
        roof = floor == w.roof_floor
        # The fourth strip holds hydraulic depth separately from the water color.
        pixels = bytearray(width * b.height * 16)
        scenery, markers, crosses = [], [], []
        wet_left, wet_top, wet_right, wet_bottom, max_depth = width, b.height, 0, 0, 0

        def marker(key, cell, *args, short=""):
            markers.append((key, cell, args, short))

        truth = self.inspect_truth
        room_colors = {RoomState.CLEARED: (32, 91, 78, 255), RoomState.ASSIGNED: (54, 67, 109, 255),
                       RoomState.SEARCHING: (47, 82, 124, 255), RoomState.VICTIM_DETECTED: (104, 65, 49, 255),
                       RoomState.RESCUE_IN_PROGRESS: (81, 64, 111, 255), RoomState.CURRENTLY_INACCESSIBLE: (87, 45, 56, 255),
                       RoomState.CONFIRMED_INACCESSIBLE: (107, 48, 63, 255),
                       RoomState.REINSPECTION_REQUIRED: (97, 75, 43, 255)}
        labels = w.coordinator.floors.graph.labels
        stone = ((119, 129, 131, 255), (133, 131, 122, 255), (106, 123, 136, 255))
        materials = {room.name: stone[room.number % len(stone)] for room in w.blueprint.rooms}
        stair_links = {}
        if self.r65:
            for source, target in w.blueprint.vertical:
                if source[0] == floor:
                    stair_links.setdefault(source, []).append(target)
        fixtures = self._interiors.get(floor, {})
        obstructions = (b.dynamic_obstacles | b.structural_damage | b.closed_exits | w.physics.roof_blocked
                        if self.r65 else ())
        heat = HEAT_COLORS.get(w.scenario, HEAT_COLORS[Scenario.FIRE])
        flood = w.r48 and w.scenario == Scenario.FLOOD
        show_forecast = self.show_heatmap and bool(w.knowledge.deadlines)
        deadline = time.perf_counter() + .005 if sliced else 0.0
        for index, (row, col) in enumerate(self.tile_order):
            if sliced and index % 32 == 0 and time.perf_counter() >= deadline:
                yield
                deadline = time.perf_counter() + .005
            cell = floor, row, col
            if roof and cell not in w.blueprint.roof_cells:
                continue
            observed = w.knowledge.cells.get(cell)
            opened = (cell not in obstructions if self.r65 else
                      not (w.physics.blocked(cell) if truth else observed.blocked if observed else False))
            severity = (w.physics.severity(cell) if truth or self.r65 and w.scenario == Scenario.FIRE
                        else observed.severity if observed else 0)
            label = labels.get(cell)
            room = w.rooms.get(label[1]) if label and label[0] == "room" else None
            fogged = self.show_fog and not observed and not truth
            if self.r65:
                if room:
                    fill = materials[room.name]
                else:
                    fill = (81, 99, 119, 255) if roof else (88, 109, 124, 255)
                if fogged:
                    fill = (round(fill[0] * .83), round(fill[1] * .84), round(fill[2] * .87), 255)
                if light := self._light_spill.get(cell):
                    r, g, blue, alpha = fill
                    fill = r + round(39*light), g + round(23*light), blue + round(5*light), alpha
            else:
                fill = (41, 53, 76, 255) if fogged else (51, 69, 95, 255)
            if not self.r65 and room and room.state in room_colors:
                fill = room_colors[room.state]
            if cell in w.blueprint.roof_zone:
                fill = (42, 113, 103, 255) if (col+row) % 2 else (46, 120, 110, 255)
            elif self.r65 and cell in fixtures and not fogged:
                # A little warm indirect light keeps furniture legible against the concrete.
                fill = tuple(min(255, shade + light) for shade, light in zip(fill, (18, 12, 4, 0)))
            outline, crossed = (72, 91, 118, 158), False
            wet_surface = False
            depth = None
            forecast = show_forecast and 0 < w.safe_until(cell) - w.steps <= 24
            if flood:
                severity = water.get(cell, 0)
                depth = w.hydraulics.depths.get(cell, 0) if severity and self.r62 else None
                fill, outline, crossed = flood_tile_style(
                    severity, forecast=forecast, fogged=fogged, dry=fill,
                    depth_mm=depth, visual_depth=depth if self.r65 and depth else None)
                if self.r65 and depth:
                    wet_surface = True
                    outline = FORECAST if outline == FORECAST else (0, 0, 0, 0)
            elif self.show_heatmap and severity:
                tint = heat[min(severity, 3) - 1]
                if self.r65 and w.scenario == Scenario.FIRE:
                    fill = tuple(round(base * .38 + hot * .62) for base, hot in zip(fill, tint)) + (255,)
                    outline = (0, 0, 0, 0)
                else:
                    fill = c(tint)
            elif forecast:
                if self.r65:
                    outline = FORECAST
                else:
                    fill = c(heat[0], 150)
            offset = (row * width * 4 + col) * 4
            color_bytes = bytes(fill)
            pixels[offset:offset+4] = color_bytes
            pixels[offset+4*width:offset+4*width+4] = bytes(outline)
            if wet_surface:
                pixels[offset+8*width:offset+8*width+4] = color_bytes
                pixels[offset+12*width] = max(1, min(255, round(depth * 255 / FLOOR_HEIGHT_MM)))
                wet_left, wet_top = min(wet_left, col), min(wet_top, row)
                wet_right, wet_bottom = max(wet_right, col + 1), max(wet_bottom, row + 1)
                max_depth = max(max_depth, depth)
            if crossed and not self.r65:
                crosses.append((col, row))
            if w.r3 and cell == w.air.pad:
                available = w.air.pad_available
                marker(("pad", cell), cell, "Boarding pad" if available else "Pad unavailable",
                       TEAL if available else RED, floor, 4 if self.r65 and available else 1, self.coordinate(cell),
                       short="Pad" if available else "Pad closed")
                if not self.r65:
                    scenery.append((row+col, col, self.draw_map_marker, (cell, "", TEAL if available else RED)))
                elif not available:
                    scenery.append((row+col, col, self.draw_blockage, (cell,)))
            landing = cell in stair_links if self.r65 else cell in w.blueprint.hatches or label and label[0] == "stair"
            if not roof and cell in b.static_blocked:
                cutaway = self.camera.mode == ViewMode.CUTAWAY or self.r65 and self.camera.mode == ViewMode.FIT
                full_height, low_height = (WALL_HEIGHT, CUTAWAY_WALL_HEIGHT) if self.r65 else (17, 6)
                wall_h = low_height if cutaway and (row == b.height-1 or col == b.width-1) else full_height
                wall = CONCRETE if self.r65 else (108, 125, 146, 255)
                if self.r65:
                    north, south = (floor, row-1, col), (floor, row+1, col)
                    axis = self._wall_axes.get(cell)
                    if wall_h == low_height:
                        axis = "x" if row == b.height-1 else "y"
                        wall = f"edge_{axis}"
                    elif cutaway and cell in self._stair_reveals:
                        wall_h = CUT_HEIGHT
                        wall = f"cut_{axis}" if axis else CONCRETE
                    elif cell in self._sconces:
                        wall = self._sconces[cell]
                    elif (cutaway and north in labels and labels[north][0] == "room"
                          and south in b.corridors):
                        wall_h = CUT_HEIGHT
                        wall = f"cut_{axis}" if axis else CONCRETE
                    elif row == 0 and col % 4 in (1, 2):
                        wall = "window_x"
                    elif col == 0 and row % 4 in (1, 2):
                        wall = "window_y"
                    else:
                        wall = f"wall_{axis}" if axis else "wall_pier"
                scenery.append((row+col, col, self.draw_block, ((col,row), wall_h, wall, floor)))
            elif not opened and not (self.r65 and landing):
                if self.r65 and (cell in b.structural_damage or cell in w.physics.roof_blocked or
                                 cell in b.dynamic_obstacles and cell not in w.blueprint.doors):
                    block = INTERIOR_SPRITES["debris"], "debris"
                else:
                    block = 21, RUBBLE
                scenery.append((row+col, col, self.draw_block, ((col,row), *block, floor)))
                if (self.r65 and cell not in w.blueprint.entrances
                        and cell not in w.blueprint.hatches and (not label or label[0] != "stair")
                        and (reason := w.blockage_reason(cell))):
                    marker(("obstruction", cell), cell, "Obstruction", RED, floor, 3,
                           f"{self.coordinate(cell)}. {reason}.", short="Blocked")
            elif self.r65 and not roof and not landing and (cell in w.blueprint.doors or cell in w.blueprint.entrances):
                along_x = (floor, row, col-1) in b.static_blocked or (floor, row, col+1) in b.static_blocked
                if cell in w.blueprint.entrances:
                    color = "entry_x" if row in (0, b.height-1) else "entry_y"
                    height = INTERIOR_SPRITES[color]
                else:
                    color, height = DOOR_FRAMES[0 if along_x else 1], DOOR_HEIGHT
                scenery.append((row+col, col, self.draw_block, ((col,row), height, color, floor)))
            elif self.r65 and not landing and cell in fixtures:
                kind = fixtures[cell]
                height = INTERIOR_SPRITES[kind]
                if not depth or depth <= height * FLOOR_HEIGHT_MM / WALL_HEIGHT:
                    if depth:
                        scenery.append((row+col, col, self.draw_block,
                                        ((col,row), height, kind, floor, depth / FLOOR_HEIGHT_MM)))
                    else:
                        scenery.append((row+col, col, self.draw_block, ((col,row), height, kind, floor)))
            visible_flame = not roof or not w.r3 or cell in w.blueprint.hatches
            if self.show_heatmap and severity and w.scenario == Scenario.FIRE and visible_flame:
                scenery.append((row+col, col, self.draw_fire, ((col,row), floor, severity)))
            if cell in w.blueprint.entrances:
                available = opened and severity < 3
                color = TEAL if available else RED
                detail = self.coordinate(cell)
                if not available:
                    detail += f". {w.blockage_reason(cell) or 'Entrance impassable'}"
                marker(("entrance", cell), cell, "Entrance" if available else "Entrance blocked",
                       color, floor, 4 if self.r65 and available else 1, detail, short="Exit" if available else "Blocked")
                if not self.r65:
                    scenery.append((row+col, col, self.draw_map_marker, (cell, "", color)))
                elif not available:
                    scenery.append((row+col, col, self.draw_blockage, (cell,)))
            elif landing:
                linked = stair_links[cell] if self.r65 else [
                    target for target in w.blueprint.adjacency[cell] if target[0] != floor]
                available = any((w.physics.link(cell, target) if self.r65 or truth
                                 else target in w.knowledge.adjacency.get(cell, {})) for target in linked)
                closure = next((w.blockage_reason(target, cell) for target in linked
                                if w.blueprint.vertical.get((cell, target)) in b.closed_staircases), None)
                if self.r65:
                    structure = stair_asset(w.blueprint, cell)
                    if not available or closure:
                        structure += "_closed"
                    scenery.append((row+col, col, self.draw_block,
                                    ((col, row), INTERIOR_SPRITES[structure], structure, floor)))
                    if self.camera.mode == ViewMode.FIT:
                        scenery.append((row+col, col, self.draw_stair_indicator, (cell, bool(closure) or not available)))
                color = RED if not available else AMBER if closure else BLUE
                access = closure or ("Open" if available else w.blockage_reason(cell) or next(
                    (reason for target in linked if (reason := w.blockage_reason(target, cell))),
                    "No passable link"))
                detail = f"{self.coordinate(cell)}. {access}."
                if roof and w.r43:
                    side = "West" if col < b.width / 2 else "East"
                    if available and not closure and side == "East":
                        color = (192, 153, 250, 255)
                    name = f"{side} roof hatch" if available and not closure else f"{side} hatch blocked"
                    marker(("stairs", cell), cell, name, color, floor,
                           4 if self.r65 and available and not closure else 1, detail,
                           short=f"{side} hatch" if available and not closure else name)
                else:
                    open_name = "Stairway" if self.r65 else "S"
                    marker(("stairs", cell), cell, open_name if available and not closure else "Stair closure",
                           color, floor, 4 if available and not closure else 2 if self.r65 else 1, detail,
                           short="Blocked stairs" if closure or not available else "")
                if not self.r65:
                    scenery.append((row+col, col, self.draw_map_marker, (cell, "", color)))
        if self.r65 and floor == 0:
            reserved = {robot.home for robot in w.fleet} | w.blueprint.ground | w.service.slots.keys()
            front = max(w.blueprint.entrances, key=lambda gate: (gate[1] + gate[2], gate), default=None)
            for gate in w.blueprint.entrances:
                _, row, col = gate
                if gate == front:
                    scenery.append((row+col, col, self.draw_entrance_sign, (gate,)))
                for side in (-3, 3):
                    _, row, col = w.blueprint.apron(gate, 4, side)
                    scenery.append((row+col, col, self.draw_block,
                                    ((col,row), INTERIOR_SPRITES["apron_light"], "apron_light", floor)))
                for side in (-5, 5):
                    cell = w.blueprint.apron(gate, 1, side)
                    if cell in w.blueprint.exterior and cell not in reserved:
                        _, row, col = cell
                        scenery.append((row+col, col, self.draw_block,
                                        ((col,row), INTERIOR_SPRITES["planter"], "planter", floor)))
        elif self.r65 and roof:
            for row, col in ((1,1), (1,b.width-2), (b.height-2,1), (b.height-2,b.width-2),
                             (1, b.width//2), (b.height-2, b.width//2)):
                cell = floor, row, col
                if (cell not in w.blueprint.hatches and cell not in w.physics.roof_blocked
                        and cell not in w.blueprint.roof_zone and cell != w.air.pad):
                    scenery.append((row+col, col, self.draw_block,
                                    ((col,row), INTERIOR_SPRITES["roof_light"], "roof_light", floor)))
            # Service equipment occupies the rear trim strip, outside the
            # roof's navigable grid and independent of the stair accesses.
            for col in dict.fromkeys((b.width//3, b.width//3 + 1, 2*b.width//3)):
                scenery.append((col, col, self.draw_block,
                                ((col, 0), INTERIOR_SPRITES["roof_vent"], "roof_vent", floor)))
        return pixels, scenery, markers, crosses, (wet_left, wet_top, wet_right, wet_bottom), max_depth

    def _deck_texture(self, floor, width, height, pixels):
        if self._deck_shader is None:
            return None
        texture = self._deck_textures.get(floor)
        if texture is not None and (texture.width != width * 4 or texture.height != height):
            rl.UnloadTexture(texture)
            del self._deck_textures[floor]
            texture = None
        if texture is None:
            image = rl.GenImageColor(width * 4, height, (0, 0, 0, 0))
            try:
                texture = rl.LoadTextureFromImage(image)
            finally:
                rl.UnloadImage(image)
            if not rl.IsTextureValid(texture):
                return None
            self._deck_textures[floor] = texture
            rl.SetTextureFilter(texture, rl.TEXTURE_FILTER_BILINEAR)
        rl.UpdateTexture(texture, rl.ffi.from_buffer(pixels))
        return texture

    def _draw_deck(self, floor, pixels, texture, roof, wet_bounds, max_depth):
        width, height = self.building.width, self.building.height
        if texture is None:
            for row, col in self.tile_order:
                offset = (row * width * 4 + col) * 4
                fill = tuple(pixels[offset:offset+4])
                if not fill[3]:
                    continue
                outline = tuple(pixels[offset+4*width:offset+4*width+4])
                self.floor_diamond((col, row), floor, fill, outline if outline[3] else None)
            return
        # A light fascia and a darker underside separate the occupied decks.
        inset = int(roof)
        trim = .08 if roof and self.r65 else inset
        nw, right, front, left = (self.project(cell, floor) for cell in (
            (trim, trim), (width-trim, trim), (width-trim, height-trim), (trim, height-trim)))
        if roof and self.r65:
            rl.DrawTriangle(nw, front, right, (73, 90, 106, 255))
            rl.DrawTriangle(nw, left, front, (73, 90, 106, 255))
        thickness = min(14, 22*self.view.zoom)
        for a, b, fascia, underside in (
                (left, front, (96, 115, 130, 255), (40, 55, 71, 255)),
                (front, right, (127, 146, 156, 255), (52, 69, 85, 255))):
            middle_a, middle_b = (a[0], a[1]+thickness*.55), (b[0], b[1]+thickness*.55)
            bottom_a, bottom_b = (a[0], a[1]+thickness), (b[0], b[1]+thickness)
            rl.DrawTriangle(a, middle_b, b, fascia)
            rl.DrawTriangle(a, middle_a, middle_b, fascia)
            rl.DrawTriangle(middle_a, bottom_b, middle_b, underside)
            rl.DrawTriangle(middle_a, bottom_a, bottom_b, underside)
            self.draw_map_stroke(a, b, .85, (169, 187, 199, 220))

        depth_ratio = min(1, max_depth / FLOOR_HEIGHT_MM)
        lift = depth_ratio * WALL_HEIGHT / self.view.tile_height
        near, right, bottom = -max(lift, 1), width + 1, height + 1
        bounds = ((near, near), (near, bottom), (right, bottom), (right, near))
        rl.SetShaderValue(self._deck_shader, self._deck_uniforms[2],
                          rl.ffi.new("float[2]", (lift, depth_ratio)), rl.SHADER_UNIFORM_VEC2)
        if max_depth:
            rl.SetShaderValue(self._deck_shader, self._deck_uniforms[3],
                              rl.ffi.new("float[4]", wet_bounds), rl.SHADER_UNIFORM_VEC4)
        rl.SetShaderValue(self._deck_shader, self._deck_uniforms[4],
                          rl.ffi.new("float *", inset), rl.SHADER_UNIFORM_FLOAT)
        rl.BeginShaderMode(self._deck_shader)
        try:
            rl.rlSetTexture(texture.id)
            rl.rlBegin(rl.RL_QUADS)
            rl.rlColor4ub(255, 255, 255, 255)
            for col, row in bounds:
                x, y = self.project((col, row), floor)
                rl.rlTexCoord2f(col/width, row/height)
                rl.rlVertex2f(x, y)
            rl.rlEnd()
            rl.rlSetTexture(0)
        finally:
            rl.EndShaderMode()

    def _deck_water(self, floor):
        world = self.world
        if world.r48 and world.scenario == Scenario.FLOOD:
            return world.physics.roof_water if floor == world.roof_floor else self.building.disaster_severity
        return {}

    def _stage_flood_deck(self):
        request = self._flood_deck_request
        if request is None:
            return
        world, step, floor, stamp = request
        view = self.building.structure_revision, self.inspect_truth, self.show_fog, self.show_heatmap, self.camera.mode
        if self.world is not world or world.steps != step or stamp[:5] != view:
            self._flood_deck_request = self._flood_deck_builder = None
            return
        if self._flood_deck_builder is None or self._flood_deck_builder[0] != request:
            self._flood_deck_builder = request, self._field_deck_tiles(floor, self._deck_water(floor), sliced=True)
        try:
            next(self._flood_deck_builder[1])
        except StopIteration as done:
            self._flood_deck_ready = request, done.value
            self._flood_deck_request = self._flood_deck_builder = None

    def visible_field_floors(self):
        b, view, canvas = self.building, self.view, self.layout.canvas
        floors = self.camera.floors(self.floor_count, self.selected_floor)
        visible = []
        for floor in floors:
            bounds = self.camera.bounds(b.width, b.height, floor)
            # Extend the ground and roof bounds to include the exterior apron
            # and the aircraft's approach past the roof edge.
            edge = floor in (0, self.world.roof_floor)
            margin_x = (7 if edge else 1) * view.tile_width * view.horizontal_scale * view.zoom / 2 + 18
            margin_y = (7 if edge else 1) * view.tile_height * view.zoom / 2 + 20
            if (bounds.right + margin_x > canvas.x and bounds.x - margin_x < canvas.right
                    and bounds.bottom + margin_y > canvas.y and bounds.y - margin_y < canvas.bottom):
                visible.append(floor)
        return visible

    def draw_field_building(self):
        w, b = self.world, self.building
        floors = self.visible_field_floors() if self.r65 else self.camera.floors(self.floor_count, self.selected_floor)
        objects = self.floor_objects(floors)
        routes = self.visible_robot_routes() if self.r65 and self.show_paths else ()
        self.field_labels.clear()
        self._label_live.clear()
        if self._deck_state is not w:
            self._interiors = room_fixtures(w.blueprint) if self.r65 else {}
            self._site_surfaces = self.site_surfaces() if self.r65 else ()
            self._site_markings = tuple(tile for tile in self._site_surfaces if tile[-1] is not None)
            if self.wall_batches is not None:
                self.wall_batches.update_site(self._site_surfaces)
            self._refuge_edges = self.refuge_edges(w.blueprint.roof_zone) if self.r65 else ()
            self._deck_layers.clear()
            self._deck_stamps.clear()
            self._flood_deck_request = self._flood_deck_ready = self._flood_deck_builder = None
        self._deck_state = w
        geometry_key = w, b.structure_revision
        if self.r65 and geometry_key != self._render_geometry_key:
            self._sconces, self._light_spill = lighting_plan(w.blueprint, b.static_blocked)
            self._wall_axes = {cell: wall_axis(b.static_blocked, cell) for cell in b.static_blocked}
            self._stair_reveals = {
                (floor, row+dr, col+dc) for floor, row, col in {a for a, _ in w.blueprint.vertical}
                for dr, dc in ((1,0),(0,1),(1,1))
            } & b.static_blocked
            self._render_geometry_key = geometry_key
        common = (b.structure_revision, self.inspect_truth, self.show_fog, self.show_heatmap, self.camera.mode)
        wet = {}
        flow = self.hydraulic_snapshot(w) if self.r65 else None
        if flow is not None:
            wet = flow["floors_max_depth_mm"]
            room_states = {floor: [] for floor in floors}
            for room in w.rooms.values():
                if room.floor in room_states:
                    room_states[room.floor].append(room.state)
            deck_states = {
                floor: (*common, w.steps if floor in wet else None,
                        w.knowledge.floor_observation_revision.get(floor, 0), tuple(room_states[floor]),
                        w.air.pad_available if floor == w.roof_floor else None)
                for floor in floors
            }
        elif self.r65:
            forecast_tick = w.steps if self.show_heatmap and w.knowledge.deadlines else None
            deck_states = {
                floor: (*common, b.revision, w.knowledge.floor_observation_revision.get(floor, 0),
                        forecast_tick, w.knowledge.forecast_revision,
                        w.air.pad_available if floor == w.roof_floor else None)
                for floor in floors
            }
        else:
            stamp = (*common, w.steps, b.revision, w.knowledge.observation_revision, w.knowledge.forecast_revision,
                     tuple(room.state for room in w.rooms.values()), w.air.pad_available if w.r3 else None)
            deck_states = dict.fromkeys(floors, stamp)
        now = time.monotonic()
        stale = [floor for floor in floors if floor not in self._deck_stamps
                 or self._deck_stamps[floor][0] != deck_states[floor]]
        staged = None
        staged_stamp = None
        if self.r65 and all(floor in self._deck_layers for floor in floors):
            # Keep the last completed texture on each floor while newer floors
            # are prepared across consecutive presentations.
            # Keep label placement and a floor-texture rebuild on different frames at overview scale.
            if self._overview_labels_pending:
                stale = []
            elif stale:
                stale.sort(key=lambda floor: (self._deck_stamps[floor][1], floor != self.selected_floor))
                floor, *next_floors = stale
                stale = [floor]
                # Build Flood floor pixels on a cached presentation. The next
                # scene then only uploads and draws them, instead of doing both jobs.
                overview = len(floors) > 1 and (self.camera.mode == ViewMode.FIT or self.view.zoom < .28)
                large_single = self.camera.mode == ViewMode.SINGLE and b.width * b.height >= 768
                if w.running and w.hydraulics is not None and (overview or large_single):
                    request = w, w.steps, floor, deck_states[floor]
                    if self._flood_deck_ready is not None:
                        (origin, step, level, signature), layer = self._flood_deck_ready
                        if (origin is w and level == floor and w.steps - step <= 1
                                and signature[:5] == common):
                            staged, staged_stamp = layer, signature
                            self._flood_deck_ready = None
                    refresh_limit = .18 if large_single else .8
                    if staged is None and now - self._deck_stamps[floor][1] < refresh_limit:
                        self._flood_deck_request = request
                        stale = []
                    else:
                        # Back-to-back ticks can leave no cached frame to build
                        # a texture. Refresh one aging floor on this map pass.
                        self._flood_deck_request = self._flood_deck_builder = None
                        if next_floors:
                            next_floor = next_floors[0]
                            self._flood_deck_request = w, w.steps, next_floor, deck_states[next_floor]
        self._refreshing_decks = bool(stale)
        if stale:
            for floor in stale:
                layer = staged if staged is not None else self._build_field_deck(floor, self._deck_water(floor))
                pixels, scenery, markers, crosses, wet_bounds, max_depth = layer
                if self.wall_batches is not None:
                    scenery = self.wall_batches.update(floor, scenery, self.draw_block)
                texture = self._deck_texture(floor, b.width, b.height, pixels)
                self._deck_layers[floor] = pixels, scenery, markers, crosses, texture, wet_bounds, max_depth
                self._deck_stamps[floor] = staged_stamp or deck_states[floor], now
        self._set_deck_uniforms()
        service = []
        for floor in floors:
            roof = floor == w.roof_floor
            if floor == 0:
                self.draw_field_aprons()
            pixels, scenery, markers, crosses, texture, wet_bounds, max_depth = self._deck_layers[floor]
            self._draw_deck(floor, pixels, texture, roof, wet_bounds, max_depth)
            if roof and self.r65:
                self.draw_roof_details(floor, w.air)
            if self.r65 and floor == 0:
                self.draw_field_service(service)
            for cell in crosses:
                a, b1, c1, d = self.building_quad(cell, floor)
                rl.DrawLineEx(a, c1, 0.65 * self.view.zoom, WATER_RIM)
                rl.DrawLineEx(b1, d, 0.65 * self.view.zoom, WATER_RIM)
            for key, cell, args, short in markers:
                self.offer_label(key, self.project_cell(cell), *args, short=short)
            self.draw_floor_routes(floor, routes)
            self._draw_deck_objects(floor, scenery, objects[floor])
            if roof and w.blueprint.roof_zone:
                center = min(w.blueprint.roof_zone, key=lambda cell: (
                    abs(cell[1] - b.height / 2) + abs(cell[2] - b.width / 2), cell))
                occupancy = f"{len(w.protected)}/{w.config.rooftop_capacity}"
                name = "Central refuge" if w.r43 else "Roof refuge"
                self.offer_label("roof-refuge", self.project_cell(center), f"{name} {occupancy}",
                                 TEAL, floor, 4 if self.r65 and not w.protected else 1,
                                 "People protected at the rooftop refuge.", short=f"Refuge {occupancy}")
            if roof and w.r3:
                self.draw_roof_aircraft(w.air)
        obstacles = []
        self.draw_floor_labels(floors, obstacles)
        if self.show_paths:
            self.draw_stair_routes(floors)
        view = self.field_label_viewport()
        if w.r3 and w.air.permitted and (not self.r65 or w.air.state in {"DELIVERING", "RETURNING", "IN TRANSIT"}):
            obstacles.append(self.draw_air_destination(w.air, view))
        if self.r65 and w.hydraulics is not None and self.show_map_legend and view.w >= 420:
            obstacles.append(self.draw_flood_depth_key(view, floors))
        self.draw_field_labels(view, obstacles)
        if self.r65:
            air = copy(w.air)
            air.onboard = tuple(air.onboard)
            self._field_frame = FieldFrame(
                w, tuple(floors),
                (tuple(map(copy, w.tasks.values())), tuple(map(copy, w.robots)),
                 tuple(map(copy, w.reserves)), tuple(self.prev_positions)),
                tuple(service), routes, self._field_lidar(floors) if self.show_lidar else (),
                wet,
                w.roof_floor, air, len(w.air_evacuated), w.steps,
            )

    def _set_deck_uniforms(self):
        if self._deck_shader is not None:
            values = (self.elapsed, min(1, self.view.zoom * 1.5))
            for location, value in zip(self._deck_uniforms, values):
                rl.SetShaderValue(self._deck_shader, location, rl.ffi.new("float *", value), rl.SHADER_UNIFORM_FLOAT)

    def _draw_deck_objects(self, floor, scenery, actors):
        scene, overlays = [], []
        for item in scenery:
            if item[2] in (self.draw_blockage, self.draw_stair_indicator):
                overlays.append(item)
            else:
                scene.append(item)
        scene.extend(actors)
        scene.sort(key=lambda obj: obj[:2])
        if self.wall_batches is not None:
            self.wall_batches.draw(floor, self.project((0, 0), floor), self.view.zoom, scene,
                                  horizontal_scale=self.view.horizontal_scale)
        else:
            for _, _, draw, args in scene:
                draw(*args)
        for _, _, draw, args in overlays:
            draw(*args)

    def draw_stair_indicator(self, cell, closed):
        x, y = self.project_cell(cell, 39 if cell[0] == self.world.roof_floor else STAIR_HEIGHT)
        points = rl.ffi.new("Vector2[]", [
            (x-6, y+3), (x-2, y+3), (x-2, y),
            (x+2, y), (x+2, y-3), (x+6, y-3), (x+6, y-6),
        ])
        # A recognizable tread profile stays legible at overview scale.
        rl.DrawLineStrip(points, len(points), STAIR_WARNING if closed else STAIR_LIGHT)

    def _replay_field_frame(self, target, source):
        frame = self._field_frame
        if (frame is None or frame.world is not self.world or not self._frame_ready
                or self._deck_shader is None or self._snapshot_pan != (0.0, 0.0)
                or self._frozen_frame.texture.width != rl.GetRenderWidth()
                or self._frozen_frame.texture.height != rl.GetRenderHeight()
                or self.layout.compact or self.setup is not None or self.draft is not None
                or self.robot_inspection is not None or self.victim_inspection is not None
                or self.algorithm_inspector and self.algorithm_inspector.open):
            return False

        # Capture an animation endpoint with the same deck and occlusion order
        # as the map pass, before the worker starts the next tick.
        canvas = self.layout.canvas
        actors = self.floor_objects(frame.floors, frame.actors)
        rl.BeginTextureMode(target)
        rl.DrawTexturePro(source, (0, 0, source.width, -source.height),
                          (0, 0, source.width, source.height), (0, 0), 0, WHITE)
        rl.BeginMode2D(((0.0, 0.0), (0.0, 0.0), 0.0, self.layout.scale))
        self.scissor(canvas)
        try:
            rl.DrawRectangleRec((canvas.x, canvas.y, canvas.w, canvas.h), BG)
            self._set_deck_uniforms()
            for floor in frame.floors:
                roof = floor == frame.roof
                if floor == 0:
                    self.draw_site_paving()
                pixels, scenery, _markers, _crosses, texture, wet_bounds, max_depth = self._deck_layers[floor]
                self._draw_deck(floor, pixels, texture, roof, wet_bounds, max_depth)
                if roof:
                    self.draw_roof_details(floor, frame.air)
                if floor == 0:
                    for tile in frame.service_tiles:
                        self.floor_diamond(*tile)
                for path, color in frame.routes:
                    self._draw_field_route(path, color, floor)
                for level, start, end, color in frame.lidar:
                    if level == floor:
                        rl.DrawLineEx(start, end, .7, color)
                self._draw_deck_objects(floor, scenery, actors[floor])
                if roof:
                    self.draw_roof_aircraft(frame.air, steps=frame.steps)
            self.draw_floor_labels(frame.floors, flooded=frame.depths)
            view = self.field_label_viewport()
            if frame.air.permitted and frame.air.state in {"DELIVERING", "RETURNING", "IN TRANSIT"}:
                self.draw_air_destination(frame.air, view, delivered=frame.deliveries)
            if frame.world.hydraulics is not None and self.show_map_legend and view.w >= 420:
                self.draw_flood_depth_key(view, frame.floors, wet=frame.depths)
            if self.show_map_labels:
                self.paint_field_labels(self.field_label_layout)
            if self.layout.mission_workspace:
                self.draw_map_viewport_controls(interactive=False)
        finally:
            rl.EndScissorMode()
            rl.EndMode2D()
            rl.EndTextureMode()
        return True

    def _prepare_motion_target(self, size):
        target = self._motion_frame
        if target is not None and (target.texture.width, target.texture.height) != size:
            rl.UnloadRenderTexture(target)
            target = self._motion_frame = None
        if target is None:
            target = rl.LoadRenderTexture(*size)
            if not rl.IsRenderTextureValid(target):
                if target.id:
                    rl.UnloadRenderTexture(target)
                return None
            rl.SetTextureFilter(target.texture, rl.TEXTURE_FILTER_BILINEAR)
            self._motion_frame = target
        return target

    def _prepare_motion_frame(self):
        self._motion_start = None
        self._motion_direct = False
        if self._motion_shader is None or not self._frame_ready or self._frozen_frame is None:
            return
        frame = self._field_frame
        if frame is not None and self._windows_presenter is not None and self._map_effects is not None:
            # The compositor can animate the hazard from the cached map.
            # Replay the map only if a visible actor still needs an endpoint.
            if self._paint_anim_t >= 1.0:
                return
            tasks, robots, _, previous = frame.actors
            moving = any(unit.position != before and unit.position[0] == before[0] and unit.position[0] in frame.floors
                         for unit, before in zip(robots, previous))
            if not moving:
                moving = any(task.position and task.previous_position and task.position != task.previous_position
                             and task.position[0] == task.previous_position[0] and task.position[0] in frame.floors
                             and task.state not in (VictimState.HIDDEN, VictimState.EVACUATED, VictimState.EVACUATED_AIR)
                             for task in tasks)
            if not moving and not (frame.roof in frame.floors and
                                   frame.air.state in {"APPROACHING", "DEPARTING", "IN TRANSIT"}):
                return
        source = self._frozen_frame.texture
        size = source.width, source.height
        target = self._prepare_motion_target(size)
        if target is None:
            return
        at, elapsed = self.anim_t, self.elapsed
        anchors = self._label_live.copy()
        self.anim_t, self.elapsed = 1.0, elapsed + .15
        try:
            if self._replay_field_frame(target, source):
                self._motion_start = time.perf_counter()
                if self._windows_presenter is not None:
                    self._motion_direct = self._windows_presenter.prepare_motion(
                        size, self._presentation_scene(), self._frozen_frame.id, target.id)
        except OSError:
            if self._windows_presenter is not None:
                self._windows_presenter.stop_motion()
        finally:
            self.anim_t, self.elapsed = at, elapsed
            self._label_live = anchors

    def _motion_phase(self):
        start = self._motion_start
        now = time.perf_counter()
        seconds = now - start
        easing = smoothstep(seconds / max(.12, self.interval / max(1, self.speed)))
        return easing, now % math.tau

    def _draw_motion_frame(self, pixel_ratio):
        texture = self._frozen_frame.texture
        _, x, y, width, height = self._snapshot_geometry()
        px, py = pixel_ratio
        values = rl.ffi.new("float[2]", self._motion_phase())
        endpoint, phase = self._motion_uniforms
        rl.BeginShaderMode(self._motion_shader)
        try:
            rl.SetShaderValueTexture(self._motion_shader, endpoint, self._motion_frame.texture)
            rl.SetShaderValue(self._motion_shader, phase, values, rl.SHADER_UNIFORM_VEC2)
            rl.DrawTexturePro(texture, (0, 0, texture.width, -texture.height),
                              (x / px, y / py, width / px, height / py), (0, 0), 0, WHITE)
        finally:
            rl.EndShaderMode()

    def draw_map_stroke(self, start, end, width, color):
        if self._map_stroke is None:
            rl.DrawLineEx(start, end, width, color)
            return
        dx, dy = end[0] - start[0], end[1] - start[1]
        thickness = width + 1.15 / self.layout.scale
        rl.DrawTexturePro(self._map_stroke, (0, 0, 1, 16),
                          (*start, math.hypot(dx, dy), thickness), (0, thickness / 2),
                          math.degrees(math.atan2(dy, dx)), color)

    def draw_roof_details(self, floor, air):
        width, height = self.building.width, self.building.height
        inset = .34
        perimeter = ((inset, inset), (width-inset, inset),
                     (width-inset, height-inset), (inset, height-inset))
        rail_color = (170, 190, 204, 225)
        for start, end in zip(perimeter, (*perimeter[1:], perimeter[0])):
            top = self.project(start, floor, 15), self.project(end, floor, 15)
            base = self.project(start, floor, 4), self.project(end, floor, 4)
            self.draw_map_stroke(*base, 1.15, (102, 121, 137, 215))
            self.draw_map_stroke(*top, .9, rail_color)
            for ratio in (.0, .18, .35, .5, .65, .82):
                cell = tuple(a + (b-a)*ratio for a, b in zip(start, end))
                self.draw_map_stroke(self.project(cell, floor), self.project(cell, floor, 15), .85, rail_color)
        water = self.world.hydraulics
        for start, end, adjacent in self._refuge_edges:
            if water is None or all(water.depths.get(cell, 0) == 0 for cell in adjacent):
                self.draw_map_stroke(self.project(start, floor, 1), self.project(end, floor, 1),
                                     .9, (114, 205, 183, 215))
        self.draw_pad_mark(air.pad, air.pad_available)

    @staticmethod
    def refuge_edges(zone):
        """Merge the contiguous edges of the actual waiting area."""
        axes = {}
        for floor, row, col in zone:
            for along_row, fixed, start, peer in (
                    (True, row, col, (floor, row-1, col)), (True, row+1, col, (floor, row+1, col)),
                    (False, col, row, (floor, row, col-1)), (False, col+1, row, (floor, row, col+1))):
                if peer not in zone:
                    axes.setdefault((along_row, fixed), {})[start] = (floor, row, col)
        edges = []
        for (along_row, fixed), cells in sorted(axes.items()):
            for start in sorted(cells):
                if start - 1 in cells:
                    continue
                end = start + 1
                while end in cells:
                    end += 1
                a, b = ((start, fixed), (end, fixed)) if along_row else ((fixed, start), (fixed, end))
                edges.append((a, b, tuple(cells[index] for index in range(start, end))))
        return tuple(edges)

    def draw_entrance_sign(self, gate):
        if gate in self.building.closed_exits:
            return
        floor, row, col = gate
        x, y = self.project((col+.5, row+.5), floor, 53)
        size = max(8, min(15, round(28*self.view.zoom)))
        width = self.measure("AEGIS", size, True) + 11
        rl.DrawRectangleRec((x-width/2, y-size/2, width, size+2), (31, 47, 61, 255))
        self.txt("AEGIS", x-width/2+5, y-size/2-1, size, WHITE, bold=True)

    def draw_pad_mark(self, pad, available=True):
        if pad is None:
            return
        floor, row, col = pad
        width, height = self.building.width, self.building.height
        center = col + .5, row + .5
        radius = min(1.70, center[0]-1, center[1]-1, width-1-center[0], height-1-center[1])
        if radius <= .2:
            return
        pad_color = (252, 214, 116, 238) if available else RED
        corners = tuple(self.project((center[0] + radius*x, center[1] + radius*y), floor, .4)
                        for x, y in PAD_RING)
        for start, end in zip(corners, (*corners[1:], corners[0])):
            self.draw_map_stroke(start, end, max(1.5, self.view.zoom * 3), pad_color)
        marks = (((-.36, -.44), (-.36, .44)), ((.36, -.44), (.36, .44)), ((-.36, 0), (.36, 0)))
        for start, end in marks:
            p, q = (self.project((center[0] + x*radius, center[1] + y*radius), floor, .5)
                    for x, y in (start, end))
            self.draw_map_stroke(p, q, max(1.4, self.view.zoom * 3.5), WHITE)

    def draw_roof_aircraft(self, air, *, steps=None):
        if not air.pad or air.state not in {"DISPATCHED", "APPROACHING", "BOARDING", "DEPARTING", "IN TRANSIT"}:
            return
        tick = self.world.steps if steps is None else steps
        fraction = min(1, max(0, (tick + self.anim_t - air.state_tick) /
                                  max(1, (air.next_tick or air.state_tick) - air.state_tick)))
        distance = (1-fraction)*6 if air.state == "APPROACHING" else 6 if air.state == "DISPATCHED" else (
            1+5*fraction if air.state == "IN TRANSIT" else fraction if air.state == "DEPARTING" else 0)
        floor, row, col = air.pad
        x, y = self.project_cell((floor, row-distance/2, col+distance), 16+distance*4)
        scale = max(0.6, min(1.4, self.view.zoom))
        self.draw_aircraft(x, y, scale)
        if steps is not None:
            self._label_live["aircraft"] = x, y - 17 * scale
            return
        aboard = f"{len(air.onboard)}/{air.capacity}"
        label = (f"{air.state.title()} / {aboard} aboard" if self.r65
                 else f"{air.state.title()}  {aboard}")
        live = x, y - 17 * scale
        self._label_live["aircraft"] = live
        self.offer_label("aircraft", self.project_cell(air.pad, 16) if self.r65 else live, label, WHITE, floor, 0,
                         "Aircraft status and passengers aboard.",
                         short=f"{aboard} aboard" if self.r65 else f"Air {aboard}")

    def draw_aircraft(self, x, y, scale=1):
        def pt(dx, dy):
            return x+dx*scale, y+dy*scale

        rl.DrawEllipse(int(x), int(y+17*scale), 35*scale, 7*scale, (4, 13, 25, 150))
        for side in (-1, 1):
            rl.DrawLineEx(pt(-19, 10+side*5), pt(30, 10+side*5), 2.8*scale, WHITE)
        rl.DrawLineEx(pt(-12, -4), pt(-48, -13), 6*scale, TEAL)
        rl.DrawTriangle(pt(-50,-21), pt(-52,-9), pt(-42,-12), TEAL)
        rl.DrawEllipse(int(x), int(y), 28*scale, 11*scale, (70, 208, 179, 255))
        rl.DrawEllipse(int(x+15*scale), int(y-4*scale), 11*scale, 6*scale, (24, 56, 89, 255))
        rl.DrawRectangleLinesEx((*pt(-8,-7), 11*scale, 14*scale), 1.4*scale, (18, 85, 80, 255))
        rl.DrawLineEx(pt(0,-7), pt(0,-19), 2.8*scale, WHITE)
        angle = self.elapsed * 16
        axis = 40*math.cos(angle), 10*math.sin(angle)
        rl.DrawLineEx(pt(-axis[0], -19-axis[1]), pt(axis[0], -19+axis[1]), 2.4*scale, WHITE)

    def draw_air_destination(self, air, view, *, delivered=None):
        width = max(202, self.measure("External air safe base", 14, True) + 20) if self.show_map_labels else 70
        x, y = view.right - width - 13, view.y + 15
        self.panel(x, y, width, 56, PANEL2, LINE, 0.12)
        interactive = delivered is None
        if interactive:
            delivered = len(self.world.air_evacuated)
        if self.show_map_labels:
            self.txt("External air safe base", x+10, y+6, 14, TEAL, bold=True)
            self.txt(f"{delivered} delivered", x+10, y+31, 14, WHITE)
        else:
            rl.DrawCircleV((x + 22, y + 28), 7, TEAL)
        if interactive:
            point = self.pointer()
            if Rect(x, y, width, 56).contains(point):
                self.hovered_help = (f"External air safe base. {delivered} delivered.", *point, view)
        if air.state in {"DELIVERING", "RETURNING"}:
            self.draw_aircraft(x + width - (41 if self.show_map_labels else 21), y + 36, 0.6)
        return Rect(x, y, width, 56)

    def _field_ground_tile(self, args, capture):
        self.floor_diamond(*args)
        if capture is not None:
            capture.append(args)

    def site_surfaces(self):
        world, base = self.world, self.world.blueprint
        plazas = set()
        for gate in base.entrances:
            plazas.update(base.apron(gate, depth, side) for depth in range(1, 8)
                          for side in range(-5, 6) if depth < 5 or abs(side) <= 3)
        homes = {robot.home for robot in world.fleet}
        cells = (plazas | homes | base.ground | world.service.slots.keys()) & base.exterior
        surfaces = []
        for floor, row, col in sorted(cells, key=lambda cell: (cell[1]+cell[2], cell[2])):
            cell = floor, row, col
            variation = (row*7 + col*11) % 5
            if cell in homes:
                # Parking marks are restrained and stay at the real pads.
                fill, edge = (58, 80, 103, 255), (104, 159, 191, 175)
            elif cell in base.ground:
                fill, edge = (58+variation, 87+variation, 87+variation, 255), None
            else:
                fill, edge = (83+2*variation, 94+2*variation, 107+2*variation, 255), None
            surfaces.append(((col, row), floor, fill, edge))
        return tuple(surfaces)

    def draw_site_paving(self):
        batched = self.wall_batches is not None and self.wall_batches.draw_site(
            self.project((0, 0)), self.view.zoom, self.view.horizontal_scale)
        for tile in self._site_markings if batched else self._site_surfaces:
            self.floor_diamond(*tile)

    def draw_field_aprons(self):
        world, base = self.world, self.world.blueprint
        if self.r65:
            self.draw_site_paving()
        for gate, zone in base.assembly.items():
            if not self.r65:
                approach = {base.apron(gate,d,side) for d in (1,2) for side in range(-3,4)}
                for _, row, col in sorted(zone | approach):
                    safe = (0,row,col) in zone
                    self.floor_diamond((col,row), 0, (46,75,69,255) if safe else (59,70,85,255),
                                       (101,158,138,150) if safe else (117,135,153,85))
            assembly = base.apron(gate, 5, 2)
            detail = ("Outdoor assembly. Flood evacuation uses the roof."
                      if world.r43 and world.scenario == Scenario.FLOOD else
                      f"Outdoor ground delivery through {self.coordinate(gate)}.")
            self.offer_label(("assembly", gate), self.project_cell(assembly), "Assembly", TEAL, 0,
                             4 if self.r65 else 1, detail)
            if world.r11:
                awaiting = sum(not r.entered and r.operational and not r.recalling and not r.withdrawn
                               and world.coordinator.entrance_for.get(r.id) == gate
                               and (not world.r2 or r.id not in world.service.requests)
                               for r in world.robots)
                if awaiting:
                    anchor = self.project_cell(base.apron(gate, 2, -3))
                    self.offer_label(("intake", gate), anchor, f"Intake queue {awaiting}", BLUE, 0, 3,
                                     f"Waiting to enter at {self.coordinate(gate)}.", short=f"Queue {awaiting}")
        if not self.r65:
            for robot in world.fleet:
                _,row,col = robot.home
                self.floor_diamond((col,row), 0, (44,64,101,255), BLUE)
        if world.robots:
            anchor = self.project_cell(world.robots[0].home)
            self.offer_label("deployment", anchor, "Deployment", BLUE, 0, 3,
                             f"{len(world.fleet)} marked exterior deployment pads.", short="Deploy pads")
        if world.r2 and not self.r65:
            self.draw_field_service()

    def draw_field_service(self, capture=None):
        world = self.world
        active = world.service.reserved
        for req in world.service.requests.values():
            _, row, col = req.holding
            self._field_ground_tile(((col,row),0,(63,64,48,255),AMBER), capture)
        for cell, available in world.service.slots.items():
            _, row, col = cell
            color = RED if not available else BLUE if cell in active else TEAL
            self._field_ground_tile(((col,row),0,(44,58,66,255),color), capture)
            name = world.service.label(cell)
            detail = ("Power off." if not available else
                      f"Reserved for {active[cell]}." if cell in active else "Powered and available.")
            self.offer_label(("dock", cell), self.project_cell(cell), name if available else f"{name} off",
                             color, 0, 1 if not available or cell in active else 3,
                             f"{self.coordinate(cell)}. {detail}")
        first_dock = next(iter(world.service.slots))
        priority = 4 if self.r65 and not world.service.requests else 2
        self.offer_label("charging-base", self.project_cell(first_dock), "Indoor charging" if world.r65 else "Charging base", TEAL, 0, priority,
                         f"{sum(world.service.slots.values())} of {len(world.service.slots)} powered docks.",
                         short="Charging")

    def draw_building(self):
        b = self.building
        dimensions = b.height, b.width
        if self.tile_dimensions != dimensions:
            self.tile_order = sorted(((r, c) for r in range(b.height) for c in range(b.width)),
                                     key=lambda cell: (sum(cell), cell[1]))
            self.tile_dimensions = dimensions
        if self.r61:
            view = self.view
            stamp = (view.origin_x, view.origin_y, view.tile_width, view.tile_height, view.zoom,
                     view.horizontal_scale, self.camera.mode, self.camera.spacing, dimensions)
            if self.tile_geometry_stamp != stamp:
                self.tile_geometry.clear()
                self.tile_outlines.clear()
                self._cell_projection.clear()
                self.tile_geometry_stamp = stamp
        if self.field_mode and self.draft is None:
            self.draw_field_building()
            return
        self.field_label_layout = self._label_layout_key = None
        cells = self.tile_order
        disaster = self.world.disaster
        forecast = disaster.arrival_times if self.show_heatmap and not self.draft else {}
        colors = HEAT_COLORS.get(disaster.scenario, HEAT_COLORS[Scenario.FIRE])
        floors = self.camera.floors(self.floor_count, self.selected_floor)
        objects = self.floor_objects(floors)
        for floor in floors:
            self.map_labels = []
            selected = floor == self.selected_floor
            edge = (79, 108, 145, 205) if selected else (55, 76, 107, 170)
            scenery = []
            if self.air_mode and self.draft and floor == b.floor_count:
                self.draw_editor_roof(cells, floor, edge)
                continue
            for row, col in cells:
                loc = (floor, row, col)
                known = self.draft is not None or not self.show_fog or self.edit_mode or loc in self.world.visible
                severity = b.severity_at(loc)
                fill = UNKNOWN if not known else PANEL2 if loc not in b.walkable else (
                    (48, 69, 101, 255) if selected else (38, 55, 82, 255))
                if self.show_heatmap and severity:
                    fill = c(colors[min(severity, UNSAFE_SEVERITY) - 1])
                elif 0 < forecast.get(loc, -1) - disaster.tick <= 24:
                    fill = c(colors[0], 133)
                self.floor_diamond((col, row), floor, fill, edge)
                if known or loc in b.structural_damage or severity:
                    scenery.append((row + col, col, self.draw_tile_features, (loc, known, severity)))
            # Routes and LiDAR lie on the deck. Elevated features are then drawn
            # from far to near, so foreground walls occlude bodies naturally.
            if not self.draft:
                self.draw_floor_routes(floor)
            for _, _, draw, args in sorted(scenery + objects[floor], key=lambda obj: obj[:2]):
                draw(*args)
            if self.draft:
                self.draw_editor_marks(floor)
            elif self.world.outdoor:
                self.draw_assembly(floor)
            for station in sorted(cell for cell in b.charging_stations if cell[0] == floor):
                x, y = self.project_cell(station)
                self.map_labels.append((x, y + 13, "C+", TEAL if b.traversable(station) else RED))
            self.draw_map_labels(floor)
        self.draw_floor_labels(floors)
        if self.show_paths and not self.draft:
            self.draw_stair_routes(floors)

    def floor_objects(self, floors, snapshot=None):
        objects = {floor: [] for floor in floors}
        if self.draft is not None:
            return objects
        if snapshot is None:
            tasks = self.world.tasks.values()
            robots, reserves, positions = self.world.robots, self.world.reserves, self.prev_positions
        else:
            tasks, robots, reserves, positions = snapshot
        for task in tasks:
            if task.position is None or task.state == VictimState.EVACUATED_AIR:
                continue
            floor, row, col = task.position
            if (floor in objects and (task.state != VictimState.HIDDEN or self.inspect_truth
                                      or not self.field_mode and not self.show_fog)
                    and task.state != VictimState.EVACUATED
                    and (self.r65 or task.state != VictimState.WALKING_OUT)):
                previous = task.previous_position
                walking = previous is not None and previous != task.position
                if previous is not None:
                    floor, row, col = self.victim_frame(task)
                offset = 0.32 if task.state == VictimState.ESCORTING else 0.05
                state = {VictimState.HIDDEN: "Waiting", VictimState.ESCORTING: "Escort", VictimState.ASSIGNED: "Assigned",
                         VictimState.ASSISTED: "Assisted", VictimState.PROTECTED_AT_ROOFTOP: "Protected",
                         VictimState.WAITING_ROOF: "Waiting", VictimState.BOARDING_AIR: "Boarding",
                         VictimState.WALKING_OUT: "To assembly",
                         VictimState.EVACUATED_OUTSIDE: "Outside", VictimState.EXIT_QUEUE: "Queue", VictimState.UNREACHABLE: "Unresolved"}
                label = f"{task.id} {state.get(task.state, task.state.value)}"
                if snapshot is not None:
                    self._label_live[task.id] = self.project((col + offset + .5, row + .5), floor)
                    label = ""
                objects[floor].append((row + col + offset, col, self.draw_victim,
                                       ((col + offset, row), task.state, floor, label, walking, task.position)))
        for index, robot in enumerate(robots):
            floor, row, col = robot.position
            if floor not in objects:
                continue
            previous = positions[index] if index < len(positions) else robot.home
            if previous[0] == floor:
                amount = smoothstep(self.anim_t)
                row = previous[1] + (row - previous[1]) * amount
                col = previous[2] + (col - previous[2]) * amount
            if snapshot is None:
                draw, args = self.draw_robot, (index, (col, row), floor)
            else:
                self._label_live[robot.id] = self.project((col + .5, row + .5), floor)
                draw, args = self._draw_snapshot_robot, (index, (col, row), floor, robot)
            objects[floor].append((row + col + 0.42, col, draw, args))
        for robot in reserves:
            floor, row, col = robot.position
            if floor in objects and not robot.deployed:
                objects[floor].append((row + col + 0.25, col, self.draw_reserve, (robot, snapshot is None)))
        if self.field_mode:
            return objects
        parked = {r.home for r in self.world.reserves if not r.deployed}
        stations = self.world.custom.layers["Standby"] if self.world.custom else {r.home for r in self.world.reserves}
        for floor, row, col in stations - parked:
            if floor in objects:
                loc = (floor, row, col)
                objects[floor].append((row + col + 0.12, col, self.draw_map_marker, (loc, "B", BLUE)))
        return objects

    def _draw_snapshot_robot(self, index, cell, floor, robot):
        self.draw_robot(index, cell, floor, robot=robot, labels=False)

    def victim_frame(self, task):
        floor, row, col = task.position
        past = task.previous_position
        if past and past[0] == floor:
            amount = smoothstep(self.anim_t)
            row = past[1] + (row - past[1]) * amount
            col = past[2] + (col - past[2]) * amount
        return floor, row, col

    def draw_assembly(self, floor):
        b = self.building
        for exit_cell in sorted(b.exits):
            if exit_cell[0] != floor:
                continue
            _, outside, pad = self.world.rescue.assembly_path(exit_cell)
            for location in (outside, pad):
                _, row, col = location
                self.floor_diamond((col, row), floor, (28, 99, 82, 255), TEAL)
            a, z = self.project_cell(exit_cell, 3), self.project_cell(pad, 3)
            rl.DrawLineEx(a, z, 2, c(TEAL if b.traversable(exit_cell) else RED, 185))
            assembled = [task for task in self.world.tasks.values() if task.exit_used == exit_cell]
            placed = sum(task.state == VictimState.EVACUATED for task in assembled)
            tag = f"Assembly {placed}"
            width = self.measure(tag, 11, True) + 9
            label_x = z[0] + 14 if exit_cell[1] == 0 else z[0] - width - 14
            label_y = z[1] + 7
            if self.show_map_labels:
                self.panel(label_x, label_y, width, 16, BG, TEAL, 0.3)
                self.txt(tag, label_x + 4, label_y + 1, 11, TEAL, bold=True)
            for idx, task in enumerate(assembled):
                _, row, col = self.victim_frame(task)
                # The assembly tile is a multi-person zone; spread human silhouettes within it.
                offset = ((idx % 5) - 2) * 0.28 if task.state == VictimState.EVACUATED else 0
                self.draw_victim((col + offset, row + idx // 5 * 0.14), task.state, floor, "", task.state == VictimState.WALKING_OUT)

    def draw_editor_roof(self, cells, floor, edge):
        roof = self.editor_roof
        for row, col in cells:
            position = floor, row, col
            if position in roof.roof_cells:
                fill = (35, 97, 86, 255) if position in roof.roof_zone else PANEL2
                self.floor_diamond((col, row), floor, fill, edge)
        for hatch in roof.hatches:
            if self.r65:
                z, row, col = hatch
                self.draw_block((col, row), INTERIOR_SPRITES["roof_hatch"], "roof_hatch", z)
            else:
                self.draw_map_marker(hatch, "S", BLUE)
        if self.r65:
            self.draw_pad_mark(roof.boarding_cell)
        else:
            self.draw_map_marker(roof.boarding_cell, "H", TEAL)
        self.draw_editor_marks(floor)
        self.draw_map_labels(floor)

    def draw_editor_marks(self, floor):
        colors = {"Victim": AMBER, "Primary": BLUE, "Backup": (192, 153, 250, 255), "Standby": BLUE,
                  "Fire": RED, "Flood": BLUE, "Damage": RED, "Stair": TEAL}
        for tool in (*colors, "Roof hatch"):
            for index, loc in enumerate(sorted(self.draft.layers.get(tool, ())), 1):
                if loc[0] != floor:
                    continue
                if tool == "Victim":
                    self.draw_victim((loc[2], loc[1]), VictimState.HIDDEN, floor, f"V{index}")
                elif self.r65 and tool in {"Stair", "Roof hatch", "Damage"}:
                    structure = "debris" if tool == "Damage" else "stairs"
                    self.draw_block((loc[2], loc[1]), INTERIOR_SPRITES[structure], structure, floor)
                elif self.r65:
                    cell = loc[2], loc[1]
                    if tool == "Fire":
                        self.draw_fire(cell, floor)
                    elif tool == "Flood":
                        self.floor_diamond(cell, floor, (35, 132, 211, 178), WATER_RIM)
                    elif tool == "Standby":
                        self.floor_diamond(cell, floor, (44, 64, 101, 255), BLUE)
                    else:
                        color = ROBOT_COLORS[0 if tool == "Primary" else 1]
                        if sprite := self.robot_sprites.get(color):
                            x, y = self.project_cell(loc)
                            scale = max(.22, min(1.5, self.view.zoom))
                            rl.DrawTexturePro(sprite.texture, (0, 0, 72, -72),
                                             (x-15*scale, y-21*scale, 30*scale, 30*scale), (0, 0), 0, WHITE)
                elif tool != "Standby" or loc not in self.draft.layers["Backup"]:
                    mark = {"Primary": "R", "Backup": "B", "Standby": "S", "Fire": "F", "Flood": "W", "Damage": "X", "Stair": "S", "Roof hatch": "H"}[tool]
                    self.draw_map_marker(loc, mark, colors.get(tool, TEAL))
        if self.editor_selection and self.editor_selection[0] == floor:
            if self.r65:
                _, row, col = self.editor_selection
                self.floor_diamond((col, row), floor, (0, 0, 0, 0), AMBER)
            else:
                x, y = self.project_cell(self.editor_selection)
                rl.DrawCircleLines(int(x), int(y), 12, AMBER)

    def draw_reserve(self, robot, labels=True):
        x, y = self.project_cell(robot.position, 3)
        color = RED if not robot.operational else BLUE
        if self.r65 and (sprite := self.robot_sprites.get(ROBOT_COLORS[0] if robot.operational else RED)):
            zoom = max(.22, min(1.5, self.view.zoom))
            rl.DrawTexturePro(sprite.texture, (0, 0, 72, -72),
                             (x-15*zoom, y-21*zoom, 30*zoom, 30*zoom), (0, 0), 0, WHITE)
        else:
            radius = max(6, 8 * self.view.zoom)
            rl.DrawRectangleRounded((x-radius, y-radius, radius*2, radius*2), 0.3, 4, BG)
            rl.DrawRectangleRoundedLinesEx((x-radius, y-radius, radius*2, radius*2), 0.3, 4, 1, color)
        if labels and self.field_mode and self.draft is None:
            self.offer_robot_label(robot, (x, y), color)
        elif labels:
            self.txt(robot.id, x - self.measure(robot.id, 10, True) / 2, y - 6, 10, color, bold=True)

    def visible_robot_routes(self):
        world = self.world
        planned = tuple((robot.id, tuple(robot.route), bool(robot.group))
                        for robot in world.robots if robot.operational)
        selected = self.selected_route_robot
        stamp = (world, world.steps, world.building.structure_revision, world.algorithm, planned, selected)
        if stamp != self._route_overlay_stamp:
            visible = []
            for unit, path, escorting in planned:
                end = 1
                for source, target in zip(path, path[1:]):
                    if (not world.robot_edge_allowed(source, target) or
                            not world.physics.link(source, target, protected_robot=not escorting)):
                        break
                    end += 1
                if end > 1:
                    color = ACTIVE_ROUTE if unit == selected else c(ACTIVE_ROUTE, 156) if escorting else c(BLUE, 154)
                    visible.append((path[:end], color))
            visible.sort(key=lambda route: route[1] == ACTIVE_ROUTE)
            self._route_overlay_stamp, self._route_overlays = stamp, tuple(visible)
        return self._route_overlays

    def _draw_field_route(self, path, color, floor):
        if color == ACTIVE_ROUTE:
            self.draw_route(path, (17, 41, 31, 218), 5.1, (floor,))
        self.draw_route(path, color, 3.0 if color == ACTIVE_ROUTE else 2.0, (floor,), arrow=True)

    def draw_floor_routes(self, floor, routes=()):
        b = self.building
        if self.show_paths:
            if self.r65:
                for path, color in routes:
                    self._draw_field_route(path, color, floor)
            else:
                self.draw_route(self.building_route[0], c(AMBER, 210), 1.7, (floor,))
                for index, robot in enumerate(self.world.robots):
                    if self.field_mode or robot.route_revision == b.revision and robot.forecast_revision == b.structure_revision:
                        color = (TEAL if robot.group else BLUE) if self.r62 else self.robot_color(index)
                        self.draw_route(robot.route, color, 2.6, (floor,))
        if self.show_lidar:
            for _, start, end, color in self._field_lidar((floor,)):
                rl.DrawLineEx(start, end, .7, color)

    def _field_lidar(self, floors):
        rays = []
        for index, scans in enumerate(self.world.lidar_scans):
            position = self.world.robots[index].position
            if position[0] in floors:
                origin = self.project_cell(position)
                color = c(self.robot_color(index), 75)
                endpoints = dict.fromkeys(ray[-1] for ray, _ in scans) if self.r65 else (ray[-1] for ray, _ in scans)
                rays.extend((position[0], origin, self.project_cell(target), color) for target in endpoints)
        return tuple(rays)

    def draw_tile_features(self, loc, known, severity):
        b = self.building
        floor, row, col = loc
        xy = col, row
        if loc in b.structural_damage and (self.show_heatmap or known):
            self.draw_block(xy, 25, (176, 86, 75, 255), floor)
        if self.world.scenario == Scenario.FIRE and severity and (self.show_heatmap or known):
            self.draw_fire(xy, floor)
        if not known:
            return
        if loc in b.static_blocked:
            lower_wall = self.camera.mode == ViewMode.CUTAWAY and (row == b.height - 1 or col == b.width - 1)
            self.draw_block(xy, 6 if lower_wall else 17, (108, 125, 146, 255), floor)
        elif loc in b.dynamic_obstacles:
            self.draw_block(xy, 25, (155, 118, 82, 255), floor)
        if self.r65:
            if (loc in b.exits or loc in b.doors) and b.traversable(loc):
                along_x = (floor, row, col-1) in b.static_blocked or (floor, row, col+1) in b.static_blocked
                self.draw_block(xy, DOOR_HEIGHT, DOOR_FRAMES[0 if along_x else 1], floor)
            return
        if loc in b.doors:
            rl.DrawCircleV(self.project_cell(loc), 3 * self.view.zoom, AMBER)
        if loc in b.exits:
            opened = b.traversable(loc)
            self.draw_map_marker(loc, "E" if opened else "X", TEAL if opened else RED)
        if loc in b.charging_stations:
            self.draw_station(xy, floor)
        for shaft, landings in b.stair_landings.items():
            if (row, col) == landings.get(floor):
                closed = shaft in b.closed_staircases or not b.traversable(loc)
                self.draw_map_marker(loc, "X" if closed else "S", RED if closed else BLUE)

    def draw_map_marker(self, location, label, color):
        x, y = self.project_cell(location)
        radius = max(3, 9 * self.view.zoom)
        rl.DrawCircleV((x, y), radius, BG)
        rl.DrawCircleLines(int(x), int(y), radius, color)
        if self.show_map_labels and label and self.view.zoom >= 0.25:
            self.txt(label, x - self.measure(label, 11, True) / 2, y - 8, 11, color, bold=True)

    def draw_blockage(self, location):
        floor, row, col = location
        a, b, c, d = (self.project((col + x, row + y), floor, 3)
                      for x, y in ((.17, .17), (.83, .17), (.83, .83), (.17, .83)))
        rl.DrawLineEx(a, c, 1.7, RED)
        rl.DrawLineEx(b, d, 1.7, RED)

    def draw_floor_labels(self, floors, obstacles=None, *, flooded=None):
        b = self.building
        if flooded is None:
            flow = self.hydraulic_snapshot(self.world) if self.r65 and self.draft is None else None
            flooded = flow["floors_max_depth_mm"] if flow is not None else {}
        for floor in floors:
            bounds = self.camera.bounds(b.width, b.height, floor)
            x, y = bounds.x - 54, bounds.center[1] - 13
            color = BLUE if floor == self.selected_floor else MUTED
            self.panel(x, y, 46, 26, BG, color, 0.28)
            depth = flooded.get(floor, 0)
            if depth:
                rl.DrawRectangleRec((x + 5, y + 22, 36 * min(1.0, max(.13, depth / 450)), 2), WATER_RIM)
            if obstacles is not None:
                obstacles.append(Rect(x, y, 46, 26))
            label = "ROOF" if self.field_mode and floor == b.floor_count else f"F{floor+1}"
            self.txt(label, x + 6, y + 3, 15, color, bold=True)
        if self.r65:
            return
        for floor in floors:
            if floor + 1 not in floors:
                continue
            lower = self.camera.bounds(b.width, b.height, floor)
            upper = self.camera.bounds(b.width, b.height, floor + 1)
            links = [(shaft, landings) for shaft, landings in b.stair_landings.items() if floor in landings and floor + 1 in landings]
            if self.field_mode and floor+1 == b.floor_count:
                blueprint = self.editor_roof if self.draft else self.world.blueprint
                links = [(blueprint.vertical[lower, upper], {floor: lower[1:], floor+1: upper[1:]})
                         for upper, lower in blueprint.hatches.items()]
            for index, (shaft, landings) in enumerate(links):
                x = lower.right + 12 + index * min(28, 42 / max(1, len(links) - 1))
                graph = self.world.knowledge.adjacency if self.field_mode and self.draft is None and not self.inspect_truth else b.adjacency
                source, target = (floor, *landings[floor]), (floor+1, *landings[floor+1])
                if self.field_mode and floor+1 == b.floor_count and self.draft:
                    open_link = target not in self.draft.layers["Damage"]
                elif self.field_mode and floor+1 == b.floor_count and self.inspect_truth:
                    open_link = self.world.physics.link(source, target)
                else:
                    open_link = target in graph.get(source, {})
                color = BLUE if open_link else RED
                rl.DrawLineEx((x, upper.center[1]), (x, lower.center[1]), 1.5, c(color, 160))
                rl.DrawCircleV((x, upper.center[1]), 3.0, color)
                rl.DrawCircleV((x, lower.center[1]), 3.0, color)
                label = "S" if floor+1 == b.floor_count else "W" if index == 0 else "E"
                label = label if open_link else "X"
                top = (upper.bottom + lower.y) / 2 - 9
                if self.show_map_labels:
                    self.txt(label, x - 5, top, 13, color, bold=True)
                    if obstacles is not None:
                        width, height = self.text_bounds(label, 13, True)
                        obstacles.append(Rect(x - 5, top, width, height))

    def project_cell(self, loc, z=0):
        floor, row, col = loc
        if not self.r65 or z not in (0, 2, 3, 5):
            return self.project((col+.5, row+.5), floor, z)
        key = (loc, z)
        point = self._cell_projection.get(key)
        if point is None:
            point = self.project((col+.5, row+.5), floor, z)
            self._cell_projection[key] = point
        return point

    def draw_stair_routes(self, floors):
        if self.r65:
            # The route reaches each landing as a continuous stroke over the deck.
            return
        building = self.building
        for index, robot in enumerate(self.world.robots):
            if not self.field_mode and (robot.route_revision != building.revision or robot.forecast_revision != building.structure_revision):
                continue
            for source, target in zip(robot.route, robot.route[1:]):
                if source[0] == target[0] or source[0] not in floors or target not in building.adjacency.get(source, {}):
                    continue
                color = self.robot_color(index)
                rl.DrawCircleV(self.project_cell(source, 5), 4, color)
                if target[0] not in floors:
                    continue
                rl.DrawCircleV(self.project_cell(target, 5), 4, color)
                for shaft, landings in enumerate(building.stair_landings.values()):
                    if source[1:] == landings.get(source[0]) and target[1:] == landings.get(target[0]):
                        a = self.camera.bounds(building.width, building.height, source[0])
                        b = self.camera.bounds(building.width, building.height, target[0])
                        rail = a.right + 18 + (shaft % 2) * 28 + (index % 3) * 3
                        rl.DrawLineEx((rail, a.center[1]), (rail, b.center[1]), 2, color)
                        break

    def robot_color(self, index):
        return ROBOT_COLORS[index % len(ROBOT_COLORS)]

    def draw_route(self, route, color, width, floors, *, arrow=False):
        start = finish = direction = None
        strokes = []
        for source, target in zip(route, route[1:]):
            if source[0] not in floors or source[0] != target[0]:
                if start is not None:
                    strokes.append((start, finish))
                    start = None
                continue
            step = target[1]-source[1], target[2]-source[2]
            if start is None:
                start = source
            elif step != direction:
                strokes.append((start, finish))
                start = source
            finish, direction = target, step
        if start is not None:
            strokes.append((start, finish))
        for source, target in strokes:
            a, b = self.project_cell(source, 2), self.project_cell(target, 2)
            rl.DrawLineEx(a, b, width + 2, (13, 20, 36, 230))
            rl.DrawLineEx(a, b, width, color)
        if arrow and strokes:
            dx, dy = b[0] - a[0], b[1] - a[1]
            length = math.hypot(dx, dy)
            if length >= 12:
                dx, dy = 5 * dx / length, 5 * dy / length
                for side in (-.55, .55):
                    rl.DrawLineEx((b[0] - dx + side * dy, b[1] - dy - side * dx), b, width, color)

    def deploy(self):
        if self.draft is not None:
            self.deploy_custom()
            return
        if self.world.complete or self.world.terminated:
            return
        self.accumulator = 0
        self.step_requested = None
        if getattr(self.world,"suspended",False):
            self.world.continue_mission()
            self.deployed_world=self.world
            return
        self.world.running = not self.world.running
        self.deployed_world = self.world
        if self.field_mode:
            self.world.deployed = True
        self.world.status = "Mission running" if self.world.running else "Mission paused"
        self.world.rescue.log(self.world.status)

    def step_control(self):
        if self.layout.mission_workspace:
            return Rect(221, self.layout.height - 47, 105, 34)
        if self.layout.compact and not self.show_sidebar:
            return None
        panel = self.compact_sidebar() if self.layout.compact else self.layout.sidebar
        right = panel.right - (87 if self.layout.compact else 13)
        return Rect(right - 104, panel.y + 10, 104, 32)

    def step_unavailable(self):
        if self.setup is not None or self.draft is not None:
            return "Close mission setup or the editor first."
        if self.robot_inspection is not None:
            return "Close robot Details first."
        if self.world.complete or self.world.terminated:
            return "Mission already finished."
        if self.world.running:
            return "Pause the mission first."
        if self.deployed_world is not self.world and self.world.steps == 0:
            return "Deploy the mission first."
        return None

    def request_step(self):
        if self.step_unavailable() is None:
            self.step_requested = self.world

    def _prepare_tick_state(self):
        self.prev_positions = list(self.world.robot_positions)

    def advance_tick(self, single=False):
        if self._tick_runner is not None:
            if self._queued_tick is None and self._tick_job is None:
                self._queued_tick = self.world, single
            return

        self._prepare_tick_state()
        self._run_tick(self.world, single)
        self._finish_tick(single)

    def _finish_tick(self, single):
        self.anim_t = 1.0 if single else 0.0
        self._hydraulic_cache_key = None

    @staticmethod
    def _run_tick(world, single):
        if single:
            world.running = True
        try:
            world.multi_tick()
        finally:
            if single:
                world.running = False
        return single

    def _run_tick_and_preview(self, world, single, show_paths, capture=None):
        if capture is None:
            result = self._run_tick(world, single)
        else:
            existing = getattr(world, "route_tracer", None)
            world.route_tracer = capture
            try:
                result = self._run_tick(world, single)
            finally:
                if existing is None:
                    del world.route_tracer
                else:
                    world.route_tracer = existing
        if show_paths:
            # This search reads the same committed state as the old UI-thread
            # refresh. Keep it off the thread that presents and polls input.
            self.refresh_building_route()
        return result

    def _prepare_frozen_frame(self):
        width = rl.GetRenderWidth()
        height = rl.GetRenderHeight()

        if width <= 0 or height <= 0:
            return False

        target = self._frozen_frame

        if target is not None:
            if (
                target.texture.width == width
                and target.texture.height == height
            ):
                return True

            rl.UnloadRenderTexture(target)
            self._frozen_frame = None

        target = rl.LoadRenderTexture(width, height)

        if not rl.IsRenderTextureValid(target):
            if target.id:
                rl.UnloadRenderTexture(target)
            return False

        self._frozen_frame = target
        if self._motion_shader is not None:
            self._prepare_motion_target((width, height))
        return True

    def _snapshot_geometry(self):
        texture = self._frozen_frame.texture
        width, height = rl.GetRenderWidth(), rl.GetRenderHeight()
        scale = min(width / texture.width, height / texture.height)
        w, h = texture.width * scale, texture.height * scale
        return scale, (width - w) / 2, (height - h) / 2, w, h

    def _capture_snapshot_effects(self):
        canvas = self.layout.canvas
        scale = self.layout.scale
        self._snapshot_canvas = Rect(canvas.x * scale, canvas.y * scale, canvas.w * scale, canvas.h * scale)
        show_scene = ((self.world.running or not self.world.deployed) and self.setup is None and self.draft is None
                      and self.robot_inspection is None and self.victim_inspection is None
                      and not (self.algorithm_inspector and self.algorithm_inspector.open)
                      and not self.live_search.reviewing(self.world)
                      and not self.layout.compact)
        if show_scene:
            hazard = 1 if self.world.hydraulics is not None else 2 if (
                self.world.scenario == Scenario.FIRE and self.show_heatmap) else 0
            x, y, width, height = self.layout.pixels(canvas)
            self._map_effects = hazard, x, y, x + width, y + height
        else:
            self._map_effects = None
        self._snapshot_pan = (0.0, 0.0)
        self._snapshot_drag = None

    def _pan_snapshot(self, mouse):
        if not self._frame_ready or self._snapshot_canvas is None:
            return
        scale, x, y, _, _ = self._snapshot_geometry()
        sx = rl.GetRenderWidth() / max(1, rl.GetScreenWidth())
        sy = rl.GetRenderHeight() / max(1, rl.GetScreenHeight())
        if scale <= 0 or not rl.IsMouseButtonDown(rl.MOUSE_BUTTON_RIGHT):
            self._snapshot_drag = None
            self.dragging = False
            return
        point = ((mouse.x * sx - x) / scale, (mouse.y * sy - y) / scale)
        if self._snapshot_drag is not None:
            dx, dy = point[0] - self._snapshot_drag[0], point[1] - self._snapshot_drag[1]
            self._snapshot_pan = self._snapshot_pan[0] + dx, self._snapshot_pan[1] + dy
            self.camera.pan(dx / self.layout.scale, dy / self.layout.scale)
            self._snapshot_drag = point
        elif (rl.IsMouseButtonPressed(rl.MOUSE_BUTTON_RIGHT) or self.dragging) and self._snapshot_canvas.contains(point):
            self._snapshot_drag = point
        if self._snapshot_drag is not None:
            self.dragging = True
            self.drag_pos = self.layout.logical_point(mouse.x * sx, mouse.y * sy)

    def _present_frozen_frame(self):
        presenter = self._windows_presenter
        direct = presenter is not None and self._motion_direct
        if self._motion_start is not None and not direct:
            self._scene_revision += 1
        if presenter is not None and self._frame_ready and self._frozen_frame is not None:
            size = rl.GetRenderWidth(), rl.GetRenderHeight()
            source = self._frozen_frame
            if ((self._motion_start is None or direct) and self._snapshot_pan == (0.0, 0.0)
                    and size == (source.texture.width, source.texture.height)):
                self._presentation_source = source.id
                return
            if presenter.scene == self._presentation_scene() and presenter.size == size:
                return
            target = self._presentation_target
            if target is not None and size != (target.texture.width, target.texture.height):
                rl.UnloadRenderTexture(target)
                self._presentation_target = target = None
            if target is None and min(size) > 0:
                target = rl.LoadRenderTexture(*size)
                if rl.IsRenderTextureValid(target):
                    self._presentation_target = target
                else:
                    if target.id:
                        rl.UnloadRenderTexture(target)
                    target = None
            if target is not None:
                rl.BeginTextureMode(target)
                try:
                    self._draw_frozen_frame((1, 1))
                finally:
                    rl.EndTextureMode()
                self._presentation_source = target.id
                return
        self._presentation_source = 0
        self._draw_frozen_frame(self.pixel_ratio)

    def _draw_frozen_frame(self, pixel_ratio):
        if not self._frame_ready or self._frozen_frame is None:
            rl.ClearBackground(BG)
            return
        if self._motion_start is not None and not self._motion_direct and self._snapshot_pan == (0.0, 0.0):
            self._draw_motion_frame(pixel_ratio)
            return
        texture = self._frozen_frame.texture
        scale, x, y, w, h = self._snapshot_geometry()
        if x or y:
            rl.ClearBackground(BG)
        px, py = pixel_ratio
        source = (0, 0, texture.width, -texture.height)
        target = (x / px, y / py, w / px, h / py)
        rl.DrawTexturePro(texture, source, target, (0, 0), 0, WHITE)

        dx, dy = self._snapshot_pan
        canvas = self._snapshot_canvas
        if (dx or dy) and canvas is not None:
            left, top = x + canvas.x * scale, y + canvas.y * scale
            width, height = canvas.w * scale, canvas.h * scale
            self._snapshot_scissor(left, top, width, height)
            try:
                rl.DrawRectangleRec((left / px, top / py, width / px, height / py), BG)
                dx, dy = dx * scale, dy * scale
                if width > abs(dx) and height > abs(dy):
                    self._snapshot_scissor(left + max(0, dx), top + max(0, dy),
                                           width - abs(dx), height - abs(dy))
                    rl.DrawTexturePro(texture, source, ((x + dx) / px, (y + dy) / py, w / px, h / py),
                                      (0, 0), 0, WHITE)
            finally:
                rl.EndScissorMode()

    def _presentation_scene(self):
        return self._scene_revision, self._frame_ready, self._snapshot_pan

    @staticmethod
    def _snapshot_scissor(x, y, w, h):
        rl.rlDrawRenderBatchActive()
        rl.rlEnableScissorTest()
        rl.rlScissor(round(x), rl.GetRenderHeight() - round(y + h), round(w), round(h))

    def _submit_tick(self):
        if self._queued_tick is None:
            return

        world, single = self._queued_tick
        self._queued_tick = None

        if (
            world is not self.world
            or world.complete
            or world.terminated
            or self.exit_requested
            or self.setup is not None
            or self.draft is not None
            or (
                self.algorithm_inspector
                and self.algorithm_inspector.hold_mission
            )
        ):
            return

        if single:
            if world.running:
                return
        elif not world.running:
            return

        if not single:
            self._prepare_motion_frame()
        self._prepare_tick_state()

        self._live_capture = self.live_search.prepare(world, self.elapsed)
        self._tick_job = self._tick_runner.submit(
            self._run_tick_and_preview, world, single, self.show_paths, self._live_capture
        )

    def _busy_frame(self):
        key = rl.GetKeyPressed()
        while key:
            self._deferred_keys.add(key)
            key = rl.GetKeyPressed()
        if rl.IsMouseButtonPressed(rl.MOUSE_BUTTON_LEFT):
            self._deferred_click = self.mouse_point()
        self._deferred_wheel += rl.GetMouseWheelMove()
        if rl.IsMouseButtonDown(rl.MOUSE_BUTTON_RIGHT) or self._snapshot_drag is not None:
            self._pan_snapshot(rl.GetMousePosition())

        dt = self._display_delta()
        self.elapsed += dt
        self.anim_t = min(1.0, self.anim_t + dt * self.speed / self.interval)
        try:
            if (self._motion_direct and self._snapshot_pan == (0.0, 0.0)
                    and not rl.IsWindowResized()):
                self._presentation_source = self._frozen_frame.id
            else:
                rl.BeginDrawing()
                self._present_frozen_frame()
        finally:
            self._finish_frame()

    def _display_delta(self):
        return min(.05, self._frame_seconds if self._composited_window else rl.GetFrameTime())

    def _finish_frame(self):
        if not self._composited_window:
            rl.EndDrawing()
            return

        if not self._motion_direct or self._snapshot_pan != (0.0, 0.0):
            rl.rlDrawRenderBatchActive()
        presenter = self._windows_presenter
        staged = False
        animated = False
        if presenter is not None:
            size = rl.GetRenderWidth(), rl.GetRenderHeight()
            if min(size) > 0:
                try:
                    effects = self._map_effects if (self._snapshot_pan == (0.0, 0.0)
                                                   and size == self.render_size) else None
                    animated = effects is not None and presenter.motion is not None
                    if self._motion_direct and self._snapshot_pan == (0.0, 0.0):
                        staged = presenter.draw_motion(size, *self._motion_phase(),
                                                       effects or (0, 0, 0, *size))
                    if not staged:
                        staged = presenter.stage(size, self._presentation_scene(), self._presentation_source,
                                                 effects=effects, seconds=time.perf_counter() % math.tau)
                except OSError:
                    self._close_windows_presenter()
                    presenter = None
                    self._draw_frozen_frame(self.pixel_ratio)
                    rl.rlDrawRenderBatchActive()
        deadline = self._frame_deadline
        if deadline is not None:
            # Give the worker a continuous CPU window, then leave room for
            # Windows to wake the renderer before its next submission.
            wake_margin = .0019 if animated or self._motion_direct else .0025 if presenter is not None else .0016
            if self._tick_job is not None and animated:
                wake_margin = .0008
            remaining = deadline - time.perf_counter()
            if remaining > wake_margin:
                time.sleep(remaining - wake_margin)
            while time.perf_counter() < deadline:
                pass
        accepted = True
        if presenter is not None:
            try:
                accepted = staged and presenter.present()
            except OSError:
                self._close_windows_presenter()
                presenter = None
                self._draw_frozen_frame(self.pixel_ratio)
                rl.rlDrawRenderBatchActive()
        if presenter is None:
            rl.SwapScreenBuffer()
        presented = time.perf_counter()
        # Queue a frame slightly ahead of the 60 Hz compositor when the
        # animation is GPU-backed. DXGI still caps the visible refresh rate.
        period = .0152 if presenter is not None and (animated or self._motion_direct) else 1 / 60
        if accepted:
            if self._last_present is not None:
                self._frame_seconds = presented - self._last_present
            self._last_present = presented
        # A late submission can recover the next refresh without forcing a new
        # 16 ms delay after every slow frame.
        guard = .003 if presenter is not None else .013
        self._frame_deadline = max((deadline or presented) + period, presented + guard)
        rl.PollInputEvents()

    def _close_windows_presenter(self):
        if self._windows_presenter is not None:
            self._windows_presenter.close()
            self._windows_presenter = None

    def _maintain_live_gc(self):
        live = (self.r65 and self.world.running
                and self.setup is None and self.draft is None
                and not (self.algorithm_inspector and self.algorithm_inspector.hold_mission))
        if live and gc.isenabled():
            # A full cyclic collection on the mission worker stalls both Python
            # threads. Continue reclaiming young cycles on spare display frames.
            gc.disable()
            self._live_gc_deferred = True
        elif not live:
            self._restore_live_gc()

    def _restore_live_gc(self):
        if self._live_gc_deferred:
            gc.enable()
            self._live_gc_deferred = False

    def _paint_live_frame(self, now):
        # Refresh animated scene content at most every other 60 Hz presentation,
        # while input, a new tick or a viewport change can request an immediate redraw.
        self.live_search.advance(self.elapsed)
        search_version = self.live_search.version
        search_updated = self.live_search.visible and search_version != self._paint_search_version
        stamp = (self.world, self.world.steps, self.world.running, self.world.terminated,
                 self.render_size, self.layout.canvas.y, self.building.structure_revision)
        view = (self.layout, self.pixel_ratio, self.camera.mode, self.view.zoom, self.view.origin_x,
                self.view.origin_y, self.selected_floor, self.selected_route_robot, self.show_map_labels,
                self.show_map_legend, self.show_heatmap, self.show_paths, self.show_fog, self.show_lidar,
                self.inspect_truth, self.dashboard_tab, self.live_search.visible, self.live_search.reviewing(self.world))
        overview = (self.world.running and not self.layout.compact
                    and (self.camera.mode == ViewMode.FIT or self.view.zoom < .28))
        interactive = ((not overview and self._frame_pointer != self._paint_pointer) or self._deferred_keys
                       or self.left_pressed() or self.wheel_delta() or self.dragging
                       or self.control_menu is not None
                       or view != self._paint_view
                       or self.setup is not None or self.draft is not None
                       or self.algorithm_inspector is not None and self.algorithm_inspector.open)
        changed = stamp != self._paint_stamp
        presenter = self._windows_presenter
        # Native hazard animation continues at the display cadence on cached
        # frames. Leave more of those frames free for deck preparation.
        native_overview = overview and presenter is not None and presenter.motion is not None
        refresh = .05 if native_overview else 1 / 30
        if (native_overview and self._frame_ready and not interactive and self._queued_tick is None
                and self._paint_stamp is not None and stamp[0] is self._paint_stamp[0]
                and now - self._paint_time < .11
                and stamp[4:] == self._paint_stamp[4:] and self._frame_deadline is not None
                and self._frame_deadline - time.perf_counter() < .008):
            # Present the GPU animation before spending the next refresh on
            # the completed scene. Input and viewport changes redraw immediately.
            self._present_frozen_frame()
            return
        if (not self._frame_ready or changed or interactive or self._dashboard_pending or search_updated
                or now - self._paint_time >= refresh):
            if not self._prepare_frozen_frame():
                self._draw_scene()
                return
            part = None
            if (self._frame_ready and not interactive and self.hovered_help is None
                    and self._paint_stamp is not None and self._paint_stamp[0] is self.world
                    and self._paint_stamp[2:] == stamp[2:] and self.world.running and not self.layout.compact):
                # Alternate when commits arrive without any spare map frames.
                # A slow simulation can otherwise repaint only the dashboard.
                map_due = now - self._paint_time >= .08
                part = "dashboard" if search_updated or self._dashboard_pending or changed and not map_due else "map"
            rl.BeginTextureMode(self._frozen_frame)
            # Source-over coverage keeps the cached scene opaque.
            rl.rlSetBlendFactorsSeparate(
                rl.RL_SRC_ALPHA, rl.RL_ONE_MINUS_SRC_ALPHA, rl.RL_ONE, rl.RL_ONE_MINUS_SRC_ALPHA,
                rl.RL_FUNC_ADD, rl.RL_FUNC_ADD,
            )
            rl.BeginBlendMode(rl.BLEND_CUSTOM_SEPARATE)
            popup = self.control_menu is not None
            try:
                self._draw_scene(part)
            finally:
                rl.EndBlendMode()
                rl.EndTextureMode()
            self._capture_snapshot_effects()
            self._scene_revision += 1
            self._frame_ready = True
            self._paint_stamp = None if popup or self.control_menu is not None else stamp
            self._paint_pointer = self._frame_pointer
            self._paint_view = view
            if part != "map":
                self._paint_search_version = search_version
            self._dashboard_pending = part == "map" and changed
            if part != "dashboard":
                self._paint_anim_t = self.anim_t
                self._paint_time = time.monotonic()
        else:
            if self._flood_deck_request is not None:
                self._stage_flood_deck()
            elif (self._live_gc_deferred and self._queued_tick is None
                  and gc.get_count()[0] >= max(2000, gc.get_threshold()[0])):
                gc.collect(0)
        self._present_frozen_frame()

    def _accept_tick(self):
        single = self._tick_job.result()
        self._tick_job = None
        self.live_search.accept(self._live_capture, self.elapsed)
        self._live_capture = None
        self._motion_start = None
        if self._motion_direct and self._windows_presenter is not None:
            self._windows_presenter.stop_motion()
        self._motion_direct = False
        self._finish_tick(single)

    def update_simulation(self, dt, *, schedule_dt=None):
        if self.algorithm_inspector and self.algorithm_inspector.world is self.world:
            if not self.r65:
                self.algorithm_inspector.update(dt)
            if self.algorithm_inspector.hold_mission:
                return
        if self.policy in ("r6", "r61", "r62", "r65") and self.setup is None and self.draft is None:
            self.world.wake_for_recovery()
        request, self.step_requested = self.step_requested, None
        if request is self.world and self.step_unavailable() is None:
            self.accumulator = 0
            self.advance_tick(single=True)
            if self.show_paths and self._tick_runner is None:
                self.refresh_building_route()
            return

        if self.world.running and self.setup is None and self.draft is None:
            self.accumulator += (dt if schedule_dt is None else schedule_dt) * self.speed
            if self.r65:
                self.accumulator = min(self.accumulator, self.interval*2)
            ticks = 0
            frame_limit = 1 if self.r61 else 2
            while (self.world.running and self.accumulator >= self.interval
                   and (not getattr(self.world, "r1", False) or ticks < frame_limit)):
                self.advance_tick()
                ticks += 1
                self.accumulator -= self.interval
            if ticks and self.show_paths and self._tick_runner is None:
                self.refresh_building_route()
        else:
            self.accumulator = 0
        self.anim_t = min(1.0, self.anim_t + dt * self.speed / self.interval)

    def draw_dashboard(self):
        p = self.layout.sidebar
        if self.live_search.reviewing(self.world) and self.draft is None:
            p = Rect(self.layout.map.x, self.layout.map.y, self.layout.width - 32, self.layout.map.h)
            self.drawing_sidebar = True
            self.live_search.draw(self, p)
            self.drawing_sidebar = False
            return
        if self.layout.compact:
            if not (self.show_sidebar or self.live_search.visible):
                return
            p = self.compact_sidebar()
        self.drawing_sidebar = True
        if self.live_search.visible and self.draft is None:
            self.live_search.draw(self, p)
            self.drawing_sidebar = False
            return
        self.panel(p.x, p.y, p.w, p.h, radius=0.025)
        x, y, w = p.x + 13, p.y + 10, p.w - 26
        world = self.world
        if self.layout.mission_workspace:
            self.draw_mission_overview(p, x, y, w)
            self.drawing_sidebar = False
            return
        self.txt("Mission control", x, y, 23, bold=True)
        if self.layout.compact and self.button("Close", p.right - 79, y, 65, 32):
            self.show_sidebar = False
        area = self.step_control()
        if area is not None:
            # Simulation input is consumed before drawing the current tick.
            reason = self.step_unavailable()
            self.button("Single Step", area.x, area.y, area.w, area.h, enabled=reason is None, hint=reason)
        y += 34
        status = world.mission_state if getattr(world, "r48", False) else (
                  ("Complete" if self.field_mode else "Evacuated") if world.complete else "Incomplete" if self.field_mode and world.terminated else "Terminated" if world.terminated else
                  "Unresolved" if world.outcome == "Mission incomplete with unresolved victims" else
                  "Live" if world.running else "Paused" if world.steps or self.deployed_world is world else "Standby")
        incident = world.scenario.value
        if self.r61 and not self.r65:
            incident += " / Recoverable" if self.scenario_profile == "recoverable" else " / Original stress"
        elif not self.r65 and self.scenario_profile == "recoverable":
            incident += " + recovery"
        if self.r65:
            status_color = TEAL if world.running or world.complete else AMBER if world.terminated else MUTED
            self.panel(x, y, w, 32, BG, LINE, .32)
            rl.DrawCircleV((x + 13, y + 16), 3.2, status_color)
            self.txt(status, x + 23, y + 9, 13, status_color, bold=True, width=w * .64)
            tick = f"Tick {world.steps:,}"
            self.txt(tick, x + w - self.measure(tick, 14) - 10, y + 8, 14, WHITE)
            y += 41
        else:
            self.txt(f"{status}   /   {incident}   /   Tick {world.steps}", x, y, 16,
                     TEAL if world.running or world.complete else AMBER, width=w)
            y += 25
        deploy = ("Ended" if world.complete or world.terminated else
                  "Pause" if world.running else "Resume" if world.steps or self.deployed_world is world else "Deploy")
        if self.button(deploy, x, y, 76, 33, active=self.r65 or world.running,
                       accent=AMBER if self.r65 and world.running else BLUE,
                       enabled=not (world.complete or world.terminated),
                       icon="pause" if world.running else "play" if deploy != "Ended" else None):
            self.deploy()
        if self.button("Reset", x + 82, y, 69, 33):
            self.reset()
        if self.button("Export", x + 157, y, 70, 33,
                       hint="Export the floor-plan route report" if self.r65 else None):
            self.export()
        if self.button("-", x + 235, y, 26, 33, enabled=self.speed > 1):
            self.speed -= 1
        if self.button("+", x + 265, y, 26, 33, enabled=self.speed < 5):
            self.speed += 1
        self.txt(f"{self.speed}x", x + 300, y + 6, 16, MUTED)
        if getattr(world, "r6", False) and self.button("Stop", x+w-56, y, 56, 33, accent=RED, icon="stop",
                                                         enabled=world.deployed and not world.terminated):
            world.cancel()

        y += 43
        for label, selected, choices, action in (
            ("Search", world.algorithm, Algorithm, self.select_algorithm),
            ("Disaster", world.scenario, Scenario, self.select_scenario),
        ):
            self.txt(label, x, y + 7, 15, MUTED)
            available = w - 64
            fractions = (0.21, 0.21, 0.34, 0.24) if label == "Disaster" else (0.21, 0.21, 0.33, 0.25)
            left = x + 64
            for choice, fraction in zip(choices, fractions):
                width = available * fraction
                if self.button(choice.value, left, y, width - 3, 30, selected == choice):
                    action(choice)
                left += width
            y += 36

        world = self.world
        if not self.r65 and getattr(world, "r45", False):
            data = world.planner.summary()
            executed = data["last_execution"]
            applied = data["last_applied"]
            if world.r48:
                self.txt(f"Selected {data['selected']} / route search {executed['algorithm'] if executed else '-'}"
                         f" / movement {applied['algorithm'] if applied else '-'}", x, y+1, 13, TEAL, width=w)
            else:
                self.txt(f"Selected {data['selected']} / executed {executed['algorithm'] if executed else '—'}"
                         f" / last move {applied['algorithm'] if applied else '—'}", x, y+1, 13, TEAL)
            self.txt(f"{data['invocations']} calls / {data['expanded_nodes']} nodes / "
                     f"{data['planning_ns']/1e6:.1f} ms", x, y+19, 13, MUTED)
            y += 43

        if self.r62 and not self.r65 and world.hydraulics is not None:
            y = self.draw_hydraulic_status(x, y, w)
        tabs = ("Fleet", "Victims", "Rooms") if getattr(world, "r6", False) else ("Fleet", "Victims")
        if not self.r65:
            tabs += ("History",)
        for index, tab in enumerate(tabs):
            width = (w - 6*(len(tabs)-1)) / len(tabs)
            if self.button(tab, x + index * (width + 6), y, width, 32, self.dashboard_tab == tab):
                self.dashboard_tab = tab
                self.sidebar_scroll = 0
        y += 43
        if getattr(world, "r48", False) and world.end_reason:
            self.txt(world.end_reason, x, y, 13, AMBER, width=w)
            y += self.wrapped_height(world.end_reason, 13, w) + 8
        if self.dashboard_tab == "Fleet" and self.r65:
            y = self._draw_operations_fleet(x, y, w)
        elif self.dashboard_tab == "Fleet":
            self.draw_fleet_summary(x, y, w)
            y += ((215 if getattr(world, "r4", False) else 197) if self.charge_mode else 169 if getattr(world, "r11", False) else 138) + (38 if getattr(world,"r46",False) else 0)
            if getattr(world, "r6", False):
                self.txt("Fleet protection: fireproof and waterproof", x, y, 13, TEAL, width=w)
                y += 23
        elif self.dashboard_tab == "Rooms":
            counts = world.coordinator.room_summary()
            self.txt(f"{counts['entered']}/{counts['total']} entered / {counts['fully_inspected']} fully inspected",
                     x, y, 14, TEAL, width=w)
            self.txt(f"{counts['unverified']} unfinished / {counts['awaiting_access']} awaiting access",
                     x, y + 20, 13, MUTED, width=w)
            y += 46
        elif self.dashboard_tab == "Victims" and getattr(world, "r48", False):
            y = self.draw_r48_victim_specification(x, y, w)
        elif self.dashboard_tab == "Victims":
            self.draw_victim_summary(x, y, w)
            if getattr(world, "r43", False):
                y += (307 if world.flood_emergency else 281) + (29 if world.r45 else 0) + (56 if world.r46 else 0)
            else:
                y += (319 if getattr(world, "r4", False) else 281) if self.air_mode else 171 if getattr(world, "r11", False) else 151
        viewport = Rect(x, y, w, max(1, p.bottom - y - 11))
        self.draw_dashboard_rows(viewport)
        self.drawing_sidebar = False

    def draw_mission_overview(self, panel, x, y, width):
        world = self.world
        self.txt("Mission overview", x, y, 23, bold=True)
        delivered, total = len(world.completed_people), world.expected_victims
        self.txt("Delivered", x, y + 36, 13, MUTED)
        self.txt(f"{delivered} / {total}", x, y + 53, 24, bold=True)
        track = width - 119
        rl.DrawRectangleRounded((x + 113, y + 62, track, 8), .8, 4, LINE)
        if total and delivered:
            rl.DrawRectangleRounded((x + 113, y + 62, track * delivered / total, 8), .8, 4, CYAN)
        rooms = world.coordinator.room_summary()
        metrics = (("Found", f"{len(world.found)} / {total}"),
                   ("Rooms inspected", rooms["fully_inspected"]),
                   ("Fleet", f"{len(world.robots)} + {len(world.reserves)}"))
        for index, (label, value) in enumerate(metrics):
            left = x + index * width / 3
            self.txt(label, left, y + 89, 12, MUTED)
            self.txt(value, left, y + 105, 17, bold=True)
        y += 138
        for index, tab in enumerate(("Fleet", "Victims", "Rooms")):
            cell = (width - 12) / 3
            left = x + index * (cell + 6)
            if self.button(tab, left, y, cell, 30, self.dashboard_tab == tab):
                self.dashboard_tab, self.sidebar_scroll = tab, 0
        y += 40
        if world.end_reason:
            self.txt(world.end_reason, x, y, 13, AMBER, width=width)
            y += self.wrapped_height(world.end_reason, 13, width) + 7
        top = panel.bottom - 70
        list_bottom = top - 9
        selected = None
        if self.dashboard_tab == "Fleet":
            self.txt("Robot", x + 10, y, 13, MUTED)
            self.txt("Status", x + 58, y, 13, MUTED)
            self.txt("Battery P / R", x + width - 155, y, 13, MUTED)
            y += 23
            selected = world.robots_by_id.get(self.selected_route_robot)
            if selected is None:
                selected = next(iter(world.fleet), None)
            if selected is not None and list_bottom - y >= 165:
                list_bottom -= 151
            else:
                selected = None
        elif self.dashboard_tab == "Victims":
            y = self.draw_r48_victim_specification(x, y, width)
        elif self.dashboard_tab == "Rooms":
            self.txt(f"{rooms['entered']}/{rooms['total']} entered  /  {rooms['awaiting_access']} awaiting access",
                     x, y, 13, MUTED, width=width)
            y += 24
        self.draw_dashboard_rows(Rect(x, y, width, max(1, list_bottom - y)))
        if selected is not None:
            self.draw_selected_robot(world.robots_by_id.get(self.selected_route_robot, selected),
                                     x, list_bottom + 5, width)
        self.panel(x, top, width, 55, BG, LINE, .07)
        if self.button("Notifications", x + 5, top + 5, 132, 24, self.dashboard_tab == "History"):
            self.dashboard_tab, self.sidebar_scroll = (
                "Fleet" if self.dashboard_tab == "History" else "History"), 0
        if world.events:
            message = world.events[-1].message
            signature = message, width
            if self._notification_line[0] != signature:
                lines = wrap_text(message, width - 27, lambda line: self.measure(line, 12))
                self._notification_line = signature, lines[0] + ("..." if len(lines) > 1 else "")
            message = self._notification_line[1]
        else:
            message = "No mission events yet"
        self.txt(message, x + 8, top + 34, 12, MUTED)

    def draw_selected_robot(self, robot, x, y, width):
        self.panel(x, y, width, 104, PANEL2, LINE, .07)
        role = "Backup" if robot.reserve else "Primary"
        self.txt(f"{robot.id}  /  {role}", x + 10, y + 8, 17, bold=True)
        self.txt(self.coordinate(robot.position), x + 10, y + 31, 13, MUTED)
        if self.button("View calculations", x + width - 147, y + 7, 137, 28,
                       hint="Follow this robot's search in the live simulation"):
            self.toggle_live_search(robot.id)
        details = self.button("Details", x + width - 77, y + 35, 67, 20,
                              hint="Inspect this robot's current assignment and decisions")
        if details:
            self.robot_inspection = robot.id
        for index, (label, percent) in enumerate(zip(("Primary", "Reserve"), robot.power.percentages)):
            top = y + 56 + index * 20
            self.txt(label, x + 10, top, 13, MUTED)
            span = width - 162
            rl.DrawRectangleRounded((x + 76, top + 5, span, 5), .8, 4, LINE)
            filled = span * max(0.0, min(1.0, percent / 100))
            if filled:
                color = TEAL if percent > 25 and robot.operational else AMBER
                rl.DrawRectangleRounded((x + 76, top + 5, filled, 5), .8, 4, color)
            self.txt(f"{percent:.0f}%", x + width - 78, top, 13, WHITE)
        service = self.world.service
        online = sum(service.slots.values())
        self.panel(x, y + 111, width, 35, PANEL2, LINE, .12)
        self.txt(f"Docks  {len(service.reserved)} / {online} in use", x + 10, y + 120, 14, MUTED)
        if self.button("Power on" if online else "Power off", x + width - 105, y + 116, 95, 25,
                       bool(online), TEAL, hint="Toggle power to the charging docks"):
            for slot in service.slots:
                service.set_available(slot, not online)

    def _draw_operations_fleet(self, x, y, width):
        world = self.world
        counts, activity = world.fleet_counts(), world.robot_activity()
        self.draw_summary(x, y, width, (
            ("Active", counts["active"]), ("Searching", activity.get("Searching", 0)),
            ("Escorting", activity.get("Escorting", 0)),
            ("Backups ready", counts["backups_available"]),
        ), row_height=54)
        y += 67
        service = world.service
        online = sum(service.slots.values())
        self.txt(f"Docks {len(service.reserved)}/{online} / {len(service.requests)} in service",
                 x, y + 5, 13, MUTED)
        if self.button("Power on" if online else "Power off", x + width - 91, y, 91, 25,
                       bool(online), TEAL, hint="Toggle power to the indoor charging docks"):
            for slot in service.slots:
                service.set_available(slot, not online)
        return y + 37

    def draw_hydraulic_status(self, x, y, width):
        world = self.world
        flow = self.hydraulic_snapshot(world)
        if flow is None:
            return y
        pump = flow["drainage"]
        self.txt(f"In {flow['inflow_l_per_tick']:,} L/tick / Out {pump['drained_l_per_tick']:,} L/tick"
                 f" / {flow['trend'].title()}", x, y, 13, BLUE, width=width)
        service = f"Drainage {pump['state']}"
        if pump["repair_due_tick"] is not None:
            service += f" / Due tick {pump['repair_due_tick']}"
        elif pump["crew_start_tick"] is not None:
            service += f" / Crew tick {pump['crew_start_tick']}"
        self.txt(service, x, y + 19, 13, TEAL, width=width)
        pad = "open" if world.air.pad_available else "unavailable"
        self.txt(f"Pad {pad} / Teal escort / Blue protected robot", x, y + 38, 12, MUTED, width=width)
        return y + 58

    def draw_fleet_summary(self, x, y, width):
        counts = self.world.fleet_counts()
        self.draw_summary(x, y, width, (
            ("Primary", counts["primary"]), ("Active", counts["active"]),
            ("Withdrawn" if self.field_mode else "Idle", counts.get("withdrawn", counts["idle"])), ("Assigned", counts["assigned"]),
            ("Disabled", counts["disabled"]), ("Destroyed", counts["destroyed"]),
            ("Backups ready", counts["backups_available"]), ("Deployed", counts["backups_deployed"]),
        ))
        if getattr(self.world, "r11", False) and self.selected_floor < self.world.roof_floor:
            data = self.world.coordinator.floor_summary(self.selected_floor)
            self.txt(f"F{self.selected_floor+1} / {data['primaries']} assigned / {data['present']} present"
                     f" / {data['escorting_away']} escorting away", x + 2, y + 129, 13, MUTED, width=width - 4)
            self.txt(f"{data['backups']} support backups / {data['standby']} standing by outside",
                     x + 2, y + 147, 13, MUTED, width=width - 4)
        if self.charge_mode:
            service = self.world.service
            online = sum(service.slots.values())
            shelter = sum(robot.sheltered for robot in self.world.fleet)
            service_text = f"Service {len(service.reserved)}/{online} docks / {len(service.requests)} requests"
            if self.world.r4:
                stranded = sum(robot.state == "STRANDED" for robot in self.world.fleet)
                self.txt(f"{shelter} sheltering on roof / {stranded} stranded",
                         x + 2, y + 193, 13, MUTED, width=width - 4)
            else:
                service_text += f" / {shelter} on roof"
            self.txt(service_text, x + 2, y + 173, 13, MUTED, width=width - 112)
            if self.button("Base on" if online else "Base off", x + width - 100, y+168, 95, 25,
                           bool(online), TEAL, hint="Toggle powered service for exterior charging slots"):
                for slot in service.slots:
                    service.set_available(slot, not online)

        if getattr(self.world,"r46",False):
            activity=self.world.robot_activity()
            self.txt(f"Searching {activity.get('Searching',0)} / approaching {activity.get('Approaching victim',0)} / escorting {activity.get('Escorting',0)}",
                     x+2,y+213,12,MUTED,width=width-4)
            self.txt(f"Charging {activity.get('Charging',0)} / waiting {activity.get('Waiting',0)} / idle {activity.get('Idle',0)}",
                     x+2,y+230,12,MUTED,width=width-4)

    def draw_victim_summary(self, x, y, width):
        world = self.world
        if getattr(world, "r43", False):
            self.draw_victim_specification(x, y, width)
            return
        counts = world.rescue.accounting()
        escorted = counts[VictimState.ASSISTED.value] + counts[VictimState.ESCORTING.value]
        if self.air_mode:
            air = world.air
            self.draw_summary(x, y, width, (
                ("Unseen", counts[VictimState.HIDDEN.value]), ("Awaiting help", counts[VictimState.DETECTED.value]),
                ("Assigned / aid", counts[VictimState.ASSIGNED.value] + counts[VictimState.ASSISTED.value]),
                ("Escorted", counts[VictimState.ESCORTING.value]),
                ("Roof waiting", len(air.waiting)-int(air.walker is not None)),
                ("Boarding", int(air.walker is not None)), ("Onboard", len(air.onboard)),
                ("Unreachable", counts[VictimState.UNREACHABLE.value]),
                ("Ground delivered", len(world.evacuated)), ("Air delivered", len(world.air_evacuated))), row_height=56)
            self.txt(air.state.title(), x+2, y+179, 15, TEAL, bold=True)
            event = f"{air.next_event.title()} at tick {air.next_tick}" if air.next_event else "No scheduled event"
            self.txt(f"{event} / Pad {'open' if air.pad_available else 'unavailable'}", x+2, y+200,
                     13, MUTED, width=width-4)
            unresolved = world.expected_victims-len(world.completed_people)
            if world.r4:
                other = unresolved - len(air.waiting) - len(air.onboard)
                room_counts = field_room_counts(world)
                entered = room_counts["rooms_entered"]
                inspected = room_counts["rooms_inspected"]
                total = room_counts["rooms_total"]
                cleared = world.clearance["CLEARED"]
                self.txt(f"{other} other unresolved / {unresolved} of {world.expected_victims} total unresolved",
                         x + 2, y + 254, 13, MUTED, width=width - 4)
                self.txt(f"Rooms {entered}/{total} entered / {inspected} inspected / {cleared} cleared",
                         x + 2, y + 273, 13, MUTED, width=width - 4)
                self.txt(f"{room_counts['rooms_inaccessible']} inaccessible / {room_counts['rooms_unverified']} unverified",
                         x + 2, y + 292, 13, MUTED, width=width - 4)
            else:
                self.txt(f"{unresolved} of {world.expected_victims} unresolved / {world.clearance['CLEARED']}/{len(world.rooms)} rooms clear",
                         x + 2, y + 254, 13, MUTED, width=width - 4)
            if self.button("Aircraft on" if air.enabled else "Aircraft off", x+2, y+219, 112, 29,
                           active=air.enabled, enabled=not world.terminated):
                air.set_enabled(not air.enabled)
            return
        metrics = mission_snapshot(world)
        if self.field_mode:
            self.draw_summary(x, y, width, (
                ("Total", world.expected_victims), ("Detected", len(world.detected)),
                ("Undetected", world.expected_victims - len(world.detected)), ("With escort", escorted),
                ("Outside", len(world.evacuated)), ("Rooftop", len(world.protected)),
                ("Unresolved", world.expected_victims - len(world.evacuated | world.protected)),
                ("Rooms clear", f"{world.clearance['CLEARED']}/{len(world.rooms)}")))
            progress = f"Coverage {metrics['map_coverage_pct']}% / shared reports {world.communication_links}"
            if world.r1:
                progress = (f"Entered {world.stats['rooms_entered']}/{len(world.rooms)} rooms"
                            f" / Sensor coverage {metrics['map_coverage_pct']}%")
            self.txt(world.outcome if world.terminated else progress,
                     x + 2, y + 130, 13, MUTED, width=width - 4)
            if world.r11 and self.selected_floor < world.roof_floor:
                data = world.coordinator.floor_summary(self.selected_floor)
                self.txt(f"F{self.selected_floor+1} / {data['detected']} detected / {data['ground']} outside"
                         f" / {data['rooftop']} roof / {data['unresolved']} unresolved",
                         x + 2, y + 149, 13, MUTED, width=width - 4)
            return
        self.draw_summary(x, y, width, (
            ("Total", world.expected_victims), ("Undetected", counts[VictimState.HIDDEN.value]),
            ("Waiting", counts[VictimState.DETECTED.value]), ("Assigned", counts[VictimState.ASSIGNED.value]),
            ("With escort", escorted), ("Evacuated", counts[VictimState.EVACUATED.value]),
            ("Unresolved", counts[VictimState.UNREACHABLE.value]),
            ("At exit", counts[VictimState.EXIT_QUEUE.value] + counts[VictimState.WALKING_OUT.value]),
        ))
        self.txt(f"Assisted {len(world.rescued)}  /  Map {metrics['map_coverage_pct']}%  /  Hazards {world.hazard_events}",
                 x + 2, y + 130, 13, MUTED, width=width - 4)

    def draw_r48_victim_specification(self, x, y, width):
        world, air = self.world, self.world.air
        counts = world.victim_summary()
        self.draw_summary(x, y, width, (
            ("Total", counts["total"]), ("Found", counts["found"]),
            ("Not found", counts["not_found"]), ("Awaiting rescue", counts["awaiting_rescue"]),
            ("With escort", counts["escorting"]), ("Upper refuge", counts["intermediate_refuge"]),
            ("Roof waiting", counts["rooftop_waiting"]), ("Boarding", counts["boarding"]),
            ("Onboard", counts["onboard"]), ("Ground delivered", counts["ground_evacuated"]),
            ("Air delivered", counts["air_evacuated"]), ("Total delivered", counts["total_evacuated"]),
        ), row_height=56)
        y += 175
        self.txt(f"Living unresolved {counts['living_unresolved']} / "
                 f"Clearance {'complete' if world.clearance_complete else 'incomplete'}",
                 x, y, 14, AMBER if counts["living_unresolved"] else TEAL, width=width)
        y += 22
        if air.permitted:
            flight = air.view()
            self.txt(f"{flight['state'].title()} / {flight['capacity']} seats / {flight['completed_trips']} trips",
                     x, y, 13, TEAL, width=width)
            y += 18
            event = (flight["departure_reason"] or
                     ("Holding for a full batch" if flight["holding_for_batch"] else
                      f"{flight['next_event'].capitalize()} at tick {flight['next_tick']}"
                      if flight["next_event"] else "Waiting for a rooftop report"))
            self.txt(event, x, y, 12, MUTED, width=width-112)
            if self.button("Aircraft on" if air.enabled else "Aircraft off", x+width-108, y-9, 108, 27,
                           active=air.enabled, enabled=not world.complete and not world.terminated):
                air.set_enabled(not air.enabled)
            y += max(26, self.wrapped_height(event, 12, width-112) + 4)
        else:
            self.txt("Earthquake uses ground assembly", x, y, 13, MUTED)
            y += 21
        if world.flood_emergency:
            water = world.flood_display(world.actual_flood_water())
            floors = ", ".join("Roof" if f == world.roof_floor else f"F{f+1}" for f in water["threatened_floors"])
            self.txt(f"Water {water['level']}/3 / {water['roof_wet']} wet roof tiles / Threatened {floors or 'none'}",
                     x, y, 13, BLUE, width=width)
            y += 20
        rooms = world.coordinator.room_summary()
        self.txt(f"Rooms {rooms['total']} / {rooms['entered']} entered / "
                 f"{rooms['searching']} searching / {rooms['cleared']} cleared", x, y, 13, MUTED, width=width)
        self.txt(f"{rooms['unsearched']} unsearched / {rooms['temporarily_inaccessible']} temporary / "
                 f"{rooms['confirmed_inaccessible']} confirmed inaccessible", x, y+18, 12, MUTED, width=width)
        return y + 44

    def draw_victim_specification(self, x, y, width):
        world, air = self.world, self.world.air
        counts = world.victim_summary()
        self.txt("Victim specification", x + 2, y, 17, bold=True)
        if world.flood_emergency:
            suffix = "" if counts["deployed"] else " / Awaiting deployment"
            self.txt(f"Flood Emergency Mode active{suffix}", x + 2, y + 22, 14, TEAL, width=width-4)
        elif not counts["deployed"]:
            self.txt("Awaiting deployment", x + 2, y + 22, 14, MUTED)
        self.draw_summary(x, y + 43, width, (
            ("Total victims", counts["total"]), ("Found", counts["found"]),
            ("Not found", counts["not_found"]), ("Being escorted", counts["escorting"]),
            ("Ground evacuated", counts["ground_evacuated"]), ("Air evacuated", counts["air_evacuated"]),
            ("Total evacuated", counts["total_evacuated"]), ("Unresolved", counts["unresolved"]),
        ), row_height=57)
        waiting = len(air.waiting) - int(air.walker is not None)
        self.txt(f"{air.capacity} seats / {len(air.onboard)} onboard / {waiting} waiting / "
                 f"{int(air.walker is not None)} boarding", x + 2, y + 168, 14, TEAL, width=width-4)
        event = f"{air.next_event.title()} tick {air.next_tick}" if air.next_event else air.state.title()
        if world.flood_emergency and air.prepositioned and air.state in {"DISPATCHED", "APPROACHING", "BOARDING"}:
            event = f"Prepositioned for rooftop escort / {event}"
        self.txt(event if air.permitted else "Earthquake uses ground assembly only", x + 2, y + 191,
                 13, MUTED, width=width-4)
        if self.button("Aircraft on" if air.enabled else "Aircraft off", x + 2, y + 213, 112, 28,
                       active=air.enabled, enabled=air.permitted and not world.terminated):
            air.set_enabled(not air.enabled)
        if world.flood_emergency:
            flood = world.flood_status(inspect=self.inspect_truth)
            floors = ", ".join("Roof" if floor == world.roof_floor else f"F{floor+1}"
                               for floor in flood["threatened_floors"])
            label = f"Water {flood['level']}/3" if flood["level"] else "Water unobserved"
            self.txt(f"{label} / Threatened {floors or 'none reported'}", x + 2, y + 251, 13, MUTED, width=width-4)
        top = y + (277 if world.flood_emergency else 251)
        if world.r45:
            rooms = world.coordinator.room_summary()
            self.txt(f"Rooms {rooms['total']} / {rooms['entered']} entered / "
                     f"{rooms['searching']} searching / {rooms['cleared']} cleared",
                     x + 2, top, 13, MUTED, width=width-4)
            self.txt(f"{rooms['unsearched']} unsearched / {rooms['inaccessible']} inaccessible / "
                     f"{rooms['reinspection']} reinspection", x + 2, top+20, 13, MUTED, width=width-4)
            if world.r46:
                pending=world.rescue_counts()
                self.txt(f"Awaiting {pending.get('Awaiting assignment',0)} / approaching {pending.get('Approaching',0)} / "
                         f"blocked {pending.get('Temporarily blocked',0)}",x+2,top+40,12,MUTED,width=width-4)
                self.txt(f"Intermediate refuge {pending.get('Intermediate refuge',0)} / living unresolved {counts['unresolved']}",
                         x+2,top+57,12,MUTED,width=width-4)
                self.txt(f"Access temporary {rooms['temporarily_inaccessible']} / confirmed {rooms['confirmed_inaccessible']}",
                         x+2,top+74,12,MUTED,width=width-4)
        else:
            rooms = field_room_counts(world)
            self.txt(f"Rooms {rooms['rooms_entered']}/{rooms['rooms_total']} entered / "
                     f"{rooms['rooms_inspected']} inspected / {world.clearance['CLEARED']} cleared",
                     x + 2, top, 13, MUTED, width=width-4)

    def draw_summary(self, x, y, width, entries, *, row_height=61):
        rows = (len(entries)+3)//4
        self.panel(x, y, width, rows*row_height+4, PANEL2, LINE, 0.08)
        cell_width = (width - 12) / 4
        for index, (label, value) in enumerate(entries):
            left = x + 8 + index % 4 * cell_width
            top = y + 6 + index // 4 * row_height
            self.txt(label, left, top, 14, MUTED, width=cell_width - 6)
            self.txt(value, left, top + 32, 19, bold=True)

    def draw_dashboard_rows(self, viewport):
        w = self.world
        if self.dashboard_tab == "Fleet":
            records = list(w.fleet)
            heights = [32 if self.layout.mission_workspace else 100 if self.r65 else 127] * len(records)
            draw = self.draw_fleet_row if self.layout.mission_workspace else self.draw_robot_card
            empty = "No units in the fleet"
        elif self.dashboard_tab == "Rooms":
            records = list(w.rooms.values())
            heights = [85] * len(records)
            draw = self.draw_victim_row
            empty = "No required rooms"
        elif self.dashboard_tab == "Victims":
            records = list(w.rooms.values()) if self.field_mode else [w.floor_progress(floor) for floor in range(w.building.floor_count)]
            victims = [task for task in w.tasks.values() if task.state != VictimState.HIDDEN or self.inspect_truth]
            records = victims + records if self.air_mode else records + victims
            heights = [51 if isinstance(record, tuple) else
                       (85 if w.r1 and hasattr(record, "verified") else 92 if getattr(w,"r46",False) else 66) for record in records]
            draw = self.draw_victim_row
            empty = "Victims appear here after LiDAR detection"
        else:
            records = w.events
            heights = [44 + self.wrapped_height(event.message, 15, viewport.w - 20) for event in records]
            draw = self.draw_event_card
            empty = "Mission events will appear here"
        maximum = max(0, sum(heights) - viewport.h)
        if viewport.contains(self.pointer()):
            self.sidebar_scroll -= self.wheel_delta() * 46
        self.sidebar_scroll = min(maximum, max(0, self.sidebar_scroll))
        self.scissor(viewport)
        self.sidebar_row_clip = viewport
        if not records:
            self.txt(empty, viewport.x + 8, viewport.y + 6, 15, MUTED, width=viewport.w - 16)
        position = viewport.y - self.sidebar_scroll
        for record, height in zip(records, heights):
            if position + height >= viewport.y and position < viewport.bottom:
                draw(record, viewport.x, position, viewport.w - (5 if maximum else 0), height - 5)
            position += height
        self.sidebar_row_clip = None
        rl.EndScissorMode()
        if maximum:
            thumb = max(14, viewport.h * viewport.h / (viewport.h + maximum))
            y = viewport.y + (viewport.h - thumb) * self.sidebar_scroll / maximum
            rl.DrawRectangleRec((viewport.right - 3, y, 3, thumb), BLUE)

    def wrapped_height(self, text, size, width):
        lines = wrap_text(text, width, lambda token: self.measure(token, size))
        return len(lines) * (size + 4)

    def coordinate(self, pos):
        roof = getattr(self.world, "r48", False) and pos[0] == self.world.roof_floor
        floor = "Roof" if roof else f"F{pos[0]+1}"
        offset = int(self.r65)
        if self.r65 and pos in self.world.blueprint.exterior:
            floor = "Exterior"
        return f"{floor} R{pos[1] + offset} C{pos[2] + offset}"

    def draw_fleet_row(self, robot, x, top, width, height):
        chosen = self.selected_route_robot or (self.world.robots[0].id if self.world.robots else None)
        selected = chosen == robot.id
        hovered = Rect(x, top, width, height).contains(self.pointer())
        self.panel(x, top, width, height, (26, 55, 67, 255) if (selected or hovered) else PANEL2,
                   CYAN if selected else LINE, .11)
        if hovered and self.left_pressed():
            self.selected_route_robot = robot.id
        state_color = RED if robot.destroyed else AMBER if not robot.operational else CYAN if selected else MUTED
        self.txt(robot.id, x + 9, top + 5, 14, WHITE, bold=True)
        rl.DrawCircleV((x + 49, top + height / 2), 3, state_color)
        state = robot.state.replace("_", " ").title()
        limit = width - 215
        if self.measure(state, 13) > limit:
            state = wrap_text(state, limit - 9, lambda line: self.measure(line, 13))[0] + "..."
        self.txt(state, x + 58, top + 5, 13)
        primary, reserve = robot.power.percentages
        self.txt(f"{primary:.0f}% / {reserve:.0f}%", x + width - 150, top + 5, 12, MUTED)
        for index, percent in enumerate((primary, reserve)):
            left = x + width - 69 + index * 31
            rl.DrawRectangleRec((left, top + 12, 25, 3), LINE)
            rl.DrawRectangleRec((left, top + 12, 25 * min(1, percent / 100), 3),
                                TEAL if percent > 25 and robot.operational else AMBER)

    def draw_robot_card(self, robot, x, top, width, height):
        self.panel(x, top, width, height, PANEL2, LINE, 0.09)
        state_color = RED if robot.destroyed else AMBER if not robot.operational else WHITE
        state = robot.state.replace("_", " ").title() if self.r65 else robot.state
        self.txt(f"{robot.id}  /  {state}" if self.r65 else f"{robot.id}  {state}",
                 x + 10, top + 6, 15 if self.r65 else 16, state_color, bold=True,
                 width=width - 149 if self.r65 else None)
        battery = (f"P {robot.power.percentages[0]:.0f}% / R {robot.power.percentages[1]:.0f}%"
                   if self.field_mode else f"{int(robot.battery)}%")
        self.txt(battery, x + width - 10 - self.measure(battery, 16), top + 6, 16,
                 TEAL if robot.battery > 25 and robot.operational else AMBER)
        if self.r65:
            for index, percent in enumerate(robot.power.percentages):
                track_x = x + width - 114 + index * 54
                rl.DrawRectangleRounded((track_x, top + 29, 49, 4), .9, 4, LINE)
                if percent > 0:
                    charge = TEAL if percent > 25 and robot.operational else AMBER
                    rl.DrawRectangleRounded((track_x, top + 29, 49 * min(1, percent / 100), 4), .9, 4, charge)
        role = "Backup deployed" if robot.deployed else "Backup base" if robot.reserve else "Primary"
        if getattr(self.world, "r11", False) and robot.reserve:
            role = ("Backup unavailable" if not robot.operational or robot.withdrawn else
                    "Backup deployed" if robot.deployed else "Backup standby")
        site = ('Exterior' if robot.position in self.world.blueprint.exterior else 'Rooftop' if robot.position[0] == self.world.roof_floor else f'Floor {robot.position[0]+1}') if self.field_mode else f'Floor {robot.position[0]+1}'
        active = f" / {robot.power.active} battery" if self.field_mode and not self.r65 else ""
        self.txt(f"{role}  /  {site}{active}",
                 x + 10, top + 31, 14, MUTED, width=width - 20)
        task = self.world.tasks.get(robot.task)
        duty = task.id if task else f"Repair {robot.repair_target}" if robot.repair_target else "None"
        if self.field_mode:
            if robot.group:
                duty = "+".join(self.world.detected[key].id for key in robot.group)
            elif not task:
                duty = self.world.coordinator.floors.claims.get(robot.id, "None")
        destination = self.coordinate(robot.destination) if robot.destination else "None"
        if self.charge_mode and (request := self.world.service.requests.get(robot.id)):
            destination = (f"Dock {self.world.service.label(request.dock)}" if request.dock is not None
                           else f"Holding {self.coordinate(request.holding)}")
        if self.r65:
            hold = robot.route_block
            label = (hold["reason"] if hold else
                     f"{duty} to {destination}" if duty != "None" else robot.decision)
            label_width = width - 98
            first_line = wrap_text(label, label_width, lambda text: self.measure(text, 13))[0]
            self.txt(first_line + ("..." if first_line != label else ""), x + 10, top + 57, 13,
                     AMBER if hold else MUTED)
            if self.button("Graph", x + width - 77, top + 56, 66, 26,
                           hint="View this robot's search graph"):
                self.toggle_live_search(robot.id)
            return
        self.txt(f"Task {duty}   |   Destination {destination}", x + 10, top + 55, 14, MUTED, width=width - 20)
        floors = ", ".join(f"F{floor+1}" for floor in sorted(robot.floors))
        description = f"Assigned {floors}  /  {robot.decision}" if floors else robot.decision
        if self.field_mode and self.measure(description, 14) > width - 20:
            description = wrap_text(description, width - 35, lambda value: self.measure(value, 14))[0] + "..."
        self.txt(description, x + 10, top + 78, 14, BLUE, width=width - 20)
        if self.button("Graph" if self.r65 else "Details", x + width - 80, top + 94, 68, 23,
                       hint="View this robot's search graph" if self.r65 else "Inspect the unit's current plan"):
            if self.r65:
                self.open_algorithm_inspector(robot)
            else:
                self.robot_inspection = robot.id

    def draw_robot_inspection(self):
        robot = self.world.robots_by_id.get(self.robot_inspection)
        if robot is None:
            self.robot_inspection = None
            return
        self.drawing_setup = True
        rl.DrawRectangleRec((0, 0, self.layout.width, self.layout.height), (5, 10, 22, 183))
        team_policy = getattr(self.world, "r11", False)
        width, height = 510, 442 if self.charge_mode else 358 if team_policy else 286
        x, y = (self.layout.width - width) / 2, (self.layout.height - height) / 2
        self.panel(x, y, width, height, PANEL, BLUE)
        self.txt(f"{robot.id} decision inspection", x + 18, y + 14, 23, WHITE, bold=True)
        power = (f"Primary {robot.power.percentages[0]:.0f}% / Reserve {robot.power.percentages[1]:.0f}% / Using {robot.power.active}"
                 if self.field_mode else f"{robot.battery:.1f}% battery")
        self.txt(f"{robot.state}  /  {power}", x + 18, y + 52, 16, MUTED)
        z = y + 84
        if self.field_mode:
            site = "Exterior" if robot.position in self.world.blueprint.exterior else (
                "Rooftop" if robot.position[0] == self.world.roof_floor else f"Floor {robot.position[0] + 1}")
            _, row, col = robot.position
            self.txt(f"Position {site} / R{row} C{col}", x + 18, z, 15, MUTED, width=width - 36)
            z += 22
        if team_policy:
            floors = ", ".join(f"F{f+1}" for f in sorted(robot.initial_floors))
            role = "Support" if robot.reserve else "Designated"
            self.txt(f"{role} floor {floors}", x + 18, z, 15, BLUE, width=width - 36)
            z += 22
            duties = [room.name for room in self.world.rooms.values() if room.owner == robot.id]
            summary = ", ".join(duties) if duties else "Corridor inspection and rescue support"
            z += self.txt(summary, x + 18, z, 15, MUTED, width=width - 36) + 6
            if robot.deployment_reason:
                z += self.txt(robot.deployment_reason, x + 18, z, 14, AMBER, width=width - 36) + 6
        if self.charge_mode:
            service = self.world.service
            charge = service.view(robot)
            if charge:
                target = charge["slot"] or f"Holding {self.coordinate(charge['holding'])}"
                queue = f" / Queue #{charge['queue_position']}" if charge["queue_position"] else ""
                z += self.txt(f"{target}{queue} / Travel {charge['travel']} / Wait ~{charge['estimated_wait']} ticks",
                              x + 18,z,15,TEAL,width=width-36) + 5
                z += self.txt(f"Charge ~{charge['charge_ticks']} ticks / {robot.power.after_service:.1f}"
                              f" of {charge['target_usable']:.1f} usable energy",
                              x+18,z,15,MUTED,width=width-36)+7
            elif service.records[robot.id].visits:
                count = service.records[robot.id].visits
                z += self.txt(f"External energy received {robot.power.received:.1f} / {count} visits",
                              x+18,z,15,TEAL,width=width-36)+6
        z += self.txt(robot.decision, x + 18, z, 17, WHITE, width=width - 36)
        if robot.task:
            victim = self.world.tasks[robot.task]
            z += self.txt(f"{victim.id}  /  Urgency {victim.priority}  /  {victim.state.value}", x + 18, z + 6, 16, MUTED) + 6
        if robot.plan:
            z += self.txt(robot.plan.explanation(), x + 18, z + 6, 15, BLUE, width=width - 36) + 6
            if getattr(robot.plan, "charger", None):
                self.txt(f"Charger {self.coordinate(robot.plan.charger)} after escort", x + 18, z, 15, MUTED)
        if self.button("Close", x + width - 85, y + height - 42, 67, 29):
            self.robot_inspection = None
        self.drawing_setup = False

    def draw_task_card(self, task, x, top, width, height):
        self.panel(x, top, width, height, PANEL2, LINE, 0.09)
        color = RED if task.state == VictimState.UNREACHABLE else TEAL if task.state == VictimState.EVACUATED else WHITE
        self.txt(f"{task.id}  {task.state.value}", x + 10, top + 6, 16, color, bold=True)
        triage = ("Stable", "Urgent", "Critical")[task.priority - 1]
        owner = f"  /  {task.owner}" if task.owner else ""
        mobility = f" / {task.mobility}" if self.field_mode else ""
        position = ("External air safe base" if task.state == VictimState.EVACUATED_AIR else
                    "Aboard helicopter" if task.position is None else self.coordinate(task.position))
        self.txt(f"{triage}{mobility}  /  {position}{owner}", x + 10, top + 33, 14, MUTED, width=width - 20)
        if self.r62 and task.detected_at is not None:
            if self.button("Details", x + width - 77, top + 5, 67, 25,
                           hint="Open the observed rescue decision and timeline"):
                self.victim_inspection = task.id
                self.victim_scroll = 0
            explanation = self.world.rescue_explanation(task)
            self.txt(explanation["detail"], x+10, top+54, 12, AMBER, width=width-20)
        elif getattr(self.world,"r46",False) and task.detected_at is not None:
            status=self.world.rescue_status(task)
            self.txt(f"{status['phase']} / {status['reason']}",x+10,top+54,12,AMBER,width=width-20)

    def draw_victim_inspection(self):
        task = next((person for person in self.world.detected.values()
                     if person.id == self.victim_inspection), None)
        if task is None:
            self.victim_inspection = None
            return
        self.drawing_setup = True
        rl.DrawRectangleRec((0, 0, self.layout.width, self.layout.height), (5, 10, 22, 183))
        width, height = min(600, self.layout.width-32), min(640, self.layout.height-32)
        x, y = (self.layout.width-width)/2, (self.layout.height-height)/2
        self.panel(x, y, width, height, PANEL, BLUE)
        self.txt(f"{task.id} rescue details", x+18, y+14, 23, bold=True)
        if self.button("Close", x+width-87, y+11, 70, 30):
            self.victim_inspection = None
        data = self.world.rescue_explanation(task)
        location = ("External air safe base" if task.air_delivered_at is not None else
                    self.coordinate(task.position) if task.position is not None else "Aboard helicopter")
        rows = [(f"{location} / {task.mobility.title()} / Urgency {task.priority}", MUTED),
                (f"Discovered tick {task.detected_at} by {task.detecting_robot or 'sensor report'}"
                 f" / Assigned {task.owner or 'unassigned'}", WHITE),
                (f"{data['stage']} / {data['detail']}", AMBER),
                (f"Human route / {data['human_route'] or 'No confirmed itinerary in the current evidence'}", WHITE),
                (f"Observed deadline / {data['observed_hazard_deadline'] if data['observed_hazard_deadline'] is not None else 'none currently estimated'}", MUTED)]
        if data["latest_rejection"]:
            last = data["latest_rejection"]
            rows.append((f"Last rejection at tick {last['tick']} by {last['robot']} / {last['reason']}", AMBER))
        evaluations = sorted(data["candidate_reviews"].values(), key=lambda item: (-item["tick"], item["robot"]))
        if evaluations:
            bid = evaluations[0]
            needed = bid["energy_required"] if bid["energy_required"] is not None else bid["energy_lower_bound"]
            needed_label = f"{needed:.1f}" if needed is not None else "unestablished"
            rows.append((f"Latest bid {bid['robot']} / Energy needed {needed_label} / Available {bid['energy_available']:.1f}", MUTED))
        if air := data["aircraft"]:
            rows.append((f"Aircraft {air['state'].title()} / Pad {'available' if air['pad_available'] else 'unavailable'}", BLUE))
        if data["drainage_state"]:
            rows.append((f"Drainage {data['drainage_state']}", BLUE))
        if data["next_action"]:
            rows.append((f"Next / {data['next_action']}", TEAL))
        if data["final_delivery_tick"] is not None:
            rows.append((f"Final delivery at tick {data['final_delivery_tick']}", TEAL))
        rows.append((f"Rescue history / {len(data['previous_assignments'])} assignments", BLUE))
        rows.extend((f"Tick {item['tick']} / {item['event']}", WHITE) for item in data["history"])
        view = Rect(x+18, y+56, width-36, height-72)
        heights = [self.wrapped_height(text, 14, view.w-12)+6 for text, _ in rows]
        if view.contains(self.mouse_point()):
            self.victim_scroll -= rl.GetMouseWheelMove() * 34
        self.victim_scroll = min(max(0, self.victim_scroll), max(0, sum(heights)-view.h))
        self.scissor(view)
        top = view.y - self.victim_scroll
        for (text, color), row_height in zip(rows, heights):
            if top + row_height > view.y and top < view.bottom:
                self.txt(text, view.x, top, 14, color, width=view.w-12)
            top += row_height
        rl.EndScissorMode()
        self.drawing_setup = False

    def draw_victim_row(self, record, x, top, width, height):
        if hasattr(record, "verified"):
            self.panel(x, top, width, height, PANEL2, LINE, 0.09)
            self.txt(f"{record.name}   {record.state.value.replace('_',' ').title()}", x + 10, top + 6, 15,
                     TEAL if record.state == RoomState.CLEARED else WHITE, width=width - 20)
            self.txt(f"Observed {record.verified}/{len(record.cells)} cells / {record.owner or 'Unassigned'}",
                     x + 10, top + 29, 14, MUTED, width=width - 20)
            if self.world.r1:
                entry = "Entered" if record.first_entry is not None else "Entry pending"
                scan_text = "Interior scan pending" if record.needs_entry else "Interior scanned"
                self.txt(f"{entry} / {scan_text} / {record.pending} known unresolved",
                         x + 10, top + 48, 13, MUTED, width=width - 20)
                if record.reinspection_reason:
                    self.txt(record.reinspection_reason, x + 10, top + 65, 12, AMBER, width=width - 20)
            return
        if not isinstance(record, tuple):
            self.draw_task_card(record, x, top, width, height)
            return
        floor, detected, evacuated = record
        self.panel(x, top, width, height, PANEL2, LINE, 0.09)
        self.txt(f"Floor {floor + 1}   {detected} detected / {evacuated} evacuated", x + 10, top + 12, 15, MUTED)

    def draw_event_card(self, event, x, top, width, height):
        self.panel(x, top, width, height, PANEL2, LINE, 0.09)
        self.txt(f"Tick {event.tick}", x + 10, top + 6, 14, BLUE, bold=True)
        self.txt(event.message, x + 10, top + 27, 15, WHITE, width=width - 20)

    def draw_header(self):
        width = self.layout.width
        rl.DrawRectangleRec((0, 0, width, 65), PANEL)
        if self.r65:
            rl.DrawRectangleRec((0, 64, width, 1), c(CYAN, 115))
        draw_logo(16, 13, 39)
        self.txt("AEGIS", 67, 9, 28, bold=True)
        if width >= 800:
            self.txt("Disaster rescue simulator", 69, 40, 15, MUTED)
        if self.layout.mission_workspace:
            report = self.algorithm_inspector
            report_open = bool(report and report.open)
            saved = report_open and isinstance(report, SavedReportInspector)
            if report_open:
                self.drawing_setup = True
            try:
                if self.button("Simulation", 278, 17, 125, 34, not report_open and not self.live_search.visible):
                    if report_open:
                        report.close()
                    self.live_search.visible = False
                if self.button("Calculations", 416, 17, 133, 34, self.live_search.visible and not report_open):
                    self.toggle_live_search()
                if self.button("Saved reports", 562, 17, 135, 34, saved):
                    self.open_saved_reports()
            finally:
                if report_open:
                    self.drawing_setup = False
            if self.button("Mission setup", width - 318, 17, 130, 34):
                self.open_setup()
            if self.button("F11", width - 174, 17, 58, 34, hint="Toggle fullscreen"):
                self.fullscreen_requested = True
            if self.button("Exit", width - 68, 17, 52, 34, accent=RED):
                self.exit_requested = True
            return
        if self.layout.compact and self.button("Fleet", width - 253, 17, 70, 34, self.show_sidebar):
            self.show_sidebar = self.live_search.visible or not self.show_sidebar
            self.live_search.visible = False
            self.sidebar_scroll = 0
        setup_right = 260 if self.layout.compact else 184
        left = width - setup_right - 324
        if self.button("Automatic", left, 17, 91, 34, self.draft is None and self.world.custom is None,
                       hint="Use an automatically generated mission with reproducible placements."):
            if self.draft is not None:
                self.close_editor()
            elif self.world.custom is not None:
                self.start_mission(self.world.config)
        if self.button("Custom", left + 97, 17, 82, 34, self.draft is not None or self.world.custom is not None,
                       hint="Open custom scenario editing and JSON scenario slots."):
            self.open_editor()
        if self.button("Mission setup", width - setup_right - 132, 17, 132, 34):
            self.open_setup()
        label = "Window  F11" if self.fullscreen_view() else "Screen  F11"
        if self.button(label, width - 174, 17, 100, 34):
            self.fullscreen_requested = True
        if self.button("Exit", width - 68, 17, 52, 34, accent=RED):
            self.exit_requested = True

    def use_automatic(self):
        if self.draft is not None:
            self.close_editor()
        elif self.world.custom is not None:
            self.start_mission(self.world.config)

    def draw_mission_workspace(self):
        width = self.layout.width
        panel = Rect(16, 77, width - 32, 46)
        self.panel(panel.x, panel.y, panel.w, panel.h, PANEL, LINE, .09)
        self.txt("MISSION WORKSPACE", 29, 91, 15, bold=True)
        world = self.world
        custom = self.draft is not None or world.custom is not None
        self.selector("mode", "Custom" if custom else "Automatic", Rect(217, 84, 115, 31),
                      (("Automatic", not custom, self.use_automatic), ("Custom", custom, self.open_editor)))
        self.selector("hazard", world.scenario.value, Rect(346, 84, 128, 31),
                      ((choice.value, choice == world.scenario, lambda choice=choice: self.select_scenario(choice))
                       for choice in Scenario))
        self.selector("algorithm", world.algorithm.value, Rect(488, 84, 96, 31),
                      ((choice.value, choice == world.algorithm, lambda choice=choice: self.select_algorithm(choice))
                       for choice in Algorithm))
        tick = f"Tick {world.steps:,}"
        right = panel.right - 14
        self.txt(tick, right - self.measure(tick, 14), 92, 14)
        status = world.mission_state.title()
        color = AMBER if world.terminated else CYAN if world.running or world.complete else MUTED
        self.txt(status, right - 103 - self.measure(status, 14), 92, 14, color, bold=True)

    SETUP_FIELDS = (
        ("scenario", "Disaster", tuple(Scenario)), ("algorithm", "Navigation", tuple(Algorithm)),
        ("width", "Width (cells)", None), ("height", "Height (cells)", None),
        ("floors", "Floors", None), ("people", "Trapped people", None),
        ("primary", "Primary robots", None), ("backups", "Backup robots", None),
        ("severity", "Severity", (1, 2, 3)), ("speed", "Simulation speed", (1, 2, 3, 4, 5)),
        ("seed", "Random seed", None),
        ("reserve_energy", "Battery reserve (%)", None),
    )

    @property
    def setup_fields(self):
        if not self.field_mode:
            return self.SETUP_FIELDS
        if self.team_mode:
            fields = tuple((name, {"primary": "Manual primaries", "backups": "Manual backup total"}.get(name, label), choices)
                           for name, label, choices in self.SETUP_FIELDS if name != "reserve_energy")
            energy_fields = (
                ("charging_slots", "Exterior charging slots", None),
                ("charging_rate", "Energy per slot per tick", None),
                ("charge_resume_percent", "Resume usable energy (%)", None),
                ("energy_safety_margin", "Energy safety margin", None),
            ) if self.charge_mode else ()
            return fields + (
                ("fleet_profile", "Fleet profile", ("teams",) if self.policy in ("r45","r46","r47","r48","r49","r5","r6","r61","r62","r65") else ("teams", "manual")),
                ("backups_per_floor", "Team backups per floor", None),
                ("primary_capacity", "Primary battery capacity", None),
                ("reserve_capacity", "Reserve battery capacity", None),
                ("switch_threshold", "Switch threshold (%)", None),
                ("group_capacity", "Group capacity", None),
                ("rooftop_capacity", "Rooftop refuge capacity", None),
            ) + energy_fields + (self.AIR_SETUP_FIELDS if self.air_mode else ())
        fields = tuple((name, "Available primaries" if self.policy == "r1" and name == "primary" else label, options)
                       for name, label, options in self.SETUP_FIELDS if name != "reserve_energy")
        return fields + (
            ("automatic_fleet", "Fleet sizing", (True, False)), ("rooms_per_robot", "Rooms per robot", None),
            ("primary_capacity", "Primary battery capacity", None), ("reserve_capacity", "Reserve battery capacity", None),
            ("switch_threshold", "Switch threshold (%)", None), ("group_capacity", "Group capacity", None),
            ("rooftop_capacity", "Rooftop refuge capacity", None),
        )

    AIR_SETUP_FIELDS = (
        ("helicopter_enabled", "Helicopter service", (True, False)),
        ("helicopter_capacity", "Passenger seats", None),
        ("helicopter_arrival_ticks", "Dispatch and arrival (ticks)", None),
        ("helicopter_board_ticks", "Board per person (ticks)", None),
        ("helicopter_outbound_ticks", "Outbound flight (ticks)", None),
        ("helicopter_delivery_ticks", "Safe-base delivery (ticks)", None),
        ("helicopter_return_ticks", "Return after delivery (ticks)", None),
    )

    def visible_setup_fields(self):
        if not self.air_mode:
            return self.setup_fields
        return self.AIR_SETUP_FIELDS if self.air_setup_page else self.setup_fields[:-len(self.AIR_SETUP_FIELDS)]

    def team_fleet_label(self, config):
        layout = (frozenset(self.draft.layers["Wall"]), frozenset(self.draft.layers["Exit"])) if self.draft else None
        key = (config.building, config.fleet_profile, config.primary, config.backups,
               config.backups_per_floor, layout)
        if key not in self.sizing_cache:
            try:
                building = self.draft.building() if self.draft else MultiFloorBuilding(config.building)
                plan = floor_fleet(Blueprint(building), config)
                text = (f"{config.floors} occupied floors / "
                        f"{'3 primaries per floor' if config.fleet_profile == 'teams' else 'Experimental manual'}"
                        f" / {len(plan.primaries)} primary + {len(plan.backups)} backup = {len(plan.pads)} total")
            except ValueError as error:
                text = str(error)
            self.sizing_cache = {key: text}
        return self.sizing_cache[key]

    def setup_number_enabled(self, name):
        if not self.team_mode:
            return True
        team_profile = self.setup["fleet_profile"] == "teams"
        if name in ("primary", "backups"):
            return not team_profile
        return name != "backups_per_floor" or team_profile

    def sizing_label(self):
        if self.team_mode:
            try:
                names = ("width", "height", "floors", "primary", "backups", "backups_per_floor")
                values = {name: int(self.setup[name]) if self.setup[name] not in (None, "") else None
                          for name in names if self.setup_number_enabled(name)}
                return self.team_fleet_label(MissionConfig(**values, fleet_profile=self.setup["fleet_profile"]))
            except (ValueError, TypeError):
                return "Enter valid dimensions and fleet settings."
        try:
            ratio = int(self.setup["rooms_per_robot"])
            w, h, f = (int(self.setup[key]) for key in ("width", "height", "floors"))
            if not (12 <= w <= 32 and 12 <= h <= 32 and 1 <= f <= 5 and 1 <= ratio <= 12):
                return "Recommended fleet appears after entering valid dimensions and ratio."
            capacity = int(self.setup["primary"]) if self.policy == "r1" else 12
            if not 1 <= capacity <= 12:
                return "Enter 1–12 available primaries to size the fleet."
            layout = (frozenset(self.draft.layers["Wall"]), frozenset(self.draft.layers["Exit"])) if self.draft else None
            key = (w, h, f, ratio, capacity, layout)
            if key not in self.sizing_cache:
                cfg = MissionConfig(width=w, height=h, floors=f)
                building = self.draft.building() if self.draft else MultiFloorBuilding(cfg.building)
                self.sizing_cache = {key: recommendation(Blueprint(building), ratio, capacity)}
            floors = self.sizing_cache[key]
            return f"Recommended {sum(floors)} primaries  /  " + "  ".join(f"F{i+1}: {count}" for i,count in enumerate(floors))
        except (ValueError, TypeError):
            return "Recommended fleet appears after entering valid dimensions and ratio."

    def open_setup(self):
        self.air_setup_page = False
        settings = replace(self.draft.config if self.draft else self.world.config, speed=self.speed)
        if self.policy in ("r45","r46","r47","r48","r49","r5","r6","r61","r62","r65") and settings.fleet_profile != "teams":
            settings = replace(settings, fleet_profile="teams")
        if getattr(self.world, "r43", False) and settings.helicopter_capacity < MIN_PASSENGER_SEATS:
            settings = replace(settings, helicopter_capacity=MIN_PASSENGER_SEATS)
        self.setup = {name: getattr(settings, name) for name, _, _ in self.setup_fields}
        self.setup_focus = None
        self.setup_error = ""

    def apply_setup(self):
        try:
            values = dict(self.setup)
            for name, label, choices in self.setup_fields:
                if not choices:
                    if not self.setup_number_enabled(name):
                        values.pop(name)
                        continue
                    value = values[name]
                    if value is None or value == "":
                        if name not in {"people", "backups"}:
                            raise ValueError(f"Enter a whole number for {label.lower()}.")
                        values[name] = None
                    else:
                        try:
                            values[name] = int(value)
                        except (TypeError, ValueError):
                            raise ValueError(f"Enter a whole number for {label.lower()}.") from None
            if getattr(self.world, "r43", False) and values["helicopter_capacity"] < MIN_PASSENGER_SEATS:
                raise ValueError(f"Enter at least {MIN_PASSENGER_SEATS} passenger seats.")
            if self.team_mode:
                previous = self.draft.config if self.draft else self.world.config
                config = replace(previous, **values)
            else:
                config = MissionConfig(**values)
            if self.draft is not None:
                if self.team_mode:
                    floor_fleet(Blueprint(self.draft.building()), config)
                if config.building != self.draft.config.building:
                    raise ValueError("Set building dimensions in Automatic mode before opening a custom draft.")
                self.draft.config = config
            else:
                self.start_mission(config)
        except ValueError as error:
            self.setup_error = str(error)
            return
        self.setup = None
        self.toast("Custom settings updated" if self.draft else "Mission ready. Select Deploy or press Space.")

    def draw_setup(self):
        self.drawing_setup = True
        rl.DrawRectangleRec((0, 0, self.layout.width, self.layout.height), (5, 10, 22, 190))
        x = (self.layout.width - 640) / 2
        air_page = self.air_mode and self.air_setup_page
        height = (385 if air_page else
                  718 if self.charge_mode else 648 if self.field_mode else 566)
        y = (self.layout.height - height) / 2
        self.panel(x, y, 640, height, PANEL, BLUE, 0.03)
        self.txt("Mission setup", x + 22, y + 17, 25, bold=True)
        action = "Apply updates this draft." if self.draft else "Apply starts a new mission."
        self.txt(f"{action} Tab moves fields. Delete clears a number.", x + 23, y + 50, 16, MUTED)
        for index, (name, label, choices) in enumerate(self.visible_setup_fields()):
            left = x + 23 + 303 * (index % 2)
            spacing = 57 if air_page else 48 if self.charge_mode else 53 if self.field_mode else 59
            top = y + (72 if self.field_mode else 91) + spacing * (index // 2)
            value = self.setup[name]
            self.txt(label, left, top, 15, MUTED)
            if choices:
                center = choices.index(value)
                labels = ("Low", "Moderate", "High")
                shown = (("Automatic" if value else "Manual") if name == "automatic_fleet" else
                         ("Three per floor" if value == "teams" else "Experimental manual") if name == "fleet_profile" else
                         ("Enabled" if value else "Disabled") if name == "helicopter_enabled" else
                         labels[center] if name == "severity" else f"{value}x" if name == "speed" else value.value)
                self.panel(left + 38, top + 17, 209, 28, PANEL2)
                self.txt(shown, left + 143 - self.measure(shown, 16) / 2, top + 22, 16)
                if self.button("<", left, top + 17, 32, 28, hint=f"Previous {label.lower()} option."):
                    self.setup[name] = choices[(center - 1) % len(choices)]
                if self.button(">", left + 253, top + 17, 32, 28, hint=f"Next {label.lower()} option."):
                    self.setup[name] = choices[(center + 1) % len(choices)]
            else:
                self.draw_setup_number(name, value, left, top + 17)
        hint = "One aircraft serves the designated roof pad." if air_page else self.sizing_label() if self.field_mode else "Empty: two people per floor and at least one backup per floor."
        self.txt(self.setup_error or hint, x + 22, y + (305 if air_page else 630 if self.charge_mode else 562 if self.field_mode else 450),
                 16, RED if self.setup_error else MUTED, width=596)
        if self.air_mode and self.button("Mission settings" if air_page else "Aircraft settings", x + 22, y + height - 51, 147, 34):
            self.air_setup_page = not air_page
            self.setup_focus = None
        if self.button("Cancel", x + 385, y + height - 51, 83, 34):
            self.setup = None
        if self.button("Apply settings", x + 481, y + height - 51, 136, 34, active=True):
            self.apply_setup()
        self.drawing_setup = False

    def draw_setup_number(self, name, value, x, y):
        enabled = self.setup_number_enabled(name)
        active = enabled and self.setup_focus == name
        field = Rect(x, y, 285, 28)
        if enabled and field.contains(self.pointer()) and rl.IsMouseButtonPressed(0):
            self.setup_focus = name
            active = True
        self.panel(x, y, field.w, field.h, PANEL2, BLUE if active else LINE, 0.1)
        automatic = value is None or value == ""
        floors = str(self.setup.get("floors", ""))
        primary = str(self.setup.get("primary", ""))
        if name == "people" and floors.isdecimal():
            source = f"Automatic   {2 * int(floors)} people"
        elif name == "backups" and floors.isdecimal() and primary.isdecimal():
            source = f"Automatic   {min(3, int(floors)) if self.field_mode else max(int(floors), int(primary))} backups"
        else:
            source = "Enter value"
        self.txt(source if automatic else str(value), x + 10, y + 5, 16, MUTED if automatic or not enabled else WHITE)
        if active and int(self.elapsed * 2) % 2:
            cursor_x = x + 10 + (0 if automatic else self.measure(str(value), 16))
            rl.DrawLineEx((cursor_x, y + 6), (cursor_x, y + 23), 1, BLUE)

    def handle_setup_input(self):
        if rl.IsKeyPressed(rl.KEY_ESCAPE):
            self.setup = None
        elif rl.IsKeyPressed(rl.KEY_ENTER):
            self.apply_setup()
        elif rl.IsKeyPressed(rl.KEY_TAB):
            names = [name for name, _, choices in self.visible_setup_fields() if not choices and self.setup_number_enabled(name)]
            current = names.index(self.setup_focus) if self.setup_focus in names else -1
            self.setup_focus = names[(current + 1) % len(names)]
        elif self.setup_focus and self.setup_number_enabled(self.setup_focus):
            name = self.setup_focus
            value = str(self.setup[name] if self.setup[name] is not None else "")
            if rl.IsKeyPressed(rl.KEY_BACKSPACE) or rl.IsKeyPressedRepeat(rl.KEY_BACKSPACE):
                value = value[:-1]
            if rl.IsKeyPressed(rl.KEY_DELETE) or (rl.IsKeyDown(rl.KEY_LEFT_CONTROL) and rl.IsKeyPressed(rl.KEY_A)):
                value = ""
            character = rl.GetCharPressed()
            while character:
                if 48 <= character <= 57 and len(value) < 10:
                    value += chr(character)
                character = rl.GetCharPressed()
            self.setup[name] = value

    def draw_footer(self):
        if self.layout.mission_workspace:
            self.draw_transport()
            return
        y = self.layout.height - 31
        if self.r65:
            width = self.layout.width - 32
            delivered = len(self.world.completed_people)
            total = self.world.expected_victims
            self.panel(16, y - 7, width, 29, PANEL, LINE, .21)
            self.txt("Evacuation", 27, y, 14, WHITE, bold=True)
            track = min(210, width * .21)
            rl.DrawRectangleRounded((122, y + 4, track, 7), .86, 4, LINE)
            if total and delivered:
                rl.DrawRectangleRounded((122, y + 4, track * min(1, delivered / total), 7), .86, 4, TEAL)
            self.txt(f"{delivered}/{total} delivered", 133 + track, y, 13, MUTED)
            if time.monotonic() < self.message_until:
                self.txt(self.message, 246 + track, y, 13, self.message_color, width=width - track - 247)
            return
        if time.monotonic() < self.message_until:
            self.txt(self.message, 17, y, 15, self.message_color, width=self.layout.width - 34)
        else:
            self.txt("Space deploy/pause   T single step   F1-F5 floor   M edit   L LiDAR   P routes   F fog   H hazards   Wheel zoom   Right-drag pan",
                     17, y, 14, MUTED)

    def draw_transport(self):
        world = self.world
        y = self.layout.height - 47
        self.panel(0, y - 8, self.layout.width, 55, PANEL, LINE)
        finished = world.complete or world.terminated
        action = ("Deploy mission" if self.draft is not None or self.deployed_world is not world
                  else "Mission ended" if finished else "Pause" if world.running else "Resume")
        if self.button(action, 20, y, 180, 34, True, CYAN,
                       enabled=not finished or self.draft is not None,
                       icon="pause" if world.running else "play"):
            self.deploy()
        step = self.step_control()
        unavailable = self.step_unavailable()
        self.button("Single step", step.x, step.y, step.w, step.h, enabled=not unavailable,
                    hint=unavailable or "Advance one completed tick")
        if self.button("Stop", 339, y, 82, 34, accent=RED,
                       enabled=self.deployed_world is world and not finished, icon="stop"):
            world.cancel()
        self.txt("Speed", 447, y + 8, 15, MUTED)
        self.selector("speed", f"{self.speed}x", Rect(501, y, 70, 34),
                      ((f"{speed}x", speed == self.speed, lambda speed=speed: setattr(self, "speed", speed))
                       for speed in range(1, 6)))
        if self.button("Reset", 602, y, 87, 34, enabled=self.draft is None):
            self.reset()
        if self.button("Export", 704, y, 96, 34, enabled=self.draft is None):
            self.export()
        if time.monotonic() < self.message_until:
            self.txt(self.message, 825, y + 8, 13, self.message_color, width=self.layout.width - 849)

    def map_viewport_controls(self):
        canvas = self.layout.canvas
        y = canvas.bottom - 34
        return Rect(canvas.x + 11, y, 88, 27), Rect(canvas.right - 125, y, 114, 27)

    def draw_map_viewport_controls(self, *, interactive=True):
        legend, zoom = self.map_viewport_controls()
        if self.world.hydraulics is not None and self.button(
                "Depth key", legend.x, legend.y, legend.w, legend.h, self.show_map_legend,
                interactive=interactive, hint="Show water depth by floor"):
            self.show_map_legend = not self.show_map_legend
        for index, (label, change, hint) in enumerate((("-", -1, "Zoom out"), ("+", 1, "Zoom in"),
                                                       ("Fit", 0, "Fit building to map"))):
            if self.button(label, zoom.x + 38 * index, zoom.y, 36, zoom.h,
                           interactive=interactive, hint=hint):
                if change:
                    b = self.building
                    point = self.project((b.width / 2, b.height / 2), self.selected_floor)
                    self.camera.wheel(change, point, self.selected_floor, b.width, b.height)
                else:
                    self.reset_camera()

    def reset(self):
        self.restart_scenario(self.world.scenario)

    def select_algorithm(self, algorithm):
        if algorithm != self.world.algorithm:
            self.world.set_algorithm(algorithm)
            self.refresh_building_route()
            self.toast(f"Navigation algorithm: {algorithm.value}")

    def select_scenario(self, scenario):
        if scenario != self.world.scenario:
            self.restart_scenario(scenario)

    def restart_scenario(self, scenario):
        if self.draft is not None:
            self.draft.config = replace(self.draft.config, scenario=scenario)
            return
        config = replace(self.world.config, scenario=scenario, speed=self.speed)
        if self.world.custom is not None:
            revised = self.draft_class(config, self.world.custom.layers)
            if self.air_mode:
                revised.schema_version = self.world.custom.schema_version
            replacement = self.new_world(custom=revised)
            self.world = replacement
            self.sync_motion()
            self.refresh_building_route()
            self.toast(f"Custom {scenario.value.lower()} scenario reset")
            return
        previous = self.building
        building = MultiFloorBuilding(config.building)
        building.dynamic_obstacles.update(previous.dynamic_obstacles)
        building.blocked_stairs.update(previous.blocked_stairs)
        building.closed_exits.update(previous.closed_exits)
        building.hazard_severity.update(previous.hazard_severity)
        building.congestion_costs.update(previous.congestion_costs)
        building.rebuild_graph()
        try:
            replacement = self.new_world(config, building=building)
        except ValueError as error:
            self.toast(error)
            return
        self.world = replacement
        self.sync_motion()
        self.refresh_building_route()
        self.sidebar_scroll = 0
        self.toast(f"{scenario.value} scenario ready to deploy")

    def sync_motion(self):
        self.algorithm_inspector = None
        self.live_search.bind(self.world)
        self.step_requested = None
        self._queued_tick = None
        self._hydraulic_cache_key = None
        self.deployed_world = self.world if self.world.running or self.world.steps else None
        self.prev_positions = list(self.world.robot_positions)
        self.accumulator = 0
        self.anim_t = 1

    def export(self):
        try:
            if self.r65:
                world = self.world
                path = export_mission(world, self.graph_directory / "exports")
                if (world.search_graphs.latest or world.search_graphs.travel or world.terminated
                        or recorded_calculation(world)):
                    export_route_report(world, self.graph_directory)
                if world.search_graphs.latest:
                    world.search_graphs.export(self.graph_directory)
            else:
                self.world.config = replace(self.world.config, speed=self.speed)
                path = export_mission(self.world)
        except (OSError, ValueError) as error:
            self.toast(f"Export failed: {error}", error=True)
            return
        self.toast(f"Saved {path.resolve()} and matching CSV tables")

    def toast(self, value, *, error=False):
        self.message = value
        self.message_color = RED if error else TEAL
        self.message_until = time.monotonic()+3.0

    def reset_camera(self):
        self.dragging = False
        self.camera.anchor = None
        self.fit_building()

    def fullscreen_view(self):
        if self._composited_window:
            return rl.IsWindowState(rl.FLAG_BORDERLESS_WINDOWED_MODE)
        return rl.IsWindowFullscreen()

    def toggle_fullscreen(self):
        was_fullscreen = self.fullscreen_view()
        if not was_fullscreen:
            self.windowed_size = rl.GetRenderWidth(), rl.GetRenderHeight()
        if self._composited_window:
            rl.ToggleBorderlessWindowed()
        else:
            rl.ToggleFullscreen()
        if was_fullscreen:
            width, height = self.windowed_size
            rl.SetWindowSize(width, height)
            self.update_window_limits()
            monitor = rl.GetCurrentMonitor()
            position = rl.GetMonitorPosition(monitor)
            rl.SetWindowPosition(int(position.x + (rl.GetMonitorWidth(monitor) - width) / 2),
                                 int(position.y + (rl.GetMonitorHeight(monitor) - height) / 2))
        self.update_layout()

    @staticmethod
    def update_window_limits():
        scale = rl.GetWindowScaleDPI()
        rl.SetWindowMinSize(round(720 * scale.x), round(480 * scale.y))

    def update_layout(self):
        rw, rh = rl.GetRenderWidth(), rl.GetRenderHeight()
        sw, sh = rl.GetScreenWidth(), rl.GetScreenHeight()
        if min(rw, rh, sw, sh) <= 0:
            return
        self.pixel_ratio = rw / sw, rh / sh
        self.screen_size = sw, sh
        top = (248 if self.show_map_tools else 174) if self.r65 and self.draft is None else 238
        if self.render_size != (rw, rh) or self.layout.canvas_setting != top:
            self.render_size = rw, rh
            self.layout = Layout(rw, rh, canvas_top=top, operations=self.r65)
            self.control_menu = None
            self.fit_building()

    def handle_input(self, dt):
        if self.fullscreen_requested or self.key_pressed(rl.KEY_F11):
            self.fullscreen_requested = False
            self.toggle_fullscreen()
        if self.control_menu is not None:
            if self.key_pressed(rl.KEY_ESCAPE):
                self.control_menu = None
            return True
        if self.setup is not None:
            self.handle_setup_input()
            return True
        if self.algorithm_inspector and self.algorithm_inspector.open:
            self.algorithm_inspector.handle(self)
            return True
        if self.victim_inspection:
            if self.key_pressed(rl.KEY_ESCAPE):
                self.victim_inspection = None
            return True
        if self.robot_inspection:
            if self.key_pressed(rl.KEY_ESCAPE):
                self.robot_inspection = None
            return True
        if self.key_pressed(rl.KEY_ESCAPE):
            if self.draft is not None:
                self.close_editor()
                return True
            if self.live_search.visible:
                if self.live_search.expanded:
                    self.live_search.expanded = False
                else:
                    self.live_search.visible = False
                return True
            return False
        if self.draft is not None and self.key_pressed(rl.KEY_SPACE):
            self.deploy_custom()
            return True
        if self.key_pressed(rl.KEY_SPACE):
            self.deploy()
        if self.r62 and self.draft is None and self.key_pressed(rl.KEY_I):
            if self.r65:
                self.toggle_live_search()
            else:
                self.open_algorithm_inspector()
            return True
        if self.draft is None and self.key_pressed(rl.KEY_R): self.reset()
        area = self.step_control()
        if self.key_pressed(rl.KEY_T) or (area is not None and area.contains(self._deferred_click or self.mouse_point())
                                        and self.left_pressed()):
            self.request_step()
        if self.draft is None and self.key_pressed(rl.KEY_E): self.export()
        if self.key_pressed(rl.KEY_G): self.inspect_truth = not self.inspect_truth
        if self.key_pressed(rl.KEY_L): self.show_lidar = not self.show_lidar
        if self.key_pressed(rl.KEY_P):
            self.show_paths = not self.show_paths
            if self.show_paths:
                self.refresh_building_route()
        if self.key_pressed(rl.KEY_F): self.show_fog = not self.show_fog
        if self.key_pressed(rl.KEY_H): self.show_heatmap = not self.show_heatmap
        if self.key_pressed(rl.KEY_M): self.edit_mode = not self.edit_mode
        if self.key_pressed(rl.KEY_EQUAL): self.speed = min(5, self.speed + 1)
        if self.key_pressed(rl.KEY_MINUS): self.speed = max(1, self.speed - 1)
        for floor in range(self.floor_count):
            if self.key_pressed(getattr(rl, f"KEY_F{floor+1}")):
                self.focus_floor(floor)

        point = self.pointer()
        panel_open = self.layout.compact and self.show_sidebar and not self.live_search.visible
        within = self.layout.canvas.contains(point) and not panel_open and not self.live_search.reviewing(self.world)
        if within and self.layout.mission_workspace and self.draft is None:
            legend, zoom = self.map_viewport_controls()
            within = not (zoom.contains(point) or self.world.hydraulics is not None and legend.contains(point))
        b = self.building
        wheel = self.wheel_delta()
        if within and wheel:
            if not self.r65 and self.camera.mode == ViewMode.FIT:
                self.camera.mode = ViewMode.EXPLODED
            floor = self.selected_floor
            if self.r65:
                if cell := self.overview_cell(point):
                    floor = cell[0]
            else:
                for candidate in self.camera.floors(self.floor_count, self.selected_floor):
                    if self.camera.bounds(b.width, b.height, candidate).contains(point):
                        floor = candidate
                        break
            self.camera.wheel(wheel, point, floor, b.width, b.height)
        if within and rl.IsMouseButtonPressed(1):
            if not self.r65 and self.camera.mode == ViewMode.FIT:
                self.camera.mode = ViewMode.EXPLODED
            self.dragging = True
            self.drag_pos = point
        if not rl.IsMouseButtonDown(1):
            self.dragging = False
        if self.dragging:
            self.camera.pan(point[0] - self.drag_pos[0], point[1] - self.drag_pos[1])
            self.drag_pos = point
        self.camera.animate(dt)
        if within and (self.edit_mode or self.draft is not None) and self.left_pressed():
            if self.r65:
                loc = self.overview_cell(point)
                if loc is None:
                    return True
            else:
                col, row = (math.floor(a) for a in self.camera.unproject(point, self.selected_floor, b.width, b.height))
                loc = (self.selected_floor, row, col)
            if self.draft is not None:
                self.edit_custom_tile(loc)
            else:
                self.edit_tile(loc)
        elif within and self.r65 and self.left_pressed():
            self.select_map_item(point)
        return True

    def select_map_item(self, point):
        world = self.world
        floors = self.camera.floors(self.floor_count, self.selected_floor)
        candidates = []
        zoom = max(.33, min(1.5, self.view.zoom))

        def consider(kind, item, floor, row, col, offset):
            if floor not in floors:
                return
            x, y = self.project((col+.5, row+.5), floor)
            distance = (x-point[0])**2 + (y-offset-point[1])**2
            if distance <= max(8, 15*zoom)**2:
                candidates.append((distance, -floor, kind, item.id))

        motion = smoothstep(self.anim_t)
        for index, robot in enumerate(world.robots):
            floor, row, col = robot.position
            last = self.prev_positions[index] if index < len(self.prev_positions) else robot.home
            if last[0] == floor:
                row = last[1] + (row-last[1])*motion
                col = last[2] + (col-last[2])*motion
            consider("robot", robot, floor, row, col, 8*zoom)
        for robot in world.reserves:
            if not robot.deployed:
                consider("robot", robot, *robot.position, 9*zoom)
        for task in world.detected.values():
            if task.position is not None and task.state not in (VictimState.EVACUATED, VictimState.EVACUATED_AIR):
                floor, row, col = self.victim_frame(task)
                offset = .32 if task.state == VictimState.ESCORTING else .05
                consider("victim", task, floor, row, col+offset, 10*max(.46, zoom))

        if candidates:
            _, negative_floor, kind, identity = min(candidates)
            self.selected_floor = -negative_floor
            self.sidebar_scroll = 0
            if kind == "robot":
                self.selected_route_robot = identity
                self.dashboard_tab = "Fleet"
                robot = world.robots_by_id[identity]
                self.toast(f"{identity} selected / {robot.state}")
            else:
                self.dashboard_tab = "Victims"
                self.victim_inspection = identity
                self.victim_scroll = 0
            return
        cell = self.overview_cell(point)
        if cell is not None:
            if cell in world.blueprint.doors:
                reason = world.blockage_reason(cell)
                self.selected_floor = cell[0]
                status = reason or "Open"
                self.toast(f"Door {self.coordinate(cell)} / {status}")
                return
            label = world.coordinator.floors.graph.labels.get(cell)
            if label and label[0] == "room":
                room = world.rooms[label[1]]
                self.selected_floor = cell[0]
                self.dashboard_tab = "Rooms"
                self.sidebar_scroll = 0
                self.toast(f"{room.name} / {room.state.value}")

    def open_editor(self):
        if self.draft is not None:
            return
        self.world.running = False
        if self.world.custom is not None:
            self.draft = self.draft_class(self.world.config, self.world.custom.layers)
            if self.air_mode:
                self.draft.schema_version = self.world.custom.schema_version
        else:
            template = self.new_world(self.world.config)
            self.draft = self.draft_class.from_mission(template)
        self.refresh_editor()
        self.toast("Custom layout ready. Select a tool, then click a floor tile.")

    def close_editor(self):
        self.draft = self.editor_preview = self.editor_selection = None
        self.selected_floor = min(self.selected_floor, self.floor_count - 1)
        self.fit_building()
        self.refresh_building_route()

    def update_editor_preview(self):
        if self.air_mode:
            self.draft.upgrade_roof_layout()
        self.editor_preview = self.draft.building()
        if self.air_mode:
            self.editor_roof = Blueprint(self.editor_preview, air_layout=True)

    def refresh_editor(self):
        self.update_editor_preview()
        self.selected_floor = min(self.selected_floor, self.floor_count - 1)
        self.fit_building()

    def edit_custom_tile(self, loc):
        tool = self.editor_tools[self.editor_tool]
        if self.editor_action == "Move" and self.editor_selection is None:
            if loc in self.draft.layers[tool]:
                self.editor_selection = loc
                self.toast(f"Selected {tool.lower()}. Click its destination.")
            return False
        try:
            self.draft.edit(tool, loc, remove=self.editor_action == "Remove", move_from=self.editor_selection)
            self.editor_selection = None
            self.update_editor_preview()
            return True
        except ValueError as error:
            self.toast(str(error), error=True)
            return False

    def deploy_custom(self):
        try:
            world = self.new_world(custom=self.draft)
        except ValueError as error:
            self.toast(str(error), error=True)
            return
        self.world = world
        self.speed = world.config.speed
        self.close_editor()
        self.sync_motion()
        self.deploy()

    def editor_file(self, loading=False):
        path = self.scenario_directory / f"mission-{self.scenario_slot}.json"
        try:
            if loading:
                draft = self.draft_class.load(path)
                self.draft = draft
                self.editor_selection = None
                self.refresh_editor()
            else:
                if self.air_mode:
                    self.draft.save(path, version=4)
                elif self.charge_mode:
                    self.draft.save(path, version=3)
                else:
                    self.draft.save(path)
            message = f"{'Loaded' if loading else 'Saved'} {path.resolve()}"
            if loading and getattr(self.draft, "migrated", False):
                message += " (legacy scenario migrated)"
            self.toast(message)
        except (OSError, ValueError, TypeError) as error:
            self.toast(f"{'Load' if loading else 'Save'} failed: {error}", error=True)

    def edit_tile(self, loc):
        if self.door_mode:
            try:
                opened = self.world.toggle_door(loc)
            except ValueError as error:
                self.toast(str(error), error=True)
                return False
            self.toast(f"Door {'opened' if opened else 'closed'} at {self.coordinate(loc)}")
            self.refresh_building_route()
            return True
        b = self.building
        if loc not in b.walkable:
            return False
        if (any(loc in (robot.position, robot.home) for robot in self.world.fleet)
                or any(loc == task.position for task in self.world.tasks.values() if task.state != VictimState.EVACUATED)):
            self.toast("That tile is occupied or reserved by the mission", error=True)
            return False
        if any(loc[1:] == landings.get(loc[0]) for landings in b.stair_landings.values()):
            self.toast("Use the staircase controls to change a shaft", error=True)
            return False
        if loc in b.structural_damage or loc in b.charging_stations:
            self.toast("Structural damage is protected" if self.field_mode else "Structural damage and charging stations are protected", error=True)
            return False
        if loc in b.exits:
            opening = loc in b.closed_exits
            b.set_exit_open(loc, opening)
            self.toast(f"Exit {'opened' if opening else 'closed'} at {self.coordinate(loc)}")
        else:
            blocked = loc not in b.dynamic_obstacles
            b.set_obstacle(loc, blocked)
            self.toast(f"{'Placed' if blocked else 'Removed'} rubble at {self.coordinate(loc)}")
        self.world.invalidate_routes()
        self.refresh_building_route()
        return True

    def _draw_scene(self, part=None):
        if part is None:
            rl.ClearBackground(BG)
        self.hovered_help = None

        rl.BeginMode2D(
            ((0.0, 0.0), (0.0, 0.0), 0.0, self.layout.scale)
        )

        try:
            if part is None:
                self.draw_header()
            if self.r65 and part != "map":
                self.draw_workspace_rail(part)
                if self.layout.mission_workspace:
                    self.draw_mission_workspace()
            review = self.live_search.reviewing(self.world) and self.draft is None
            if part != "dashboard" and not review and not (self.r65 and self.algorithm_inspector and self.algorithm_inspector.open):
                self.draw_map(part)
            if part == "map":
                return

            if not (
                self.algorithm_inspector
                and self.algorithm_inspector.open
            ):
                self.draw_dashboard()

            if part is None or self.r65:
                self.draw_footer()

            self.draw_control_menu()

            if self.setup is not None:
                self.draw_setup()

            if self.robot_inspection is not None:
                self.draw_robot_inspection()

            if self.victim_inspection is not None:
                self.draw_victim_inspection()

            if self.algorithm_inspector and self.algorithm_inspector.open:
                self.drawing_setup = True
                try:
                    self.algorithm_inspector.draw(self)
                finally:
                    self.drawing_setup = False

            self.draw_tooltip()

        finally:
            rl.EndMode2D()

    def run(self):
        original_switch = sys.getswitchinterval()
        restore_priority = None
        restore_process = None
        restore_scheduler = None
        flags = rl.FLAG_WINDOW_RESIZABLE | rl.FLAG_WINDOW_HIGHDPI
        if not self._composited_window:
            flags |= rl.FLAG_VSYNC_HINT
        if not self.r65:
            flags |= rl.FLAG_MSAA_4X_HINT
        # The R65 scene is already rasterized when it reaches the window buffer.
        rl.SetConfigFlags(flags)

        rl.InitWindow(
            W, H,
            b"AEGIS - Autonomous Multi-Floor Disaster Rescue & Evacuation Simulator"
        )

        try:
            monitor = rl.GetCurrentMonitor()
            monitor_w = rl.GetMonitorWidth(monitor)
            monitor_h = rl.GetMonitorHeight(monitor)

            dpi = rl.GetWindowScaleDPI()

            self.windowed_size = (
                min(round(W * dpi.x), round(monitor_w * 0.88)),
                min(round(H * dpi.y), round(monitor_h * 0.84))
            )

            self.update_window_limits()
            # The Windows compositor owns display sync. Exclusive OpenGL
            # swapping can block the window thread across several refreshes.
            if self._composited_window:
                rl.ToggleBorderlessWindowed()
            else:
                rl.SetWindowSize(monitor_w, monitor_h)
                rl.ToggleFullscreen()
            rl.SetExitKey(0)

            install_window_icon()
            self.load_fonts()

            if self.r61:
                self.load_block_sprites()
            if self.r65:
                stroke = rl.GenImageColor(1, 16, (255, 255, 255, 0))
                try:
                    for row, alpha in enumerate((0, 30, 110, 196, 248, 255, 255, 255,
                                                  255, 255, 255, 248, 196, 110, 30, 0)):
                        rl.ImageDrawPixel(rl.ffi.addressof(stroke), 0, row, (255, 255, 255, alpha))
                    texture = rl.LoadTextureFromImage(stroke)
                    if rl.IsTextureValid(texture):
                        self._map_stroke = texture
                        rl.SetTextureFilter(texture, rl.TEXTURE_FILTER_BILINEAR)
                finally:
                    rl.UnloadImage(stroke)
                self.load_robot_sprites()
                self.fire_sprites = FireSprites()
                self.wall_batches = WallBatches(self.block_sprites, self.view.tile_width, self.view.tile_height)
                shader = rl.LoadShaderFromMemory(rl.ffi.NULL, FIELD_MOTION_SHADER)
                if rl.IsShaderValid(shader) and shader.id != rl.rlGetShaderIdDefault():
                    self._motion_shader = shader
                    self._motion_uniforms = tuple(rl.GetShaderLocation(shader, name) for name in
                                                  (b"motionFrame", b"motionTime"))
            if self.field_mode:
                shader = rl.LoadShaderFromMemory(rl.ffi.NULL, FIELD_DECK_SHADER)
                if rl.IsShaderValid(shader) and shader.id != rl.rlGetShaderIdDefault():
                    self._deck_shader = shader
                    self._deck_uniforms = tuple(rl.GetShaderLocation(shader, name) for name in
                                                 (b"sceneTime", b"gridOpacity", b"waterLevel", b"wetBounds", b"deckInset"))

            if not self._composited_window:
                rl.SetTargetFPS(60)
            else:
                from aegis_ui_windows_presenter import WindowsPresenter

                try:
                    hwnd = int(rl.ffi.cast("uintptr_t", rl.GetWindowHandle()))
                    self._windows_presenter = WindowsPresenter(hwnd, rl.GetRenderWidth(), rl.GetRenderHeight())
                except (OSError, AttributeError) as error:
                    rl.TraceLog(rl.LOG_WARNING, b"DirectComposition unavailable: %s",
                                rl.ffi.new("char[]", str(error).encode("utf-8")))
            self.update_layout()

            if self.r65:
                # Avoid delaying input and native draw calls behind a full worker timeslice.
                sys.setswitchinterval(.001)
                restore_priority = _prefer_window_thread()
                if self._windows_presenter is not None:
                    restore_process = _prefer_game_process()
                    restore_scheduler = _use_game_scheduler()
                self._tick_runner = ThreadPoolExecutor(
                    max_workers=1,
                    thread_name_prefix="aegis-mission"
                )

            last_update = time.monotonic()
            while not rl.WindowShouldClose() and not self.exit_requested:

                if self._queued_tick is not None:
                    self._submit_tick()
                if (self._tick_runner is not None and self.world is not self._prepared_flood_world
                        and self.world.flood_emergency and self.world.steps == 0 and self._tick_job is None):
                    self._prepared_flood_world = self.world
                    self._tick_runner.submit(self.world.prepare_flood_navigation)
                if self._tick_job is not None:
                    if not self._tick_job.done():
                        self._busy_frame()
                        continue

                    self._accept_tick()

                    if self.exit_requested:
                        break

                dt = self._display_delta()
                self.elapsed += dt
                now = time.monotonic()
                schedule_dt = min(now - last_update, self.interval) if self.r65 else dt
                last_update = now

                self.update_layout()
                self._frame_pointer = self.mouse_point()
                if self.r65:
                    key = rl.GetKeyPressed()
                    while key:
                        self._deferred_keys.add(key)
                        key = rl.GetKeyPressed()

                if not self.handle_input(dt):
                    break

                self.update_simulation(dt, schedule_dt=schedule_dt)
                self._maintain_live_gc()

                if self._queued_tick is not None and schedule_dt >= self.interval:
                    # After an overrun we may immediately start the next tick.
                    # Show the newly committed positions and water in its snapshot.
                    self.anim_t = 1.0
                rl.BeginDrawing()

                try:
                    if self.r65:
                        self._paint_live_frame(now)
                    else:
                        self._draw_scene()

                finally:
                    self._finish_frame()
                    self._deferred_keys.clear()
                    self._deferred_click = None
                    self._deferred_wheel = 0.0

            self._queued_tick = None
            if self._tick_job is not None:
                # A native window close can arrive while the worker owns the mission.
                self._accept_tick()

        finally:
            if isinstance(self.algorithm_inspector, SavedReportInspector):
                self.algorithm_inspector.close(wait=True)
            self._close_windows_presenter()
            if self._tick_runner is not None:
                self._tick_runner.shutdown(wait=True)
                self._tick_runner = None
            if self.r65:
                sys.setswitchinterval(original_switch)
            self._restore_live_gc()
            if restore_scheduler is not None:
                leave, handle = restore_scheduler
                leave(handle)
            if restore_priority is not None:
                set_priority, thread, previous = restore_priority
                set_priority(thread, previous)
            if restore_process is not None:
                set_class, process, previous = restore_process
                set_class(process, previous)

            if self._frozen_frame is not None:
                rl.UnloadRenderTexture(self._frozen_frame)
                self._frozen_frame = None
            if self._presentation_target is not None:
                rl.UnloadRenderTexture(self._presentation_target)
                self._presentation_target = None
            if self._map_stroke is not None:
                rl.UnloadTexture(self._map_stroke)
                self._map_stroke = None
            if self.wall_batches is not None:
                self.wall_batches.close()
                self.wall_batches = None
            if self.fire_sprites is not None:
                self.fire_sprites.close()
                self.fire_sprites = None

            for sprite in self.block_sprites.values():
                rl.UnloadRenderTexture(sprite)
            for sprite in self.robot_sprites.values():
                rl.UnloadRenderTexture(sprite)

            self.block_sprites.clear()
            self.robot_sprites.clear()
            for texture in self._deck_textures.values():
                rl.UnloadTexture(texture)
            self._deck_textures.clear()
            self._deck_layers.clear()
            self._deck_state = None
            if self._deck_shader is not None:
                rl.UnloadShader(self._deck_shader)
            if self._motion_shader is not None:
                rl.UnloadShader(self._motion_shader)
                self._motion_shader = None
            if self._motion_frame is not None:
                rl.UnloadRenderTexture(self._motion_frame)
                self._motion_frame = None
                self._deck_shader = None

            for font in self.owned_fonts:
                rl.UnloadFont(font)

            rl.CloseWindow()


def main():
    from argparse import ArgumentParser

    parser = ArgumentParser(description="AEGIS R6.5 desktop simulator")
    parser.add_argument("--graph-dir", "--history-dir", type=Path, default=Path("mission_history"),
                        help="Directory for manually exported route reports and search graphs")
    args = parser.parse_args()
    RaylibApp(policy="r65", history_directory=args.graph_dir).run()
