"""Inspect native navigation search graphs and legacy trace recordings."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
import json
from math import inf
from pathlib import Path

import raylib as rl

from aegis_navigation_instrumentation import TraceRecorder, objective_group
from aegis_navigation_search import Algorithm
from aegis_services_mission_history import MissionArchive
from aegis_ui_route_report import PLAN_COLORS, floor_plan, recorded_calculation, search_links

PANEL = (20, 32, 51, 255)
TEXT = (240, 246, 255, 255)
MUTED = (172, 194, 219, 255)
CURRENT = (255, 235, 135, 255)
FRONTIER = (77, 211, 249, 255)
EXPANDED = (152, 138, 245, 255)
REJECTED = (255, 125, 127, 255)
PATH = (93, 243, 177, 255)
REPORT_TRAVEL = (7, 130, 105, 255)
REPORT_CURRENT = (181, 67, 37, 255)
REPORT_SEARCH = (48, 101, 154, 170)
REPORT_PLAN = (116, 76, 184, 255)
OBJECTIVES = ("Any objective", "Room search", "Victim approach", "Victim escort", "Charging", "Withdrawal",
              "Point route")
ALGORITHMS = ("Any algorithm", "BFS", "DFS", "Dijkstra", "A*")
OP_LABELS = {"enqueue": "Enqueue (FIFO)", "dequeue": "Dequeue (FIFO)", "push": "Push (LIFO)",
             "pop": "Pop (LIFO)", "heap_insert": "Insert in min-heap", "heap_remove": "Remove heap minimum",
             "backtrack": "Backtrack to next branch", "expanded": "Expand node", "edge": "Evaluate edge",
             "relaxation": "Compare distance", "stale_entry": "Skip stale heap/arrival entry",
             "route_rejected": "Reject candidate route", "label_removed": "Remove dominated arrival"}


class SearchGraphInspector:
    def __init__(self, world):
        self.world = world
        self.open = False
        self.robot = 0
        self.algorithm = world.algorithm
        self.floor = 0
        self.move = None
        self.calculations = False
        self.event_index = 0
        self._capture = None
        self._graph = None
        self._links = []
        self._plans = {}
        self._plan_revision = None

    @property
    def hold_mission(self):
        return self.open

    def handle(self, app):
        if app.key_pressed(rl.KEY_ESCAPE) or app.key_pressed(rl.KEY_I):
            self.close()
        elif app.key_pressed(rl.KEY_E):
            app.export()
        change = int(app.key_pressed(rl.KEY_RIGHT)) - int(app.key_pressed(rl.KEY_LEFT))
        if change:
            if self.calculations:
                self.select_event(self.event_index + change)
            else:
                self.change_move(change)
        for floor in range(self.world.roof_floor + 1):
            if app.key_pressed(getattr(rl, f"KEY_F{floor+1}")):
                self.floor = floor

    def close(self):
        self.open = False
        self._graph = None
        self._links.clear()

    @property
    def moves(self):
        robot = self.world.fleet[self.robot]
        return self.world.search_graphs.travel.get(robot.id, ())

    def change_move(self, change):
        moves = self.moves
        index = len(moves) if self.move is None else self.move
        self.move = min(len(moves), max(0, index + change))
        if self.move:
            self.floor = moves[self.move-1][2][0]

    def label(self, cell):
        floor, row, col = cell
        name = "Exterior" if cell in self.world.blueprint.exterior else (
            "Roof" if floor == self.world.roof_floor else f"F{floor + 1}")
        return f"{name} R{row + 1} C{col + 1}"

    def select_event(self, index):
        if self._capture is None or not self._capture.playback_count:
            return
        self.event_index = min(max(index, 0), self._capture.playback_count - 1)
        event = self._capture.playback_event(self.event_index)
        cell = event.get("node") or event.get("source")
        if isinstance(cell, (tuple, list)) and len(cell) == 3:
            self.floor = cell[0]

    def capture_next(self, app, robot):
        recorder = getattr(self.world, "route_tracer", None)
        if recorder is None:
            recorder = self.world.route_tracer = TraceRecorder(steps=inf, requests=1)
        recorder.arm(robot.id, algorithm=self.algorithm.value)
        self.close()
        action = "Return to Calculations after the request is recorded." if self.world.running else (
            "Deploy or resume the mission, then return to Calculations.")
        app.toast(f"Recording the next {self.algorithm.value} request for {robot.id}. {action}")

    def draw(self, app):
        area = app.layout.map
        app.panel(area.x, area.y, area.w, area.h, PANEL, FRONTIER, .025)
        x, y, width = area.x + 16, area.y + 12, area.w - 32
        app.txt("Robot route report", x, y, 23, TEXT, bold=True)
        if app.button("Close", x + width - 66, y, 66, 29):
            self.close()
            return
        if app.button("Export report", x + width - 197, y, 123, 29):
            app.export()
        if app.button("Route map" if self.calculations else "Calculations", x + width - 326, y, 121, 29):
            self.calculations = not self.calculations
        units = self.world.fleet
        if not units:
            app.txt("No robots in this mission", x, y + 50, 15, MUTED)
            return

        y += 38
        change = int(app.button(">", x + 108, y, 29, 29, enabled=len(units) > 1))
        change -= int(app.button("<", x, y, 29, 29, enabled=len(units) > 1))
        if change:
            self.robot = (self.robot + change) % len(units)
            self.move = None
        robot = units[self.robot]
        app.txt(robot.id, x + 36, y + 5, 16, TEXT, width=69)
        for i, algorithm in enumerate(Algorithm):
            if app.button(algorithm.value, x + 147 + 73 * i, y, 68, 29, self.algorithm == algorithm):
                self.algorithm = algorithm
        graph = self.world.search_graphs.latest.get((robot.id, self.algorithm))
        if graph is not self._graph:
            self._graph = graph
            self._links = search_links(graph)

        y += 36
        for floor in range(self.world.roof_floor + 1):
            name = "Roof" if floor == self.world.roof_floor else f"F{floor + 1}"
            if app.button(name, x + floor * 54, y, 50, 27, self.floor == floor):
                self.floor = floor

        if self.calculations:
            bottom = area.bottom - 20
            event = self._draw_calculations(app, robot, graph, x, y + 36, width, bottom)
            top = y + 85
            if self.open:
                self._draw_floor(app, self._plan(), (), x, top, width * .54, max(1, bottom - top), None,
                                 capture=self._capture, event=event)
            return

        moves = self.moves
        index = len(moves) if self.move is None else min(self.move, len(moves))
        y += 35
        if app.button("<", x, y, 29, 27, enabled=index > 0):
            self.change_move(-1)
        if app.button(">", x + 35, y, 29, 27, enabled=index < len(moves)):
            self.change_move(1)
        if app.button("All moves", x + 70, y, 94, 27, self.move is None, enabled=bool(moves)):
            self.move = None
        index = len(moves) if self.move is None else min(self.move, len(moves))
        if index:
            tick, source, target = moves[index - 1]
            label = f"Move {index}/{len(moves)} · Tick {tick} · {self.label(source)} → {self.label(target)}"
        else:
            label = f"Move 0/{len(moves)}" if moves else "No travel recorded for this robot"
        app.txt(label, x + 174, y + 4, 14, TEXT, width=width - 174)
        summary = (f"{self.algorithm.value} · {graph.kind} · Tick {graph.tick} · {len(graph.parents):,} search states"
                   if graph else f"No {self.algorithm.value} search graph for this robot")
        app.txt(summary, x, y + 32, 14, MUTED, width=width)
        if robot.route_block:
            block = robot.route_block
            app.txt(f"Held at tick {block['tick']} / {self.label(block['target'])} / {block['reason']}",
                    x, y + 53, 14, REJECTED, width=width)
        elif self.world.terminated and self.world.end_reason:
            app.txt(self.world.end_reason, x, y + 53, 14, MUTED, width=width)

        legend_x = x
        for color, label in ((REPORT_TRAVEL, "Travel"), (REPORT_CURRENT, "Selected move"),
                             (REPORT_SEARCH, "Search links"), (REPORT_PLAN, "Planned route"),
                             (PLAN_COLORS["closed_stair"], "Closed or blocked"),
                             (PLAN_COLORS["hazard"], "Unsafe for people")):
            rl.DrawRectangleRec((legend_x, area.bottom - 19, 10, 6), color)
            app.txt(label, legend_x + 15, area.bottom - 24, 13, TEXT)
            legend_x += app.measure(label, 13) + 31

        top = y + 92
        self._draw_floor(app, self._plan(), moves[:index], x, top, width, area.bottom - top - 29,
                         robot.route_block)

    def _plan(self):
        revision = self.world.steps, self.world.building.structure_revision, frozenset(self.world.physics.roof_blocked)
        if revision != self._plan_revision:
            self._plans.clear()
            self._plan_revision = revision
        if self.floor not in self._plans:
            self._plans[self.floor] = floor_plan(self.world, self.floor)
        return self._plans[self.floor]

    def _draw_calculations(self, app, robot, graph, x, y, width, bottom):
        trace = recorded_calculation(self.world, robot.id, self.algorithm.value)
        if trace is not self._capture:
            self._capture = trace
            self.select_event(0)
        recorder = getattr(self.world, "route_tracer", None)
        armed = (isinstance(recorder, TraceRecorder) and recorder.remaining
                 and recorder.robot == robot.id and recorder.algorithm == self.algorithm.value)
        available = (self.algorithm == self.world.algorithm and not self.world.terminated and not self.world.complete
                     and (recorder is None or isinstance(recorder, TraceRecorder)))
        event = trace.playback_event(self.event_index) if trace and trace.playback_count else None
        left = width * .54
        rx, rw = x + left + 15, width - left - 15
        app.txt("Floor graph and route", x, y + 4, 16, TEXT, bold=True, width=left)
        app.txt("Current floor layout", x, y + 27, 12, MUTED, width=left)
        if app.button("Cancel capture" if armed else "Record next request", rx, y, min(166, rw), 28,
                      enabled=bool(armed or available)):
            if armed:
                recorder.remaining = 0
            else:
                self.capture_next(app, robot)
                return
        y += 40
        if trace is None:
            status = "A request is queued. Resume the mission to capture it." if armed else (
                "Record a request to see the edge weights and calculations used by the planner." if available else
                "Detailed capture uses the mission's active algorithm while the mission is still running or ready to deploy.")
            y += app.txt(status, rx, y, 14, MUTED, width=rw) + 10
            if graph:
                app.txt(f"{graph.kind} · Tick {graph.tick} · {len(graph.parents):,} states\n"
                        f"Route cost {value(graph.cost)} · {max(0, len(graph.path)-1)} edges",
                        rx, y, 14, TEXT, width=rw)
            return

        algorithms = ", ".join(dict.fromkeys(phase["algorithm"] for phase in trace.phases)) or "No search ran"
        result = trace.result
        y += app.txt(f"Request #{trace.number} · Tick {trace.tick} · {trace.purpose}", rx, y, 15, TEXT,
                     bold=True, width=rw) + 2
        y += app.txt(f"Selected {trace.selected} · Executed {algorithms}", rx, y, 13, MUTED, width=rw) + 2
        y += app.txt(f"Result {value(result.get('status'))} · Path {value(result.get('algorithm'))} · "
                     f"Cost {value(result.get('path_cost'))}", rx, y, 13, MUTED, width=rw) + 2
        if event is None:
            app.txt("This request contains no recorded search events.", rx, y, 14, MUTED, width=rw)
            return

        end = trace.playback_count - 1
        if app.button("<", rx, y, 28, 25, enabled=self.event_index > 0):
            self.select_event(self.event_index - 1)
        if app.button(">", rx + rw - 28, y, 28, 25, enabled=self.event_index < end):
            self.select_event(self.event_index + 1)
        app.txt(f"Event {self.event_index+1:,} / {end+1:,}", rx + 37, y + 4, 13, TEXT, width=rw-74)
        bar_x, bar_w = rx + 4, rw - 8
        y += 30
        rl.DrawRectangleRec((bar_x, y + 4, bar_w, 6), REPORT_SEARCH)
        rl.DrawRectangleRec((bar_x, y + 4, max(3, bar_w * self.event_index / max(1, end)), 6), FRONTIER)
        px, py = app.pointer()
        if end and app.left_pressed() and bar_x <= px <= bar_x + bar_w and y <= py <= y + 15:
            self.select_event(round(end * (px - bar_x) / bar_w))

        if trace.dropped_steps or trace.dropped_annotations:
            y += app.txt("Some evidence was not retained. See the exported capture summary.",
                         rx, y + 16, 12, REJECTED, width=rw) + 5
        y += 19
        event = trace.playback_event(self.event_index)
        phase = trace.phases[event["phase"]] if event["phase"] is not None else None
        op = OP_LABELS.get(event["kind"], event["kind"].replace("_", " ").capitalize())
        y += app.txt(f"{phase['algorithm']} / {op}" if phase else op,
                     rx, y, 14, FRONTIER, bold=True, width=rw) + 4
        cells = [self.label(cell) for cell in (event.get("source"), event.get("node"))
                 if isinstance(cell, (tuple, list)) and len(cell) == 3]
        if cells:
            y += app.txt(" → ".join(cells), rx, y, 13, TEXT, width=rw) + 3
        for detail in calculation_lines(event, phase):
            if y >= bottom - 31:
                break
            y += app.txt(detail, rx, y, 12, MUTED, width=rw) + 2
        return event

    def _draw_floor(self, app, plan, moves, x, y, width, height, blockage, *, capture=None, event=None):
        left, top, columns, rows = plan["bounds"]
        scale = min(width / columns, height / rows)
        x += (width - columns * scale) / 2 - left * scale
        y += (height - rows * scale) / 2 - top * scale
        rl.DrawRectangleRec((x + left * scale, y + top * scale, columns * scale, rows * scale),
                            (131, 151, 169, 255))

        def point(cell):
            return x + (cell[2] + .5) * scale, y + (cell[1] + .5) * scale

        for kind, cells in plan["tiles"].items():
            for row, col in cells:
                rl.DrawRectangleRec((x + col * scale, y + row * scale, scale + .12, scale + .12),
                                    PLAN_COLORS[kind])
        for name, row, c1, _, c2 in plan["rooms"]:
            label_size = max(8, min(13, scale * .68))
            label_width = app.measure(name, label_size)
            app.txt(name, x + (c1 + c2 + 1) * scale / 2 - label_width / 2,
                    y + row * scale, label_size, (38, 58, 78, 255))

        floor = self.floor
        reasons = {(row, col): reason for row, col, reason in plan["blockers"]}
        mouse = app.pointer()
        hovered = int((mouse[1] - y) // scale), int((mouse[0] - x) // scale)
        if reason := reasons.get(hovered):
            app.hovered_help = (f"{self.label((floor, *hovered))} / {reason}", *mouse, app.layout.map)
        for start, end in self._links if capture is None else ():
            if start[0] == end[0] == floor:
                rl.DrawLineEx(point(start), point(end), max(.8, scale * .065), REPORT_SEARCH)
        path = capture.result.get("path", ()) if capture else self._graph.path if self._graph else ()
        for start, end in zip(path, path[1:]):
            if start[0] == end[0] == floor:
                rl.DrawLineEx(point(start), point(end), max(1.4, scale * .14), REPORT_PLAN)
            elif floor in (start[0], end[0]):
                rl.DrawCircleV(point(start if start[0] == floor else end), max(2, scale * .26), REPORT_PLAN)
        if blockage and blockage["target"][0] == floor:
            target = blockage["target"]
            px, py = point(target)
            radius = max(3, scale * .27)
            rl.DrawCircleV((px, py), radius + 1, TEXT)
            rl.DrawCircleV((px, py), radius, PLAN_COLORS["closed_stair"])
            if hovered == target[1:]:
                app.hovered_help = (f"{blockage['robot']} / {blockage['reason']}", *mouse, app.layout.map)

        def draw_move(source, target, color, selected=False):
            if source[0] == target[0] == floor:
                a, b = point(source), point(target)
                dx, dy = b[0] - a[0], b[1] - a[1]
                length = (dx * dx + dy * dy) ** .5
                if not length:
                    return
                ux, uy = dx / length, dy / length
                ox, oy = -uy * scale * .14, ux * scale * .14
                ax, ay = a[0] + ox + ux * scale * .17, a[1] + oy + uy * scale * .17
                bx, by = b[0] + ox - ux * scale * .15, b[1] + oy - uy * scale * .15
                thickness = max(1.2, scale * (.18 if selected else .12))
                rl.DrawLineEx((ax, ay), (bx, by), thickness, color)
                for side in (-1, 1):
                    tail = (bx - (ux + uy * side) * scale * .2, by - (uy - ux * side) * scale * .2)
                    rl.DrawLineEx((bx, by), tail, thickness, color)
            elif floor in (source[0], target[0]):
                cell = source if source[0] == floor else target
                rl.DrawCircleV(point(cell), max(2, scale * .26), color)

        for source, target in dict.fromkeys((source, target) for _, source, target in moves
                                           if floor in (source[0], target[0])):
            draw_move(source, target, REPORT_TRAVEL)
        if moves:
            _, start, _ = moves[0]
            if start[0] == floor:
                rl.DrawCircleV(point(start), max(2, scale * .22), (32, 57, 85, 255))
            _, source, target = moves[-1]
            draw_move(source, target, REPORT_CURRENT, selected=True)
        if event:
            source = event.get("source") or event.get("parent")
            target = event.get("node")
            if isinstance(target, (tuple, list)) and len(target) == 3 and target[0] == floor:
                rl.DrawCircleV(point(target), max(2.5, scale * .27), REPORT_CURRENT)
                if isinstance(source, (tuple, list)) and len(source) == 3:
                    draw_move(source, target, REPORT_CURRENT, selected=True)
                if event.get("weight") is not None:
                    px, py = point(target)
                    label = value(event["weight"])
                    rl.DrawRectangleRec((px + 4, py - 15, app.measure(label, 12) + 8, 17), PANEL)
                    app.txt(label, px + 8, py - 13, 12, CURRENT)


def value(number):
    if number is None:
        return "n/a"
    if isinstance(number, bool):
        return "yes" if number else "no"
    if isinstance(number, float):
        return f"{number:.8g}"
    return str(number)


class SavedReportInspector:
    """Read saved summaries and indexed evidence away from the drawing thread."""

    REQUESTS = 8
    EVENTS = 6
    TABS = ("Mission results", "All calculations", "Notifications")

    def __init__(self, world, directory):
        self.world, self.directory = world, directory
        self.open = True
        self.tab = self.TABS[0]
        self.paths = [None]
        self.mission = self.robot = self.request_page = self.event_page = 0
        self.robots = []
        self.report = {}
        self.notifications = []
        self.requests = []
        self.request = None
        self.trace = None
        self.notice = ""
        self._reader = ThreadPoolExecutor(max_workers=1, thread_name_prefix="aegis-reports")
        self._work(self._catalog, self._set_catalog)

    @property
    def hold_mission(self):
        return self.open

    @property
    def path(self):
        return self.paths[self.mission]

    def _catalog(self):
        paths = (*self.directory.glob("*.sqlite3"), *self.directory.glob("exports/aegis_mission_*.json"))
        return sorted(paths, key=lambda path: path.stat().st_mtime_ns, reverse=True)

    def _set_catalog(self, paths):
        self.paths = [None, *paths]

    def _work(self, read, accept):
        self._pending = self._reader.submit(read)
        self._accept = accept

    def close(self, *, wait=False):
        self.open = False
        self._reader.shutdown(wait=wait, cancel_futures=True)

    def handle(self, app):
        if app.key_pressed(rl.KEY_ESCAPE):
            self.close()
            return
        if self._pending is not None and self._pending.done():
            result, accept = self._pending, self._accept
            self._pending = None
            try:
                accept(result.result())
            except (OSError, ValueError) as error:
                self.notice = str(error)
        if self.trace and self.tab == self.TABS[1] and self._pending is None:
            change = int(app.key_pressed(rl.KEY_RIGHT)) - int(app.key_pressed(rl.KEY_LEFT))
            if change and 0 <= (self.event_page + change)*self.EVENTS < self.trace[-2]:
                self._events(self.event_page + change)

    def _choose_mission(self, offset):
        self.mission = (self.mission + offset) % len(self.paths)
        self.robot = self.request_page = self.event_page = 0
        self.report, self.robots, self.notifications = {}, [], []
        self.requests, self.request, self.trace = [], None, None
        self.notice = ""
        if self.path is None:
            return
        path = self.path

        def read():
            if path.suffix == ".json":
                report = json.loads(path.read_text(encoding="utf-8"))
                notes = [(e["tick"], "Info", e["message"]) for e in reversed(report.get("events", [])[-12:])]
                return report, [], notes
            with closing(MissionArchive(path)) as archive:
                return archive.report(), archive.choices("robot"), archive.notices(limit=12)

        def accept(result):
            self.report, self.robots, self.notifications = result
            if path.suffix == ".sqlite3":
                self._requests(0)

        self._work(read, accept)

    def _requests(self, page):
        if self.path is None:
            return
        path = self.path
        robot = self.robots[self.robot-1] if self.robot else None
        offset = max(0, page)*self.REQUESTS
        self.request, self.trace = None, None

        def read():
            with closing(MissionArchive(path)) as archive:
                return archive.requests(filters={"robot": robot}, offset=offset, limit=self.REQUESTS+1), archive.error

        def accept(result):
            self.requests, error = result
            self.request_page = offset//self.REQUESTS
            if error:
                self.notice = error

        self._work(read, accept)

    def _events(self, page):
        if self.request is None:
            return
        path, request, offset = self.path, self.request, max(0,page)*self.EVENTS

        def read():
            with closing(MissionArchive(path)) as archive:
                trace = archive.trace(request)
                if trace is None:
                    return None, archive.error
                rows = [trace.playback_event(i) for i in range(offset, min(trace.playback_count, offset+self.EVENTS))]
                return (trace.data, trace.result, trace.phases, trace.commit, trace.playback_count, rows), archive.error

        def accept(result):
            self.trace, error = result
            self.event_page = offset//self.EVENTS
            if error:
                self.notice = error

        self._work(read, accept)

    def _export(self):
        path, directory = self.path, self.directory / "exports"
        if path.suffix == ".json":
            self.notice = f"JSON and CSV report folder / {path.parent}"
            return

        def save():
            with closing(MissionArchive(path)) as archive:
                return archive.export(directory)

        self._work(save, lambda location: setattr(self, "notice", f"JSON and CSV saved to {location}"))

    def draw(self, app):
        area = app.layout.map
        app.panel(area.x, area.y, area.w, area.h, PANEL, FRONTIER, .025)
        x, y, width = area.x + 16, area.y + 12, area.w - 32
        idle = self._pending is None
        app.txt("Saved reports", x, y, 23, TEXT, bold=True)
        if app.button("Close", x+width-66, y, 66, 28):
            self.close()
            return
        if app.button("Export JSON / CSV", x+width-248, y, 173, 28, enabled=idle):
            if self.path:
                self._export()
            else:
                app.export()
        y += 38
        back = app.button("<", x, y, 30, 27, enabled=idle and len(self.paths)>1)
        forward = app.button(">", x+width-30, y, 30, 27, enabled=idle and len(self.paths)>1)
        title = f"Saved {self.mission}/{len(self.paths)-1} / {self.path.stem}" if self.path else "Current mission"
        if self.report.get("exported_at"):
            title += f" / {self.report['exported_at'][:19].replace('T',' ')}"
        app.txt(title, x+40, y+4, 14, TEXT, width=width-80)
        if back or forward:
            self._choose_mission(int(forward)-int(back))
        y += 35
        tab_width = (width-12)/3
        for i, tab in enumerate(self.TABS):
            if app.button(tab, x+i*(tab_width+6), y, tab_width, 29, self.tab==tab):
                self.tab = tab
        y += 42
        if self.tab == self.TABS[0]:
            self._results(app, x, y, width)
        elif self.tab == self.TABS[1]:
            self._calculations(app, x, y, width, area.bottom - 64, idle)
        else:
            notes = self.notifications if self.path else [(e.tick, "Info", e.message) for e in reversed(self.world.events[-12:])]
            for tick, level, message in notes[:max(0,int((area.bottom-y-54)/29))]:
                app.txt(f"Tick {tick} / {level} / {message}", x, y, 14, TEXT, width=width)
                y += 29
            if not notes:
                app.txt("No recorded notifications", x, y, 14, MUTED)
        caption = "Reading saved evidence..." if not idle else self.notice or self.report.get("evidence_error") or ""
        app.txt(caption, x, area.bottom-41, 13, MUTED, width=width)

    def _results(self, app, x, y, width):
        if self.path:
            data = self.report.get("mission", {})
            status = " / ".join(filter(None, (self.report.get("record_state"), data.get("status")))) or "Unavailable"
            counts = (("Configured", data.get("survivors_total")), ("Found", data.get("survivors_detected")),
                      ("Not found", data.get("survivors_undetected")),
                      ("Escorting", data.get("survivors_escorted")),
                      ("Waiting for air", data.get("survivors_waiting_roof")),
                      ("Boarding", data.get("survivors_boarding")),
                      ("Onboard", data.get("survivors_onboard")),
                      ("Delivered", data.get("survivors_delivered_total")),
                      ("Rooms inspected", data.get("rooms_inspected")),
                      ("Rooms remaining", data.get("rooms_unverified")))
            reason = data.get("end_reason")
            footer = self.report.get("evidence_status")
        else:
            w = self.world
            status, reason, footer = f"{w.status} / {w.scenario.value} / {w.algorithm.value} / Tick {w.steps}", w.end_reason, None
            room = w.coordinator.room_summary()
            boarding = int(w.air.walker is not None)
            counts = (("Configured", w.expected_victims), ("Found", len(w.detected)),
                      ("Not found", w.expected_victims-len(w.detected)), ("Escorting", w.accounting()["Escorting"]),
                      ("Waiting for air", len(w.air.waiting)-boarding), ("Boarding", boarding),
                      ("Onboard", len(w.air.onboard)),
                      ("Delivered", len(w.completed_people)), ("Rooms inspected", room["fully_inspected"]),
                      ("Rooms remaining", room["unverified"]))
        y += app.txt(status, x, y, 20, TEXT, bold=True, width=width) + 16
        for label, amount in counts:
            app.txt(label, x, y, 15, MUTED)
            app.txt(value(amount), x+189, y, 16, TEXT, bold=True)
            y += 26
        if reason:
            y += app.txt(reason, x, y+8, 15, REJECTED, width=width)+16
        if footer:
            app.txt(footer, x, y, 14, MUTED, width=width)

    def _calculations(self, app, x, y, width, bottom, idle):
        if self.path is None:
            app.txt("Open the current floor graph to review a recorded request or capture the next one. "
                    "Saved missions show evidence that was recorded at the time.", x, y, 16, TEXT, width=width)
            if app.button("Open calculations", x, y+61, 171, 29):
                app.open_algorithm_inspector(calculations=True)
            return
        if self.path.suffix == ".json":
            app.txt("This file contains a mission summary. Select a recorded mission to inspect individual requests.",
                    x, y, 15, MUTED, width=width)
            return
        left = width*.45
        change = int(app.button(">", x+left-29, y, 29, 26, enabled=idle and bool(self.robots)))
        change -= int(app.button("<", x, y, 29, 26, enabled=idle and bool(self.robots)))
        app.txt(self.robots[self.robot-1] if self.robot else "All robots", x+39, y+3, 14, TEXT)
        if change:
            self.robot = (self.robot+change) % (len(self.robots)+1)
            self._requests(0)
        y += 34
        for i, row in enumerate(self.requests[:self.REQUESTS]):
            req, robot, tick, objective, _, _, selected, executed, _, steps = row
            label = f"#{req}  {robot}  /  Tick {tick}  /  {steps:,} events"
            if app.button(label, x, y+i*37, left, 32, req==self.request, enabled=idle,
                          hint=f"{objective} / Selected {selected} / Recorded {executed}"):
                self.request = req
                self._events(0)
        base = y + self.REQUESTS*37 + 4
        if app.button("< Requests", x, base, left/2-3, 27, enabled=idle and self.request_page>0):
            self._requests(self.request_page-1)
        if app.button("Requests >", x+left/2+3, base, left/2-3, 27,
                      enabled=idle and len(self.requests)>self.REQUESTS):
            self._requests(self.request_page+1)
        if self.trace is None:
            app.txt("Select a recorded request.", x+left+18, y, 14, MUTED)
            return
        meta, result, phases, commit, total, rows = self.trace
        rx, rw = x+left+18, width-left-18
        y += app.txt(f"Request #{meta['request']} / {meta['robot']} / {meta['objective']}", rx, y, 14, TEXT, width=rw) + 5
        selected = meta["selected_algorithm"]
        recorded = ", ".join(dict.fromkeys(p["algorithm"] for p in phases)) or "No execution recorded"
        y += app.txt(f"Selected {selected} / Executed {recorded}", rx, y, 13, MUTED, width=rw)+4
        y += app.txt(f"Route cost {value(result.get('path_cost'))} / {value(result.get('path_length'))} edges"
                     f" / Movement tick {value(commit.get('last_tick'))}", rx, y, 13, MUTED, width=rw)+4
        expansions = sum(p.get("expanded", 0) for p in phases)
        y += app.txt(f"{expansions:,} expansions / {total:,} playback rows", rx, y, 13, FRONTIER, width=rw)+7
        path = result.get("path", ())
        if path:
            y += app.txt(f"Route {path[0]} to {path[-1]}", rx, y, 13, MUTED, width=rw)+6
        for row in rows:
            if y + 36 >= bottom:
                break
            phase = phases[row["phase"]] if row["phase"] is not None and row["phase"] < len(phases) else None
            label = OP_LABELS.get(row["kind"], row["kind"].replace("_", " ").title())
            app.txt(f"{row['index']+1:,}  {label}  {value(row.get('node'))}", rx, y, 13, TEXT, width=rw)
            detail = calculation_lines(row, phase)
            if row.get("parent") is not None:
                detail.append(f"Parent {row['parent']}")
            if row.get("frontier_size") is not None:
                detail.append(f"Frontier size {row['frontier_size']:,}")
            if detail:
                app.txt(detail[0], rx, y+16, 12, MUTED, width=rw)
                px, py = app.pointer()
                if rx <= px < rx+rw and y <= py < y+34:
                    app.hovered_help = ("\n".join(detail), px, py, app.layout.map)
            y += 35
        if app.button("< Events", rx, bottom, 82, 25, enabled=idle and self.event_page>0):
            self._events(self.event_page-1)
        if app.button("Events >", rx+rw-82, bottom, 82, 25,
                      enabled=idle and (self.event_page+1)*self.EVENTS<total):
            self._events(self.event_page+1)
        track = rw - 181
        if track > 12:
            bar = rx + 91
            rl.DrawRectangleRec((bar, bottom+9, track, 6), FRONTIER)
            if idle and total and app.left_pressed():
                px, py = app.pointer()
                if bar <= px < bar+track and bottom <= py < bottom+25:
                    self._events(int((px-bar)/track * ((total-1)//self.EVENTS+1)))


class AlgorithmInspector:
    def __init__(self, world):
        self.world = world
        self.recorder = TraceRecorder()
        world.route_tracer = self.recorder
        self.open = False
        self.live_capture = False
        self.robot = 0
        self.objective = 0
        self.algorithm = 0
        self.request = None
        self.index = 0
        self.playing = False
        self.play_time = 0.0
        self.message = ""
        self._overlay_key = None

    @property
    def robot_id(self):
        fleet = self.world.fleet
        return fleet[self.robot % len(fleet)].id if fleet else None

    def matching(self):
        return [r for r in self.recorder.records if r.robot == self.robot_id
                and (self.objective == 0 or OBJECTIVES[self.objective] == objective_group(r.purpose))
                and (self.algorithm == 0 or ALGORITHMS[self.algorithm] in {
                    r.selected, r.result.get("algorithm"), *(phase["algorithm"] for phase in r.phases)
                })]

    @property
    def trace(self):
        records = self.matching()
        return next((r for r in records if r.number == self.request), records[-1] if records else None)

    @property
    def hold_mission(self):
        return self.open and not self.live_capture

    def capture(self):
        self.recorder.arm(self.robot_id, objective=OBJECTIVES[self.objective] if self.objective else None,
                          algorithm=ALGORITHMS[self.algorithm] if self.algorithm else None)
        self.live_capture = True
        self.playing = False
        self.message = "Waiting for a matching live route" if self.world.running else "Capture armed. Resume the mission to record."

    def update(self, dt):
        if self.live_capture and not self.recorder.remaining:
            self.live_capture = False
            self.reset()
            latest = self.recorder.records[-1]
            self.request = latest.number
            self.message = f"Captured request {latest.number} at mission tick {latest.tick}"
        if self.open and self.playing:
            self.play_time += dt
            if self.play_time >= .30:
                self.play_time -= .30
                self.step(1, manual=False)

    def close(self):
        self.open = self.playing = False

    def reset(self):
        self.index = 0
        self.play_time = 0.0
        self.playing = False

    def step(self, amount, *, manual=True):
        trace = self.trace
        if trace:
            last = max(0, trace.playback_count - 1)
            self.index = max(0, min(last, self.index + amount))
            if manual or self.index == last:
                self.playing = False

    def select_request(self, amount):
        records = self.matching()
        if records:
            index = records.index(self.trace)
            self.request = records[(index + amount) % len(records)].number
        self.reset()

    def jump(self):
        trace = self.trace
        if not trace:
            return
        phase = trace.playback_event(self.index)["phase"] if trace.playback_count else None
        executor = trace.phases[phase]["algorithm"] if phase is not None else None
        kinds = {"A*": ("heap_insert",), "Dijkstra": ("relaxation",)}.get(
            executor, ("edge", "relaxation", "heap_insert"))
        indices = [event["index"] for event in trace.steps
                   if event["kind"] in kinds and (event["kind"] != "heap_insert" or "h" in event)]
        if indices:
            self.index = next((index for index in indices if index > self.index), indices[0])
            self.playing = False

    def export(self, directory=Path("exports") / "calculations"):
        trace = self.trace
        if trace:
            try:
                path = trace.export(directory)
                self.message = f"Saved {path.name}.json and .csv"
                return path
            except OSError as error:
                self.message = f"Export failed: {error.strerror}"
        return None

    def handle(self, app):
        if rl.IsKeyPressed(rl.KEY_ESCAPE) or rl.IsKeyPressed(rl.KEY_I):
            self.close()
        elif not self.live_capture and rl.IsKeyPressed(rl.KEY_LEFT):
            self.step(-1)
        elif not self.live_capture and rl.IsKeyPressed(rl.KEY_RIGHT):
            self.step(1)
        for floor in range(app.floor_count):
            if rl.IsKeyPressed(getattr(rl, f"KEY_F{floor+1}")):
                app.focus_floor(floor)

    def _filter(self, app, attr, options, x, y, width, label):
        index = getattr(self, attr) % len(options)
        app.txt(label, x + 36, y - 15, 12, MUTED)
        delta = int(app.button(">", x + width - 29, y, 28, 28)) - int(app.button("<", x, y, 28, 28))
        app.txt(options[index], x + 36, y + 5, 14, TEXT, width=width - 68)
        if delta:
            setattr(self, attr, (index + delta) % len(options))
            self.request = None
            self.reset()

    def draw(self, app):
        width = min(492, app.layout.width * .56)
        x = app.layout.width - width - 16
        y = app.layout.map.y
        bottom = app.layout.map.bottom
        app.panel(x, y, width, bottom-y, PANEL, FRONTIER, .025)
        x += 15
        width -= 30
        app.txt("Algorithm Inspector", x, y+9, 23, TEXT, bold=True)
        if app.button("Close", x+width-66, y+9, 66, 30):
            self.close()
        status = "Live capture in progress" if self.live_capture else "Live mission held during review"
        app.txt(f"{status}  |  Tick {self.world.steps}", x, y+39, 13, MUTED)
        half = (width - 10) / 2
        self._filter(app, "robot", [r.id for r in self.world.fleet] or ["No fleet"], x, y+78, half, "Robot")
        self._filter(app, "objective", OBJECTIVES, x+half+10, y+78, half, "Search objective")
        self._filter(app, "algorithm", ALGORITHMS, x, y+126, half, "Algorithm filter")
        capture_label = "Stop capture" if self.live_capture else "Capture live"
        if app.button(capture_label, x+half+10, y+126, half, 28, self.live_capture, enabled=self.robot_id is not None):
            if self.live_capture:
                self.recorder.remaining = 0
                self.live_capture = False
                self.message = "Capture stopped"
            else:
                self.capture()
        record = self.trace
        if app.button("<", x, y+170, 28, 27, enabled=record is not None):
            self.select_request(-1)
        if app.button(">", x+width-28, y+170, 28, 27, enabled=record is not None):
            self.select_request(1)
        record = self.trace
        request_label = f"#{record.number}  {record.purpose}  /  tick {record.tick}" if record else "No matching request"
        app.txt(request_label, x+36, y+174, 14, TEXT, width=width-70)
        if record is not None:
            self._draw_record(app, record, x, y+206, width, bottom-104)
        else:
            app.txt("Arm a robot and objective, then let a mission run. Requests stay available for playback and export.",
                    x, y+228, 16, MUTED, width=width)
        has_steps = bool(record and record.playback_count and not self.live_capture)
        play_label = "Pause" if self.playing else "Play"
        controls = (("Previous", lambda: self.step(-1), has_steps),
                    ("Next", lambda: self.step(1), has_steps),
                    (play_label, self.toggle_play, has_steps and not self.live_capture),
                    ("Reset", self.reset, has_steps),
                    ("Find math", self.jump, has_steps),
                    ("Export", self.export, record is not None))
        size = (width-5*4)/6
        for index, (label, action, enabled) in enumerate(controls):
            if app.button(label, x+index*(size+4), bottom-97, size, 28, enabled=enabled):
                action()
        app.txt(self.message, x, bottom-61, 12, MUTED, width=width)
        colors = (("Current", CURRENT), ("Frontier", FRONTIER), ("Expanded", EXPANDED),
                  ("Rejected", REJECTED), ("Final path", PATH))
        for index, (label, color) in enumerate(colors):
            left = x+index*width/5
            rl.DrawCircle(int(left+4), int(bottom-19), 4, color)
            app.txt(label, left+12, bottom-27, 12, TEXT)

    def toggle_play(self):
        trace = self.trace
        if trace and trace.playback_count:
            if self.index >= trace.playback_count - 1:
                self.index = 0
            self.playing = not self.playing
            self.play_time = 0

    def _draw_record(self, app, trace, x, y, width, bottom):
        phases = ", ".join(dict.fromkeys(p["algorithm"] for p in trace.phases)) or "none (cache/precheck)"
        fallback = trace.fallback or {}
        final = trace.result
        y += app.txt(f"Selected {trace.selected}   |   Executed {phases}", x, y, 14, TEXT, width=width)
        y += app.txt(f"Route {value(final.get('algorithm'))}   |   Fallback {value(fallback.get('algorithm'))}"
                     f"   |   Committed {value(trace.commit.get('algorithm'))}", x, y, 14, TEXT, width=width)
        if fallback:
            y += app.txt(fallback["reason"], x, y, 13, REJECTED, width=width)
        if final:
            y += app.txt(f"{final['status']}  /  {final['path_length']} edges  /  weight {value(final['path_cost'])}",
                         x, y, 13, PATH, width=width)
        if trace.commit:
            movement = trace.commit["last_edge"]
            y += app.txt(f"Spent {value(movement['required_energy'])} energy at tick {trace.commit['last_tick']}. "
                         f"Usable {value(movement['usable_before'])} to {value(movement['usable_after'])}.",
                         x, y, 13, MUTED, width=width)
        if not trace.playback_count:
            return
        index = min(self.index, trace.playback_count-1)
        event = trace.playback_event(index)
        phase_index = event["phase"]
        phase = trace.phases[phase_index] if phase_index is not None else None
        metrics = phase or (trace.phases[-1] if trace.phases else {})
        ops = sum(metrics.get(k, 0) for k in ("enqueue", "dequeue", "push", "pop", "heap_insert", "heap_remove"))
        y += app.txt(f"{metrics.get('expanded', 0)} expanded / {metrics.get('discovered', 0)} discovered "
                     f"/ peak frontier {metrics.get('maximum_frontier', 0)} / {ops} operations",
                     x, y, 13, MUTED, width=width)
        y += app.txt(f"{metrics.get('edge', 0)} edges / {metrics.get('relaxation', 0)} relaxations "
                     f"/ {metrics.get('elapsed_ns', 0)/1e6:.2f} ms", x, y, 13, MUTED, width=width)
        truncation = f"  |  {trace.dropped_steps} steps omitted" if trace.dropped_steps else ""
        phase_label = phase["algorithm"] if phase else "Route evidence"
        y += app.txt(f"Step {index+1}/{trace.playback_count}  |  {phase_label}{truncation}",
                     x, y+4, 15, CURRENT, bold=True, width=width)
        y += 5
        op = OP_LABELS.get(event["kind"], event["kind"].replace("_", " ").capitalize())
        node = event.get("node")
        y += app.txt(f"{op}  {value(node)}", x, y, 16, TEXT, bold=True, width=width)
        details = calculation_lines(event, phase)
        for line in details:
            if y+18 > bottom:
                break
            y += app.txt(line, x, y, 13, MUTED, width=width)
        if phase and phase["algorithm"] in ("BFS", "DFS") and y+38 < bottom:
            tip = ("BFS minimizes edge count with unweighted or equal-cost edges."
                   if phase["algorithm"] == "BFS" else "DFS follows the last branch pushed. It does not guarantee shortest paths.")
            app.txt(tip, x, y+3, 12, FRONTIER, width=width)

    def overlay(self, app):
        trace = self.trace
        if not self.open or not trace:
            return
        index = min(self.index, max(0, trace.playback_count-1))
        key = trace.number, index, trace.playback_count
        if self._overlay_key != key:
            expanded, rejected, frontier, active, phase = set(), set(), (), None, None
            for i in range(min(index + 1, trace.playback_count)):
                event = trace.playback_event(i)
                if event["phase"] is not None and event["phase"] != phase:
                    expanded, rejected, frontier = set(), set(), ()
                    phase = event["phase"]
                node = event.get("node")
                if event["kind"] == "expanded" and node is not None:
                    expanded.add(node)
                if (event.get("reason") and event["kind"] in ("edge", "node_rejected", "route_rejected", "physical_move_rejected")
                        or event.get("accepted") is False) and node is not None:
                    rejected.add(node)
                if "frontier" in event:
                    frontier = tuple(entry["node"] for entry in event["frontier"])
                if node is not None:
                    active = node
            self._overlay_key = key
            self._overlay = expanded, rejected, frontier, active
        floors = app.camera.floors(app.floor_count, app.selected_floor)
        expanded, rejected, frontier, active = self._overlay

        def mark(nodes, radius, color):
            for node in nodes:
                if isinstance(node, tuple) and len(node) == 3 and node[0] in floors:
                    rl.DrawCircleV(app.project_cell(node, 5), radius, color)

        for points, radius, color in ((expanded, 3, EXPANDED), (rejected, 4, REJECTED), (frontier, 5, FRONTIER)):
            mark(points, radius, color)
        path = trace.result.get("path", ())
        for first, last in zip(path, path[1:]):
            if first[0] in floors and last[0] in floors:
                rl.DrawLineEx(app.project_cell(first, 6), app.project_cell(last, 6), 3, PATH)
        if active is not None:
            mark((active,), 7, CURRENT)


def calculation_lines(event, phase):
    lines = []
    if "reason" in event and event["reason"]:
        lines.append(event["reason"])
    if event["kind"] == "initial":
        lines.append("Origin distance 0. Other distances initially unassigned (infinite).")
    if "g" in event and "h" in event and event.get("formula"):
        lines += [f"f(n) = g(n) + h(n) = {value(event['g'])} + {value(event['h'])} = {value(event['f'])}"]
        if phase and phase.get("heuristic"):
            lines.append(f"h(n) = {phase['heuristic']}")
    elif "candidate" in event and "current_distance" in event:
        lines.append(f"d(u) + w(u,v) = {value(event['current_distance'])} + {value(event['weight'])} "
                     f"= {value(event['candidate'])}. Prior {value(event['previous'])}.")
        distance = event.get("result_distance", event.get("value"))
        if distance is not None and event["formula"].startswith("d(v)"):
            lines.append(f"d(v) = min({value(event['previous'])}, {value(event['candidate'])}) = {value(distance)}")
        elif event.get("formula"):
            lines.append(event["formula"])
        lines.append("Update accepted" if event.get("accepted") else "Update rejected")
    elif "weight" in event and "base_cost" in event:
        lines += [f"Weight {value(event['weight'])} = base {value(event['base_cost'])} + "
                  f"vertical {value(event['vertical_cost'])} + hazard {value(event['hazard_cost'])}",
                  f"Arrival {value(event['arrival_tick'])} / deadlines "
                  f"{value(event['source_deadline'])}, {value(event['target_deadline'])} "
                  f"/ slack {value(event['safety_slack'])}",
                  f"Robot link {value(event['robot_traversable'])} / human link "
                  f"{value(event['human_traversable'])} / reservation {value(event['reservation_allowed'])}"]
        if event.get("departure") is not None:
            lines.append(f"Arrival = {value(event['departure'])} + {value(event['depth'])} x {value(event.get('speed', 1))}")
        if event.get("robot_traversable") and event.get("human_traversable") is False:
            lines.append("Protected robot uses the structural graph. An escort needs a human-safe link.")
    if event["kind"] == "convoy_deadline":
        lines.append(f"Arrival {event['departure']} + {event['speed']} = {event['arrival_tick']} / slack "
                     f"{value(event['safety_slack'])}")
        lines.append(f"Deadlines {value(event['source_deadline'])}, {value(event['target_deadline'])}")
    if event.get("required_energy") is not None:
        lines.append(f"Energy needed {value(event['required_energy'])} / usable {value(event.get('usable_energy'))}")
        if event.get("formula"):
            lines.append(event["formula"])
    if event.get("depth") is not None:
        lines.append(f"Level / depth {event['depth']}   |   parent {value(event.get('parent'))}")
    if "frontier" in event:
        front = event["frontier"]
        sample = ", ".join(f"{item['node']}:{value(item['priority'])}" if "priority" in item else
                           str(item["node"]) for item in front[:4])
        lines.append(f"Frontier {event['frontier_size']}  [{sample}{', ...' if event['frontier_size'] > 4 else ''}]")
    return lines
