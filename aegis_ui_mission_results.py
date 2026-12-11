"""Native results, mission history and playback of persisted search operations."""

from collections import deque
from heapq import heappop, heappush
from pathlib import Path

import raylib as rl

from aegis_services_exporter import field_snapshot
from aegis_services_mission_history import MissionArchive, MissionRecorder
from aegis_ui_algorithm_inspector import (
    AlgorithmInspector, CURRENT, EXPANDED, FRONTIER, MUTED, PANEL, PATH, REJECTED, TEXT, calculation_lines,
)
from aegis_ui_layout import Rect

REPORTS = ("Mission Summary", "All Calculations", "BFS Calculations", "DFS Calculations",
           "Dijkstra Calculations", "A* Calculations", "Robot Reports", "Victim Reports", "Room Search Reports",
           "Battery Reports", "Disaster Reports", "Helicopter Reports", "Failure Analysis", "Export All Reports")
FILTERS = ("robot", "algorithm", "tick", "victim", "room", "objective", "result")
EVENT_COLORS = {"info": FRONTIER, "warning": CURRENT, "success": PATH, "critical": REJECTED}


def snapshot(world):
    document = field_snapshot(world)
    blueprint = world.blueprint
    victims = [row["rescue_explanation"] for row in document["survivors"] if row.get("rescue_explanation")]
    for report in victims:
        ID = report["victim"]
        task = next(t for t in world.tasks.values() if t.id == ID)
        report["last_progress_tick"] = task.last_rescue_progress if report["known"] else None
        report["disposition"] = ("delivered" if report["final_delivery_tick"] is not None else
                                 "resumable" if not world.terminated else "operator stopped")
    document["failures"] = [item for item in victims if item["final_delivery_tick"] is None]
    document["map"] = dict(width=world.building.width, height=world.building.height,
                           floors=world.display_floors, indoor=sorted(blueprint.indoor | blueprint.roof_cells),
                           blocked=sorted(cell for cell in blueprint.indoor | blueprint.roof_cells
                                          if world.physics.blocked(cell)))
    return document


class Playback:
    """Rebuild the frontier from actual operations while keeping one playback state."""

    def __init__(self):
        self.reset(None)

    def reset(self, identity):
        self.identity = identity
        self.index = -1
        self.phase = None
        self.active = None
        self.expanded = set()
        self.rejected = set()
        self.linear = deque()
        self.heap = []

    def seek(self, trace, index):
        key = trace.archive.id, trace.number
        if self.identity != key or index < self.index:
            self.reset(key)
        while self.index < index:
            self.index += 1
            event = trace.playback_event(self.index)
            if event.get("phase") is not None and event["phase"] != self.phase:
                self.phase = event["phase"]
                self.expanded.clear()
                self.rejected.clear()
                self.linear.clear()
                self.heap.clear()
            node, kind = event.get("node"), event["kind"]
            if node is not None:
                self.active = node
                if kind == "expanded":
                    self.expanded.add(node)
                if event.get("accepted") is False or (event.get("reason") and kind in
                                                       ("edge", "node_rejected", "route_rejected")):
                    self.rejected.add(node)
            item = event.get("operation_item")
            if item is None:
                continue
            if kind == "heap_insert":
                heappush(self.heap, (item["priority"], item["sequence"], item["node"]))
            elif kind == "heap_remove" and self.heap:
                heappop(self.heap)
            elif kind in ("push", "enqueue"):
                self.linear.append(item["node"])
            elif kind == "pop" and self.linear:
                self.linear.pop()
            elif kind == "dequeue" and self.linear:
                self.linear.popleft()


class MissionResults:
    def __init__(self, directory=Path("mission_history")):
        self.directory = Path(directory)
        self.live = None
        self.live_world = None
        self.view = None
        self.document = {}
        self.victim_details = None
        self.open = False
        self.history = False
        self.section = "Mission Summary"
        self.filters = {}
        self.offset = 0
        self.index = 0
        self.trace = None
        self.playing = False
        self.elapsed = 0
        self.notice_scroll = 0
        self.floor = 0
        self.status = ""
        self.playback = Playback()
        self.seen_outcome = None

    def ensure(self, world):
        if self.live_world is world and self.live is not None:
            return
        self.abandon()
        self.live_world = world
        self.live = MissionArchive.create(self.directory)
        world.route_tracer = MissionRecorder(self.live)
        for robot in world.robots:
            world.route_tracer.log(world.steps, f"{robot.id} deployed at exterior pad {robot.position}")
        self.live.save_report(snapshot(world), state="recording")
        self.seen_outcome = None

    def maintain(self, world):
        if self.live_world is not world or self.live is None:
            return
        tag = world.stop_kind
        if (world.complete or world.terminated or world.suspended) and self.seen_outcome != (tag, world.steps):
            self.seen_outcome = tag, world.steps
            self.live.notification(world.steps, world.end_reason or world.mission_state,
                                   "success" if world.complete else "critical", key=("outcome", tag))
            state = "success" if world.complete else "cancelled" if world.terminated else "incomplete"
            self.live.save_report(snapshot(world), state=state)
            self.show(self.live)
        elif world.running and world.steps % 20 == 0:
            self.live.save_report(snapshot(world), state="recording")
        else:
            self.live.checkpoint()

    def abandon(self):
        if self.live is None:
            return
        world = self.live_world
        state = "success" if world.complete else "cancelled" if world.terminated else "incomplete"
        self.live.save_report(snapshot(world), state=state)
        if self.view is self.live:
            self.view = None
            self.open = False
        self.live.close()
        self.live = self.live_world = None

    def show(self, archive, *, calculations=False):
        if self.view is not None and self.view is not self.live and self.view is not archive:
            self.view.close()
        self.view = archive
        self.document = archive.report()
        self.algorithms = archive.algorithms()
        self.open = True
        self.history = False
        self.status = ""
        self.select("All Calculations" if calculations else "Mission Summary")

    def show_history(self):
        self.open = self.history = True
        self.offset = 0
        self.trace = None
        self.playing = False
        self.history_paths = sorted(self.directory.glob("*.sqlite3"),
                                    key=lambda path: path.stat().st_mtime_ns, reverse=True)

    def close(self):
        self.open = self.playing = False
        if self.view is not None and self.view is not self.live:
            self.view.close()
        self.view = None

    def select(self, section):
        self.trace = None
        self.playing = False
        self.section = section
        self.victim_details = None
        self.filters = {}
        prefix = section.removesuffix(" Calculations")
        if prefix != "All" and section.endswith(" Calculations"):
            self.filters["algorithm"] = prefix
        self.offset = 0

    def read_trace(self, identity):
        self.trace = self.view.trace(identity)
        self.index = 0
        self.playing = False
        if self.trace is None:
            self.status = f"Request #{identity} did not finalize. Earlier recorded requests remain available."
        elif self.trace.source_floor is not None:
            self.floor = self.trace.source_floor

    def update(self, dt):
        if self.playing and self.trace:
            self.elapsed += dt
            if self.elapsed >= .24:
                self.elapsed = 0
                self.step(1, manual=False)

    def step(self, move, *, manual=True):
        if self.trace:
            last = max(0, self.trace.playback_count-1)
            self.index = min(last, max(0, self.index + move))
            if manual or self.index == last:
                self.playing = False

    def draw_notifications(self, app, x, y, width, height):
        app.panel(x, y, width, height, PANEL)
        app.txt("Notifications", x+12, y+8, 16, TEXT, bold=True)
        if self.live is None:
            app.txt("Mission events appear after deployment.", x+12, y+36, 13, MUTED, width=width-24)
            return
        if self.live.error:
            app.txt(self.live.error, x+12, y+32, 13, REJECTED, width=width-24)
            return
        if Rect(x, y, width, height).contains(app.pointer()):
            self.notice_scroll = max(0, self.notice_scroll - round(rl.GetMouseWheelMove()) * 3)
        notices = self.live.notices(offset=self.notice_scroll, limit=5)
        remaining = y+height
        y += 32
        for tick, level, message in notices:
            if y+17 > remaining:
                break
            y += app.txt(f"{tick:>3}  {message}", x+12, y, 12, EVENT_COLORS[level], width=width-24)

    def draw(self, app):
        layout = app.layout
        x, y, w, h = 24, 78, layout.width-48, layout.height-120
        app.panel(x, y, w, h, PANEL, FRONTIER, .02)
        app.txt("Mission History" if self.history else "Mission Results", x+16, y+10, 24, TEXT, bold=True)
        if app.button("Close", x+w-84, y+10, 68, 28):
            self.close()
            return
        if app.button("History", x+w-170, y+10, 76, 28):
            self.show_history()
        if self.history:
            self.draw_history(app, x+16, y+60, w-32, h-70)
            return
        if self.view is None:
            return
        if self.trace:
            self.draw_trace(app, x+16, y+50, w-32, h-60)
            return
        self.draw_menu(app, x+16, y+53, w-32)
        if self.section.endswith("Calculations"):
            self.draw_requests(app, x+16, y+172, w-32, h-187)
        else:
            self.draw_report(app, x+16, y+170, w-32, h-182)

    def draw_history(self, app, x, y, width, height):
        if not self.history_paths:
            app.txt("No saved missions", x, y, 16, MUTED)
        count = min(12, int((height-40)//32))
        for index, path in enumerate(self.history_paths[self.offset:self.offset+count]):
            archive = self.live if self.live and path == self.live.path else None
            if archive is None:
                archive = MissionArchive(path)
                document = archive.report()
                archive.close()
            else:
                document = archive.report()
            mission = document.get("mission", {})
            label = (f"{mission.get('scenario', mission.get('config', {}).get('scenario', 'Mission'))}  /  "
                     f"{document['record_state']}  /  {document.get('exported_at', '')}  /  {path.stem[:10]}")
            if app.button(label, x, y+32*index, width, 29):
                self.show(self.live if self.live and path == self.live.path else MissionArchive(path))
                return
        self.pagination(app, x, y+height-34, width, count, self.offset+count < len(self.history_paths))

    def draw_menu(self, app, x, y, width):
        columns = 5
        cell = width/columns
        for index, section in enumerate(REPORTS + ("Notifications",)):
            algorithm = section.removesuffix(" Calculations")
            enabled = (not section.endswith("Calculations") or algorithm == "All" or algorithm in self.algorithms)
            hint = f"No {algorithm} executions were recorded for this saved mission." if not enabled else None
            if app.button(section, x+index%columns*cell, y+index//columns*35, cell-5, 30,
                          section == self.section, enabled=enabled, hint=hint):
                if section == "Export All Reports":
                    try:
                        self.status = f"Exported to {self.view.export(self.directory / 'exports')}"
                    except (OSError, ValueError) as error:
                        self.status = f"Export failed. {error}"
                else:
                    self.select(section)

    def pagination(self, app, x, y, width, count, has_next):
        if app.button("Previous page", x, y, 120, 28, enabled=self.offset > 0):
            self.offset = max(0, self.offset-count)
        if app.button("Next page", x+127, y, 100, 28, enabled=has_next):
            self.offset += count
        error = self.document.get("evidence_error") or self.status
        if error:
            app.txt(error, x+238, y+4, 13, REJECTED if self.document.get("evidence_error") else MUTED,
                    width=width-238)

    def draw_requests(self, app, x, y, width, height):
        column = width/4
        for index, field in enumerate(FILTERS):
            left, top = x+index%4*column, y+index//4*32
            selected = self.filters.get(field)
            label = f"{field.capitalize()}  {selected if selected is not None else 'Any'}"
            if len(label) > 30 and column < 245:
                label = label[:28]+"..."
            if app.button(label, left, top, column-6, 28, selected is not None):
                choices = sorted(self.algorithms) if field == "algorithm" else self.view.choices(field)
                values = [None, *choices]
                self.filters[field] = values[(values.index(selected)+1) % len(values)]
                self.offset = 0
        if app.button("Clear filters", x+3*column, y+32, column-6, 28):
            self.filters.clear()
            self.offset = 0
        n = max(1, int((height-105)//32))
        rows = self.view.requests(filters=self.filters, offset=self.offset, limit=n+1)
        app.txt(f"{self.view.request_count()} recorded requests", x, y+64, 13, MUTED)
        for index, (identity, robot, tick, objective, victim, room, selected, executed, result, steps) in enumerate(rows[:n]):
            label = f"#{identity}   Tick {tick}   {robot}   {objective}   {result or 'incomplete evidence'}   /   {steps} steps"
            if app.button(label, x, y+83+index*32, width, 29):
                self.read_trace(identity)
                return
        self.pagination(app, x, y+height-26, width, n, len(rows) > n)

    def draw_trace(self, app, x, y, width, height):
        trace = self.trace
        if app.button("Requests", x, y, 95, 29):
            self.trace = None
            self.playing = False
            return
        for index, (label, action) in enumerate((
            ("Previous", lambda: self.step(-1)), ("Next", lambda: self.step(1)),
            ("Pause" if self.playing else "Play", self.toggle), ("Reset", self.reset_playback))):
            if app.button(label, x+102+index*84, y, 78, 29, enabled=trace.playback_count > 0):
                action()
        app.txt(f"#{trace.number}  {trace.robot}  /  tick {trace.tick}  /  {trace.purpose}", x, y+37,
                17, TEXT, bold=True, width=width)
        map_width = width*.51
        if trace.playback_count:
            self.playback.seek(trace, self.index)
        floors = self.document.get("map", {}).get("floors", 0)
        for floor in range(floors):
            label = "Roof" if floor == floors-1 else f"F{floor+1}"
            if app.button(label, x+floor*46, y+64, 43, 24, floor == self.floor):
                self.floor = floor
        self.draw_map(app, trace, x, y+93, map_width, height-98)
        details_x, details_y = x+map_width+12, y+64
        details_w = width-map_width-12
        AlgorithmInspector._draw_record(self, app, trace, details_x, details_y, details_w, y+height-82)
        if trace.playback_count:
            event = trace.playback_event(self.index)
            source = event.get("original_request") or event.get("request_id")
            if source and source != trace.number and app.button(f"Open linked request #{source}", details_x,
                                                                  y+height-70, min(details_w, 235), 28):
                self.read_trace(source)
            if "operation_item" in event:
                samples = [node for _, _, node in self.playback.heap[:6]] or list(self.playback.linear)[:6]
                app.txt(f"Frontier size {event['frontier_size']}   {samples}", details_x, y+height-35,
                        13, FRONTIER, width=details_w)

    def toggle(self):
        self.playing = not self.playing

    def reset_playback(self):
        self.index = 0
        self.playing = False

    def draw_map(self, app, trace, x, y, w, h):
        map_data = self.document.get("map", {})
        if not map_data:
            return
        app.panel(x, y, w, h)
        state = self.playback
        size = min((w-28)/(map_data["width"]+10), (h-26)/(map_data["height"]+8))
        left = x+(w-map_data["width"]*size)/2
        top = y+(h-map_data["height"]*size)/2

        def point(cell):
            return left+(cell[2]+.5)*size, top+(cell[1]+.5)*size

        blocked = {tuple(c) for c in map_data["blocked"]}
        for cell in map_data["indoor"]:
            if cell[0] == self.floor:
                cx, cy = point(cell)
                rl.DrawRectangleRec((cx-size/2, cy-size/2, size-1, size-1),
                                    (59, 74, 97, 255) if tuple(cell) not in blocked else (94, 49, 58, 255))
        if trace.playback_count:
            frontier = [node for _, _, node in state.heap] or state.linear
            for nodes, color in ((state.expanded, EXPANDED), (state.rejected, REJECTED), (frontier, FRONTIER),
                                 ((state.active,), CURRENT)):
                for node in nodes:
                    if isinstance(node, tuple) and len(node) == 3 and node[0] == self.floor:
                        rl.DrawCircleV(point(node), max(2, size*.19), color)
        event = trace.playback_event(self.index) if trace.playback_count else {}
        route = event.get("path", ()) or trace.result.get("path", ())
        for a, b in zip(route, route[1:]):
            if a[0] == b[0] == self.floor:
                rl.DrawLineEx(point(a), point(b), max(2, size*.13), PATH)

    def draw_report(self, app, x, y, width, height):
        if self.victim_details:
            self.draw_victim_evidence(app, x, y, width, height)
            return
        mission = self.document.get("mission", {})
        if self.section == "Mission Summary":
            state = self.document.get("record_state", "")
            title = mission.get("mission_state", state)
            if state in ("incomplete", "interrupted") and title != "AWAITING RECOVERY":
                title = "MISSION INCOMPLETE / " + title
            rows = [
                (title, mission.get("end_reason") or ("Latest saved checkpoint" if state == "interrupted" else "")),
                ("Victims", f"{mission.get('survivors_total', 0)} total  /  "
                 f"{mission.get('survivors_detected', 0)} found  /  {mission.get('survivors_undetected', 0)} not found  /  "
                 f"{mission.get('survivors_delivered_total', 0)} delivered  /  "
                 f"{mission.get('survivors_unresolved', 0)} unresolved"),
                ("Rooms fully inspected", f"{mission.get('room_search', {}).get('fully_inspected', 0)} of "
                 f"{mission.get('room_search', {}).get('total', 0)} / "
                 f"{mission.get('room_search', {}).get('total', 0)-mission.get('room_search', {}).get('fully_inspected', 0)} unfinished"),
                ("Unresolved victims", ", ".join(item["victim"] for item in self.document.get("failures", ())) or "None"),
                ("Status", "Physical recovery can be reviewed and the active mission resumed."
                 if self.view is self.live and self.live_world.suspended else "Saved mission record"),
            ]
        elif self.section == "Robot Reports":
            rows = [(r["robot_id"], f"{r.get('status', '')}  {r.get('position', '')}  "
                     f"{r.get('failure_reason') or ''}") for r in self.document.get("robots", ())]
        elif self.section == "Victim Reports":
            rows = [(r["victim_id"], f"{r.get('rescue_detail', '')}  "
                     f"Discovery {r.get('rescue_explanation', {}).get('discovery_tick')}  "
                     f"Delivery {r.get('rescue_explanation', {}).get('final_delivery_tick')}")
                    for r in self.document.get("survivors", ())]
        elif self.section == "Room Search Reports":
            rows = [(r["room_id"], f"{r.get('state', '')}  entered {r.get('first_entry')}  "
                     f"remaining cells {len(r.get('remaining_inspection_cells', ()))}")
                    for r in self.document.get("rooms", ())]
        elif self.section == "Battery Reports":
            rows = [(r["robot_id"], f"{r.get('usable_energy', 0):.2f} usable  /  "
                     f"{r.get('charging_visits', 0)} charge visits  /  {r.get('energy', {})}")
                    for r in self.document.get("robots", ())]
        elif self.section == "Disaster Reports":
            flood = mission.get("flood_hydraulics")
            rows = [("Scenario", str(mission.get("scenario", mission.get("config", {}))))]
            if flood:
                rows.append(("Volume", f"{flood['volume_l']} L / maximum {flood['max_depth_mm']} mm"))
                roof = self.document.get("map", {}).get("floors", 0) - 1
                depths = flood.get("floors_max_depth_mm", {})
                for floor, tick in flood["first_wet_tick_by_floor"].items():
                    name = "Rooftop" if int(floor) == roof else f"F{int(floor) + 1}"
                    depth = depths.get(floor, 0)
                    rows.append((name, f"Water arrived at tick {tick} / current peak {depth} mm"))
        elif self.section == "Helicopter Reports":
            aircraft = mission.get("helicopter", {})
            rows = [("Aircraft", f"{aircraft.get('state', '')}  /  Capacity {aircraft.get('capacity', '')}")]
            rows += [(f"Trip {i+1}", f"{len(trip['passengers'])} passengers  /  {trip['departure_reason']}  /  "
                      f"delivered {trip.get('delivered')}") for i, trip in enumerate(aircraft.get("trips", ()))]
        elif self.section == "Notifications":
            rows = [(f"Tick {tick} / {level}", message) for tick, level, message in
                    self.view.notices(offset=self.offset, limit=13)]
        else:
            rows = [(item["victim"], f"{item['detail']}  /  Position {item['position']}  /  "
                     f"Discovery {item['discovery_tick']}  /  Last progress {item['last_progress_tick']}  /  "
                     f"Severity {item['observed_severity']}  /  Deadline {item['observed_hazard_deadline']}  /  "
                     f"{item['next_action']}") for item in self.document.get("failures", ())]
        if self.section == "Notifications":
            subset = rows
            count = 8
            more = len(rows) > count
        else:
            count = max(1, int((height-44)//53))
            subset = rows[self.offset:self.offset+count]
            more = self.offset+count < len(rows)
        yy = y+20
        for title, detail in subset[:count]:
            if yy+35 > y+height-32:
                break
            victim = next((v for v in self.document.get("failures", ()) if v["victim"] == title), None)
            if self.section == "Failure Analysis" and victim:
                if app.button(title + "  Details", x, yy, 134, 25):
                    self.victim_details = victim
                    self.offset = 0
                    return
                yy += 27
            else:
                yy += app.txt(title, x, yy, 15, TEXT, bold=True, width=width)
            yy += app.txt(detail, x, yy, 13, MUTED, width=width)+7
        if not rows:
            app.txt("No entries in this report.", x, y+24, 15, MUTED)
        self.pagination(app, x, y+height-26, width, count, more)


    def draw_victim_evidence(self, app, x, y, width, height):
        item = self.victim_details
        if app.button("Back", x, y, 70, 28):
            self.victim_details = None
            self.offset = 0
            return
        app.txt(f"{item['victim']}  /  {item['stage']}", x+84, y+4, 17, TEXT, bold=True, width=width-84)
        lines = [
            f"{item['cause']}  /  {item['detail']}",
            f"Last known position {item['position']}  /  Discovery {item['discovery_tick']}  /  "
            f"Last progress {item['last_progress_tick']}",
            f"Hazard {item['observed_severity']}  /  Deadline {item['observed_hazard_deadline']}",
            f"Recovery option  {item['next_action']}",
        ]
        lines += [f"Tick {row['tick']}  /  Assigned {row['robot']}" for row in item["previous_assignments"]]
        review = item.get("latest_rejection")
        if review:
            lines.append("Latest rejection  " + "  /  ".join(f"{k} = {v}" for k, v in review.items()))
        lines += [f"Tick {row['tick']}  /  {row.get('robot') or ''} {row['details']}"
                  for row in item["rescue_attempts"]]
        lines += [f"Tick {row['tick']}  /  {row['event']}" for row in item["history"]]
        count = max(1, int((height-87)//37))
        for index, line in enumerate(lines[self.offset:self.offset+count]):
            app.txt(line, x, y+42+index*37, 14, MUTED, width=width)
        self.pagination(app, x, y+height-28, width, count, self.offset+count < len(lines))
