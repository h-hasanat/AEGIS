"""Bounded playback of completed search events in the simulation sidebar."""

from math import ceil, hypot, inf

import raylib as rl

from aegis_navigation_instrumentation import OPERATION, RouteTrace, TraceRecorder
from aegis_ui_algorithm_inspector import MUTED, OP_LABELS, TEXT, calculation_lines, value
from aegis_ui_layout import Rect, wrap_text


GRAPH = (11, 18, 32, 255)
LINE = (43, 64, 87, 255)
EDGE = (93, 119, 145, 255)
ROUTE = (53, 205, 181, 255)
FOCUS = (248, 188, 98, 255)
REJECTED = (229, 106, 100, 255)
ROW = (24, 54, 61, 255)


class LiveTrace(RouteTrace):
    """Record priorities and frontier sizes without copying the frontier."""

    live_preview = True
    frontier_limit = 0
    path_weights = ()

    def operation(self, pending, node, depth, insert, *, records, parent=None, **fields):
        kind = OPERATION[self.phase["structure"]][not insert]
        size = len(pending)
        self._counts["maximum_frontier"] = max(self._counts["maximum_frontier"], size)
        self.event(kind, node=node, depth=depth, parent=parent, frontier_size=size, **fields)


class LiveRecorder(TraceRecorder):
    trace_type = LiveTrace

    def matches(self, robot, purpose, algorithm):
        if self.robot is None:
            return self.remaining > 0 and self.algorithm == algorithm
        return super().matches(robot, purpose, algorithm)


def location(cell):
    return tuple(cell) if isinstance(cell, (tuple, list)) and len(cell) == 3 and all(
        isinstance(component, int) for component in cell
    ) else None


def event_label(event, algorithm=None):
    kind = event["kind"]
    if event.get("candidate") is not None and event.get("current_distance") is not None:
        candidate = f"{value(event['current_distance'])} + {value(event['weight'])} = {value(event['candidate'])}"
        change = f"  |  prior {value(event.get('previous'))}"
        return "Accepted" if event.get("accepted") else "Rejected", candidate + change
    if event.get("h") is not None and event.get("f") is not None:
        if algorithm == "Dijkstra":
            return "Heap priority", f"Priority = g = {value(event['g'])}"
        return "Heap priority", f"f = g + h = {value(event['g'])} + {value(event['h'])} = {value(event['f'])}"
    if kind == "edge":
        reason = event.get("reason")
        cost = f"Weight {value(event.get('weight'))}"
        if event.get("base_cost") is not None:
            cost += (f" = {value(event['base_cost'])} base + {value(event.get('vertical_cost'))} stairs"
                     f" + {value(event.get('hazard_cost'))} risk")
        return cost, reason or "Edge checked"
    title = OP_LABELS.get(kind, kind.replace("_", " ").capitalize())
    parts = []
    if event.get("depth") is not None:
        parts.append(f"Depth {event['depth']}")
    if event.get("g") is not None:
        parts.append(f"g = {value(event['g'])}")
    if event.get("parent") is not None:
        _, row, col = event["parent"]
        parts.append(f"Parent R{row + 1} C{col + 1}")
    if event.get("frontier_size") is not None:
        parts.append(f"Frontier {event['frontier_size']}")
    return title, "  |  ".join(parts) or event.get("reason") or ""


class LiveSearchPanel:
    FRAME_SECONDS = .17
    VISIBLE_STEPS = 24
    HISTORY_LIMIT = 12
    SAMPLE_LIMIT = 4096
    GRAPH_CONTEXT_LIMIT = 1536

    def __init__(self):
        self.visible = False
        self.expanded = False
        self.robot = None
        self.version = 0
        self._mission = None
        self._algorithm = None
        self._sequence = 0
        self.records = []
        self.follow_latest = True
        self.full_next = False
        self.next_tick = 0
        self._show(None, 0)

    def _show(self, trace, now):
        self.trace = trace
        self.index = 0
        self.playing = True
        self.due = now + self.FRAME_SECONDS
        self.floor = None
        self.events = trace.steps if trace is not None else ()
        if trace is not None and trace.playback_count > len(self.events):
            self.events = self.events + [trace.playback_event(i)
                                         for i in range(len(self.events), trace.playback_count)]
        self.edges = {}
        self.weights = {}
        for event in self.events[:self.GRAPH_CONTEXT_LIMIT]:
            if event["kind"] != "edge":
                continue
            start, end = location(event.get("source")), location(event.get("node"))
            if not start or not end or start == end:
                continue
            phase = event["phase"]
            a, b = sorted((start, end))
            self.edges.setdefault((phase, a, b), event)
            if phase is not None and not event.get("reason"):
                self.weights[(trace.phases[phase]["algorithm"], start, end)] = event["weight"]
        if trace is not None:
            route = trace.result.get("path", ())
            for start, end, weight in zip(route, route[1:], trace.path_weights):
                self.weights[(trace.result["algorithm"], start, end)] = weight
        self.version += 1

    def bind(self, world):
        if self._mission is not world:
            self._mission = world
            self.records.clear()
            self.follow_latest = True
            self.expanded = False
            self.full_next = False
            self._sequence = 0
            self.next_tick = 0
            self._show(None, 0)
        if self._algorithm != world.algorithm:
            self._algorithm = world.algorithm
            self.next_tick = 0

    def reviewing(self, world):
        return self.visible and self.expanded and not world.running

    def matching_records(self):
        return [trace for trace in self.records if self.robot is None or trace.robot == self.robot]

    def select(self, robot, now=0):
        if robot != self.robot:
            self.robot = robot
            self.follow_latest = True
            self.next_tick = 0
            matches = self.matching_records()
            self._show(matches[-1] if matches else None, now)

    def prepare(self, world, now):
        self.bind(world)
        if world.steps < self.next_tick or not world.fleet:
            return None
        if not self.full_next:
            if self.visible and self.follow_latest:
                if self.trace and (not self.playing or self.index < len(self.events) - 1 or now < self.due + .75):
                    return None
            elif self.records and world.steps - self.records[-1].tick < 24:
                return None
        existing = getattr(world, "route_tracer", None)
        if existing is not None and (existing.remaining or getattr(existing, "automatic", False)
                                     or any(existing.observing(robot.id) for robot in world.fleet)):
            return None
        self.next_tick = world.steps + 2
        robot = self.robot if self.visible or self.full_next else None
        recorder = LiveRecorder(steps=inf if self.full_next else self.SAMPLE_LIMIT, requests=1)
        recorder.sequence = self._sequence
        recorder.arm(robot, algorithm=world.algorithm.value)
        return recorder

    def accept(self, recorder, now):
        if recorder is None or not recorder.records:
            return
        trace = recorder.records[-1]
        self._sequence = recorder.sequence
        if not trace.phases or not any(event["kind"] == "edge" and "weight" in event
                                       for event in trace.steps[:self.GRAPH_CONTEXT_LIMIT]):
            return
        if trace.budget == inf:
            self.full_next = False
            # Keep one unlimited trace alongside the bounded mission history.
            self.records[:] = [old for old in self.records if old.budget != inf]
        self.records.append(trace)
        if len(self.records) > self.HISTORY_LIMIT:
            remove = next(i for i, old in enumerate(self.records) if old.budget != inf and old is not self.trace)
            del self.records[remove]
        if (self.visible and (self.follow_latest or self.trace not in self.records)
                and (self.robot is None or self.robot == trace.robot)):
            self._show(trace, now)
        else:
            self.version += 1

    def advance(self, now):
        if self.visible and self.playing and self.events and self.index < len(self.events) - 1 and now >= self.due:
            self.index = min(len(self.events) - 1, self.index + ceil(len(self.events) / self.VISIBLE_STEPS))
            self.due = now + self.FRAME_SECONDS
            self.version += 1

    def seek(self, index):
        self.index = min(len(self.events) - 1, max(0, index))
        self.playing = False
        self.follow_latest = False
        self.version += 1

    def draw(self, app, area):
        world = app.world
        self.bind(world)
        expanded = self.reviewing(world)
        app.panel(area.x, area.y, area.w, area.h, radius=.04)
        x, y, width = area.x + 13, area.y + 12, area.w - 26
        ended = world.complete or world.terminated
        title = "Mission search review" if ended else "Live calculations"
        app.txt(title, x, y, 21, TEXT, bold=True)
        if app.button("Close", x + width - 65, y, 65, 27):
            self.visible = self.expanded = False
            return
        if app.button("Sidebar" if expanded else "Expand", x + width - 145, y, 73, 27,
                      enabled=self.trace is not None and not world.running,
                      hint="Pause the mission or open this view after it ends."):
            self.expanded = not expanded
        y += 38
        choices = (None, *(robot.id for robot in world.fleet))
        if self.robot not in choices:
            self.select(None, app.elapsed)
        forward = app.button(">", x + 102, y, 27, 27, enabled=len(choices) > 1, hint="Next robot")
        back = app.button("<", x, y, 27, 27, enabled=len(choices) > 1, hint="Previous robot")
        if forward or back:
            self.select(choices[(choices.index(self.robot) + int(forward) - int(back)) % len(choices)], app.elapsed)
        app.txt(self.robot or "Auto", x + 37, y + 5, 15, TEXT, bold=True)
        app.txt(world.algorithm.value, x + 146, y + 5, 15, ROUTE, bold=True)
        if not ended and app.button("Cancel full" if self.full_next else "Full next search",
                                    x + width - 131, y, 131, 27, active=self.full_next,
                                    hint="Capture all calculation events for one upcoming search."):
            self.full_next = not self.full_next
            self.next_tick = 0
        y += 37
        choices = self.matching_records()
        if choices and (self.trace not in choices or self.follow_latest and self.trace is not choices[-1]):
            self._show(choices[-1], app.elapsed)
        if not choices:
            message = ("No search was captured for this robot." if ended else
                       "Waiting for a search." if world.running else "Deploy or resume to capture a search.")
            app.txt(message, x, y, 15, MUTED, width=width)
            return

        selected = choices.index(self.trace)
        back = app.button("<", x, y, 26, 26, enabled=selected > 0, hint="Previous captured search")
        forward = app.button(">", x + 32, y, 26, 26, enabled=selected < len(choices) - 1, hint="Next captured search")
        if back or forward:
            self.follow_latest = False
            self._show(choices[selected + int(forward) - int(back)], app.elapsed)
            self.playing = False
        if app.button("Latest", x + width - 70, y, 70, 26, active=self.follow_latest):
            self.follow_latest = True
            if self.trace is not choices[-1]:
                self._show(choices[-1], app.elapsed)
            else:
                self.playing = True
        trace = self.trace
        caption = f"#{trace.number}  {trace.robot}  /  {trace.selected}  /  Tick {trace.tick}"
        app.txt(caption, x + 67, y + 5, 13, TEXT, bold=True, width=width - 144)
        y += 34

        shown_index = self.index
        event = self.events[shown_index]
        active = location(event.get("node")) or location(event.get("source")) or trace.target or trace.source
        floor = active[0] if self.floor is None else self.floor
        split = expanded and width >= 800
        graph_width = round(width * .53) if split else width
        if expanded:
            if app.button("F -", x + graph_width - 64, y, 28, 24, enabled=floor > 0, hint="Previous graph floor"):
                self.floor = floor = floor - 1
            if app.button("F +", x + graph_width - 30, y, 28, 24,
                          enabled=floor < world.roof_floor, hint="Next graph floor"):
                self.floor = floor = floor + 1
        label = "Roof" if floor == world.roof_floor else f"F{floor + 1}"
        app.txt(f"Weighted floor graph  /  {label}", x, y + 3, 16, TEXT, bold=True)
        graph_top = y + 29
        remaining = area.bottom - graph_top
        graph_height = max(95, remaining - 80) if split else max(82, min(245, remaining * .42))
        result = trace.result
        path = result.get("path", ())
        candidate = next((stage for stage in trace.phases
                          if stage.get("path") and tuple(stage["path"]) != tuple(path)), None)
        self._draw_graph(app, Rect(x, graph_top, graph_width, graph_height), floor, event, active, candidate)
        y = graph_top + graph_height + 9
        outcome = result.get("status")
        if path:
            prefix = "Chosen" if outcome == "route adopted" else "Found"
            summary = f"{prefix} {result.get('algorithm')}  /  {len(path)-1} moves  /  Cost {value(result.get('path_cost'))}"
            tint = ROUTE
        else:
            summary = f"Result  /  {outcome or trace.phases[-1].get('reason') or 'Route pending'}"
            tint = FOCUS
        app.panel(x, y, graph_width, 31, ROW, LINE, .13)
        app.txt(summary, x + 8, y + 7, 14, tint, bold=True, width=graph_width - 16)
        y += 38
        if candidate:
            summary = (f"{candidate['algorithm']} candidate  /  {len(candidate['path'])-1} moves"
                       f"  /  Cost {value(candidate['cost'])}")
            y += app.txt(summary, x + 8, y, 12, FOCUS, width=graph_width - 16)

        table_x, table_y, table_width = (x + graph_width + 18, graph_top - 27, width - graph_width - 18) if split else (
            x, y, width
        )
        self._draw_events(app, Rect(table_x, table_y, table_width, max(0, area.bottom - table_y - 8)),
                          expanded, shown_index)

    def _draw_events(self, app, area, expanded, shown_index):
        if area.h < 70:
            return
        x, y, width = area.x, area.y, area.w
        app.txt("Search calculations", x, y, 16, TEXT, bold=True)
        progress = f"Event {shown_index + 1:,}/{len(self.events):,}"
        app.txt(progress, area.right - app.measure(progress, 12), y + 3, 12, MUTED)
        y += 26
        if app.button("Pause playback" if self.playing else "Play events", x, y, 129, 26):
            if not self.playing and self.index >= len(self.events) - 1:
                self.index = 0
            self.playing = not self.playing
            self.due = app.elapsed + self.FRAME_SECONDS
            self.version += 1
        prev = app.button("<", x + 136, y, 26, 26, enabled=shown_index > 0, hint="Previous calculation")
        following = app.button(">", x + 167, y, 26, 26,
                               enabled=shown_index < len(self.events) - 1, hint="Next calculation")
        if prev or following:
            self.seek(shown_index + int(following) - int(prev))
        rail = Rect(x + 203, y + 5, width - 203, 18)
        app.panel(rail.x, rail.y + 6, rail.w, 6, LINE, LINE, .15)
        ratio = shown_index / max(1, len(self.events) - 1)
        rl.DrawCircleV((rail.x + 3 + ratio * (rail.w - 6), rail.y + 9), 4, ROUTE)
        if app.left_pressed() and rail.contains(app.pointer()):
            self.seek(round((app.pointer()[0] - rail.x) / rail.w * (len(self.events) - 1)))
        y += 35
        if self.trace.dropped_steps:
            y += app.txt(f"Preview limit reached. {self.trace.dropped_steps:,} later events were not retained.",
                         x, y, 12, FOCUS, width=width) + 4
        if expanded:
            current = self.events[shown_index]
            stage = self.trace.phases[current["phase"]] if current["phase"] is not None else None
            title, summary = event_label(current, stage["algorithm"] if stage is not None else None)
            y += app.txt(f"{title}  /  {summary}" if summary else title,
                         x + 5, y, 15, ROUTE, bold=True, width=width - 10) + 4
            details = calculation_lines(current, stage)
            if details:
                y += app.txt("\n".join(details), x + 5, y, 13, TEXT, width=width - 10) + 8
            split = round(width * .45)
            app.txt("Operation", x + 5, y, 13, MUTED, bold=True)
            app.txt("Calculation", x + split + 5, y, 13, MUTED, bold=True)
            y += 22

        row_count = max(0, min(12 if expanded else 5, int((area.bottom - y) / 39)))
        first = max(0, min(shown_index - row_count // 2, len(self.events) - row_count))
        for index in range(first, first + row_count):
            event = self.events[index]
            current = index == shown_index
            rect = Rect(x, y, width, 37)
            if current:
                rl.DrawRectangleRec((x, y, width, 37), ROW)
            if app.left_pressed() and rect.contains(app.pointer()):
                self.seek(index)
            phase = event["phase"]
            title, detail = event_label(event, self.trace.phases[phase]["algorithm"] if phase is not None else None)
            node = location(event.get("node")) or location(event.get("source"))
            if node:
                title += f"  /  R{node[1] + 1} C{node[2] + 1}"
            if expanded:
                title = f"{index+1:,}  {title}"
            color = ROUTE if current else MUTED
            if expanded:
                rl.DrawLineEx((x, y), (area.right, y), 1, LINE)
                app.txt(title, x + 5, y + 9, 14, color, bold=True, width=split - 10)
                app.txt(detail, x + split + 5, y + 9, 13, TEXT, width=width - split - 10)
            else:
                app.txt(title, x + 5, y + 3, 12, color, bold=True)
                clipped = wrap_text(detail, width - 10, lambda text: app.measure(text, 11))
                app.txt(clipped[0] + ("..." if len(clipped) > 1 else ""), x + 5, y + 19, 11, TEXT)
            y += 39

    def _draw_graph(self, app, area, floor, event, active, candidate):
        app.panel(area.x, area.y, area.w, area.h, GRAPH, LINE, .10)
        path = self.trace.result.get("path", ())
        alternative = candidate["path"] if candidate else ()
        phase = event["phase"]
        links = [(a, b, info) for (stage, a, b), info in self.edges.items()
                 if a[0] == b[0] == floor and (phase is None or stage == phase)]
        nodes = {cell for route in (path, alternative) for cell in route if cell[0] == floor}
        nodes.update(cell for a, b, _ in links for cell in (a, b))
        start, end = location(event.get("source")), location(event.get("node"))
        nodes.update(cell for cell in (start, end, active) if cell is not None and cell[0] == floor)
        if not nodes:
            app.txt("The captured search has no links on this floor.", area.x + 15, area.y + 18, 14,
                    MUTED, width=area.w - 30)
            return
        min_row, max_row = min(c[1] for c in nodes), max(c[1] for c in nodes)
        min_col, max_col = min(c[2] for c in nodes), max(c[2] for c in nodes)
        scale = min((area.w - 64) / max(2, max_col - min_col), (area.h - 56) / max(2, max_row - min_row), 92)

        def project(cell):
            return (area.x + area.w / 2 + (cell[2] - (max_col + min_col) / 2) * scale,
                    area.y + area.h / 2 + (cell[1] - (max_row + min_row) / 2) * scale)

        def weight_label(a, b, weight, tint):
            text = value(weight)
            size = 14 if area.w > 530 else 12
            center = (a[0] + b[0]) / 2, (a[1] + b[1]) / 2
            half = app.measure(text, size, True) / 2
            rl.DrawRectangleRounded((center[0] - half - 5, center[1] - 9, 2 * half + 10, 18), .4, 4, GRAPH)
            app.txt(text, center[0] - half, center[1] - 7, size, tint, bold=True)

        def arrow(a, b, tint, width):
            dx, dy = b[0] - a[0], b[1] - a[1]
            distance = hypot(dx, dy)
            if not distance:
                return
            ux, uy = dx / distance, dy / distance
            tip = b[0] - ux * 6, b[1] - uy * 6
            rl.DrawLineEx(a, tip, width, tint)
            if distance > 22:
                for side in (-1, 1):
                    tail = tip[0] - (ux + uy * side * .6) * 7, tip[1] - (uy - ux * side * .6) * 7
                    rl.DrawLineEx(tail, tip, width, tint)

        for a, b, info in links:
            seen = info["index"] <= event["index"]
            tint = REJECTED if seen and info.get("reason") else EDGE if seen else LINE
            rl.DrawLineEx(project(a), project(b), 1.15, tint)
        for cell in nodes:
            rl.DrawCircleV(project(cell), 2 if scale < 23 else 3.5, EDGE)
        selected_links = set(zip(path, path[1:]))
        for a, b in zip(alternative, alternative[1:]):
            if a[0] == b[0] == floor and (a, b) not in selected_links:
                first, last = project(a), project(b)
                if scale > 24:
                    for offset in (0, .36, .72):
                        dash_start = tuple(f + (l - f) * offset for f, l in zip(first, last))
                        dash_end = tuple(f + (l - f) * (offset + .22) for f, l in zip(first, last))
                        rl.DrawLineEx(dash_start, dash_end, 2.1, FOCUS)
                else:
                    rl.DrawLineEx(first, last, 1.8, FOCUS)
        for a, b in zip(path, path[1:]):
            if a[0] == b[0] == floor:
                first, last = project(a), project(b)
                arrow(first, last, ROUTE, 3)
                weight = self.weights.get((self.trace.result.get("algorithm"), a, b))
                if weight is not None and scale >= 25:
                    weight_label(first, last, weight, ROUTE)
            elif floor == a[0] or floor == b[0]:
                cell, other = (a, b) if a[0] == floor else (b, a)
                px, py = project(cell)
                rl.DrawCircleLinesV((px, py), 7, ROUTE)
                label = "Roof" if other[0] == self._mission.roof_floor else f"F{other[0]+1}"
                app.txt(label, px + 7, py - 13, 11, ROUTE)
        for cell, name in ((path[0] if path else self.trace.source, "Start"),
                           (path[-1] if path else self.trace.target, "Goal")):
            if cell and cell[0] == floor and cell in nodes:
                px, py = project(cell)
                rl.DrawCircleV((px, py), 6, ROUTE)
                app.txt(name, px - app.measure(name, 12) / 2, py + 8, 12, TEXT)
        if start and end and start[0] == end[0] == floor:
            a, b = project(start), project(end)
            tint = REJECTED if event.get("reason") else FOCUS
            arrow(a, b, tint, 2.7)
            if event.get("weight") is not None:
                weight_label(a, b, event["weight"], tint)
        if active[0] == floor:
            rl.DrawCircleLinesV(project(active), 8, FOCUS)

