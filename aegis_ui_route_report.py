"""Full floor plans and a standalone report of planned and committed routes."""
import json

from aegis_simulation_building import UNSAFE_SEVERITY


PLAN_COLORS = {
    "walkable": (230, 237, 245, 255),
    "room": (206, 220, 234, 255),
    "wall": (75, 89, 110, 255),
    "damage": (169, 89, 103, 255),
    "hazard": (211, 143, 76, 255),
    "closed_stair": (173, 67, 82, 255),
    "door": (242, 194, 109, 255),
    "stair": (192, 169, 235, 255),
    "exit": (99, 199, 174, 255),
    "pad": (172, 221, 205, 255),
}


def floor_plan(world, floor):
    base, building = world.blueprint, world.building
    roof = floor == world.roof_floor
    margin = 7 if floor == 0 else 0
    rooms = [room for room in base.rooms if room.floor == floor]
    stairs = {a for a, _ in base.vertical if a[0] == floor}
    damage = building.dynamic_obstacles | building.structural_damage | building.closed_exits | world.physics.roof_blocked
    closed = {a: world.blockage_reason(a, b) for (b, a), shaft in base.vertical.items()
              if a[0] == floor and shaft in building.closed_staircases}
    hazard = {cell for cell in world.hazards
              if cell[0] == floor and world.physics.severity(cell) >= UNSAFE_SEVERITY} - damage
    reasons = {cell: world.blockage_reason(cell) for cell in damage | hazard if cell[0] == floor}
    reasons.update(closed)
    return dict(
        floor=floor, label="Rooftop" if roof else f"F{floor + 1}",
        bounds=(-margin, -margin, building.width + margin * 2, building.height + margin * 2),
        rooms=[(room.name, room.top, room.left, room.bottom, room.right) for room in rooms],
        blockers=[(row, col, reason) for (_, row, col), reason in sorted(reasons.items())],
        tiles={kind: sorted((r, c) for f, r, c in cells if f == floor) for kind, cells in (
            ("walkable", base.roof_cells if roof else base.indoor),
            ("room", {cell for room in rooms for cell in base.room_cells[room.name]}),
            ("wall", building.static_blocked),
            ("door", base.doors),
            ("pad", base.roof_zone | ({base.boarding_cell} if base.boarding_cell is not None else set())),
            ("exit", base.exits), ("stair", stairs), ("hazard", hazard),
            ("damage", damage), ("closed_stair", closed),
        )},
    )


def search_links(graph):
    links = set()
    if graph is not None:
        for node, parent in graph.parents.items():
            if parent is not None:
                start, end = graph.cell(parent), graph.cell(node)
                if start != end:
                    links.add(tuple(sorted((start, end))))
    return sorted(links)


def recorded_calculation(world, robot=None, algorithm=None):
    """Find the actual operator-captured request, if the selection matches."""
    recorder = getattr(world, "route_tracer", None)
    for trace in reversed(getattr(recorder, "records", ())):
        if (robot is None or trace.robot == robot) and (algorithm is None or trace.selected == algorithm):
            return trace
    return None


def export_route_report(world, directory):
    graphs = world.search_graphs
    searches = graphs.latest if graphs is not None else {}
    travel = graphs.travel if graphs is not None else {}
    capture = recorded_calculation(world)
    if not (searches or travel or world.terminated or capture):
        raise ValueError("Run the mission to generate routes first.")
    payload = dict(
        scenario=world.scenario.value, tick=world.steps, selected=world.algorithm.value,
        outcome=world.mission_state, reason=world.end_reason,
        width=world.building.width, height=world.building.height,
        calculation=capture.snapshot() if capture is not None else None,
        floors=[floor_plan(world, floor) for floor in range(world.roof_floor + 1)],
        robots=[dict(id=robot.id, block=robot.route_block, moves=travel.get(robot.id, ()), searches={
            algorithm.value: dict(tick=graph.tick, states=len(graph.parents), kind=graph.kind,
                                  cost=graph.cost, path=graph.path, links=search_links(graph))
            for (unit, algorithm), graph in searches.items() if unit == robot.id
        }) for robot in world.fleet],
        colors={kind: "#%02x%02x%02x" % color[:3] for kind, color in PLAN_COLORS.items()},
    )
    # Keep user-defined room names inert inside the embedded JSON script.
    data = json.dumps(payload, separators=(",", ":"), allow_nan=False).replace("<", "\\u003c")
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "route_report.html"
    path.write_text(REPORT_HTML.replace("{{ route_data }}", data), encoding="utf-8")
    return path


REPORT_HTML = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>AEGIS robot route report</title>
<style>
  * { box-sizing: border-box }
  [hidden] { display: none !important }
  body { margin: 0; color: #172c43; background: #edf2f7; font: 16px system-ui, sans-serif }
  main { max-width: 1180px; margin: auto; padding: clamp(16px, 4vw, 46px) }
  h1 { margin: 0 0 .3em; font-size: clamp(1.65rem, 4vw, 2.6rem); line-height: 1.15 }
  h2 { font-size: 1.2rem; margin: 0 }
  p { margin: .4rem 0 }
  .sub { color: #476079 }
  .controls, .floor { background: #fff; border: 1px solid #cdd8e4; border-radius: 10px;
    padding: 18px; margin: 17px 0 }
  .controls { display: flex; gap: 14px; align-items: end; flex-wrap: wrap }
  label { display: grid; gap: 5px; font-weight: 600 }
  select, button { min-height: 36px; padding: 6px 12px; border: 1px solid #9bafc2;
    border-radius: 6px; color: #172c43; background: #fff; font: inherit }
  button { cursor: pointer }
  #step { flex: 1; min-width: 180px }
  .legend { display: flex; flex-wrap: wrap; gap: 8px 18px; margin: 9px 0; font-size: .88rem }
  .legend b { display: inline-block; width: 14px; height: 5px; vertical-align: middle; margin-right: 6px }
  .floor svg { display: block; margin-top: 12px; width: 100%; height: auto; max-height: 630px; background: #f4f7fa }
  .links { stroke: #3979b7; stroke-width: .075; opacity: .66 }
  .planned { stroke: #6946aa; stroke-width: .16; stroke-dasharray: .14 .09 }
  .travel { stroke: #078269; stroke-width: .13 }
  .current { stroke: #a53b1b; stroke-width: .22 }
  .plan-label { fill: #293b51; font-size: .62px; text-anchor: middle; paint-order: stroke;
    stroke: #fff; stroke-width: .14; stroke-linejoin: round }
  .marker { fill: #a53b1b; stroke: #fff; stroke-width: .09 }
  .block-text { color: #882c3d; font-weight: 600 }
  details { margin-top: 12px }
  summary { cursor: pointer; font-weight: 600 }
  table { margin-top: 10px; width: 100%; border-collapse: collapse; font-size: .88rem }
  th, td { text-align: left; padding: 5px 7px; border-bottom: 1px solid #dae3ed }
  #calculations { border-top: 3px solid #078269 }
  #report-body.calculation-view { display: grid; grid-template-columns: minmax(0, 3fr) minmax(0, 2fr);
    gap: 16px; align-items: start }
  .calculation-view #calculations { grid-column: 2; grid-row: 1 }
  .calculation-view #floors { grid-column: 1; grid-row: 1 }
  #calculations .controls { margin: 12px 0; padding: 0; border: 0; align-items: center }
  #calculations label { display: flex; align-items: center }
  #event-number { width: 8em; padding: 6px; font: inherit }
  .fields { display: grid; grid-template-columns: max-content minmax(0, 1fr); gap: .35em 1em }
  .fields dt { font-weight: 600 }
  .fields dd { margin: 0; overflow-wrap: anywhere }
  .edge-accepted { stroke: #367797; stroke-width: .055 }
  .edge-rejected { stroke: #ae454d; stroke-width: .075; stroke-dasharray: .15 .08 }
  .event-edge { stroke: #a53b1b; stroke-width: .19 }
  @media (max-width: 850px) {
    #report-body.calculation-view { display: block }
  }
  @media print {
    body { background: #fff; print-color-adjust: exact; -webkit-print-color-adjust: exact }
    main { padding: 0 } .controls { display: none }
    .floor { break-inside: avoid; break-after: page; margin: 12px 0 }
    .floor:last-child { break-after: auto }
    #report-body.calculation-view { display: block }
  }
</style>
</head>
<body><main>
  <h1>Robot route report</h1>
  <p id="mission" class="sub"></p>
  <p id="result" class="block-text"></p>
  <div class="controls">
    <label>Robot <select id="robot"></select></label>
    <label>Search algorithm <select id="algorithm"><option>BFS</option><option>DFS</option><option>Dijkstra</option><option>A*</option></select></label>
    <label id="step">Travel through move <input id="timeline" type="range" min="0" value="0"></label>
    <button id="calculation-toggle" type="button" aria-controls="calculations" aria-pressed="false">Calculations</button>
    <button id="print" type="button">Print report</button>
  </div>
  <p id="travel" aria-live="polite"></p>
  <p id="search" class="sub"></p>
  <p id="block" class="block-text" aria-live="polite"></p>
  <div class="legend">
    <span><b style="background:#078269"></b>Travel direction</span>
    <span><b style="background:#a53b1b"></b>Highlighted move or edge</span>
    <span><b style="background:#3979b7"></b>Search links</span>
    <span id="rejected-legend" hidden><b style="background:#ae454d"></b>Rejected edge</span>
    <span><b style="background:#6946aa"></b>Planned route</span>
    <span><b style="background:#c0a9eb"></b>Stairs or hatch</span>
    <span><b style="background:#f2c26d"></b>Door</span>
    <span><b style="background:#a95967"></b>Blocked or damaged cell</span>
    <span><b style="background:#ad4352"></b>Closed stairs or hatch</span>
    <span><b style="background:#d38f4c"></b>Unsafe for people</span>
  </div>
  <div id="report-body">
  <section class="floor" id="calculations" hidden>
    <h2>Search calculations</h2>
    <p id="calculation-summary" aria-live="polite"></p>
    <div id="recorded-events" hidden>
      <p class="sub">The floor plan is from the export tick. Edge weights and the highlighted route come from the recorded request.</p>
      <div class="controls" id="event-controls">
        <button type="button" id="previous-event">Previous event</button>
        <label>Event <input id="event-number" type="number" min="1" value="1"></label>
        <button type="button" id="next-event">Next event</button>
        <span id="event-count"></span>
      </div>
      <p id="event-heading" aria-live="polite"></p>
      <dl id="event-fields" class="fields"></dl>
      <details>
        <summary>Route sequence and recorded edge costs</summary>
        <table aria-label="Recorded route sequence">
          <thead><tr><th scope="col">Step</th><th scope="col">From</th><th scope="col">To</th>
            <th scope="col">Weight</th><th scope="col">Cumulative cost</th></tr></thead>
          <tbody id="recorded-route"></tbody>
        </table>
        <p id="route-cost-note" class="sub"></p>
      </details>
    </div>
  </section>
  <div id="floors"></div>
  </div>
</main>
<script type="application/json" id="route-data">{{ route_data }}</script>
<script>
  const data = JSON.parse(document.getElementById("route-data").textContent);
  const get = id => document.getElementById(id);
  const robot = get("robot"), algorithm = get("algorithm"), timeline = get("timeline");
  const name = ([floor, row, col]) => {
    const outside = floor === 0 && (row < 0 || col < 0 || row >= data.height || col >= data.width);
    return (outside ? "Exterior" : data.floors[floor].label) + " R" + (row + 1) + " C" + (col + 1);
  };
  const count = new Intl.NumberFormat();
  let views = [];
  let showCalculations = false, focusCapture = true, displayedPhase;
  const capture = data.calculation;
  const readCell = value => Array.isArray(value) && value.length === 3 && value.every(Number.isInteger);
  const edgeKey = (a, b) => a.join(',') + '>' + b.join(',');
  const playback = capture ? capture.steps.concat(capture.route_evidence.filter(e => e.recorded_step === null)) : [];
  const considered = capture ? capture.phases.map(() => new Map()) : [];
  for (const event of playback) {
    const {source, node: target, phase, weight, reason, kind} = event;
    if (kind !== "edge" || considered[phase] === undefined || !readCell(source) || !readCell(target) || weight == null) continue;
    const edges = considered[phase], key = edgeKey(source, target);
    if (!edges.has(key) || !reason) edges.set(key, event);
  }
  const node = (svg, kind, attrs, text) => {
    const n = document.createElementNS("http://www.w3.org/2000/svg", kind);
    for (const [key, value] of Object.entries(attrs)) n.setAttribute(key, value);
    if (text !== undefined) n.textContent = text;
    svg.append(n);
    return n;
  };

  function segment(svg, a, b, style, arrow) {
    const dx = b[2] - a[2], dy = b[1] - a[1], length = Math.hypot(dx, dy);
    if (!length) return;
    const offset = arrow ? .14 : 0;
    const margin = arrow ? .22 : 0;
    const ox = -dy / length * offset, oy = dx / length * offset;
    const ax = a[2] + .5 + ox, ay = a[1] + .5 + oy, bx = b[2] + .5 + ox, by = b[1] + .5 + oy;
    const jx = dx / length * margin, jy = dy / length * margin;
    const line = node(svg, "line", {x1: ax + jx, y1: ay + jy, x2: bx - jx, y2: by - jy,
      class: style, "stroke-linecap": "round"});
    if (arrow) line.setAttribute("marker-end", "url(#" + arrow + ")");
    return line;
  }

  function buildFloor(plan, graph, block, trace) {
    const section = document.createElement("section");
    section.className = "floor";
    const title = document.createElement("h2"), note = document.createElement("p");
    title.textContent = plan.label;
    note.className = "sub";
    section.append(title, note);
    const svg = node(section, "svg", {viewBox: plan.bounds.join(" "), role: "img",
      "aria-label": plan.label + " full floor plan and route"});
    const arrow = "arrow-" + plan.floor;
    const marker = node(svg, "marker", {id: arrow, viewBox: "0 0 5 5", refX: 4.6, refY: 2.5,
      markerWidth: 3.4, markerHeight: 3.4, orient: "auto"});
    node(marker, "path", {d: "M0 0L5 2.5L0 5z", fill: "#078269"});
    const weightArrow = "weight-" + plan.floor;
    const weightMarker = node(svg, "marker", {id: weightArrow, viewBox: "0 0 5 5", refX: 4.6, refY: 2.5,
      markerWidth: 3.1, markerHeight: 3.1, orient: "auto"});
    node(weightMarker, "path", {d: "M0 0L5 2.5L0 5z", fill: "context-stroke"});
    for (const [kind, cells] of Object.entries(plan.tiles)) {
      const d = cells.map(([r,c]) => "M" + c + " " + r + "h1v1h-1z").join("");
      node(svg, "path", {d, fill: data.colors[kind]});
    }
    for (const [label, top, left, bottom, right] of plan.rooms)
      node(svg, "text", {x: (left+right+1)/2, y: top+.8, class: "plan-label"}, label);
    const f = plan.floor;
    const weights = node(svg, "g", {});
    if (graph && !trace) {
      for (const [a,b] of graph.links)
        if (a[0] === f && b[0] === f) segment(svg, a, b, "links");
    }
    const path = trace ? trace.result.path || [] : graph?.path || [];
    for (let i = 1; i < path.length; i++) {
      const a = path[i-1], b = path[i];
      if (a[0] === f && b[0] === f) segment(svg, a, b, "planned");
      else if (a[0] === f || b[0] === f) {
        const p = a[0] === f ? a : b;
        const marker = node(svg, "circle", {cx:p[2]+.5, cy:p[1]+.5, r:.25, fill:"#6946aa"});
        node(marker, "title", {}, "Planned floor transition: " + name(a) + " → " + name(b));
      }
    }
    for (const [row,col,reason] of plan.blockers) {
      const hit = node(svg, "rect", {x:col,y:row,width:1,height:1,fill:"transparent"});
      node(hit,"title",{},name([f,row,col]) + " / " + reason);
    }
    if (block && block.target[0] === f) {
      const [,row,col] = block.target;
      const flag = node(svg,"circle",{cx:col+.5,cy:row+.5,r:.37,fill:"#8f253c",stroke:"#fff","stroke-width":.09});
      node(flag,"title",{},block.robot + " stopped here / " + block.reason);
    }
    const layer = node(svg, "g", {});
    const details = document.createElement("details");
    const summary = document.createElement("summary");
    summary.textContent = "Route sequence";
    const table = document.createElement("table");
    const header = table.createTHead().insertRow();
    for (const label of ["Move", "Tick", "From", "To"]) {
      const cell = document.createElement("th");
      cell.scope = "col";
      cell.textContent = label;
      header.append(cell);
    }
    const body = table.createTBody();
    details.append(summary, table);
    section.append(details);
    if (plan.blockers.length) {
      const list = document.createElement("details");
      const heading = document.createElement("summary");
      heading.textContent = plan.blockers.length + " blocked or unsafe locations";
      const items = document.createElement("ul");
      for (const [row,col,reason] of plan.blockers) {
        const item = document.createElement("li");
        item.textContent = name([f,row,col]) + " / " + reason;
        items.append(item);
      }
      list.append(heading,items);
      section.append(list);
    }
    return {section, note, layer, body, details, floor: f, arrow, weights, weightArrow,
      activeEvent: node(svg, "g", {})};
  }

  function drawTravel(view, moves) {
    const {note, layer, body, details, floor: f, arrow} = view;
    layer.replaceChildren();
    body.replaceChildren();
    const edges = new Map();
    let onFloor = 0, transitions = 0;
    moves.forEach(([tick,a,b], index) => {
      if (a[0] !== f && b[0] !== f) return;
      const key = [a,b].join("|");
      if (!edges.has(key)) edges.set(key, {a,b, entries: []});
      edges.get(key).entries.push("Move " + (index+1) + " (tick " + tick + ")");
      const row = body.insertRow();
      for (const value of [index+1,tick,name(a),name(b)]) row.insertCell().textContent = value;
      if (a[0] === b[0]) onFloor++; else transitions++;
    });
    for (const {a,b,entries} of edges.values()) {
      let shape;
      if (a[0] === b[0]) {
        shape = segment(layer, a, b, "travel", arrow);
      } else {
        const p = a[0] === f ? a : b;
        shape = node(layer, "circle", {cx:p[2]+.5, cy:p[1]+.5, r:.31, fill:"#078269", stroke:"white", "stroke-width":.08});
      }
      if (shape) node(shape, "title", {}, name(a) + " → " + name(b) + "\n" + entries.join(", "));
    }
    const active = moves.at(-1);
    if (active) {
      const start = moves[0][1];
      if (start[0] === f) {
        const dot = node(layer, "circle", {cx:start[2]+.5, cy:start[1]+.5, r:.22, fill:"#203955", stroke:"white", "stroke-width":.08});
        node(dot, "title", {}, "Route start at " + name(start));
      }
      const [,a,b] = active;
      if (a[0] === f && b[0] === f) segment(layer, a, b, "current", arrow);
      for (const p of [a,b])
        if (p[0] === f) node(layer, "circle", {cx:p[2]+.5, cy:p[1]+.5, r:.19, class:"marker"});
    }
    note.textContent = onFloor + " floor moves · " + transitions + " stair or hatch transitions";
    details.hidden = !(onFloor || transitions);
  }

  function drawRecordedEvent(view, event, refreshWeights) {
    const {floor, weights, weightArrow, activeEvent} = view;
    if (refreshWeights) {
      weights.replaceChildren();
      for (const edge of considered[event?.phase]?.values() || []) {
        if (edge.source[0] !== floor || edge.node[0] !== floor) continue;
        const link = segment(weights, edge.source, edge.node, edge.reason ? "edge-rejected" : "edge-accepted", weightArrow);
        if (link) node(link, "title", {}, name(edge.source) + " → " + name(edge.node) + " · Weight " + edge.weight +
          (edge.reason ? " · " + edge.reason : ""));
      }
    }
    activeEvent.replaceChildren();
    if (!readCell(event?.node)) return;
    const target = event.node, from = event.source || event.parent;
    if (readCell(from) && from[0] === floor && target[0] === floor)
      segment(activeEvent, from, target, "event-edge", weightArrow);
    if (target[0] !== floor) return;
    node(activeEvent, "circle", {cx:target[2]+.5, cy:target[1]+.5, r:.23, class:"marker"});
    if (event.weight != null)
      node(activeEvent, "text", {x:target[2]+.5, y:target[1]-.08, class:"plan-label"}, String(event.weight));
  }

  const matchingCapture = (unit) => showCalculations && capture?.robot === unit.id &&
    capture.selected_algorithm === algorithm.value ? capture : null;
  const humanize = key => key.replaceAll("_", " ").replace(/^./, c => c.toUpperCase());

  function routeEvidence(trace) {
    const path = trace.result.path || [];
    const phase = trace.phases.findLastIndex(p => p.algorithm === trace.result.algorithm &&
      JSON.stringify(p.path) === JSON.stringify(path));
    const weights = considered[phase];
    const table = get("recorded-route");
    table.replaceChildren();
    let cumulative = 0;
    for (let i = 1; i < path.length; i++) {
      const edge = weights?.get(edgeKey(path[i-1], path[i]));
      const weight = edge && !edge.reason ? edge.weight : null;
      cumulative = Number.isFinite(cumulative) && Number.isFinite(weight) ? cumulative + weight : null;
      const row = table.insertRow();
      for (const v of [i,name(path[i-1]),name(path[i]),weight,cumulative])
        row.insertCell().textContent = v ?? "Unavailable";
    }
    get("route-cost-note").textContent = path.length < 2 ? "No multi-step route was recorded for this request." :
      "Recorded route cost: " + (trace.result.path_cost ?? "unavailable") +
      (cumulative === null ? " · Some adopted edges lack evidence in the matching search phase." : "");
  }

  function selectEvent(index, refreshWeights = false) {
    const last = playback.length - 1;
    const offset = Math.max(0, Math.min(last, Math.round(index) || 0));
    const event = playback[offset];
    const phase = capture?.phases[event?.phase];
    get("event-number").max = last + 1;
    get("event-number").value = offset + 1;
    get("previous-event").disabled = offset === 0;
    get("next-event").disabled = offset >= last;
    get("event-count").textContent = "of " + count.format(last + 1);
    get("event-heading").textContent = event ? (phase ? phase.algorithm + " · " : "") + humanize(event.kind) : "";
    const fields = get("event-fields");
    fields.replaceChildren();
    const facts = [];
    if (event?.g != null && event.h != null && event.f != null)
      facts.push(["Priority", event.g + " + " + event.h + " = " + event.f]);
    if (event?.current_distance != null && event.weight != null && event.candidate != null)
      facts.push(["Candidate distance", event.current_distance + " + " + event.weight + " = " + event.candidate]);
    if (event?.base_cost != null && event.weight != null)
      facts.push(["Edge cost", event.base_cost + " base + " + event.vertical_cost + " stairs + " +
        event.hazard_cost + " hazard = " + event.weight]);
    for (const [key,val] of Object.entries(event || {})) {
      if (["kind", "index", "phase", "recorded_step"].includes(key) || val == null) continue;
      facts.push([key === "frontier" ? "Frontier sample" : humanize(key),
        readCell(val) && ["node","source","parent","previous_node"].includes(key) ? name(val) :
          typeof val === "object" ? JSON.stringify(val) : String(val)]);
    }
    for (const [key,val] of facts) {
      const term = document.createElement("dt"), description = document.createElement("dd");
      term.textContent = key;
      description.textContent = val;
      fields.append(term, description);
    }
    views.forEach(view => drawRecordedEvent(view, event, refreshWeights || event?.phase !== displayedPhase));
    displayedPhase = event?.phase;
  }

  function committedMoves(unit, trace) {
    const commit = trace.physical_commit;
    if (!commit.steps) return [];
    return unit.moves.filter(([tick]) => commit.first_tick <= tick && tick <= commit.last_tick);
  }

  function render(reset, redrawPlans) {
    const unit = data.robots[Number(robot.value)];
    if (!unit) return;
    const trace = matchingCapture(unit);
    const graph = unit.searches[algorithm.value];
    timeline.disabled = showCalculations;
    timeline.max = unit.moves.length;
    if (reset) timeline.value = unit.moves.length;
    const step = Number(timeline.value);
    get("block").textContent = unit.block ? unit.id + " held at tick " + unit.block.tick + " · " +
      name(unit.block.source) + " → " + name(unit.block.target) + " · " + unit.block.reason : "";
    const moves = trace ? committedMoves(unit, trace) : unit.moves.slice(0, step), active = moves.at(-1);
    get("travel").textContent = trace ? moves.length + " committed moves linked to this request" :
      active ? unit.id + " · Move " + step + " of " + unit.moves.length + " · Tick " + active[0] +
        " · " + name(active[1]) + " → " + name(active[2]) : unit.id + " · No travel shown";
    get("search").textContent = graph ? algorithm.value + " · " + graph.kind + " at tick " + graph.tick
      + " · " + count.format(graph.states) + " states" + (graph.cost === null ? "" : " · Cost " + graph.cost)
      : "No " + algorithm.value + " search graph for this robot";
    get("search").hidden = Boolean(trace);
    get("block").hidden = Boolean(trace);
    get("rejected-legend").hidden = !trace;
    get("recorded-events").hidden = !trace;
    get("event-controls").hidden = !trace || !playback.length;
    if (showCalculations) {
      get("calculation-summary").textContent = trace ?
        unit.id + " · Request #" + trace.request + " · Tick " + trace.request_tick + " · " + trace.objective +
        " · Selected " + trace.selected_algorithm + " · Executed " +
        ([...new Set(trace.phases.map(p => p.algorithm))].join(", ") || "no search phase recorded") +
        " · Result " + (trace.result.status || "unavailable") +
        (trace.result.algorithm ? " · Route algorithm " + trace.result.algorithm : "") +
        (trace.truncated ? " · Some evidence was not retained" : "") :
        "No detailed request is recorded for this selection. Use Record next request in the simulator's Calculations view." +
        (capture ? " This export includes a capture for " + capture.robot + " / " + capture.selected_algorithm + "." : "");
    }
    if (redrawPlans) {
      views = data.floors.map(plan => buildFloor(plan, graph, trace ? null : unit.block, trace));
      get("floors").replaceChildren(...views.map(view => view.section));
      if (trace) {
        routeEvidence(trace);
        selectEvent(0, true);
      }
    }
    views.forEach(view => drawTravel(view, moves));
  }

  data.robots.forEach((r, i) => robot.add(new Option(r.id, i)));
  robot.value = Math.max(0, data.robots.findIndex(r => r.block || r.moves.length));
  algorithm.value = data.selected;
  get("mission").textContent = data.scenario + " · Captured at tick " + data.tick;
  get("result").textContent = data.reason ? data.outcome + " · " + data.reason : "";
  robot.addEventListener("change", () => render(true, true));
  algorithm.addEventListener("change", () => render(false, true));
  timeline.addEventListener("input", () => render(false, false));
  const toggle = get("calculation-toggle");
  toggle.addEventListener("click", () => {
    showCalculations = !showCalculations;
    toggle.setAttribute("aria-pressed", String(showCalculations));
    get("calculations").hidden = !showCalculations;
    get("report-body").classList.toggle("calculation-view", showCalculations);
    if (showCalculations && capture && focusCapture) {
      robot.value = data.robots.findIndex(r => r.id === capture.robot);
      algorithm.value = capture.selected_algorithm;
      focusCapture = false;
    }
    render(false, true);
  });
  const eventNumber = get("event-number");
  eventNumber.addEventListener("change", () => selectEvent(Number(eventNumber.value) - 1));
  get("previous-event").addEventListener("click", () => selectEvent(Number(eventNumber.value) - 2));
  get("next-event").addEventListener("click", () => selectEvent(Number(eventNumber.value)));
  get("print").addEventListener("click", () => window.print());
  render(true, true);
</script></body></html>
"""
