# AEGIS handover for Member 3

**Checkpoint date:** 4 December 2026  
**Completed scope:** Live multi-floor integration, Phase 3 and Phase 4.

For subsequent work, see [the Phase 5 handover](HANDOVER_MEMBER_4.md). This page records the earlier checkpoint and its original test results.

## Implemented features

- Three autonomous robots move on `(floor, row, column)` graph edges. They explore rooms on multiple floors, use either open staircase, reveal floors with simulated LiDAR, detect and assist victims, return for charging and report a stranded or unavailable-route state. Floor edits, blocked stairs and hazard changes trigger replanning.
- Independent weighted directed adjacency graph, binary min heap, stable priority queue, FIFO queue, LIFO stack, separate-chaining hash map, hash set and disjoint-set union. Directed traversal determines reachability. Topology edits invalidate the weak component analysis, which is rebuilt on the next query.
- BFS, DFS, Dijkstra, A* and multi-source BFS. Searches reconstruct paths using parent maps. BFS and DFS use edge order. Weighted algorithms use destination hazard severity, congestion, doors and staircase movement weights. Predictive weighted search distinguishes early arrival from low cost when both matter.
- Fire spreads across open structural edges, including stairs. Multi-source arrival estimates account for open topology and update after structural edits. Fire severity rises after ignition. Predictive routes apply safety deadlines to both reaching and leaving cells.
- Earthquake damage affects corridor cells and stair shafts in stages. The fleet can replan around damage using the other stair until the affected floors become disconnected.
- Flood water spreads horizontally and downstairs. It rises through three depth levels. The route planner honors both the current impassable level and predicted movement deadlines.
- Existing Raylib cutaway with live colored routes, floor-aware positions and telemetry, LiDAR, fog, fire and smoke, hazard heatmaps, route preview, disaster and algorithm controls, pan and zoom, building resize, floor editing and staircase controls. Choosing a disaster or changing building dimensions starts a fresh mission in standby.
- JSON and robot CSV export. Schema 1.1 identifies location order, algorithm, scenario, robot status, structural damage and closed staircases. Existing single-floor callers continue to produce schema 1.0.

## Files added

| Path | Contents |
| --- | --- |
| `resqbot/navigation/__init__.py` | Navigation package |
| `resqbot/navigation/structures.py` | Custom data structures |
| `resqbot/navigation/graph.py` | Directed graph and weak connectivity |
| `resqbot/navigation/search.py` | Route algorithms, predictive search and path reconstruction |
| `resqbot/simulation/fleet.py` | Live multi-floor mission, robot movement and floor-local scanning |
| `resqbot/simulation/disasters.py` | Fire, earthquake and flood models |
| `tests/test_navigation.py` | Custom structures, search, reachability, dynamics and deadlines |
| `tests/test_multifloor_mission.py` | Fleet integration, replanning, disaster and export tests |
| `docs/HANDOVER_MEMBER_3.md` | Checkpoint handover |

## Files updated

| Path | Changes |
| --- | --- |
| `.gitignore` | Ignore `.venv-aegis` |
| `resqbot/simulation/building.py` | Navigation graph, dynamic weights, passability, damage and structure revisions |
| `resqbot/ui/raylib_app.py` | Live fleet, controls, heatmaps, rendering, animation, editor integration and route display |
| `resqbot/ui/isometric.py` | Updated the module description |
| `resqbot/analytics/metrics.py` | Coverage uses the actual building dimensions |
| `resqbot/services/exporter.py` | Floor-aware mission metadata and exports |
| `README.md` | Windows installation, launch, controls and project notes |
| `docs/ARCHITECTURE.md` | Runtime boundaries, disaster timing and algorithm analysis |
| `docs/DEVELOPMENT_PROGRESS.md` | Completed scope and recorded verification |
| `docs/RAYLIB_NEXT_PHASE.md` | Work after the checkpoint |
| `docs/ROADMAP.md` | Phase status |

## Verification

From the folder that contains `raylib_main.py`, use the native Windows `.venv-aegis` environment. The verified versions were Python 3.14.10 and Raylib 6.2.0.0.

```powershell
.\.venv-aegis\Scripts\python.exe -m unittest discover -s tests -v
.\.venv-aegis\Scripts\python.exe raylib_main.py
```

- **Baseline:** 19 passing tests before edits.
- **Final suite:** 45 passing tests. The coverage includes the original tests plus structures, five search algorithms, weighted costs, directed versus undirected connectivity, live upper-floor victim detection, alternate and unreachable routes, fire predictions, flood severity, earthquake collapse, automatic replanning and floor-aware JSON/CSV.
- **Windows launch:** The standard command opened the 1440 × 900 Raylib window, rendered frames and exited normally.
- **Graphical smoke:** An automated Raylib window run rendered 252 frames. Fire and flood reached 84 ticks each. Earthquake completed its mission at tick 77. All three showed upper-floor movement and hazard updates. The run exercised the four search selectors, floor and dimension controls, obstacle placement and removal, and a manual stair toggle. Screenshots of a live fire mission and the resized building were inspected.

## Pending features and known limits

- **Phase 5:** Persistent victim task states, priority and capacity-based assignment, escort and delivery to an open exit. In the current model, reaching a victim records immediate assistance.
- **Phase 6:** Fleet reservations, collision avoidance, task reassignment and deadlock recovery. Robots can currently occupy the same cell or pursue the same goal.
- **Phases 7–8:** Mission setup and reports, timeline, editing workflows, controlled algorithm benchmarks and CLO 1–4 mapping when the rubric is available.
- Fire and flooding use discrete forecast ticks and the current topology. Earthquake damage is scripted, and a sudden collapse can strand a robot. Search on the largest maps can slow high-speed rendering. No release-blocking bug remained in the verified flows.

## Source attribution and reuse

The local Git clone log identifies `Karthik0514/RESQBot` at commit `24db3306d54904888c9763c79ea8bef6224f636e` as the supplied project's origin. The workspace contains no project `LICENSE`, `COPYING` or `NOTICE`. The upstream repository and public license endpoint were inaccessible during verification. Permission to reuse or distribute the supplied legacy sources remains unverified. Existing source and history were preserved. [Upstream repository](https://github.com/Karthik0514/RESQBot) · [Public license endpoint](https://api.github.com/repos/Karthik0514/RESQBot/license)

The checkpoint independently implements the navigation structures, searches, fleet simulation, floor scanner and disaster engine. The Raylib frontend integrates those modules with the existing AEGIS layout, projection, procedural branding and export interfaces. The historical single-floor engine stays available through its existing entry points. No upstream implementation was downloaded or copied during this work. No changes were pushed to GitHub.
