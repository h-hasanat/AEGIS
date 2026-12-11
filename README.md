# AEGIS: Autonomous Evacuation Guidance and Intelligence System

**Multi-Floor Disaster Rescue Simulator**

AEGIS is a Python and Raylib desktop simulator for studying how a rescue team navigates a building when a hazard changes which routes are safe. The simulator represents corridors, doors, stairs, and exits as a directed, weighted graph. As robots inspect rooms and discover victims, the planner evaluates new routes. The interface shows the mission and the graph calculations that produced each captured route.

![Live fire mission with A-star route calculations](screenshot-fire-a-star-live-gameplay.png)

## Academic project

| Field | Details |
| --- | --- |
| Course | CSL-221 Data Structures and Algorithms Lab |
| Project | Project 1, Pathfinding and Graph Theory |
| University | Bahria University, Lahore Campus |
| Class | BSCS 3A, Part 1 |
| Term | Fall 2026 |
| Instructor | Ms. Zoobia Fatima |
| Group members | Laviza Majeed, Hasher Hasanat Habib, Hibah Naeem Rana, and Mariah Ahmed |

## Problem and objectives

A route can become unsafe during an evacuation. Fire changes traversal risk, an earthquake can damage passages and stairs, and rising water can force an evacuation to higher floors. Robots also work with a partially discovered map and a finite battery.

- Model a multi-floor building, including rooms, stairs, doors, access closures, ground exits, and rooftop connections.
- Use BFS, DFS, Dijkstra, and A* to explore and compare search behavior on the same environment.
- Replan as the building or hazard changes, prioritize victim rescue, and inspect required rooms.
- Track discovery, escorting, and final delivery to safety as distinct mission events.
- Make routing decisions inspectable with a weighted graph, search events, and real route costs.

## Run on Windows

The simulator was tested on Windows with CPython 3.15. Use the versions pinned in [requirements-raylib.txt](requirements-raylib.txt). Open PowerShell in the repository root and run:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-raylib.txt
.\.venv\Scripts\python.exe -B raylib_main.py
```

### Controls and demonstration

1. Use **Automatic** for a seeded mission or **Custom** to edit a layout and load a saved scenario slot.
2. Select a scenario and algorithm, then choose **Deploy mission**. Use **Pause**, **Resume**, **Single step**, **Stop**, and **Reset** to control the run.
3. Switch between **Overview** and **Floor** to inspect rooms, closures, and robot routes. In Flood, open **Depth key** to read the modeled water level.
4. Open **Calculations** during the run. Choose a captured robot request, then step through its events. Pause or end the mission and choose **Expand** for a larger graph and event table.
5. Use **Saved reports** and **Export** for mission evidence and available JSON and CSV outputs.

## Scenarios and rescue behavior

| Scenario | What changes during the mission |
| --- | --- |
| Clear | Baseline for room search and evacuation with ordinary access. |
| Fire | Spreading fire changes risk and can make a route unsafe. The live model uses a weighted ignition schedule. A separate multi-source BFS forecasts hazard arrival from observed conditions. |
| Earthquake | Scheduled shocks and aftershocks create rubble or close stair connections. The graph changes when access is blocked. |
| Flood | The hydraulic model tracks water depth as it rises through floors. Robots can redirect compatible victims to rooftop refuge and aircraft pickup when conditions allow. |

Robots can escort up to four compatible victims when they share a feasible route. The mission controller manages battery use, charging, room inspection, and movement. In rooftop evacuation, sheltering and boarding remain separate from final delivery.

## Data structures and algorithms

| Structure | Purpose |
| --- | --- |
| Weighted directed graph with adjacency lists | Represents permitted transitions and their costs. Storage is O(V + E). |
| FIFO queue and LIFO stack | Drive BFS and DFS frontier order. |
| Binary min-heap and priority queue | Order search candidates by cost or estimated total cost. |
| Hash map and set | Track discovered states, parents, and arrival costs. |
| Disjoint-set union | Filters weakly disconnected candidates before directional and safety checks. |

| Algorithm | Rule | Time | Auxiliary space |
| --- | --- | --- | --- |
| BFS | FIFO. Finds a fewest-hop path when edges have equal cost. | O(V + E) | O(V) |
| DFS | LIFO. Explores a branch before backtracking. | O(V + E) | O(V) |
| Dijkstra | Expands the lowest accumulated cost g on a graph with nonnegative edges. | O(V + E log(E + 1)) | O(V + E) |
| A* | Expands the lowest f = g + h, combining cost so far and an estimated remaining cost. | O(V + E log(E + 1)) with a consistent heuristic | O(V + E) |

Here V and E are the states and transitions examined by the search. A timed search may visit the same physical cell at different arrival times. These bounds cover graph search. The application also performs simulation, rendering, and optional calculation capture.

## How the simulator works

```text
Building and hazard state
        |
        v
Robot observations and known graph
        |
        v
Reachability checks and selected search
        |
        v
Route validation, movement and rescue
        |
        v
Map, live calculations and mission reports
```

The planner checks route feasibility against current access, safety forecasts, and movement constraints. The calculation viewer can show weights, frontier operations, accepted and rejected distance updates, and the route that was actually chosen. BFS and DFS expose their queue or stack behavior. Dijkstra exposes accumulated costs. A* exposes g, h, and f.

## Source guide

| File or component | Responsibility |
| --- | --- |
| [raylib_main.py](raylib_main.py) | Desktop entry point |
| [aegis_simulation_building.py](aegis_simulation_building.py) and [aegis_simulation_field_map.py](aegis_simulation_field_map.py) | Building topology, observed map, and hazard forecast |
| [aegis_simulation_disasters.py](aegis_simulation_disasters.py) and [aegis_simulation_hydraulics.py](aegis_simulation_hydraulics.py) | Hazard and water progression |
| [aegis_navigation_graph.py](aegis_navigation_graph.py), [aegis_navigation_structures.py](aegis_navigation_structures.py), and [aegis_navigation_search.py](aegis_navigation_search.py) | Graph storage, data structures, and search |
| [aegis_navigation_field_planner.py](aegis_navigation_field_planner.py) | Timing-aware planning and route validation |
| [aegis_simulation_field_mission.py](aegis_simulation_field_mission.py) and [aegis_simulation_field_rescue.py](aegis_simulation_field_rescue.py) | Mission coordination and victim rescue |
| [aegis_ui_raylib_app.py](aegis_ui_raylib_app.py) and [aegis_ui_live_search.py](aegis_ui_live_search.py) | Simulation view, controls, and calculation playback |
| [aegis_services_exporter.py](aegis_services_exporter.py) | Mission results and exports |
| [mission-1.json](mission-1.json) and [mission-2.json](mission-2.json) | Editable scenario slots |

The module filenames use component prefixes because the repository is flat. Additional demo JSON files and [default-config.json](default-config.json) are included as reference material. The program creates its local history and output directories as needed.

## Verification and evidence

- The flat Windows launcher opened and closed normally. Its mission state and captured search outcomes matched the original simulator for 20 ticks across all 16 scenario and algorithm combinations.
- The seeded 25 × 18 Fire and A* example with three occupied floors delivered all six victims and completed its required room inspections at tick 100. The evidence ZIP contains the mission success and A* playback screenshot.
- In a separate Fire and Dijkstra run with seed 7, robot R1's request #2 at tick 24 routed from F1 R5 C8 to F2 R12 C5. The trace recorded 2,362 events. The 15 selected moves cost 18.5 in total, including a stair transition with weight 3.
- A recorded Windows Flood test used a 32 × 32 five-floor map, A*, seed 7, Overview, and 1× speed. Water reached the roof at tick 173. The run averaged 60.02 FPS and its longest frame gap was 83.5 ms, above the project's 50 ms target.

## Screenshots and calculation evidence

The table links to 16 live gameplay captures, one for every scenario and algorithm combination. The [screenshot evidence ZIP](AEGIS%20Calculation%20and%20Extra%20Screenshots.zip) holds 22 more PNGs, including all 16 expanded calculation reviews and six additional gameplay views. Together they show the rescue, route selection, and post-mission calculation review workflow.

| Scenario | BFS | DFS | Dijkstra | A* |
| --- | --- | --- | --- | --- |
| Clear | [Gameplay](screenshot-clear-bfs-live-gameplay.png) | [Gameplay](screenshot-clear-dfs-live-gameplay.png) | [Gameplay](screenshot-clear-dijkstra-live-gameplay.png) | [Gameplay](screenshot-clear-a-star-live-gameplay.png) |
| Fire | [Gameplay](screenshot-fire-bfs-live-gameplay.png) | [Gameplay](screenshot-fire-dfs-live-gameplay.png) | [Gameplay](screenshot-fire-dijkstra-live-gameplay.png) | [Gameplay](screenshot-fire-a-star-live-gameplay.png) |
| Earthquake | [Gameplay](screenshot-earthquake-bfs-live-gameplay.png) | [Gameplay](screenshot-earthquake-dfs-live-gameplay.png) | [Gameplay](screenshot-earthquake-dijkstra-live-gameplay.png) | [Gameplay](screenshot-earthquake-a-star-live-gameplay.png) |
| Flood | [Gameplay](screenshot-flood-bfs-live-gameplay.png) | [Gameplay](screenshot-flood-dfs-live-gameplay.png) | [Gameplay](screenshot-flood-dijkstra-live-gameplay.png) | [Gameplay](screenshot-flood-a-star-live-gameplay.png) |

## Attribution and publication

AEGIS is a group project developed by the four contributors listed above. The [contributor handover](HANDOVER_MEMBER_3.md) records part of the development history. The [release notes](RELEASE_BLOCKERS.md) record unresolved source redistribution permissions for portions of the inherited code. Review those notes before public publication.
