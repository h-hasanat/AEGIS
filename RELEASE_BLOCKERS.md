# AEGIS release blockers

**F5 COMPLETE · F6 INCOMPLETE · R4 INCOMPLETE.** The 169-entry manifest identifies the frozen, verified F6 snapshot `AEGIS-F6-af218a7e63c07012`. The later academic documentation is recorded separately. Distribution is blocked pending the permissions below. The prior fresh Windows verification and five saved demos remain the test evidence. [F6 closeout](F6_CLOSEOUT_REPORT.md) · [Candidate manifest](../results/f6_candidate_manifest.json)

## 1. Source permission and provenance

### Permission evidence

The file-level comparison uses the candidate manifest and supplied base `24db3306d54904888c9763c79ea8bef6224f636e`. Twenty-four selected paths are also in that commit. The supplied history attributes the relevant commits to Karthik0514. The prior handovers describe independent floor-aware work and acknowledge the inherited single-floor implementation and shared interfaces. They record development history and attribution. [Member 3 attribution](HANDOVER_MEMBER_3.md#source-attribution-and-reuse) · [Member 4 handover](HANDOVER_MEMBER_4.md#remaining-work-and-attribution) · [Optimized mission handover](HANDOVER_OPTIMIZED_MISSIONS.md) · [F6 permission record](F6_PACKAGE_CONTENTS.md)

| Candidate file history | Count | Available evidence and remaining action |
| --- | ---: | --- |
| **M** · matches the V7 merge | 9 | The Git-tracked contents match the MIT-bearing V7 merge, allowing for working-tree line endings. The license supports redistribution of these V7 versions subject to retaining the original copyright and permission notice. |
| **M + local edits** · V7 base with local changes | 2 | The inherited portion matches V7 in the supplied base. Identify the authors of the local changes and record their permission for redistribution of the current versions. |
| **M + V8 edits** · V7 base changed upstream | 6 | The V7 predecessor appears in the MIT-bearing merge. Confirm the terms for the later upstream changes. Four of these six files also have local changes. |
| **V8** · first appeared in V8 | 7 | These paths were introduced in the same commit that deleted `LICENSE`. No separate grant for them was located. `resqbot/analytics/metrics.py` also has local changes. |

The V7 source entered history at `2f4b02de5535b3dd567adc747772e22ef6e5f4c7`. The standalone root `a26f037b02338ed3602dab9f64b57aa1253a0fd6` contains the MIT notice with copyright 2026 Karthik0514. The merge `29ac8262e23a2e5cfec4ff58b60bac081b4680b6` adds that notice to the V7 tree without changing the source. The 17 V7 predecessors were therefore present in the same tree as the notice. Inspect that exact text with `git show 29ac826:LICENSE` and compare the V7 root and merge with `git diff --name-status 2f4b02d 29ac826`. [Standard MIT terms](https://opensource.org/license/mit)

The V8 upgrade `7e02f0c4966eacd7a8e35cc388e79cc5db944122` deleted `LICENSE`, changed six of the 24 paths and added seven. The next supplied commit, `24db3306d54904888c9763c79ea8bef6224f636e`, adds further upstream changes to `README.md` within this inventory. The V8 deletion leaves the earlier MIT-bearing tree as evidence for those historical versions. A file's presence in that tree cannot establish permission for material added later. `git show --name-status 7e02f0c` records the addition, modification and deletion relationship. The supplied base, reachable notice history, current headers and handovers yielded no separate V8 grant. The public repository and license endpoint were inaccessible and the public search yielded no additional permission record. [Upstream repository](https://github.com/Karthik0514/RESQBot) · [Upstream license endpoint](https://api.github.com/repos/Karthik0514/RESQBot/license)

### Runtime and imports required by the current launcher

These files are included through the current manifest's source selection. The launch chain is `raylib_main.py` → logging and `resqbot/ui/raylib_app.py` → metrics and exporter → core configuration. The metrics call is reached by the older non-air UI branches. For R4.2 the dependency is its top-level import. The exporter supplies the active R4.2 room summary and export. [Launcher](../raylib_main.py) · [Raylib UI](../resqbot/ui/raylib_app.py) · [Manifest code](../tools/f6_candidate_manifest.py)

| File and origin | Included behavior and callers | Tests and saved demos | Exclusion or replacement contract |
| --- | --- | --- | --- |
| `resqbot/services/logging_service.py` · **M + local edits** | The standard launcher calls `configure_logging()` before opening Raylib. Its downstream dependencies are standard logging and paths. The local edits changed the log path and logger name to AEGIS. | Starting a saved demo through the documented launcher exercises it. The F6 scripted demo instantiates `RaylibApp` directly and bypasses launcher logging. | Required by the current launcher. An independent bootstrap would create `logs`, keep UTF-8 INFO file logging at `logs/aegis.log`, and return the named logger if retaining the interface. |
| `resqbot/analytics/metrics.py` · **V8 + local edits** | `RaylibApp` imports `mission_snapshot(world)` at module load. Older non-air Victims views call it. It imports `COLS` and `ROWS` from `core/config.py` for fallback dimensions. The local edit accounts for the world's actual coverage and dimensions. | `tests/test_v8.py` calls the metrics function. R4.2 UI tests and saved demo loading require the module import. The R4.2 summary uses the exporter and world accounting. | Required by the current import. An approved R4.2-only payload could drop this import along with its old consumers. If retained, preserve the snapshot keys, metric rounding, and world-derived coverage with the legacy dimension fallback. |
| `resqbot/services/exporter.py` · **M + V8 and local edits** | The UI calls `field_room_counts` and `export_mission`. This module imports `COLS` and `ROWS` for non-revised snapshots. `mission_snapshot` dispatches revised worlds to `field_snapshot`. Benchmarks also call `field_snapshot`. | Used directly by F5 tests, R4 tests and `tests/smoke_f6_demo.py`. All five demos check JSON/CSV against the displayed or model outcome. | Required for launch, Victims and Export. An independent R4.2 export service must preserve schema 3.1 room/victim/robot/air/energy/event accounting, the returned JSON path, CSV companions, and rollback of partially published exports on I/O failure. Older schemas are needed if their callers stay in the payload. |
| `resqbot/core/config.py` · **M + V8 and local edits** | Metrics and exporter import the dimension constants at load time. The R4.2 mission geometry comes from its own `MissionConfig` and blueprint. The legacy world, geometry and A* depend on this file's dimensions, directions and simulation constants. | Required transitively by F5 UI tests and all current saved demos. `tests/test_smoke.py` and `tests/test_v8.py` also reach it directly through the legacy model and helpers. | Required with the current imports. For an approved R4.2-only payload, move fallback handling to the independent reporting interface and remove the inherited import. If the single-floor regression suite stays, preserve legacy constants used by its retained callers. |

These inherited package initializers contain only docstrings. Python reaches them while importing the modules above or other active files beneath the same package. They enter through the source glob and support both the app and the current suite. For a future payload, a fresh empty initializer can preserve the package interface. Exclusion requires a deliberate namespace-package decision and a focused import check.

| Exact path | Origin and import used by the app, tests and demos |
| --- | --- |
| `resqbot/__init__.py` | **M**. Root package for the app, tests and saved demos. |
| `resqbot/analytics/__init__.py` | **V8**. Reached through the UI metrics import and legacy metrics tests, including when importing the app for a saved demo. |
| `resqbot/core/__init__.py` | **M**. Reached through reporting configuration and legacy geometry. |
| `resqbot/services/__init__.py` | **M**. Reached through launcher logging and export, including F5 and F6 verification. |
| `resqbot/simulation/__init__.py` | **M**. Reached through the active simulation imports and legacy tests. |
| `resqbot/ui/__init__.py` | **M**. Reached through the Raylib launcher and app-driven tests and demos. |

### Legacy code retained for test compatibility

These paths enter through the source or test glob. The active R4.2 launcher and five saved demos use the separate floor-aware engine. The two inherited test modules keep the following single-floor code in the current candidate. All listed files could stay in the local checkout while being excluded together from a future approved desktop-only payload. Omitting a dependency while retaining the tests that import it would break test discovery. Each interface below applies only if the group chooses to retain that coverage in the distribution.

| Exact path and origin | Dependency and reason for inclusion | Independent interface or behavior if retained |
| --- | --- | --- |
| `resqbot/ai/__init__.py` · **M** | Single-floor A* and allocator, imported by the legacy world and `test_smoke.py`. | Package initializer. |
| `resqbot/ai/pathfinding.py` · **M** | Legacy world and `test_smoke.py` call it. Imports directions and geometry. | `astar(start, goal, blocked, risk=None)` on the legacy two-dimensional grid. Preserve path endpoints, blocked-cell and risk behavior. |
| `resqbot/ai/task_allocator.py` · **M** | Legacy world and `test_smoke.py` call it. Imports Manhattan distance. | `rank_survivors(targets, triage, robot_position)`. Preserve triage and distance ordering. |
| `resqbot/core/geometry.py` · **M** | Legacy world, A* and ranking use it. `test_smoke.py` imports it. Reads the grid dimensions from core config. | `inside(x, y)` and `manhattan(a, b)` on legacy coordinates. |
| `resqbot/mapping/__init__.py` · **V8** | Legacy world and `test_v8.py` import occupancy mapping. | Package initializer. |
| `resqbot/mapping/occupancy_grid.py` · **V8** | `OccupancyGrid` is constructed by the legacy world and tested directly. Legacy export reads its counters. | Preserve scan updates, occupancy states, known-cell counts and the update count. |
| `resqbot/robotics/__init__.py` · **V8** | Legacy world and `test_v8.py` import LiDAR. | Package initializer. |
| `resqbot/robotics/lidar.py` · **V8** | The legacy world and `test_v8.py` call `cast_scan`. | Produce per-ray traversed cells and hit flags within grid bounds, with configured range and ray count. |
| `resqbot/simulation/world.py` · **M + V8 edits** | `RescueWorld` consumes the legacy modules above and supplies state to legacy metrics and export. Both inherited test modules instantiate it. | Preserve seeded repeatability, three-robot initialization, sensor state, and the attributes consumed by retained reporting tests. |
| `tests/test_smoke.py` · **M + local edits** | Inherited geometry, A*, ranking, world and export checks. Two local assertions check AEGIS export naming. | Independently authored compatibility checks for those behaviors if the legacy suite is retained. |
| `tests/test_v8.py` · **V8** | Inherited LiDAR, occupancy, seeded world and metrics checks. | Independently authored checks for the same exposed behaviors if retained. |

### Optional files, documentation and provenance checks

| Exact path or component | Candidate relationship and next scope decision |
| --- | --- |
| `config/default.json` · **M + V8 edits** | Explicit manifest entry. The search found the manifest entry and no reader in the launcher, tests or saved demos. The release candidate can omit it after the manifest changes. An independent replacement is unnecessary for the desktop scope. |
| `README.md` · **M + V8, later upstream and local edits** | The user guide retains inherited and later content. Upstream also changed it after the V8 upgrade at `24db330`. If replacement documentation is approved, cover setup and controls and preserve the historical attribution. |
| `docs/ARCHITECTURE.md` · **M + V8 and local edits** | The report retains inherited and later content. If replacement documentation is approved, cover scope, architecture and evaluation and preserve the historical attribution. |
| `main.py`, `streamlit_app.py`, `run_windows.bat`, `run_pygame_legacy.bat`, `run_streamlit.bat`, `requirements.txt`, `pyproject.toml`, `resqbot/ui/app.py`, `resqbot/analytics/experiments.py` | Excluded historical entry points, dependency declarations and helpers. The retained `RescueWorld` and reporting helpers have the separate test dependencies above. No independent replacement is needed for these excluded paths. |
| Later project work and selected evidence | Handover records identify project contributions, and the manifest identifies actual bytes. Ask the group to confirm authorship and permission for the selected local additions, mixed-file edits, reports and captures. Presence outside the supplied base shows when the path entered this checkout. It does not grant redistribution permission. |

### Third-party terms

The pins are included as text. The recipient installs the dependencies separately, as verified in F6. The app uses host Windows fonts and has a Raylib default fallback. The manifest includes neither font files nor dependency wheels. [Requirements](../requirements-raylib.txt) · [F6 package contents](F6_PACKAGE_CONTENTS.md)

| Dependency | Evidence inspected |
| --- | --- |
| Raylib Python binding `6.2.0.0` | The installed wheel's `raylib-6.2.0.0.dist-info/licenses/LICENSE` contains EPL 2.0. Its metadata declares CFFI. Keep the wheel's notices with any future review that changes the packaging scope to bundle dependencies. [Published release](https://pypi.org/project/raylib/6.2.0.0/) |
| CFFI `2.1.1` | Its installed metadata declares MIT-0 and pycparser on CPython. The wheel includes its license text. [Published release](https://pypi.org/project/cffi/2.1.1/) |
| pycparser `3.12` | Its installed metadata declares BSD-3-Clause and the wheel includes its license text. [Published release](https://pypi.org/project/pycparser/3.12/) |

### Permissions to confirm

- [ ] **Project group and developer · V7 notice.** Record `29ac826:LICENSE` as the evidence for V7-covered material. Verify that the full copyright and permission notice will accompany retained copies or substantial portions of the covered source and documentation. Keep the original attribution. Label the notice's scope in the release record.
- [ ] **Karthik0514 or the verified rights holder · 13 upstream V8 or later paths.** Obtain the applicable license record or written permission for the seven V8 additions and six V7 paths with later upstream changes listed above, including the later `README.md` revision. Cover the applicable inherited versions at `7e02f0c` and `24db330`, their inclusion in the proposed source ZIP and redistribution with local modifications. Record the grantor and authority, exact paths and revisions, permitted recipients and any notice or other conditions. If rights are split, obtain coverage from each relevant holder.
- [ ] **Project group and local contributors · seven mixed files and remaining project material.** Record the local contributions to `README.md`, `docs/ARCHITECTURE.md`, `resqbot/analytics/metrics.py`, `resqbot/core/config.py`, `resqbot/services/exporter.py`, `resqbot/services/logging_service.py` and `tests/test_smoke.py`. Record permission for those contributions and the other selected project source, tests, scenarios, reports and captures. The group's approval covers the material its contributors can authorize. The upstream clearance above covers the inherited portions.
- [ ] **Project group · exact approved scope.** Match each retained path to its evidence, versions and notices before approving the file list. If permissions remain unresolved, record which optional files can be excluded and which required interfaces would need separate, approved work. Keep any blocked material out of distribution.

The previous desktop-only option remains a planning record. If approved later, it would leave the legacy engine and its two tests in the checkout, omit them and the unused default JSON from that payload, and retain the five demos and relevant native and R4.2 checks. Its proposed independent interfaces are launcher logging, removal of legacy metrics/config imports from the R4.2-only app, and export and room counting. Any such work would require reviewed authorship records, focused import and export verification, demo outcomes, and a fresh manifest.

## 2. Official CLO evidence

The official Fall 2026 CSL-221 lab project brief closes the wording and source requirement. The CLOs appear on page 1. The official mapping cites the project brief, code, tests and handover records. Remaining academic evidence consists of verified individual contributions and peer review for CLO3, and faculty confirmation of the Raylib interface under the brief's CLI/Tkinter wording. [Official brief](sources/DSA_Lab_Project_Fall_2026.pdf) · [Official mapping](DSA_AND_VIVA.md#official-fall-2026-csl-221-clo-mapping)

## 3. ZIP creation and extraction verification

`dist/AEGIS-demo-candidate.zip` is absent. The current manifest marks distribution blocked. F6 verified installation, launch, tests and demos in a fresh local folder on the same Windows machine. Archive extraction remains **unverified**. After the group confirms the authorized inclusion list, the developer can freeze a new manifest if the payload changes, create the approved ZIP, extract it into a separate fresh directory and verify the manifest, install, native launch, saved scenarios, export and documentation paths. Record the actual archive path and SHA-256. [F6 closeout](F6_CLOSEOUT_REPORT.md) · [Candidate manifest](../results/f6_candidate_manifest.json)

## 4. R4 reliability acceptance

R4 stays **incomplete**. Nine matched R4.2 replays delivered **32/48** victims and cleared **99/144** required rooms. One of three compact missions finished both objectives. None of six standard missions did. Compact Flood V4, Standard Flood 35 V3 and Earthquake 31 R7 remain open. To close acceptance, the group and instructor must agree on the feasible suite and criteria before evaluation. The developer would then collect evidence for the unresolved outcomes and evaluate the agreed criteria on independent cases. The group and instructor review that evidence. [R4 acceptance review](R4_ACCEPTANCE_REVIEW.md) · [Frozen inventory](../results/r4_acceptance_inventory.json)

## Final release-blocker checklist

| Open item | Owner | Evidence required to close |
| --- | --- | --- |
| ☐ Source permission | **Project group, verified rights holder and local contributors** | V7 notice retained for covered material. Written or published evidence covers the 13 paths with upstream V8 or later material and the seven paths with local edits, plus the other selected contributions. Record final file-by-file decisions against the manifest. |
| ☑ Official CLO wording and source | **Project group** | The official CSL-221 project brief and page references substantiate all three CLOs. [Official mapping](DSA_AND_VIVA.md#official-fall-2026-csl-221-clo-mapping) |
| ☐ Remaining academic evidence | **Project group and instructor** | Verify individual contributions and peer review for CLO3. Confirm whether the Raylib GUI satisfies the specified interface option. |
| ☐ ZIP creation and extraction | **Project group**, then **developer** | Group approval of the exact cleared payload and notices comes first. Record the archive path and hash, and verify the manifest, installation, launch, saved scenarios, exports and documentation from an actual clean extraction. |
| ☐ R4 reliability acceptance | **Project group and instructor**, then **developer** | Agree on the feasible independent suite and criteria. Evaluate and review the unresolved cases and acceptance results against those criteria. |
