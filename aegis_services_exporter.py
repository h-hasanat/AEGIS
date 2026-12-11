"""Mission snapshot exporters (JSON + CSV)."""
import csv
from dataclasses import asdict
import json
from datetime import datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4
from aegis_core_config import COLS, ROWS

def mission_snapshot(world):
    if getattr(world, "revised", False):
        return field_snapshot(world)
    snapshot = {
        "schema_version": "1.0",
        "application": {
            "name": "AEGIS",
            "title": "AEGIS — Autonomous Multi-Floor Disaster Rescue & Evacuation Simulator",
            "tagline": "Intelligent Navigation. Coordinated Rescue. Adaptive Evacuation.",
        },
        "exported_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "mission": {
            "status": world.status,
            "average_battery_percent": round(sum(world.robot_battery) / len(world.robot_battery), 1),
            "active_robots": sum(1 for ticks in world.robot_failure_ticks if ticks <= 0),
            "occupancy_known_cells": world.occupancy.known_cells(),
            "lidar_scan_updates": world.occupancy.updates,
            "running": world.running,
            "complete": world.complete,
            "steps": world.steps,
            "distance_cells": world.distance,
            "map_coverage_percent": round(100 * len(world.visible) / getattr(world, "map_cell_count", COLS * ROWS), 2),
            "survivors_total": len(world.survivors),
            "survivors_detected": len(world.found),
            "survivors_assisted": len(world.rescued),
            "hazards_known": len(world.known_hazards),
            "hazard_events": world.hazard_events,
            "communication_links": world.communication_links,
        },
        "robots": [
            {
                "robot_id": f"R{i+1}",
                "position": list(world.robot_positions[i]),
                "home": list(world.robot_homes[i]),
                "steps": world.robot_steps[i],
                "battery_percent": round(world.robot_battery[i], 1),
                "returning_to_recharge": world.robot_returning[i],
                "failure_ticks_remaining": world.robot_failure_ticks[i],
            }
            for i in range(len(world.robot_positions))
        ],
        "survivors": [
            {
                "position": list(pos),
                "detected": pos in world.found,
                "assisted": pos in world.rescued,
                "synthetic_priority": world.triage.get(pos, "UNKNOWN"),
                "synthetic_detection_confidence": world.detection_confidence.get(pos),
            }
            for pos in sorted(world.survivors)
        ],
        "hazards": [
            {"position": list(pos), "intensity": world.hazard_levels.get(pos, 1)}
            for pos in sorted(world.hazards)
        ],
    }
    if hasattr(world, "building"):
        snapshot["schema_version"] = "1.4"
        snapshot["location_order"] = ["floor", "row", "column"]
        snapshot["mission"]["algorithm"] = world.algorithm.value
        snapshot["mission"]["scenario"] = world.scenario.value
        snapshot["mission"]["survivors_evacuated"] = len(world.evacuated)
        snapshot["mission"]["configuration"] = asdict(world.config)
        snapshot["mission"]["fleet"] = world.fleet_counts()
        snapshot["mission"]["outcome"] = world.outcome
        snapshot["mission"]["survivors_unresolved"] = world.expected_victims - len(world.evacuated)
        snapshot["mission"]["navigation_metrics"] = asdict(world.metrics)
        snapshot["mission"]["policy"] = world.policy
        snapshot["mission"]["scenario_mode"] = "custom" if world.custom is not None else "automatic"
        snapshot["mission"]["victim_states"] = world.rescue.accounting()
        snapshot["mission"]["charging_events"] = world.charging.events
        snapshot["mission"]["battery_depletions"] = world.battery_depletions
        snapshot["structural_damage"] = sorted(world.building.structural_damage)
        snapshot["closed_staircases"] = sorted(world.building.closed_staircases)
        for record, robot in zip(snapshot["robots"], world.robots):
            record["robot_id"] = robot.id
            record["state"] = robot.state
            record["failure_ticks_remaining"] = None
            record["destination"] = robot.destination
            record["task"] = world.tasks[robot.task].id if robot.task else robot.repair_target
            record["last_known_position"] = robot.last_known
            record["backup"] = robot.reserve
            record["responsibility_floors"] = sorted(robot.floors)
            record["decision"] = robot.decision
        snapshot["reserve_fleet"] = [{"robot_id": r.id, "base": r.home, "state": r.state,
                                     "battery_percent": round(r.battery, 1), "deployed": r.deployed}
                                    for r in world.reserves]
        for record, (_, task) in zip(snapshot["survivors"], sorted(world.tasks.items())):
            record.update(victim_id=task.id, current_position=task.position, state=task.state.value, owner=task.owner,
                          detected_at=task.detected_at, evacuated_at=task.evacuated_at, exit_used=task.exit_used,
                          rescue_history=task.history)
        snapshot["events"] = [asdict(event) for event in world.events]
    return snapshot

def field_room_counts(world):
    rooms = world.rooms.values()
    return dict(
        rooms_total=len(rooms),
        rooms_entered=sum(room.first_entry is not None for room in rooms),
        rooms_interior_scanned=sum(not room.needs_entry for room in rooms),
        rooms_inspected=sum(not room.needs_entry and not room.remaining for room in rooms),
        rooms_unverified=sum(room.needs_entry or bool(room.remaining) for room in rooms),
        rooms_inaccessible=sum(room.accessibility == "inaccessible" for room in rooms),
    )


def field_snapshot(world):
    totals = world.accounting()
    config = asdict(world.config)
    config.pop("reserve_energy")
    stats = dict(world.stats)
    mission = dict(status=world.status, complete=world.complete, rescue_complete=world.rescue_complete,
                   clearance_complete=world.clearance_complete, running=world.running, steps=world.steps,
                   scenario=world.scenario.value, algorithm=world.algorithm.value, policy=world.policy,
                   scenario_mode="custom" if world.custom else "automatic", configuration=config,
                   recommended_fleet=list(world.sizing), survivors_total=world.expected_victims,
                   survivors_detected=len(world.detected), survivors_undetected=world.expected_victims-len(world.detected),
                   survivors_assisted=totals["Assisted"], survivors_escorted=totals["Escorting"],
                   survivors_evacuated=len(world.evacuated), survivors_protected=len(world.protected),
                   survivors_unresolved=world.expected_victims-len(world.evacuated | world.protected),
                   victim_states=totals, rooms_searched=sum(room.verified > 0 for room in world.rooms.values()),
                   rooms_cleared=world.clearance["CLEARED"], rooms_reinspection=world.clearance["REINSPECTION_REQUIRED"],
                   rooms_inaccessible=world.clearance["CURRENTLY_INACCESSIBLE"],
                   search_coverage=round(100*world.covered_cells/max(1, world.map_cell_count), 2),
                   fleet=world.fleet_counts(), navigation_metrics=asdict(world.metrics), operations=stats)
    robots = [dict(robot_id=r.id, state=r.state, position=r.position, deployment_pad=r.home, backup=r.reserve,
                   deployed=r.deployed, recalled=r.recalling, withdrawn=r.withdrawn, active_battery=r.power.active,
                   primary_battery_percent=round(r.power.percentages[0], 2),
                   reserve_battery_percent=round(r.power.percentages[1], 2), steps=r.distance,
                   floors=sorted(r.floors), decision=r.decision) for r in world.fleet]
    victims = [dict(victim_id=t.id, position=t.position, start=k, detected=t.detected_at, urgency=t.priority,
                    mobility=t.mobility, state=t.state.value, robot=t.owner, evacuated_at=t.evacuated_at,
                    protected_at=t.protected_at, ground_exit=t.exit_used, rescue_history=t.history) for k,t in sorted(world.tasks.items())]
    rooms = [dict(room_id=r.name, floor=r.floor, state=r.state.value, search_owner=r.owner,
                  verified_cells=r.verified, total_cells=len(r.cells)) for r in world.rooms.values()]
    if world.r1:
        room_counts = field_room_counts(world)
        entries = room_counts["rooms_entered"]
        mission.update(end_reason=world.end_reason,
                       room_entry_percent=round(100 * entries / max(1, len(world.rooms)), 2),
                       **room_counts, map_revisions={"observations": world.knowledge.observation_revision,
                                      "graph": world.knowledge.graph.revision,
                                      "structure": world.knowledge.structural_revision,
                                      "forecast": world.knowledge.forecast_revision})
        for record in robots:
            owner = record["robot_id"]
            robot = world.robots_by_id[owner]
            record.update(designated_floors=sorted(getattr(robot, "initial_floors", ())),
                          designated_floor_reached_at=world.coordinator.designated_arrival.get(owner),
                          initial_rooms=list(world.coordinator.initial_tasks.get(owner, ())),
                          current_room=world.coordinator.claims.get(owner))
        for record in rooms:
            room = world.rooms[record["room_id"]]
            record.update(first_entry=room.first_entry, last_interior_scan=room.interior_scan,
                          inspected_current_epoch=not room.needs_entry,
                          uncertain_cells=len(room.remaining), known_victims_unresolved=room.pending,
                          accessibility=room.accessibility, reinspection_reason=room.reinspection_reason)
    if world.r11:
        mission.update(fleet_profile=world.config.fleet_profile, occupied_floors=world.blueprint.floors,
                       total_robots=len(world.fleet), floor_progress=[
                           world.coordinator.floor_summary(f) for f in range(world.blueprint.floors)])
        for record in robots:
            robot = world.robots_by_id[record["robot_id"]]
            readiness = ("unavailable" if not robot.operational or robot.withdrawn else
                         "deployed" if robot.deployed else "standby") if robot.reserve else None
            record.update(ground_entry_at=robot.ground_entry_at, backup_status=readiness,
                          backup_deployment_reason=robot.deployment_reason,
                          queued_for_entry=world.coordinator.queued(robot),
                          assigned_rooms=[room.name for room in world.rooms.values() if room.owner == robot.id])
        for record in rooms:
            room = world.rooms[record["room_id"]]
            record.update(last_relevant_update=room.last_update, remaining_inspection_cells=sorted(room.remaining))
        rejections = {}
        for (_, victim_id), reason in world.care.last_rejection.items():
            rejections.setdefault(victim_id, set()).add(reason)
        for record in victims:
            key = tuple(record["start"])
            if key in world.completed_people:
                reason = None
            elif world.r3 and key in world.air.onboard:
                reason = "Onboard, pending delivery at the external safe base"
            elif world.r3 and key in world.air.waiting:
                reason = ("Walking to the boarding door" if key == world.air.walker else
                          "Waiting at the roof; aircraft or boarding area unavailable"
                          if not world.air.enabled or not world.air.pad_available else
                          "Waiting for an available seat and reachable boarding door")
            elif key not in world.detected:
                reason = "Undetected by mission sensors"
            elif record["robot"]:
                reason = "Assigned itinerary still in progress"
            elif tuple(record["position"]) not in world.knowledge.adjacency:
                reason = "Current position unavailable on the observed graph"
            else:
                reason = "; ".join(sorted(rejections.get(record["victim_id"], ()))) or "Awaiting a feasible assignment"
            record["unresolved_reason"] = reason
    if world.r2:
        service = world.service
        current = {r.position: r.id for r in world.fleet if not r.destroyed}
        totals = dict(initial=0.0, consumed=0.0, received=0.0, remaining=0.0, balance_error=0.0)
        for record in robots:
            robot = world.robots_by_id[record["robot_id"]]
            battery = robot.power
            activity = service.records[robot.id]
            energy = dict(initial=battery.initial, consumed=battery.consumed, received=battery.received,
                          remaining=battery.primary+battery.reserve, balance_error=battery.balance_error)
            for key in totals:
                totals[key] += energy[key]
            record.update(energy=energy, primary_energy=battery.primary, reserve_energy=battery.reserve,
                          primary_capacity=battery.primary_capacity, reserve_capacity=battery.reserve_capacity,
                          usable_energy=battery.usable, reserve_switches=battery.switches,
                          charging_visits=activity.visits, charging_duration=activity.duration,
                          queue_wait=activity.queued, charge_history=activity.history,
                          charging_plan=service.view(robot), last_service_reason=activity.reason,
                          sheltered_on_rooftop=robot.sheltered, failure_reason=robot.failure_reason)
        mission.update(energy=totals, external_supply="modeled ground-level powered depot",
                       energy_failures=world.stats["battery_failures"],
                       rooftop_robot_refuge=sum(r.sheltered for r in world.fleet),
                       charging_slots=[dict(id=service.label(cell), position=cell, available=available,
                                            rate=service.rate, occupant=current.get(cell),
                                            reserved=service.reserved.get(cell))
                                       for cell, available in service.slots.items()])
    if world.r3:
        air = world.air
        mission.update(survivors_delivered_ground=len(world.evacuated),
                       survivors_delivered_air=len(world.air_evacuated),
                       survivors_waiting_roof=len(air.waiting) - int(air.walker is not None),
                       survivors_boarding=int(air.walker is not None), survivors_onboard=len(air.onboard),
                       survivors_unresolved=world.expected_victims-len(world.completed_people),
                       helicopter={**air.view(), "trips": [asdict(trip) for trip in air.trips],
                                   "boarding_wait_ticks": air.boarded_waits})
        for record in victims:
            task = world.tasks[tuple(record["start"])]
            record.update(roof_arrived_at=task.roof_arrived_at, boarded_at=task.boarded_at,
                          air_delivered_at=task.air_delivered_at)
    else:
        for name in tuple(config):
            if name.startswith("helicopter_"):
                config.pop(name)
    if world.r4:
        mission.update(full_success=world.rescue_complete and world.clearance_complete,
                       horizon_reached=world.steps >= world.tick_limit,
                       other_unresolved=(mission["survivors_unresolved"]-mission["survivors_waiting_roof"]
                                         -mission["survivors_boarding"]-mission["survivors_onboard"]),
                       withdrawn_robots=sum(r.withdrawn for r in world.fleet),
                       sheltered_robots=sum(r.sheltered for r in world.fleet),
                       stranded_robots=sum(r.state == "STRANDED" for r in world.fleet))
    if world.r43:
        summary = world.victim_summary()
        mission.update(deployed=summary["deployed"], survivors_total=summary["total"],
                       survivors_detected=summary["found"], survivors_undetected=summary["not_found"],
                       survivors_escorted=summary["escorting"], survivors_delivered_ground=summary["ground_evacuated"],
                       survivors_delivered_air=summary["air_evacuated"], survivors_delivered_total=summary["total_evacuated"],
                       survivors_unresolved=summary["unresolved"])
        for record in victims:
            record["staged_at"] = world.tasks[tuple(record["start"])].staged_at
    if world.flood_emergency:
        mission["flood_emergency"] = {**world.flood_status(), **world.care.telemetry(),
                                       "predictive_dispatches": world.stats["flood_predictive_dispatches"],
                                       "boarding_stall_releases": world.stats["flood_boarding_stall_releases"]}
        for record in victims:
            record["first_safe_floor_at"] = world.tasks[tuple(record["start"])].first_safe_floor_at
    if world.r45:
        room_counts = world.coordinator.room_summary()
        active_rooms = world.coordinator.active_room_searches()
        mission.update(full_success=world.complete, room_search=room_counts,
                       rooms_inaccessible=room_counts["inaccessible"], robot_outcomes=world.robot_outcomes(),
                       termination_details=world.terminal_work, live_algorithm=world.planner.summary())
        for record in rooms:
            room = world.rooms[record["room_id"]]
            record.update(permanent_blueprint_disconnection=room.name in world.coordinator.permanently_inaccessible,
                          active_search=room.name in active_rooms,
                          last_search_tick=room.last_search_tick)
    if world.r46:
        mission.update(rescue_responsibilities=world.rescue_counts(),robot_activity=world.robot_activity(),
                       suspended=world.suspended,stop_kind=world.stop_kind)
        for record in victims:
            record["rescue_responsibility"]=world.rescue_status(world.tasks[tuple(record["start"])])
    if world.r48:
        summary = world.victim_summary()
        mission.update(completion_mode=world.completion_mode, mission_state=world.mission_state,
                       end_reason=world.end_reason,
                       rescue_success=world.rescue_complete,
                       building_clearance_complete=world.clearance_complete,
                       full_success=world.complete and world.rescue_complete and world.clearance_complete
                       and not world.robot_outcomes()["unresolved"] and not world.air.progressing,
                       survivors_awaiting_rescue=summary["awaiting_rescue"],
                       survivors_intermediate_refuge=summary["intermediate_refuge"],
                       survivors_living_unresolved=summary["living_unresolved"],
                       confirmed_deceased=summary["confirmed_deceased"], mortality_model=None)
    if world.r6:
        mission.update(robot_protection={"fireproof": True, "waterproof": True},
                       scenario_profile=world.scenario_profile, objectives_satisfied=world.complete,
                       full_success=world.complete, room_search=world.coordinator.room_summary())
    if getattr(world, "r62", False):
        if world.hydraulics:
            mission["flood_hydraulics"] = world.hydraulics.snapshot()
            mission["flood_depths_mm"] = [dict(cell=cell, depth_mm=value)
                                         for cell, value in sorted(world.hydraulics.depths.items())]
        for row in victims:
            task = world.tasks[tuple(row["start"])]
            explanation = world.rescue_explanation(task)
            row.update(rescue_explanation=explanation, rescue_cause=explanation["cause"],
                       rescue_detail=explanation["detail"], next_rescue_action=explanation["next_action"])
    schema_version = ("4.1" if getattr(world, "r62", False) else "4.0" if world.r6 else "3.6" if world.r48 else "3.5" if world.r46 else "3.4" if world.r45 else "3.3" if world.flood_emergency else "3.2" if world.r43 else "3.1" if world.r4 else "3.0" if world.r3 else
                      "2.3" if world.r2 else "2.2" if world.r11 else "2.1" if world.r1 else "2.0")
    return {"schema_version": schema_version, "application": {"name": "AEGIS"},
            "exported_at": datetime.now().astimezone().isoformat(timespec="seconds"),
            "mission": mission, "robots": robots, "survivors": victims, "rooms": rooms,
            "reserve_fleet": [record for record in robots if record["backup"]],
            "events": [asdict(event) for event in world.events],
            "discovered_environment": [dict(position=cell, **asdict(observation))
                                       for cell, observation in sorted(world.knowledge.cells.items())]}


def export_mission(world, output_dir="exports"):
    folder = Path(output_dir)
    folder.mkdir(parents=True, exist_ok=True)
    stamp = f"{datetime.now():%Y%m%d_%H%M%S}_{uuid4().hex[:8]}"
    snapshot = mission_snapshot(world)
    stem = f"aegis_mission_{stamp}"
    published = []
    try:
        with TemporaryDirectory(dir=folder) as staging:
            temp = Path(staging)
            (temp / f"{stem}.json").write_text(json.dumps(snapshot, indent=2, allow_nan=False), encoding="utf-8")
            tables = {"robots": snapshot["robots"], "victims": snapshot["survivors"],
                      "events": snapshot.get("events", []),
                      "summary": [{"metric": key, "value": json.dumps(value) if isinstance(value, (dict, list)) else value}
                                  for key, value in snapshot["mission"].items()]}
            if "rooms" in snapshot:
                tables["rooms"] = snapshot["rooms"]
            for name, records in tables.items():
                fields = list(records[0]) if records else (["tick", "message"] if name == "events" else ["position", "state"])
                with (temp / f"{stem}_{name}.csv").open("w", newline="", encoding="utf-8") as handle:
                    writer = csv.DictWriter(handle, fieldnames=fields)
                    writer.writeheader()
                    if name == "victims" and getattr(world, "r62", False):
                        writer.writerows({key: json.dumps(value, ensure_ascii=False, allow_nan=False)
                                          if isinstance(value, (dict, list, tuple)) else value
                                          for key, value in row.items()} for row in records)
                    else:
                        writer.writerows(records)
            for path in sorted(temp.iterdir()):
                destination = folder / path.name
                path.replace(destination)
                published.append(destination)
    except OSError:
        for path in published:
            path.unlink(missing_ok=True)
        raise
    return folder / f"{stem}.json"
