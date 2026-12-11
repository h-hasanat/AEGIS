"""Explain current rescue blockers from observed planner and execution evidence."""
from math import isfinite

from aegis_simulation_hydraulics import DrainageState

ACTIONS = {
    "undiscovered": "Continue physical room search and LiDAR inspection",
    "structural_obstruction": "Review another observed route or wait for physical access to reopen",
    "no_accessible_approach": "Review other eligible robots or contact cells",
    "no_human_safe_route": "Retry the convoy after reliable access or hazard observations change",
    "insufficient_energy": "Review a charged robot, charging access, or a lower-energy route",
    "traffic_obstruction": "Retry under collision reservations or use a different approach",
    "no_available_rescuer": "Review when an eligible robot finishes, charges, or becomes available",
    "planning_budget": "Defer the bid to a later bounded planning round",
    "competing_assignment": "Retain the request and rebid when competing assignments change",
    "approach_interrupted": "Re-evaluate the saved approach or assign a replacement",
    "escort_interrupted": "Retain the victim's current position and re-evaluate a convoy or handoff",
    "hazard_deadline": "Check a route that fits the observed safety window",
    "roof_access_unavailable": "Review reachable mapped roof hatches and refuge space",
    "pad_unavailable": "Wait for a positive boarding-pad report or review another destination",
    "aircraft_unavailable": "Wait for service or review another permitted destination",
    "drainage_failure": "Restore pumping service and obtain new human-route observations",
    "awaiting_physical_recovery": "Replan after water recedes or structural access is restored",
    "undetermined": "Retain the request pending another observed bid",
}


def finite(value):
    return value if value is not None and isfinite(value) else None


def reason_code(reason):
    return {
        "search budget exhausted": "planning_budget",
        "Planning budget exhausted": "planning_budget",
        "temporarily blocked": "traffic_obstruction",
        "currently unreachable": "no_accessible_approach",
        "forecast-infeasible": "hazard_deadline",
        "Waiting for an eligible robot": "no_available_rescuer",
        "Observed victim cell is structurally obstructed": "structural_obstruction",
        "Observed victim cell is unsafe for a human convoy": "no_human_safe_route",
        "No accessible robot contact cell was found": "no_accessible_approach",
        "No human-safe complete convoy itinerary found": "no_human_safe_route",
        "Observed hazard deadline precedes feasible contact or convoy travel": "hazard_deadline",
        "No usable rooftop access or refuge capacity was observed": "roof_access_unavailable",
        "Boarding pad reported unavailable": "pad_unavailable",
        "Aircraft service unavailable": "aircraft_unavailable",
        "No safe aircraft boarding itinerary found": "roof_access_unavailable",
        "insufficient usable energy for complete rescue and safe withdrawal": "insufficient_energy",
        "Feasible bid deferred by competing assignments": "competing_assignment",
    }.get(reason, "undetermined")


def record(task, tick, code, details, *, robot=None, **evidence):
    if not task.keep_history:
        if code == "assigned":
            task.last_event_was_assignment = True
        else:
            latest = task.latest_execution_issue
            event = dict(code=code, details=details, robot=robot, **evidence)
            if (task.last_event_was_assignment or latest is None
                    or any(latest.get(key) != value for key, value in event.items())):
                task.latest_execution_issue = dict(tick=tick, **event)
            task.last_event_was_assignment = False
        return
    event = dict(code=code, details=details, robot=robot, **evidence)
    if task.rescue_events and all(task.rescue_events[-1].get(k) == v for k, v in event.items()):
        return
    task.rescue_events.append(dict(tick=tick, **event))


def planner_reason(review):
    return review.get("code", reason_code(review["reason"]))


def explain(world, task, status):
    detected = task.detected_at is not None
    phase = status["phase"]
    air = world.air
    aircraft = None if not detected or not air.permitted else dict(
        enabled=air.enabled, pad_available=air.pad_available,
        pad_report_tick=air.pad_report_tick, state=air.state, next_event=air.next_event,
        next_tick=air.next_tick)
    hydrology = world.hydraulics
    pump = hydrology.machine if hydrology else None
    candidates = list(task.candidate_reviews.values())
    rejected = [item for item in candidates if item.get("code") != "feasible"]
    latest_rejection = max(rejected, key=lambda item: item["tick"], default=None)
    newest = next((event for event in reversed(task.rescue_events) if event["code"] != "assigned"),
                  task.latest_execution_issue)

    code, detail = "undetermined", "No conclusive rejection has been recorded"
    if not detected:
        code, detail = "undiscovered", "No robot has legitimately detected this victim"
    elif task.evacuated_at is not None:
        code, detail = "delivered", phase
    elif phase == "Onboard helicopter":
        code, detail = "air_transport", f"Aircraft {air.state.lower()}; final safe-base delivery pending"
    elif phase in ("Rooftop waiting", "Boarding") and not air.enabled:
        code, detail = "aircraft_unavailable", "Aircraft service is disabled"
    elif phase in ("Rooftop waiting", "Boarding") and not air.pad_available:
        code, detail = "pad_unavailable", "Latest boarding-area beacon reports an unavailable pad"
    elif phase in ("Rooftop waiting", "Boarding"):
        code, detail = "boarding_pending", f"Aircraft {air.state.lower()}; boarding or batch dispatch pending"
    elif task.owner:
        if newest and newest["tick"] >= (task.last_rescue_progress or 0) and newest["code"] in (
                "structural_obstruction", "traffic_obstruction", "no_human_safe_route", "hazard_deadline",
                "pad_unavailable", "insufficient_energy"):
            code, detail = newest["code"], newest["details"]
        else:
            code, detail = "physical_rescue", phase
    elif reason_code(task.waiting_reason) != "undetermined":
        code, detail = reason_code(task.waiting_reason), task.waiting_reason
    elif newest and (latest_rejection is None or newest["tick"] > latest_rejection["tick"]):
        code, detail = newest["code"], newest["details"]
    elif latest_rejection:
        code, detail = planner_reason(latest_rejection), latest_rejection["reason"]
    elif task.waiting_reason:
        detail = task.waiting_reason

    route = None
    if detected and task.owner:
        plan = world.robots_by_id[task.owner].plan
        if plan:
            route = "Intermediate refuge itinerary" if plan.intermediate else "Final destination itinerary"
    elif latest_rejection and code in ("no_human_safe_route", "hazard_deadline", "roof_access_unavailable"):
        route = "No feasible route in the latest bounded evaluation"
    observed = world.knowledge.cells.get(task.position) if detected else None
    recovery = []
    if observed and observed.severity >= 3 and hydrology and task.responsibility_open:
        if pump.state == DrainageState.FAILED:
            recovery.append(dict(code="drainage_failure", action=ACTIONS["drainage_failure"]))
        if hydrology.recovering:
            recovery.append(dict(code="awaiting_physical_recovery", action=ACTIONS["awaiting_physical_recovery"]))
    deadline = finite(world.safe_until(task.position)) if detected and task.position is not None else None
    next_actions = {
        "physical_rescue": "Execute the currently assigned physical itinerary",
        "boarding_pending": "Continue physical boarding or wait for service",
        "air_transport": "Wait for final safe-base delivery",
    }
    next_action = recovery[0]["action"] if recovery else ACTIONS.get(code, next_actions.get(code))
    timeline = ([dict(tick=tick, event=event) for tick, event in sorted(task.history, key=lambda row: row[0])]
                if detected else [])
    return dict(victim=task.id, known=detected, position=task.position if detected else None,
                floor=task.position[0]+1 if detected and task.position is not None else None,
                mobility=task.mobility if detected else None, urgency=task.priority if detected else None,
                stage=phase, cause=code, detail=detail, discovery_tick=task.detected_at,
                detecting_robot=task.detecting_robot, assigned_robot=task.owner,
                previous_assignments=[item for item in task.rescue_events if item["code"] == "assigned"],
                rescue_attempts=task.rescue_events.copy(), latest_rejection=latest_rejection,
                candidate_reviews=task.candidate_reviews.copy(), human_route=route,
                observed_hazard_deadline=deadline, observed_severity=observed.severity if observed else None,
                aircraft=aircraft, drainage_state=pump.state.value if pump else None,
                recovery_context=recovery, next_action=next_action, final_delivery_tick=task.evacuated_at,
                history=timeline)

