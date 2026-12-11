"""Scheduled site intervention for the separately scored R6 scenario profile."""
from aegis_simulation_disasters import Scenario

INTERVENTION_START = 96
CLEARANCE_INTERVAL = 6
INTERVENTION_END = INTERVENTION_START + 3 * CLEARANCE_INTERVAL


class SiteRecovery:
    """A fixed external crew operation, independent of victims and robot decisions."""

    def __init__(self, world):
        self.world = world
        self.enabled = world.scenario != Scenario.CLEAR

    @property
    def pending(self):
        return self.enabled and self.world.steps < INTERVENTION_END

    def advance(self):
        w = self.world
        d, b = w.disaster, w.building
        if not self.enabled or d.tick < INTERVENTION_START:
            w.physics.advance()
            if self.enabled and d.tick == INTERVENTION_START:
                w.log("Site crew begins incident containment and access recovery")
            return
        # The incident clock continues. Its input is isolated at the start of recovery.
        d.tick += 1
        if d.tick > INTERVENTION_END or (d.tick - INTERVENTION_START) % CLEARANCE_INTERVAL:
            return
        if w.scenario == Scenario.EARTHQUAKE:
            if d.tick != INTERVENTION_END:
                return
            repaired = set(b.structural_damage) | w.physics.roof_blocked
            restored_shafts = set(b.damaged_stairs) - b.blocked_stairs
            b.structural_damage.clear()
            b.damaged_stairs.clear()
            w.physics.roof_blocked.clear()
            b.rebuild_graph()
            for cell in sorted(repaired):
                w.knowledge.observe(cell, d.tick, w.physics.blocked(cell), 0)
            for (origin, target), shaft in w.blueprint.vertical.items():
                if shaft in restored_shafts:
                    w.knowledge.observe_edge(origin, target, d.tick, w.physics.link(
                        origin, target, protected_robot=True))
        else:
            retained = {cell:depth-1 for cell, depth in b.disaster_severity.items() if depth > 1}
            b.set_disaster_severity(retained)
            roof = {cell:depth-1 for cell, depth in w.physics.roof_hazard.items() if depth > 1}
            w.physics.roof_hazard = roof
            if w.scenario == Scenario.FLOOD:
                w.physics.roof_water = roof
        d.events += 1
        if d.tick == INTERVENTION_END:
            # The mitigation report supersedes hazard readings, not prior inspection timestamps.
            for cell, report in list(w.knowledge.cells.items()):
                if report.severity:
                    w.knowledge.observe(cell, report.tick, report.blocked, 0)
            for room in w.rooms.values():
                room.since = d.tick
                room.reinspection_reason = "Search after site recovery"
                w.coordinator.dirty.add(room.name)
            w.coordinator.search_epoch = d.tick
            w.knowledge.refresh(d.tick)
            w._useful_tick = d.tick
            w.log("Site crew completes incident recovery. Operator barriers remain in place.")
            w.invalidate_routes()
