"""Mission metrics derived from simulation state."""
from aegis_core_config import COLS,ROWS
def mission_snapshot(world):
    total=max(1,len(world.survivors))
    return {
      "survivors_total":len(world.survivors),
      "survivors_detected":len(world.found),
      "survivors_assisted":len(world.rescued),
      "detection_rate_pct":round(100*len(world.found)/total,1),
      "assisted_rate_pct":round(100*len(world.rescued)/total,1),
      "map_coverage_pct":round(100*getattr(world,"covered_cells",len(world.visible))/getattr(world,"map_cell_count",COLS*ROWS),1),
      "distance_cells":int(world.distance),"movement_steps":int(world.steps),
      "hazard_events":int(world.hazard_events),
      "mean_battery_pct":round(sum(world.robot_battery)/len(world.robot_battery),1),
      "active_robots":sum(t<=0 for t in world.robot_failure_ticks),
      "communication_links":int(getattr(world,"communication_links",0))
    }
