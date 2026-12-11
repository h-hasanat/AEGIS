"""Help text for toolbar, mission setup and navigation controls."""


HELP = {
    "Single floor": "Focus on the selected floor.", "Exploded": "Separate and display every floor.",
    "Cutaway": "Lower foreground walls for an unobstructed view of each deck.",
    "Fit all": "Frame all floors, floor labels and staircase rails in the viewport.",
    "Reset camera": "Restore the current view's default pan and zoom without restarting the mission.",
    "Gap -": "Reduce the visual gap between floors.", "Gap +": "Increase the visual gap between floors.",
    "Edit tiles": "Toggle edit mode (M). Click a cell on the selected floor to edit it.",
    "W-": "Decrease building width and start a new mission.", "W+": "Increase building width and start a new mission.",
    "H-": "Decrease building height and start a new mission.", "H+": "Increase building height and start a new mission.",
    "F-": "Remove a building floor and start a new mission.", "F+": "Add a building floor and start a new mission.",
    "LiDAR": "Show the fleet's latest range scans (L).", "Routes": "Show current fleet paths and staircase transitions (P).",
    "Fog": "Shade unseen cells. The fleet still needs LiDAR to detect victims (F).",
    "Hazards": "Show current intensity and forecast danger. Simulation rules stay active (H).",
    "Deploy": "Start the autonomous mission (Space).", "Resume": "Resume movement and the disaster clock (Space).",
    "Single Step": "Advance one tick while paused (T).",
    "Pause": "Pause movement and the disaster clock (Space).", "Reset": "Restart this scenario with the same settings and manual edits (R).",
    "Export": "Write JSON and CSV mission reports to the exports folder (E).",
    "-": "Decrease simulator speed.", "+": "Increase simulator speed.",
    "BFS": "Minimize hop count. BFS does not minimize weighted hazard and traversal costs.",
    "DFS": "Explore depth-first. DFS does not guarantee a shortest or cheapest route.",
    "Dijkstra": "Find a minimum-cost route under the current hazard and timing rules.",
    "A*": "Find a minimum-cost route using an admissible grid-and-stair estimate.",
    "Mission setup": "Configure victims, fleets, building, hazard severity, algorithm and seed.",
    "Apply settings": "Validate the scenario and start a fresh mission.", "Cancel": "Discard the draft and return to the current mission.",
    "Window  F11": "Switch to a resizable window without resetting the mission.",
    "Screen  F11": "Switch to fullscreen without resetting the mission.", "Exit": "Close AEGIS (Esc).",
    "Fleet": "Show primary, deployed backup and standby robot status.",
    "Victims": "Show tracked victim status and evacuation progress by floor.",
    "History": "Scroll through mission events in chronological order.", "Close": "Return to the building view.",
}


def control_help(label):
    if label.startswith(("West stair", "East stair")):
        return "Toggle this shaft between floors. Structural damage cannot be edited here."
    if label.startswith("F") and label[1:].isdigit():
        return f"Select floor {label[1:]} for inspection and tile editing."
    if label in {"Clear", "Fire", "Earthquake", "Flood"}:
        return f"Restart with the {label.lower()} scenario and current mission settings."
    return HELP.get(label, f"Select {label}.")
