"""Flood presentation colors for physical water, forecast and fog."""
from functools import lru_cache

from aegis_simulation_hydraulics import DEEP_MM, FLOOR_HEIGHT_MM, UNSAFE_MM

DRY = (54, 67, 79, 255)
FOG = (30, 38, 52, 255)
SHALLOW = (71, 178, 234, 255)
DEEP = (28, 126, 222, 255)
BLOCKED = (29, 82, 193, 255)
SUBMERGED = (16, 48, 140, 255)
FORECAST = (248, 183, 63, 255)
WATER_RIM = (121, 219, 255, 175)
GRID = (72, 91, 118, 158)
DEPTH_KEY = (
    ("< 0.12 m", (74, 177, 218, 255)),
    ("0.12 to <0.45 m", (32, 140, 240, 255)),
    ("0.45 to <1.00 m", (29, 112, 200, 255)),
    ("1.00 m and deeper", (28, 87, 159, 255)),
)


@lru_cache(maxsize=8192)
def _depth_color(dry, depth):
    depths = (0, 8, DEEP_MM, UNSAFE_MM, 1000, FLOOR_HEIGHT_MM)
    colors = (dry, *(color for _, color in DEPTH_KEY), (25, 87, 135, 255))
    upper = next((index for index, limit in enumerate(depths[1:], 1) if depth <= limit), len(depths) - 1)
    low, high = depths[upper - 1], depths[upper]
    alpha = min(1, max(0, (depth - low) / (high - low)))
    return tuple(round(a + (b - a) * alpha) for a, b in zip(colors[upper - 1], colors[upper]))


def flood_tile_style(level, *, forecast, fogged, dry=DRY, depth_mm=None, visual_depth=None):
    """Actual inundation wins over forecast and fog. A forecast only changes the rim."""
    if level:
        water = (SHALLOW, DEEP, BLOCKED)[min(level, 3)-1]
        if visual_depth is not None:
            water = _depth_color(FOG if fogged else dry, round(visual_depth))
        elif depth_mm is not None:
            fraction = min(1, depth_mm / (DEEP_MM, UNSAFE_MM, FLOOR_HEIGHT_MM)[level-1])
            water = tuple(round(channel * (1 - .27*fraction)) for channel in water[:3]) + (255,)
        rim = FORECAST if depth_mm is not None and forecast and level < 3 else WATER_RIM
        return water, rim, level >= 3
    return (FOG if fogged else dry), (FORECAST if forecast else GRID), False


LEGEND = (("Shallow", SHALLOW), ("Deep", DEEP), ("Blocked", BLOCKED),
          ("Forecast rim", FORECAST), ("Fog", FOG))
