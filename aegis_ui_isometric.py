"""Isometric projection and animation helpers for the Raylib renderer."""
import math
from enum import Enum

from aegis_ui_layout import Rect


class IsoView:
    """Project grid coordinates onto an isometric diamond and invert screen points."""

    def __init__(self, tile_width=34.0, tile_height=17.0, origin=(480.0, 155.0)):
        self.tile_width = tile_width
        self.tile_height = tile_height
        self.origin_x, self.origin_y = origin
        self.zoom = 1.0
        self.horizontal_scale = 1.0

    def project(self, cell, z=0.0):
        x, y = cell
        return (self.origin_x + (x-y)*self.tile_width*self.horizontal_scale*self.zoom/2,
                self.origin_y + (x+y)*self.tile_height*self.zoom/2 - z*self.zoom)

    def unproject(self, point):
        sx = (point[0]-self.origin_x) / (self.tile_width*self.horizontal_scale*self.zoom/2)
        sy = (point[1]-self.origin_y) / (self.tile_height*self.zoom/2)
        return ((sx+sy)/2, (sy-sx)/2)


def quad_points(view, cell, z=0.0):
    x, y = cell
    return [view.project((x, y), z), view.project((x+1, y), z),
            view.project((x+1, y+1), z), view.project((x, y+1), z)]


def interpolate(a, b, amount):
    return (a[0] + (b[0]-a[0])*amount, a[1] + (b[1]-a[1])*amount)


def smoothstep(value):
    value = max(0.0, min(1.0, value))
    return value*value*(3-2*value)


class ViewMode(str, Enum):
    SINGLE = "Single floor"
    EXPLODED = "Exploded"
    CUTAWAY = "Cutaway"
    FIT = "Fit all"


class BuildingCamera:
    """Keep model floor coordinates independent of projected deck separation."""

    OBJECT_HEIGHT = 66
    LABEL_MARGIN = 64

    def __init__(self, *, wide_overview=False):
        self.view = IsoView(34, 15, (0, 0))
        self.mode = ViewMode.FIT
        self.wide_overview = wide_overview
        self.spacing = 1.0
        self.minimum = 0.10
        self.maximum = 3.0
        self.target_zoom = 1.0
        self.anchor = None

    def floors(self, count, selected):
        return range(selected, selected + 1) if self.mode == ViewMode.SINGLE else range(count)

    def floor_lift(self, width, height):
        flat_height = (width + height) * self.view.tile_height / 2
        gap = 2 if self.wide_overview and self.mode == ViewMode.FIT else 42
        return flat_height + self.OBJECT_HEIGHT + gap * self.spacing

    def bounds(self, width, height, floor):
        left = self.project((0, height), floor, width, height)[0]
        right = self.project((width, 0), floor, width, height)[0]
        top = self.project((0, 0), floor, width, height, self.OBJECT_HEIGHT)[1]
        bottom = self.project((width, height), floor, width, height)[1]
        return Rect(left, top, right - left, bottom - top)

    def project(self, cell, floor, width, height, z=0):
        return self.view.project(cell, floor * self.floor_lift(width, height) + z)

    def unproject(self, point, floor, width, height):
        lift = floor * self.floor_lift(width, height) * self.view.zoom
        return self.view.unproject((point[0], point[1] + lift))

    def cell_at(self, point, width, height, floors, *, roof=None):
        """Pick the visible deck under the pointer, leaving the gaps inert."""
        for floor in reversed(floors):
            col, row = (math.floor(value) for value in self.unproject(point, floor, width, height))
            inset = int(floor == roof)
            if inset <= row < height-inset and inset <= col < width-inset:
                return floor, row, col
        return None

    def fit(self, canvas, width, height, floors, *, padding=32):
        self.view.origin_x = self.view.origin_y = 0
        self.view.zoom = 1
        # The wider cutaway projection preserves the vertical space needed for
        # each deck while giving rooms and stairs more room across the canvas.
        overview = self.wide_overview and self.mode == ViewMode.FIT
        self.view.horizontal_scale = (2.18 if len(floors) > 4 else 1.96) if overview else 1.0
        lower = self.bounds(width, height, floors[0])
        upper = self.bounds(width, height, floors[-1])
        # Reserve a gutter for the floor badges on the left, and just enough
        # space on the right for the exterior apron and viewport controls.
        width_budget = canvas.w - (self.LABEL_MARGIN + 78 if overview else 2 * self.LABEL_MARGIN)
        self.view.zoom = min(1.35, max(8, width_budget) / lower.w,
                             max(8, canvas.h - padding) / (lower.bottom - upper.y))
        self.minimum = min(0.45, self.view.zoom * 0.65)
        self.target_zoom = self.view.zoom
        self.anchor = None
        lower = self.bounds(width, height, floors[0])
        upper = self.bounds(width, height, floors[-1])
        self.view.origin_x = canvas.center[0] - lower.center[0]
        self.view.origin_y = canvas.center[1] - (lower.bottom + upper.y) / 2 - (5 if overview else 0)

    def pan(self, dx, dy):
        self.view.origin_x += dx
        self.view.origin_y += dy
        self.anchor = None
        self.target_zoom = self.view.zoom

    def wheel(self, amount, point, floor, width, height):
        self.anchor = (point, self.unproject(point, floor, width, height), floor, width, height)
        self.target_zoom = min(self.maximum, max(self.minimum, self.target_zoom * 1.18 ** amount))

    def animate(self, dt):
        if self.anchor is None:
            return
        point, cell, floor, width, height = self.anchor
        delta = self.target_zoom - self.view.zoom
        self.view.zoom += delta * (1 - math.exp(-18 * dt))
        if abs(delta) < 0.0001:
            self.view.zoom = self.target_zoom
            self.anchor = None
        x, y = self.project(cell, floor, width, height)
        self.view.origin_x += point[0] - x
        self.view.origin_y += point[1] - y
