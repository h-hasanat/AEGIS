"""Place map annotations in logical screen coordinates after world projection."""
from collections import defaultdict
from dataclasses import dataclass
from math import ceil, floor

from aegis_ui_layout import Rect


@dataclass(frozen=True)
class MapLabel:
    key: str
    anchor: tuple[float, float]
    text: str
    color: tuple
    priority: int
    detail: str
    short: str = ""


@dataclass(frozen=True)
class PlacedLabel:
    label: MapLabel
    text: str
    rect: Rect


@dataclass(frozen=True)
class LabelLayout:
    viewport: Rect
    placed: tuple[PlacedLabel, ...]
    omitted: tuple[MapLabel, ...]
    overflow: Rect | None = None

    def hover_at(self, point):
        if not self.viewport.contains(point):
            return None
        if self.overflow is not None and self.overflow.contains(point):
            names = ", ".join(label.text for label in self.omitted[:4])
            suffix = f" and {len(self.omitted)-4} more" if len(self.omitted) > 4 else ""
            return f"Additional labels: {names}{suffix}. Hover an entity or zoom in for details."
        for item in self.placed:
            if item.rect.contains(point):
                return item.label.detail
        anchors = tuple(item.label for item in self.placed) + self.omitted
        label = nearest_anchor(anchors, point)
        return label.detail if label else None


def nearest_anchor(labels, point):
    px, py = point
    nearby = []
    for label in labels:
        x, y = label.anchor
        distance = (x - px) ** 2 + (y - py) ** 2
        if distance <= 9 ** 2:
            nearby.append((distance, label.priority, label.key, label))
    return min(nearby, key=lambda item: item[:3])[-1] if nearby else None


def label_dimensions(text, measure):
    width, height = measure(text)
    return ceil(width) + 12, ceil(height) + 8


def alternate_boxes(anchor, width, height):
    x, y = anchor
    for gap in (12, 31):
        yield Rect(x - width / 2, y - height - gap, width, height)
        yield Rect(x + gap, y - height - gap, width, height)
        yield Rect(x - width - gap, y - height - gap, width, height)
        yield Rect(x + gap, y - height / 2, width, height)
        yield Rect(x - width - gap, y - height / 2, width, height)
        yield Rect(x - width / 2, y + gap, width, height)
        yield Rect(x + gap, y + gap, width, height)
        yield Rect(x - width - gap, y + gap, width, height)


class RectangleIndex:
    """Index small screen regions so a label only tests nearby obstacles."""

    def __init__(self, rectangles):
        self.buckets = defaultdict(list)
        for rectangle in rectangles:
            self.add(rectangle)

    @staticmethod
    def cells(rectangle):
        size = 48
        for y in range(floor(rectangle.y/size), floor(rectangle.bottom/size)+1):
            for x in range(floor(rectangle.x/size), floor(rectangle.right/size)+1):
                yield x, y

    def add(self, rectangle):
        for cell in self.cells(rectangle):
            self.buckets[cell].append(rectangle)

    def overlaps(self, rectangle):
        return any(rectangle.overlaps(other) for cell in self.cells(rectangle)
                   for other in self.buckets.get(cell, ()))


def fits(box, viewport, occupied):
    if not (viewport.x <= box.x and viewport.y <= box.y
            and box.right <= viewport.right and box.bottom <= viewport.bottom):
        return False
    expanded = Rect(box.x - 2, box.y - 2, box.w + 4, box.h + 4)
    if isinstance(occupied, RectangleIndex):
        return not occupied.overlaps(expanded)
    return not any(expanded.overlaps(other) for other in occupied)


def arrange_labels(labels, viewport, measure, *, obstacles=(), pointer=None, indexed=False, limit=None,
                   show_overflow=True):
    """Use ordered alternatives, short names and a reserved count badge for overflow."""
    visible = tuple(label for label in labels if viewport.contains(label.anchor))
    hovered = (nearest_anchor(visible, pointer)
               if pointer is not None and viewport.contains(pointer) else None)
    ordered = sorted(visible, key=lambda label: (label is not hovered, label.priority, label.key))
    candidates, overflow = (ordered, ()) if limit is None else (ordered[:limit], ordered[limit:])
    dimensions = {text: label_dimensions(text, measure)
                  for text in {text for label in candidates for text in (label.text, label.short) if text}}

    def fit_labels(reserved):
        placed, omitted = [], []
        occupied = RectangleIndex(reserved) if indexed else list(reserved)
        reserve = occupied.add if indexed else occupied.append
        for label in candidates:
            variants = (label.text, label.short) if label.short else (label.text,)
            placement = next(
                ((text, box) for text in variants
                 for box in alternate_boxes(label.anchor, *dimensions[text])
                 if fits(box, viewport, occupied)), None)
            if placement is None:
                omitted.append(label)
            else:
                text, box = placement
                reserve(box)
                placed.append(PlacedLabel(label, text, box))
        return tuple(placed), (*omitted, *overflow)

    if not show_overflow:
        placed, omitted = fit_labels(obstacles)
        return LabelLayout(viewport, placed, omitted)
    if not overflow:
        placed, omitted = fit_labels(obstacles)
        if not omitted:
            return LabelLayout(viewport, placed, omitted)

    # Reserve room for the largest possible count before placing the remaining labels.
    width, height = label_dimensions(f"+{len(visible)} labels", measure)
    choices = (Rect(viewport.x + 8, viewport.y + 8, width, height),
               Rect(viewport.x + 8, viewport.bottom - height - 8, width, height),
               Rect(viewport.right - width - 8, viewport.bottom - height - 8, width, height))
    badge = next((box for box in choices if fits(box, viewport, obstacles)), None)
    if badge is not None:
        placed, omitted = fit_labels((*obstacles, badge))
    elif overflow:
        placed, omitted = fit_labels(obstacles)
    return LabelLayout(viewport, placed, omitted, badge)
