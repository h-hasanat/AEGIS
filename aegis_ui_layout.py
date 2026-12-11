"""Pure screen layout and typography measurements for the Raylib UI."""
from dataclasses import dataclass


@dataclass(frozen=True)
class Rect:
    x: float
    y: float
    w: float
    h: float

    @property
    def right(self):
        return self.x + self.w

    @property
    def bottom(self):
        return self.y + self.h

    @property
    def center(self):
        return self.x + self.w / 2, self.y + self.h / 2

    def contains(self, point):
        x, y = point
        return self.x <= x < self.right and self.y <= y < self.bottom

    def overlaps(self, other):
        return self.x < other.right and self.right > other.x and self.y < other.bottom and self.bottom > other.y


class Layout:
    def __init__(self, screen_width, screen_height, *, canvas_top=238, operations=False):
        # Keep the setup modal and dashboard list usable at the minimum window size.
        self.scale = min(screen_width / 735, screen_height / 760,
                         max(0.82, min(1.5, screen_width / 1450, screen_height / 900)))
        self.width = screen_width / self.scale
        self.height = screen_height / self.scale
        self.compact = self.width < 1190 or screen_width < 1000
        self.mission_workspace = operations and not self.compact
        side = min(420, self.width * 0.29)
        main_width = self.width - 32 if self.compact else self.width - side - 48
        self.workspace_rail = None
        map_y = 137 if self.mission_workspace else 76
        bottom = 61 if self.mission_workspace else 44
        self.map = Rect(16, map_y, main_width, self.height - map_y - bottom)
        self.canvas_setting = canvas_top
        if self.mission_workspace:
            canvas_top += 11 if canvas_top in (174, 248) else 61
        bottom_inset = 25 if operations else 35
        self.canvas = Rect(17, canvas_top, main_width - 2,
                           max(1, self.map.bottom - canvas_top - bottom_inset))
        sidebar_x = self.width - side - 16
        self.sidebar = Rect(sidebar_x, map_y, side, self.map.h)

    def logical_point(self, x, y):
        return x / self.scale, y / self.scale

    def pixels(self, rect):
        x, y = round(rect.x * self.scale), round(rect.y * self.scale)
        return x, y, max(1, round(rect.right * self.scale) - x), max(1, round(rect.bottom * self.scale) - y)


def wrap_text(text, width, measure):
    """Wrap on words and split words wider than the available measure."""
    lines = []
    for paragraph in str(text).split('\n'):
        line = ''
        for word in paragraph.split():
            combined = f'{line} {word}' if line else word
            if measure(combined) <= width:
                line = combined
                continue
            if line:
                lines.append(line)
            while len(word) > 1 and measure(word) > width:
                end = 1
                while end < len(word) and measure(word[:end + 1]) <= width:
                    end += 1
                lines.append(word[:end])
                word = word[end:]
            line = word
        lines.append(line)
    return lines
