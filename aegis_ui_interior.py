"""Static cutaway fixtures and stair sprites for the building view."""

from collections import defaultdict

import raylib as rl


WALL_HEIGHT = 60
STAIR_HEIGHT = 63
CUT_HEIGHT = 23
EDGE_HEIGHT = 10
STAIR_LIGHT = (65, 231, 121, 255)
STAIR_WARNING = (247, 80, 58, 255)
FURNITURE = {"desk": 32, "cabinet": 35, "bench": 21, "bed": 27, "planter": 24, "shelving": 36}
SPRITES = {
    **FURNITURE,
    "stairs": STAIR_HEIGHT, "stairs_closed": STAIR_HEIGHT,
    "stairs_e": STAIR_HEIGHT, "stairs_e_closed": STAIR_HEIGHT,
    "stairs_w": STAIR_HEIGHT, "stairs_w_closed": STAIR_HEIGHT,
    "roof_hatch": 45, "roof_hatch_closed": 45, "roof_vent": 22,
    "debris": 15, "apron_light": 38, "roof_light": 14,
    "window_x": WALL_HEIGHT, "window_y": WALL_HEIGHT,
    "sconce_x": WALL_HEIGHT, "sconce_y": WALL_HEIGHT,
    "wall_x": WALL_HEIGHT, "wall_y": WALL_HEIGHT, "wall_pier": WALL_HEIGHT,
    "cut_x": CUT_HEIGHT, "cut_y": CUT_HEIGHT, "edge_x": EDGE_HEIGHT, "edge_y": EDGE_HEIGHT,
    "entry_x": 59, "entry_y": 59,
}


def sprite_scale(kind):
    return 3 if kind in FURNITURE else 2


def sprite_padding(kind):
    """Additional atlas space for wide stair runs and their soft shadows."""
    if isinstance(kind, str) and kind.startswith("stairs"):
        return 19, 9
    if kind in ("entry_x", "entry_y", "apron_light"):
        return 13, 7
    return 0, 0


def stair_asset(blueprint, cell):
    floor, row, col = cell
    if floor == blueprint.floors:
        return "roof_hatch"
    direction = 1 if col < blueprint.width / 2 else -1
    neighbor = floor, row, col + direction
    if neighbor not in blueprint.adjacency[cell] or neighbor in blueprint.doors:
        return "stairs"
    return "stairs_e" if direction > 0 else "stairs_w"


def wall_axis(walls, cell):
    floor, row, col = cell
    x = (floor,row,col-1) in walls or (floor,row,col+1) in walls
    y = (floor,row-1,col) in walls or (floor,row+1,col) in walls
    return "x" if x and not y else "y" if y and not x else None


def lighting_plan(blueprint, static_walls):
    """Place room lights on real walls and cache their warm floor spill."""
    sconces, spill = {}, {}
    for room in blueprint.rooms:
        mid_row, mid_col = (room.top + room.bottom) // 2, (room.left + room.right) // 2
        cols = sorted(range(room.left, room.right+1), key=lambda col: abs(col-mid_col))
        rows = sorted(range(room.top, room.bottom+1), key=lambda row: abs(row-mid_row))
        candidates = [
            *((room.top-1, col, room.top, col, "sconce_x") for col in cols),
            *((row, room.left-1, row, room.left, "sconce_y") for row in rows),
        ]
        selected = []
        for wall_row, wall_col, row, col, kind in candidates:
            if (room.floor, wall_row, wall_col) not in static_walls or any(
                    abs(wall_row - prior_row) + abs(wall_col - prior_col) < 3
                    for prior_row, prior_col in selected):
                continue
            sconces[(room.floor, wall_row, wall_col)] = kind
            selected.append((wall_row, wall_col))
            for cell in blueprint.room_cells[room.name]:
                distance = (cell[1] - row) ** 2 + (cell[2] - col) ** 2
                intensity = max(0, 1 - distance / 17) ** 2
                if intensity:
                    spill[cell] = max(spill.get(cell, 0), intensity)
            if len(selected) >= (2 if len(blueprint.room_cells[room.name]) >= 28 else 1):
                break
    return sconces, spill


def room_fixtures(blueprint):
    """Arrange furniture along room edges while leaving access and aisles open."""
    floors = defaultdict(dict)
    portals = blueprint.doors.union(blueprint.entrances, (source for source, _ in blueprint.vertical))
    protected = portals | {neighbor for portal in portals for neighbor in blueprint.adjacency.get(portal, ())}
    for room in blueprint.rooms:
        if room.right - room.left < 2 or room.bottom - room.top < 2:
            continue
        top, left, bottom, right = room.top, room.left, room.bottom, room.right
        room_cells = blueprint.room_cells[room.name]
        middle = (left + right) // 2
        furnishing, side = (("desk", "shelving"), ("bed", "cabinet"), ("bench", "planter"),
                            ("desk", "cabinet"))[(room.number - 1 + room.floor) % 4]
        front_room = (top + bottom) / 2 >= blueprint.height / 2
        row = bottom - 1 if front_room else top + 1
        furniture_cell = next((cell for cell in ((room.floor, row, middle),
                                                (room.floor, row, max(left, middle - 1)),
                                                (room.floor, (top + bottom) // 2, right - 1))
                               if cell in room_cells and cell not in protected), None)
        if furniture_cell is not None:
            floors[room.floor].setdefault(furniture_cell, furnishing)
        placements = (
            (top, left + 1, side),
            (top, right - 1, "planter"),
            ((top + bottom) // 2, right, "cabinet" if furnishing == "bed" else "bench"),
            (bottom - 1, left, "planter"),
        )
        for row, col, kind in placements:
            cell = room.floor, row, col
            if cell in room_cells and cell not in protected:
                floors[room.floor].setdefault(cell, kind)
    return floors


class TileSprite:
    """Draw small volumes in the same projected coordinates as a wall tile."""

    def __init__(self, corners, block, *, furniture=False):
        self.x, self.y = corners[0]
        self.dx = corners[1][0] - self.x
        self.dy = corners[1][1] - self.y
        self.block = block
        self.furniture = furniture

    def point(self, x, y, z=0):
        if self.furniture:
            x = max(.015, min(.985, .5 + (x - .5) * 1.13))
            y = max(.015, min(.985, .5 + (y - .5) * 1.38))
            z *= 1.52
        return self.x + (x - y) * self.dx, self.y + (x + y) * self.dy - z

    def box(self, x, y, w, d, bottom, height, color):
        vertices = ((x, y), (x + w, y), (x + w, y + d), (x, y + d))
        base = [self.point(a, b, bottom) for a, b in vertices]
        top = [self.point(a, b, bottom + height) for a, b in vertices]
        self.block(base, top, color, outline=False)

    def line(self, a, b, width, color):
        rl.DrawLineEx(self.point(*a), self.point(*b), width, color)

    def light_pool(self, x, y, radius):
        cx, cy = self.point(x, y)
        for scale, opacity in ((1, 13), (.78, 20), (.56, 25), (.36, 29)):
            rl.DrawEllipse(round(cx), round(cy), radius * self.dx * scale,
                           radius * self.dy * scale, (255, 184, 90, opacity))


def draw_fixture(kind, base, draw_block):
    tile = TileSprite(base, draw_block, furniture=kind in FURNITURE)
    steel = (104, 122, 132, 255)
    wood = (184, 143, 99, 255)
    navy = (46, 66, 80, 255)
    if kind in FURNITURE:
        cx, cy = tile.point(.51, .57)
        rl.DrawEllipse(round(cx), round(cy), tile.dx * .78, tile.dy * .69, (12, 18, 24, 55))
        rl.DrawEllipse(round(cx), round(cy), tile.dx * .58, tile.dy * .49, (12, 18, 24, 63))
    if kind == "desk":
        for x in (.14, .71):
            tile.box(x, .15, .10, .34, 0, 8, steel)
        tile.box(.04, .08, .91, .55, 8, 2, wood)
        for x in (.20, .56):
            tile.box(x + .085, .26, .10, .10, 10, 2, steel)
            tile.box(x, .23, .29, .07, 12, 5.5, navy)
            tile.line((x+.03, .306, 16), (x+.25, .306, 16), 2.45, (94, 191, 219, 255))
        tile.box(.41, .45, .23, .12, 10, .45, (226, 220, 201, 255))
        tile.box(.38, .74, .32, .20, 0, 4.2, steel)
        tile.box(.37, .82, .32, .11, 4, 6.8, (78, 115, 127, 255))
    elif kind == "cabinet":
        tile.box(.12, .24, .76, .38, 0, 20, (114, 141, 151, 255))
        for height in (5, 10, 15):
            tile.line((.16, .625, height), (.83, .625, height), .8, navy)
            tile.line((.40, .626, height + 2), (.60, .626, height + 2), 1.2, (220, 231, 231, 255))
    elif kind == "shelving":
        tile.box(.12, .22, .76, .41, 0, 22, (153, 132, 109, 255))
        for shelf, color in ((4, (62, 132, 142, 255)), (11, (181, 122, 67, 255)), (17, (83, 119, 151, 255))):
            tile.line((.17, .635, shelf), (.83, .635, shelf), 2.4, navy)
            tile.box(.24, .59, .17, .08, shelf, 3, color)
            tile.box(.56, .59, .13, .08, shelf, 2.3, (221, 210, 183, 255))
    elif kind == "bench":
        tile.box(.10, .15, .77, .58, 0, 5, (102, 124, 121, 255))
        tile.box(.12, .17, .74, .15, 4, 7, (151, 168, 143, 255))
        for x in (.23, .50):
            tile.box(x, .36, .23, .31, 5, 1.6, (137, 161, 151, 255))
        for x in (.11, .78):
            tile.box(x, .31, .1, .34, 2.5, 2.2, (106, 120, 124, 255))
    elif kind == "bed":
        frame = (107, 94, 81, 255)
        linen = (238, 236, 224, 255)
        blanket = (81, 154, 174, 255)
        tile.box(.04, .13, .92, .70, 0, 5, frame)
        tile.box(.05, .15, .89, .64, 5, 3, linen)
        tile.box(.32, .14, .62, .68, 8, 1.3, blanket)
        tile.box(.28, .15, .10, .64, 8.3, 1.1, (177, 211, 206, 255))
        tile.box(.08, .20, .16, .51, 8, 2.3, (249, 247, 237, 255))
        tile.box(.02, .11, .06, .75, 0, 14, frame)
    elif kind == "planter":
        tile.box(.24, .24, .45, .45, 0, 4.5, (195, 178, 150, 255))
        tile.line((.46, .46, 3), (.46, .46, 13), 1.5, wood)
        for x, y, z, shade in ((.31, .46, 8, (42, 109, 73, 255)), (.53, .67, 9, (80, 140, 83, 255)),
                               (.61, .37, 11, (48, 125, 72, 255)), (.43, .43, 13, (109, 168, 96, 255))):
            rl.DrawEllipse(*map(round, tile.point(x, y, z)), 3.1, 2.5, shade)
    elif kind.startswith("stairs"):
        light = STAIR_WARNING if kind.endswith("_closed") else STAIR_LIGHT
        west = kind.startswith("stairs_w")
        start = -.67 if west else .05
        span = 1.68 if west or kind.startswith("stairs_e") else .90
        landing = span * .23
        pitch = (span - landing) / 9
        tile.box(start - .02, .02, span + .04, .96, 0, 3, (52, 67, 77, 255))
        for step in range(9):
            rise = 7 + step * 5.1 if west else 47.8 - step * 5.1
            x = start + (0 if west else landing) + step * pitch
            tile.box(x, .09, pitch + .01, .82, 3, rise - 3, (153, 171, 184, 255))
            tread = x + pitch * (.94 if west else .06)
            tile.line((tread, .10, rise), (tread, .90, rise), 1.25, (230, 236, 236, 255))
        top = start + span - landing if west else start
        tile.box(top, .07, landing, .86, 39, 11, (176, 193, 202, 255))
        tile.box(top + landing * .14, .12, landing * .72, .14, 50, 2.8, light)
        for y in (.09, .91):
            low, high = (start, start + span - landing) if west else (start + span, start + landing)
            tile.line((low, y, 8), (high, y, 50), 2.7, (81, 107, 128, 255))
            tile.line((low, y, 18), (high, y, 61), 2.0, (225, 231, 237, 255))
            tile.line((low, y, 13), (high, y, 55), 1.0, (175, 197, 209, 255))
            for amount in (.04, .37, .71, .98):
                x, z = low + (high - low) * amount, 7 + 42 * amount
                tile.line((x, y, z), (x, y, z + 11), 1.25, steel)
            end = high + landing if west else high - landing
            tile.line((high, y, 61), (end, y, 61), 2, (218, 230, 234, 255))
        if kind.endswith("_closed"):
            gate = start + .07 if west else start + span - .07
            tile.line((gate, .12, 13), (gate, .88, 13), 2.5, STAIR_WARNING)
    elif kind in ("roof_hatch", "roof_hatch_closed"):
        light = STAIR_WARNING if kind.endswith("_closed") else STAIR_LIGHT
        tile.box(.02, .08, .91, .86, 0, 3.0, (87, 108, 125, 255))
        tile.box(.06, .07, .80, .52, 3, 31, (179, 193, 199, 255))
        tile.box(.01, .025, .91, .64, 34, 4, (218, 224, 226, 255))
        tile.box(.22, .588, .42, .037, 3.2, 22, navy)
        tile.line((.22, .63, 26), (.65, .63, 26), 1.3, (230, 219, 190, 255))
        tile.line((.22, .70, 4), (.65, .70, 4), 2.0, light)
        tile.box(.39, .68, .34, .28, 0, 2, steel)
    elif kind == "roof_vent":
        tile.box(.10, .13, .82, .75, 0, 3, (89, 105, 118, 255))
        tile.box(.14, .20, .72, .61, 3, 14, (171, 185, 194, 255))
        tile.box(.25, .32, .51, .36, 17, 1, navy)
        for x in (.29, .37, .45, .53, .61, .69):
            tile.line((x, .33, 18), (x, .65, 18), 1, steel)
    elif kind in ("apron_light", "roof_light"):
        short = kind == "roof_light"
        height = 10 if short else 32
        tile.light_pool(.50, .50, .79 if short else 1.25)
        tile.box(.42, .41, .18, .19, 0, 2, steel)
        tile.box(.49, .48, .06, .06, 2, height - 2, (80, 95, 107, 255))
        cx, cy = tile.point(.52, .51, height)
        rl.DrawCircleGradient((cx, cy), 6, (255, 183, 104, 155), (255, 183, 104, 0))
        tile.box(.42, .40, .20, .22, height - 2, 3, (255, 224, 171, 255))
    elif kind in ("entry_x", "entry_y"):
        along_x = kind.endswith("_x")
        def entrance_plane(u0, v0, w, d, bottom, height, color):
            x, y, width, depth = (u0, v0, w, d) if along_x else (v0, u0, d, w)
            tile.box(x, y, width, depth, bottom, height, color)

        tile.light_pool(.54, .51, 1.17)
        for u in (.02, .82):
            entrance_plane(u, .32, .16, .37, 0, 40, (153, 175, 184, 255))
            entrance_plane(u+.038, .694, .08, .032, 5, 29, (65, 105, 123, 255))
        entrance_plane(-.20, .12, 1.40, .72, 41, 6, (188, 205, 213, 255))
        entrance_plane(-.25, .07, 1.50, .81, 47, 3, (78, 101, 117, 255))
        entrance_plane(-.13, .81, 1.26, .08, 39, 10, (38, 56, 70, 255))
        a, b = ((.12,.90,39),(.88,.90,39)) if along_x else ((.90,.12,39),(.90,.88,39))
        tile.line(a, b, 2.5, (255, 225, 166, 255))
    elif kind == "debris":
        for x, y, width, depth, rise, color in (
            (.02, .04, .38, .33, 3, (125, 105, 90, 255)),
            (.52, .15, .36, .38, 5.5, (147, 122, 101, 255)),
            (.25, .28, .42, .32, 8, (162, 137, 113, 255)),
            (.62, .59, .32, .33, 3.2, (128, 109, 97, 255)),
            (.03, .65, .39, .28, 4.5, (111, 102, 95, 255)),
        ):
            tile.box(x, y, width, depth, 0, rise, color)
        tile.line((.38, .58, 6), (.64, .73, 1.7), 1.3, (174, 114, 91, 255))
    elif kind.startswith(("wall_", "cut_", "edge_", "sconce_", "window_")):
        horizontal = kind.endswith("_x")
        x, y, w, d = (0, .23, 1, .54) if horizontal else (.23, 0, .54, 1)
        if kind == "wall_pier":
            tile.box(0, .23, 1, .54, 0, WALL_HEIGHT, (181, 194, 201, 255))
        height = SPRITES[kind]
        tile.box(x, y, w, d, 0, height, (191, 200, 201, 255))
        tile.box(x, y, w, d, 0, min(4, height), (111, 130, 139, 255))
        tile.box(x, y, w, d, height-2, 2, (218, 222, 217, 255))
        if not kind.startswith(("sconce_", "window_")):
            return
        if kind.startswith("sconce"):
            p = (.53, .79, 44) if horizontal else (.79, .53, 44)
            x, y = tile.point(*p)
            rl.DrawCircleGradient((x, y), 10, (255, 187, 105, 210), (255, 185, 105, 0))
            a,b = ((.31,.80,44),(.74,.80,44)) if horizontal else ((.80,.31,44),(.80,.74,44))
            tile.line(a, b, 3.0, (255, 222, 164, 255))
            tile.line(a, b, 1.2, (255, 245, 212, 255))
            return
        x, y, w, d = (.10, .77, .80, .045) if horizontal else (.77, .10, .045, .80)
        tile.box(x, y, w, d, 20, 29, (102, 126, 140, 255))
        for u in (.15, .52):
            x, y, w, d = (u, .816, .32, .023) if horizontal else (.816, u, .023, .32)
            tile.box(x, y, w, d, 23, 23, (71, 115, 139, 255))
            a, b = ((u+.02,.85,39),(u+.29,.85,39)) if horizontal else ((.85,u+.02,39),(.85,u+.29,39))
            tile.line(a, b, 1.1, (164, 197, 207, 255))
