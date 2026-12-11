"""Original AEGIS vector mark and application icon drawn with Raylib."""
import raylib as rl


CYAN = (62, 211, 190, 255)
GOLD = (246, 187, 83, 255)
INK = (8, 14, 24, 255)


def draw_logo(x, y, size=42):
    """Draw a shield-and-compass AEGIS mark using native line geometry."""
    pts = [(x+size*.5, y), (x+size*.91, y+size*.15),
           (x+size*.85, y+size*.61), (x+size*.5, y+size),
           (x+size*.15, y+size*.61), (x+size*.09, y+size*.15)]
    for a, b in zip(pts, pts[1:]+pts[:1]):
        rl.DrawLineEx(a, b, max(2, size*.055), CYAN)
    apex = (x+size*.5, y+size*.22)
    left = (x+size*.27, y+size*.72)
    right = (x+size*.73, y+size*.72)
    rl.DrawLineEx(left, apex, max(2, size*.075), GOLD)
    rl.DrawLineEx(apex, right, max(2, size*.075), GOLD)
    rl.DrawLineEx((x+size*.37, y+size*.53), (x+size*.63, y+size*.53), max(2, size*.065), GOLD)
    rl.DrawCircleV(apex, max(2, size*.06), CYAN)


def install_window_icon():
    """Create a compact matching native window icon without external assets."""
    image = rl.GenImageColor(64, 64, INK)
    image_ptr = rl.ffi.addressof(image)
    points = [(32, 5), (54, 13), (51, 39), (32, 59), (13, 39), (10, 13)]
    for a, b in zip(points, points[1:]+points[:1]):
        rl.ImageDrawLine(image_ptr, a[0], a[1], b[0], b[1], CYAN)
    rl.ImageDrawLine(image_ptr, 21, 43, 32, 19, GOLD)
    rl.ImageDrawLine(image_ptr, 32, 19, 43, 43, GOLD)
    rl.ImageDrawLine(image_ptr, 26, 34, 38, 34, GOLD)
    rl.SetWindowIcon(image)
    rl.UnloadImage(image)
