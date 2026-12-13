"""Minimal standard-library line plot writer (grayscale PNG).

Used by run_demo.py only when matplotlib is not installed, so the demo can
always produce results/figure.png. Text uses a built-in 5x7 bitmap font
(uppercase letters, digits and a few symbols).
"""

import math
import struct
import zlib

GLYPH_W, GLYPH_H = 5, 7
SCALE = 2
GRID = 225

_FONT_SRC = {
    " ": "..... ..... ..... ..... ..... ..... .....",
    "A": ".###. #...# #...# ##### #...# #...# #...#",
    "B": "####. #...# #...# ####. #...# #...# ####.",
    "C": ".###. #...# #.... #.... #.... #...# .###.",
    "D": "####. #...# #...# #...# #...# #...# ####.",
    "E": "##### #.... #.... ####. #.... #.... #####",
    "F": "##### #.... #.... ####. #.... #.... #....",
    "G": ".###. #...# #.... #.### #...# #...# .####",
    "H": "#...# #...# #...# ##### #...# #...# #...#",
    "I": ".###. ..#.. ..#.. ..#.. ..#.. ..#.. .###.",
    "J": "..### ...#. ...#. ...#. ...#. #..#. .##..",
    "K": "#...# #..#. #.#.. ##... #.#.. #..#. #...#",
    "L": "#.... #.... #.... #.... #.... #.... #####",
    "M": "#...# ##.## #.#.# #.#.# #...# #...# #...#",
    "N": "#...# #...# ##..# #.#.# #..## #...# #...#",
    "O": ".###. #...# #...# #...# #...# #...# .###.",
    "P": "####. #...# #...# ####. #.... #.... #....",
    "Q": ".###. #...# #...# #...# #.#.# #..#. .##.#",
    "R": "####. #...# #...# ####. #.#.. #..#. #...#",
    "S": ".#### #.... #.... .###. ....# ....# ####.",
    "T": "##### ..#.. ..#.. ..#.. ..#.. ..#.. ..#..",
    "U": "#...# #...# #...# #...# #...# #...# .###.",
    "V": "#...# #...# #...# #...# #...# .#.#. ..#..",
    "W": "#...# #...# #...# #.#.# #.#.# #.#.# .#.#.",
    "X": "#...# #...# .#.#. ..#.. .#.#. #...# #...#",
    "Y": "#...# #...# .#.#. ..#.. ..#.. ..#.. ..#..",
    "Z": "##### ....# ...#. ..#.. .#... #.... #####",
    "0": ".###. #...# #..## #.#.# ##..# #...# .###.",
    "1": "..#.. .##.. ..#.. ..#.. ..#.. ..#.. .###.",
    "2": ".###. #...# ....# ...#. ..#.. .#... #####",
    "3": "##### ...#. ..#.. ...#. ....# #...# .###.",
    "4": "...#. ..##. .#.#. #..#. ##### ...#. ...#.",
    "5": "##### #.... ####. ....# ....# #...# .###.",
    "6": "..##. .#... #.... ####. #...# #...# .###.",
    "7": "##### ....# ...#. ..#.. .#... .#... .#...",
    "8": ".###. #...# #...# .###. #...# #...# .###.",
    "9": ".###. #...# #...# .#### ....# ...#. .##..",
    ".": "..... ..... ..... ..... ..... .##.. .##..",
    "-": "..... ..... ..... .###. ..... ..... .....",
    "(": "...#. ..#.. .#... .#... .#... ..#.. ...#.",
    ")": ".#... ..#.. ...#. ...#. ...#. ..#.. .#...",
}
_FONT = {k: v.split() for k, v in _FONT_SRC.items()}


def text_width(s, scale=SCALE):
    return max(0, len(s) * (GLYPH_W + 1) * scale - scale)


class Canvas:
    """Grayscale pixel buffer, 0 = black, 255 = white."""

    def __init__(self, width, height):
        self.w, self.h = width, height
        self.pix = bytearray([255]) * (width * height)

    def put(self, x, y, v):
        if 0 <= x < self.w and 0 <= y < self.h:
            self.pix[y * self.w + x] = v

    def fill_rect(self, x0, y0, x1, y1, v):
        """Fill [x0, x1) x [y0, y1)."""
        x0, y0 = max(0, int(x0)), max(0, int(y0))
        x1, y1 = min(self.w, int(x1)), min(self.h, int(y1))
        for y in range(y0, y1):
            row = y * self.w
            for x in range(x0, x1):
                self.pix[row + x] = v

    def stroke(self, points, v=0, pattern=None, width=2):
        """Polyline. pattern is None (solid) or (on, off) lengths in pixels."""
        travelled = 0.0
        period = float(sum(pattern)) if pattern else 0.0
        half = width // 2
        for (xa, ya), (xb, yb) in zip(points, points[1:]):
            seg = math.hypot(xb - xa, yb - ya)
            steps = max(1, int(seg * 2))
            for i in range(steps + 1):
                t = i / steps
                if pattern and (travelled + t * seg) % period >= pattern[0]:
                    continue
                x = int(round(xa + t * (xb - xa))) - half
                y = int(round(ya + t * (yb - ya))) - half
                self.fill_rect(x, y, x + width, y + width, v)
            travelled += seg

    def marker(self, x, y, kind, r=4, v=0):
        """Filled marker: 'o' circle, 's' square, '^' triangle."""
        x, y = int(round(x)), int(round(y))
        for dy in range(-r, r + 1):
            for dx in range(-r, r + 1):
                if kind == "o":
                    inside = dx * dx + dy * dy <= r * r
                elif kind == "s":
                    inside = abs(dx) < r and abs(dy) < r
                else:
                    inside = abs(dx) <= (dy + r) / 2.0
                if inside:
                    self.put(x + dx, y + dy, v)

    def text(self, x, y, s, scale=SCALE, v=0):
        for n, ch in enumerate(s.upper()):
            rows = _FONT.get(ch, _FONT[" "])
            gx = x + n * (GLYPH_W + 1) * scale
            for r, row in enumerate(rows):
                for c, bit in enumerate(row):
                    if bit == "#":
                        px, py = gx + c * scale, y + r * scale
                        self.fill_rect(px, py, px + scale, py + scale, v)

    def save_png(self, path):
        raw = bytearray()
        for y in range(self.h):
            raw.append(0)
            raw.extend(self.pix[y * self.w:(y + 1) * self.w])

        def chunk(tag, data):
            return (struct.pack(">I", len(data)) + tag + data
                    + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF))

        header = struct.pack(">IIBBBBB", self.w, self.h, 8, 0, 0, 0, 0)
        png = (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header)
               + chunk(b"IDAT", zlib.compress(bytes(raw), 9))
               + chunk(b"IEND", b""))
        with open(path, "wb") as f:
            f.write(png)


def _nice_ticks(lo, hi, target=5):
    raw = (hi - lo) / target
    mag = 10 ** math.floor(math.log10(raw))
    step = 10 * mag
    for m in (1, 2, 2.5, 5, 10):
        if m * mag >= raw:
            step = m * mag
            break
    ticks = []
    k = math.ceil(lo / step - 1e-9)
    while k * step <= hi + 1e-9:
        ticks.append(k * step)
        k += 1
    dec = 0
    while dec < 4 and abs(round(step, dec) - step) > 1e-9 * max(1.0, step):
        dec += 1
    return ticks, dec


def _panel(c, box, xs, series, styles, title, xlabel, hline=None):
    x0, y0, x1, y1 = box
    vals = [v for s in series for v in s]
    if hline is not None:
        vals.append(hline)
    lo, hi = min(vals), max(vals)
    pad = 0.06 * (hi - lo) if hi > lo else 0.5
    lo, hi = lo - pad, hi + pad
    lx = [math.log2(x) for x in xs]
    xpad = 0.04 * (lx[-1] - lx[0]) if lx[-1] > lx[0] else 0.5
    xa, xb = lx[0] - xpad, lx[-1] + xpad

    def fx(x):
        return x0 + (math.log2(x) - xa) / (xb - xa) * (x1 - x0)

    def fy(y):
        return y1 - (y - lo) / (hi - lo) * (y1 - y0)

    ticks, dec = _nice_ticks(lo, hi)
    for t in ticks:
        yy = int(round(fy(t)))
        c.fill_rect(x0, yy, x1, yy + 1, GRID)
        lab = "%.*f" % (dec, t)
        c.text(x0 - 6 - text_width(lab), yy - GLYPH_H * SCALE // 2, lab)
    for x in xs:
        xx = int(round(fx(x)))
        c.fill_rect(xx, y0, xx + 1, y1, GRID)
        lab = str(x)
        c.text(xx - text_width(lab) // 2, y1 + 8, lab)
    if hline is not None:
        yy = int(round(fy(hline)))
        c.fill_rect(x0, yy, x1, yy + 1, 140)
    for s, (marker, pattern) in zip(series, styles):
        pts = [(fx(x), fy(y)) for x, y in zip(xs, s)]
        c.stroke(pts, pattern=pattern)
        for px, py in pts:
            c.marker(px, py, marker)
    c.fill_rect(x0, y0, x1 + 1, y0 + 1, 0)
    c.fill_rect(x0, y1, x1 + 1, y1 + 1, 0)
    c.fill_rect(x0, y0, x0 + 1, y1 + 1, 0)
    c.fill_rect(x1, y0, x1 + 1, y1 + 1, 0)
    mid = (x0 + x1) // 2
    c.text(mid - text_width(title) // 2, y0 - 28, title)
    c.text(mid - text_width(xlabel) // 2, y1 + 32, xlabel)


def save_two_panel_png(path, xs, left, right, styles, labels, suptitle,
                       left_title, right_title, xlabel, right_hline=None):
    """Two side-by-side panels sharing x values (log2 x axis) and a legend."""
    width, height = 1000, 510
    c = Canvas(width, height)
    c.text((width - text_width(suptitle)) // 2, 12, suptitle)

    sample, gap, spacing = 44, 8, 36
    entry_w = [sample + gap + text_width(lab) for lab in labels]
    lx = (width - (sum(entry_w) + spacing * (len(labels) - 1))) // 2
    ly = 42
    for (marker, pattern), lab, w in zip(styles, labels, entry_w):
        mid_y = ly + GLYPH_H * SCALE // 2
        c.stroke([(lx, mid_y), (lx + sample, mid_y)], pattern=pattern)
        c.marker(lx + sample // 2, mid_y, marker)
        c.text(lx + sample + gap, ly, lab)
        lx += w + spacing

    _panel(c, (75, 100, 475, 450), xs, left, styles, left_title, xlabel)
    _panel(c, (575, 100, 975, 450), xs, right, styles, right_title, xlabel,
           hline=right_hline)
    c.save_png(path)
