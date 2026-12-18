# Author: Jaidev B - https://github.com/jaidevxb - https://linkedin.com/in/jaidevb
#
# lily_bouquet.py - a slowly turning bouquet of pink, freckled (Stargazer-style) lilies, pink and
# cream roses and leaves in a pleated paper wrap with a ribbon bow, circled by a blue morpho
# butterfly. Everything is drawn as coloured "code text": every screen cell holds one monospace
# character (taken from tokens such as "lily()" or "rose()") tinted with the shaded colour of the
# surface behind it.
#
# Pipeline
#   1. Scene construction (Scene.__init__, once per output size): every object is sampled as a
#      cloud of 3D points, each with a normal, a base colour and a material id. Static parts
#      (paper, ribbon, leaves, roses) are baked into chunks that can be culled as a whole; the
#      lilies keep their petal parameters so they can be re-bent every frame as they bloom; the
#      butterfly is re-posed every frame.
#   2. Per frame (Scene.render): work out the camera yaw/tilt, close-up zoom and bloom amount,
#      pick the visible chunks, rotate/animate their points, project them with a pinhole camera
#      onto the character grid, keep only the front-most points of each cell (a z-buffer), light
#      them (key + rim light, specular, dew glints) and average them into one colour and one
#      material per cell.
#   3. Drawing (Painter.draw): each cell's material and brightness choose a character; glyph
#      bitmaps from a pre-rendered atlas are multiplied by the cell colours, then the intro
#      particles and the HUD caption are drawn on top.
#   4. Export (Exporter, optional): frames are rendered on a fixed 30 fps clock and piped to
#      ffmpeg through imageio, producing one intro + one full loop as an MP4 in video/.
#
# Timeline: a 4 s intro in which the butterfly sheds glowing dots that fly into place and build
# the bouquet from the bottom up (the lilies open near its end), then an endlessly repeating 11 s
# turntable loop with a slow zoom onto one lily in the middle.
#
# Run from the repo root (needs numpy and pygame-ce; export also needs imageio[ffmpeg]):
#   py python/lily_bouquet.py                    live preview window
#   py python/lily_bouquet.py --export social    render video/lily_bouquet.mp4 and exit
#   py python/lily_bouquet.py --export lossless  render video/lily_bouquet_lossless.mp4 and exit
#   py python/lily_bouquet.py --scale 2          canvas = 2 x 1080x1920 (4K); default 4/3
# Preview keys: Space pause, R restart, S lossless / Shift+S social export, Esc cancel export/quit.

from __future__ import annotations

import argparse
import math
import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pygame


# Canvas, timing and output. WIDTH x HEIGHT is the reference portrait canvas; the real canvas is
# scaled by --scale (default VIDEO_SCALE). Pixel sizes below are given at the reference width.
WIDTH, HEIGHT = 1080, 1920
VIDEO_SCALE = 4 / 3
FPS = 30
VIDEO_FOLDER = "video"  # exports go to <repo>/video/
LOOP_SECONDS = 11.0  # one full turn of the bouquet
START_ANGLE = 30.0  # yaw (degrees) at the start of the loop
BACKGROUND = (5, 5, 5)
SEED = 4  # seed for the flower arrangement

# Assembly intro. INTRO_FLIGHT, BLOOM_START and BLOOM_END are fractions of INTRO_SECONDS: each
# dot flies for INTRO_FLIGHT of the intro, and the lilies open between BLOOM_START and BLOOM_END.
INTRO_SECONDS = 4.0
INTRO_FLIGHT = 0.22
INTRO_DOTS = 40000  # max flying particles (fewer in small windows)
INTRO_DOT_SIZE = 2.6  # particle size in px
INTRO_TURNS = 1.3  # extra orbits the butterfly makes while it swoops in
INTRO_GLOW = 0.14  # seconds for the white flash of a newly arrived point to fade
BLOOM_START, BLOOM_END = 0.52, 1.0

# Bouquet layout and flower shapes (world units; the flowers sit on a dome of radius ~1.8).
LILY_RINGS = ((3, 27.0, 30.0), (6, 70.0, 0.0))  # (count, tilt from vertical deg, azimuth offset deg)
LILY_LENGTH = 1.22
PETAL_WIDTH = 0.33  # half-widths of the 3 wide petals and the 3 narrow sepals (they alternate)
SEPAL_WIDTH = 0.22
DEW_PER_PETAL = 4
ROSE_SIZE = 0.43
ROSE_CREAM_RATIO = 0.40  # share of cream (vs pink) roses
LEAF_COUNT = 26  # leaves tried around the rim (those under a lily are skipped)
BREATH = 0.05  # how far the open lilies gently close and reopen ("breathe") during the loop

# Blue morpho butterfly: on/off, wingspan, wing beats per loop (an integer keeps the loop seamless).
BUTTERFLY = True
BUTTERFLY_SPAN = 1.35
BUTTERFLY_FLAPS = 30

# Mid-loop close-up on lily number CLOSEUP_LILY. CLOSEUP_TIMES = (start zooming in, fully in,
# start zooming out, fully out) as fractions of the loop; CLOSEUP_SLOWDOWN slows the turn there.
CLOSEUP_LILY = 1
CLOSEUP_ZOOM = 2.3
CLOSEUP_TIMES = (0.16, 0.42, 0.62, 0.88)
CLOSEUP_SLOWDOWN = 0.62

# Camera: downward tilt (degrees), distance from the bouquet centre, world width visible across
# the screen at that distance, and framing (world height -CENTER_HEIGHT sits at screen centre).
CAMERA_TILT = 30.0
CAMERA_DISTANCE = 17.0
VIEW_WIDTH = 6.7
CENTER_HEIGHT = 1.05

# Character-grid look: font size (px), row height relative to the font size, how bright a cell's
# background is behind its glyph (CELL_FILL), overall gain, darkness of the outlines at depth
# edges, and the lowest point budget the live preview may drop to when it runs slow.
CHAR_SIZE = 10
LINE_HEIGHT = 0.95
BOLD = True
CELL_FILL = 0.56
BRIGHTNESS = 1.22
OUTLINE = 0.55
PREVIEW_DETAIL = 0.45

# Colour palette (RGB).
LILY_WHITE, LILY_PINK, LILY_DEEP = (255, 242, 248), (250, 98, 168), (214, 14, 100)
LILY_SPOT, LILY_THROAT = (122, 0, 44), (190, 216, 84)
PETAL_SHADOW = (236, 128, 184)
FILAMENT_COLOR, ANTHER_COLOR, STIGMA_COLOR = (224, 226, 172), (164, 60, 16), (150, 70, 110)
ROSE_PINK, ROSE_PINK_DARK = (244, 150, 150), (128, 34, 52)
ROSE_CREAM, ROSE_CREAM_DARK = (250, 230, 188), (146, 98, 56)
LEAF_LIGHT, LEAF_DARK = (104, 158, 74), (16, 46, 26)
PAPER_LIGHT, PAPER_DARK = (246, 164, 184), (150, 62, 92)
RIBBON_LIGHT, RIBBON_DARK = (255, 236, 226), (176, 120, 124)
MORPHO_LIGHT, MORPHO_BLUE, MORPHO_EDGE = (120, 222, 255), (26, 120, 246), (22, 34, 84)
DUST_COLOR = (150, 226, 255)

# Bottom-left caption: text, size and margin (px), colours, and monospace font preferences
# (the first installed one wins).
USERNAME = "Jaidev B"
HUD_SIZE = 25
HUD_MARGIN = 56
HUD_COLOR = (190, 190, 190)
HUD_DIM = (130, 130, 130)
FONT_NAMES = "consolas,jetbrainsmono,couriernew,dejavusansmono,menlo,monospace"


# Material ids. Each material has three tokens (for dark, mid and bright cells); a cell shows one
# character of its token, picked by the cell's position, so surfaces read like repeating code.
EMPTY_M, LILY_M, STAMEN_M, ROSE_M, LEAF_M, PAPER_M, RIBBON_M, WING_M, DEW_M = range(9)
TOKENS = (
    (" ", " ", " "),
    ("~;", "lily()", "bloom{}lily()"),
    ("i;", "ij", "01"),
    ("(;)", "rose()", "rose(){}"),
    (";,", "leaf;", "leaf()"),
    (":;", "wrap=", "paper[]="),
    ("=-", "bow()", "ribbon[]"),
    ("\\/", "fly()", "morpho{}"),
    ("o", "o", "@"),
)

# Internals: worker threads and the minimum points per thread, extra coarseness of the paper
# sampling, the golden angle (for spiral/phyllotaxis layouts), the centre of the flower dome, and
# unit light directions in camera space (lights stay put while the bouquet turns underneath:
# key light from the upper left towards the viewer, rim light from the right).
TAU = math.tau
WORKERS = min(5, os.cpu_count() or 1)
POINTS_PER_WORKER = 30000
PAPER_GRAIN = 1.5
GOLDEN = math.pi * (3.0 - math.sqrt(5.0))
DOME_CENTER = np.array([0.0, -0.45, 0.0])
KEY_LIGHT = np.array([-0.50, 0.68, 0.54]) / np.linalg.norm([-0.50, 0.68, 0.54])
RIM_LIGHT = np.array([0.80, 0.35, 0.10]) / np.linalg.norm([0.80, 0.35, 0.10])


# Small vector / colour helpers.
def rgb(color) -> np.ndarray:
    return np.array(color, dtype=np.float32)


def normalize(v: np.ndarray) -> np.ndarray:
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-9)


# Hermite 0 -> 1 ramp between lo and hi; with lo > hi it ramps 1 -> 0 (used for fade-outs).
def smoothstep(lo, hi, x):
    x = np.clip((x - lo) / (hi - lo), 0.0, 1.0)
    return x * x * (3.0 - 2.0 * x)


# Linear blend; t gets a trailing axis so it can blend arrays of colours/vectors per point.
def mix(a, b, t):
    return a + (b - a) * np.asarray(t)[..., None]


# Unit vector from a polar angle measured from +Y (up) and an azimuth around Y (0 = towards +Z).
def direction(polar: float, azimuth: float) -> np.ndarray:
    return np.array([math.sin(polar) * math.sin(azimuth), math.cos(polar), math.sin(polar) * math.cos(azimuth)])


# Orthonormal frame with rows (side, axis, other): `local @ frame` maps local coordinates whose y
# runs along `axis` into world space. `spin` rolls the frame around the axis.
def flower_frame(axis: np.ndarray, spin: float) -> np.ndarray:
    # pick a helper vector that is not (nearly) parallel to the axis
    ref = np.array([0.0, 0.0, 1.0]) if abs(axis[1]) > 0.9 else np.array([0.0, 1.0, 0.0])
    side = normalize(np.cross(ref, axis))
    other = np.cross(side, axis)
    c, s = math.cos(spin), math.sin(spin)
    return np.stack([c * side + s * other, axis, c * other - s * side])


# Cubic Bezier curve through 4 control points, sampled at n points.
def bezier(points, n: int) -> np.ndarray:
    p = np.asarray(points, float)
    t = np.linspace(0, 1, n)[:, None]
    return ((1 - t) ** 3 * p[0] + 3 * t * (1 - t) ** 2 * p[1]
            + 3 * t ** 2 * (1 - t) * p[2] + t ** 3 * p[3])


# Resample a polyline to n points (evenly by index, not by arc length).
def resample(path: np.ndarray, n: int) -> np.ndarray:
    old = np.linspace(0, 1, len(path))
    return np.stack([np.interp(np.linspace(0, 1, n), old, path[:, k]) for k in range(3)], axis=1)


def path_length(path: np.ndarray) -> float:
    return float(np.linalg.norm(np.diff(path, axis=0), axis=1).sum())


# Normals of a (rows, cols, 3) surface grid: cross product of its two finite-difference tangents.
def sheet_normals(grid: np.ndarray) -> np.ndarray:
    return normalize(np.cross(np.gradient(grid, axis=0), np.gradient(grid, axis=1)))


# Low-discrepancy value in [0, 1) per grid cell (R2 sequence, plastic-number constants). Sorting
# points by it makes every prefix an evenly spread subset. This is the level-of-detail trick: to
# draw fewer points, draw only the first N% of a chunk.
def spread_order(rows: int, cols: int) -> np.ndarray:
    return (np.arange(rows)[:, None] * 0.7548776662 + np.arange(cols)[None] * 0.5698402910) % 1.0


# Collects the static point clouds. close() turns everything added since the previous close() into
# one "chunk": its points sorted by spread order, plus a bounding sphere and a facing axis with a
# threshold (`hidden`) so Scene._select can skip whole chunks that are off-screen or face away.
# axis=(0, 0, 0) with hidden=-1 means the chunk is never culled for facing.
class Points:
    def __init__(self):
        self.parts: list[tuple[np.ndarray, ...]] = []
        self.done: list[tuple[np.ndarray, ...]] = []
        self.chunks: list[tuple] = []
        self.raw: list[np.ndarray] = []
        self.total = 0

    def add(self, pos, nrm, color, material, order=None):
        pos = np.asarray(pos, np.float32)
        if order is None:
            # default draw order: R2 for (rows, cols) grids, golden-ratio sequence for flat lists
            order = spread_order(*pos.shape[:2]) if pos.ndim == 3 else np.arange(len(pos)) * 0.6180339887 % 1.0
        pos = pos.reshape(-1, 3)
        nrm = np.asarray(nrm, np.float32).reshape(-1, 3)
        color = np.broadcast_to(np.asarray(color, np.float32).reshape(-1, 3), pos.shape)
        self.parts.append((pos, nrm, color, np.full(len(pos), material, np.int8), order.ravel()))

    def close(self, axis=(0.0, 0.0, 0.0), hidden: float = -1.0) -> None:
        self.raw = [part[0] for part in self.parts]  # unsorted positions per part (see rose_visibility)
        pos, nrm, color, material, order = (np.concatenate(c) for c in zip(*self.parts))
        self.parts = []
        rank = np.argsort(order, kind="stable")
        center = 0.5 * (pos.min(axis=0) + pos.max(axis=0))
        radius = float(np.linalg.norm(pos - center, axis=1).max())
        self.done.append((pos[rank], nrm[rank], color[rank], material[rank]))
        self.chunks.append((self.total, len(pos), center, radius, axis, hidden))
        self.total += len(pos)

    # Flatten all chunks into (pos, nrm, color, material, chunk list).
    def build(self):
        return (*(np.concatenate(c) for c in zip(*self.done)), self.chunks)


# Tube around `path` (radius may be a profile along it); returns an (n, m, 3) point grid and normals.
def tube(path: np.ndarray, radius, spacing: float):
    n = max(3, int(path_length(path) / spacing))
    center = resample(path, n)
    profile = np.atleast_1d(radius)
    r = np.interp(np.linspace(0, 1, n), np.linspace(0, 1, len(profile)), profile)
    m = max(6, int(TAU * r.max() / spacing))
    tangent = normalize(np.gradient(center, axis=0))
    side = normalize(np.cross(tangent, [0.31, 0.22, 0.92]))  # any fixed vector unlikely to be parallel
    up = np.cross(side, tangent)
    a = np.linspace(0, TAU, m, endpoint=False)[None, :, None]
    nrm = side[:, None] * np.cos(a) + up[:, None] * np.sin(a)
    return center[:, None] + nrm * r[:, None, None], nrm


# Directions (from the dome centre) of every flower: lilies in jittered rings, then roses greedily
# packed into the free space: random candidates down to just below the equator, at least 0.30 rad
# from any lily and 0.42 rad from each other (a simple Poisson-disc fill).
def arrange() -> tuple[list[np.ndarray], list[np.ndarray]]:
    rng = np.random.default_rng(SEED)
    lilies = []
    for count, polar, turn in LILY_RINGS:
        for k in range(count):
            lilies.append(direction(math.radians(polar + rng.uniform(-3, 3)),
                                    TAU * k / count + math.radians(turn + rng.uniform(-4, 4))))
    spots = normalize(rng.normal(0, 1, (9000, 3)))
    spots = spots[spots[:, 1] > math.cos(math.radians(93.0))]
    clear = (spots @ np.array(lilies).T).max(axis=1) < math.cos(0.30)
    roses: list[np.ndarray] = []
    for spot in spots[clear]:
        if all(spot @ other < math.cos(0.42) for other in roses):
            roses.append(spot)
    return lilies, roses


# Rough visibility test: "render" the points from 31 directions (top + 3 rings of 10) into a coarse
# depth grid of cell size `size` and mark every point that is front-most (within 0.04) in at least
# one view. Used to throw away rose petal points that are always hidden inside the flower.
def visible_from_outside(pos: np.ndarray, size: float) -> np.ndarray:
    seen = np.zeros(len(pos), bool)
    views = [(0.0, 0.0)] + [(polar, TAU * k / 10) for polar in (0.45, 0.90, 1.35) for k in range(10)]
    for polar, azimuth in views:
        axis = direction(polar, azimuth)
        frame = flower_frame(axis, 0.0)
        x, depth, y = (pos @ frame.T).T  # depth = distance along the view axis (bigger = nearer)
        col = np.floor((x - x.min()) / size).astype(np.int64)
        row = np.floor((y - y.min()) / size).astype(np.int64)
        cell = row * (col.max() + 1) + col
        top = np.full(cell.max() + 1, -np.inf)
        np.maximum.at(top, cell, depth)  # per-cell z-buffer (unbuffered max over repeated indices)
        seen |= depth >= top[cell] - 0.04
    return seen


# One rose: 17 petals placed along a golden-angle spiral. Inner petals (q ~ 0) stand upright and
# tight, outer ones (q ~ 1) lean out by up to ~65 degrees and curl back at the tips. Each petal is a
# grid over s (base -> tip) and u (across, -1..1) mapped to cylindrical coordinates in the rose's
# frame. `kept` holds per-petal masks from rose_visibility (empty = keep everything).
def build_rose(points: Points, axis, light, dark, spin, spacing, lily_dirs, kept: list[np.ndarray]) -> None:
    frame = flower_frame(axis, spin)
    origin = DOME_CENTER + axis * 1.60
    petals = 17
    for k in range(petals):
        q = k / (petals - 1)
        reach = ROSE_SIZE * (0.95 + 0.22 * q)
        span = 1.35 - 0.50 * q
        ns = max(6, int(0.75 * reach / spacing))
        nu = max(6, int(2 * span * ROSE_SIZE * (0.25 + 0.75 * q) / spacing))
        s = np.linspace(0.25, 1.0, ns)[:, None]
        u = np.linspace(-1, 1, nu)[None]
        lean = math.radians(3 + 62 * q ** 1.15)
        curl = 0.55 * q * smoothstep(0.62, 1.0, s)
        edge = 1.0 - 0.20 * np.abs(u) ** 2.6
        radius = 0.035 + 0.11 * q + reach * s * edge * math.sin(lean) * 0.80 + 0.11 * curl
        radius = radius + 0.03 * u * (1 - 0.4 * q)
        height = reach * s * edge * math.cos(lean) * (1.0 - 0.12 * q) - 0.09 * curl + 0.06 * (1 - q)
        angle = GOLDEN * k + u * span
        local = np.stack([radius * np.cos(angle), height, radius * np.sin(angle)], axis=-1)
        pos = origin + local @ frame
        tone = smoothstep(0.62, 1.0, s) * (0.85 + 0.15 * q) + 0.08 * math.sin(k * 2.1)
        color = mix(rgb(dark), rgb(light), np.clip(tone, 0, 1))
        # darken parts tucked under a lily, and the outer reach of the big petals (fake occlusion)
        cover = (normalize(pos - DOME_CENTER) @ lily_dirs.T).max(axis=-1)
        color = color * (1.0 - 0.28 * smoothstep(math.cos(0.50), math.cos(0.18), cover))[..., None]
        color = color * (1.0 - 0.45 * smoothstep(0.70, 1.22, radius / ROSE_SIZE))[..., None]
        keep = kept[k].reshape(pos.shape[:2]) if kept else np.ones(pos.shape[:2], bool)
        points.add(pos[keep], sheet_normals(pos)[keep], color[keep], ROSE_M, spread_order(*pos.shape[:2])[keep])
    points.close(axis, -0.60)  # one chunk per rose, skipped when it faces well away from the camera


# Build one template rose pointing straight up and work out, per petal, which points can ever be
# seen. Every rose has the same petal grids (only rotated/recoloured), so the masks are shared.
def rose_visibility(spacing: float) -> list[np.ndarray]:
    sample = Points()
    up = np.array([0.0, 1.0, 0.0])
    build_rose(sample, up, ROSE_PINK, ROSE_PINK_DARK, 0.0, spacing, up[None], [])
    seen = visible_from_outside(np.concatenate(sample.raw), spacing * 2.0)
    return np.split(seen, np.cumsum([len(part) for part in sample.raw])[:-1])


# Greenery. (1) A mottled leafy dome under the flowers, sampled as a Fibonacci sphere and split
# into one culling chunk per rose (each point goes to its nearest rose). (2) Up to LEAF_COUNT
# separate leaves sticking out around the rim of the bouquet.
def build_leaves(points: Points, rng, spacing: float, rose_dirs: np.ndarray, lily_dirs: np.ndarray) -> None:
    count = int(TAU * 2 * 1.56 ** 2 / (1.3 * spacing) ** 2)  # sphere area / area per point
    index = np.arange(count)
    # Fibonacci sphere: evenly stepped heights with golden-angle turns
    height = 1.0 - 2.0 * (index + 0.5) / count
    turn, ring = GOLDEN * index, np.sqrt(1.0 - height ** 2)
    d = np.stack([ring * np.sin(turn), height, ring * np.cos(turn)], axis=1)
    d, turn = d[height > -0.37], np.arctan2(d[:, 0], d[:, 2])[height > -0.37]
    polar = np.arccos(d[:, 1])
    # interfering waves give the dome a mottled, leafy texture
    tone = 0.28 + 0.22 * np.sin(9 * turn + 14 * polar) * np.sin(17 * polar - 4 * turn)
    color = mix(rgb(LEAF_DARK), rgb(LEAF_LIGHT), tone) * 0.6
    nearest = (d @ rose_dirs.T).argmax(axis=1)
    for k, axis in enumerate(rose_dirs):
        mine = (nearest == k) & (d @ axis < math.cos(0.20))  # minus the patch hidden under the rose
        points.add(DOME_CENTER + d[mine] * 1.56, d[mine], color[mine], LEAF_M)
        points.close(axis, -0.45)
    for k in range(LEAF_COUNT):
        azimuth = TAU * (k + rng.uniform(-0.3, 0.3)) / LEAF_COUNT
        axis = direction(math.radians(rng.uniform(58, 86)), azimuth)
        if (lily_dirs @ axis).max() > math.cos(0.36):
            continue
        side = normalize(np.cross(axis, [0.0, 1.0, 0.0]))
        side = normalize(side + rng.uniform(-0.5, 0.5) * np.cross(axis, side))  # random roll
        back = np.cross(side, axis)
        length, width = rng.uniform(0.95, 1.25), rng.uniform(0.13, 0.19)
        s = np.linspace(0, 1, max(8, int(length / spacing)))[:, None]
        v = np.linspace(-1, 1, max(5, int(2 * width / spacing)))[None]
        w = width * np.sin(math.pi * s ** 0.8) ** 0.8
        # blade: out along the axis, width profile w, drooping (s^2) and folded along the midrib (|v|)
        grid = (DOME_CENTER + axis * (1.45 + length * s)[..., None] + side * (w * v)[..., None]
                + back * (0.22 * s ** 2 + 0.05 * np.abs(v))[..., None])
        tone = np.clip(0.35 + 0.45 * s - 0.35 * np.exp(-(v / 0.22) ** 2) + rng.uniform(-0.1, 0.1), 0, 1)
        points.add(grid, sheet_normals(grid), mix(rgb(LEAF_DARK), rgb(LEAF_LIGHT), tone), LEAF_M)
        points.close()


# Paper cone wrapping, in two layers (5 and 6 corners). The profile (stops -> radii, heights) goes
# from the flared bottom through the narrow waist where the ribbon is tied up to the wide open top;
# q is the position along that profile and a the angle around the cone.
def build_paper(points: Points, spacing: float) -> None:
    stops = (0.0, 0.10, 0.16, 0.50, 0.78, 1.0, 1.2)
    radii = (0.95, 0.42, 0.36, 1.34, 2.16, 2.76, 3.18)
    heights = (-5.15, -4.42, -4.10, -2.10, -0.80, 0.02, 0.52)
    for layer, (corners, turn, gap) in enumerate(((5, 0.2, 0.0), (6, 0.75, 0.09))):
        a = np.linspace(0, TAU, int(TAU * 2.5 / spacing), endpoint=False)[None]
        s = np.linspace(0, 1, int(6.4 / spacing))[:, None]
        # triangle wave around the cone: the paper reaches higher at its `corners` points
        wedge = np.abs(((a / TAU * corners + turn) % 1.0) * 2 - 1)
        q = s * (0.84 + (0.25 - 0.05 * layer) * wedge ** 1.2)
        fold = np.sin(a * corners * 3 + 1.4 * layer) + 0.5 * np.sin(a * corners * 5 + 2.0)  # pleats
        r = np.interp(q, stops, radii) + gap * smoothstep(0.2, 0.8, q)
        # pleats bulge the cone above the waist; a stronger crinkle below it
        r = r * (1 + 0.040 * fold * smoothstep(0.02, 0.35, q) * (1 - 0.45 * q) + 0.05 * fold * smoothstep(0.12, 0.0, q))
        y = np.interp(q, stops, heights) - 0.10 * layer * smoothstep(0.3, 0.9, q)
        grid = np.stack([r * np.sin(a), y, r * np.cos(a)], axis=-1)
        # pleat shading, lighter towards the top, dark band at the waist, pale highlight on the cut edge
        tone = 0.62 + 0.10 * fold + 0.22 * smoothstep(0.35, 1.0, s) - 0.45 * np.exp(-((q - 0.14) / 0.06) ** 2)
        color = mix(rgb(PAPER_DARK), rgb(PAPER_LIGHT), np.clip(tone, 0, 1))
        color = mix(color, rgb((255, 226, 232)), 0.75 * smoothstep(0.975, 0.99, s))
        nrm = sheet_normals(grid)
        order = spread_order(*grid.shape[:2])
        # every ring has the same number of points, so thin them out where the radius is small
        keep = (order * 7.0) % 1.0 < 1.15 * r / 2.9
        # 14 x 24 tiles = chunks. Lower tiles get an outward facing axis so the far side of the cone
        # is culled; tiles near the open top are always drawn since their inside shows.
        for rows in np.array_split(np.arange(grid.shape[0]), 14):
            for cols in np.array_split(np.arange(grid.shape[1]), 24):
                part = np.ix_(rows, cols)
                mask = keep[part]
                points.add(grid[part][mask], nrm[part][mask], color[part][mask], PAPER_M, order[part][mask])
                middle = a[0, cols].mean()
                inner = q[part].mean() < 0.70
                points.close((math.sin(middle), 0.0, math.cos(middle)) if inner else (0.0, 0.0, 0.0), -0.15)


# Ribbon: a band around the paper's waist plus a bow on the front (two loops, two tails and a knot),
# each strip swept along a Bezier centre line.
def build_ribbon(points: Points, spacing: float) -> None:
    a = np.linspace(0, TAU, int(TAU * 0.5 / spacing), endpoint=False)[None]
    h = np.linspace(-1, 1, max(6, int(0.34 / spacing)))[:, None]
    r = 0.44 + 0.03 * np.cos(h * 2.5)
    band = np.stack([r * np.sin(a), -4.22 + 0.17 * h * np.ones_like(a), r * np.cos(a)], axis=-1)
    tone = 0.80 + 0.2 * np.sin(h * 9) * np.ones_like(a)
    points.add(band, sheet_normals(band), mix(rgb(RIBBON_DARK), rgb(RIBBON_LIGHT), tone), RIBBON_M)

    front = np.array([0.0, -4.20, 0.52])
    for sign in (-1, 1):
        loop = bezier([(0, 0, 0), (sign * 0.85, 0.80, 0.16), (sign * 1.45, -0.25, 0.20), (0, 0, 0.10)], 60)
        tail = bezier([(0, 0, 0.05), (sign * 0.20, -0.35, 0.22), (sign * 0.28, -0.75, 0.20),
                       (sign * 0.62, -1.22, 0.30)], 40)
        for path, width, is_loop in ((loop, 0.17, True), (tail, 0.13, False)):
            n = int(path_length(path) / spacing)
            t = np.linspace(0, 1, n)
            center = resample(path, n)
            flat = normalize(np.cross(np.gradient(center, axis=0), [0.0, 0.0, 1.0]))
            across = normalize(0.75 * flat + [0.0, 0.0, 0.66])  # strip width direction, tilted to the viewer
            v = np.linspace(-1, 1, max(6, int(2 * width / spacing)))
            pinch = smoothstep(1.0, 0.7, t) if is_loop else 1.0  # loops narrow back into the knot
            w = width * (0.35 + 0.65 * smoothstep(0, 0.3, t) * pinch)
            grid = front + center[:, None] + across[:, None] * (w[:, None] * v[None])[..., None]
            tone = np.clip(0.55 + 0.45 * np.abs(v)[None] + 0.2 * np.sin(5 * t)[:, None], 0, 1)
            points.add(grid, sheet_normals(grid), mix(rgb(RIBBON_DARK), rgb(RIBBON_LIGHT), tone), RIBBON_M)
    ball = normalize(np.random.default_rng(1).normal(0, 1, (900, 3)))  # the knot: a small squashed sphere
    points.add(front + (0, 0, 0.08) + ball * (0.13, 0.15, 0.11), ball, rgb(RIBBON_LIGHT), RIBBON_M)
    points.close()


# The animated lilies. Instead of fixed 3D points, every tepal point is stored in "petal space":
# which lily, which bend profile (row), how far along the tepal (step), its angle around the lily
# (phi), sideways offset (across), offset off the centre line (lift), normal tilts and colour.
# Every frame curves() bends the centre lines for the current bloom and the points are rebuilt from
# them, then placed in the world with each lily's frame. All lilies share one stamen template.
class Lilies:
    STEPS = 320  # samples along each tepal's centre line

    def __init__(self, axes: list[np.ndarray], spacing: float):
        rng = np.random.default_rng(SEED + 2)
        self.count = len(axes)
        self.frames = np.stack([flower_frame(a, rng.uniform(0, TAU)) for a in axes]).astype(np.float32)
        self.origins = np.stack([DOME_CENTER + a * 1.80 for a in axes]).astype(np.float32)  # on the dome
        self.size = rng.uniform(0.95, 1.06, self.count).astype(np.float32)
        self.offset = rng.uniform(0, TAU, self.count)  # per-lily "breathing" phase
        fields, self.chunks = [], []
        start = 0
        for lily, axis in enumerate(axes):
            parts = []
            for k in range(6):
                petal = self._petal(lily, k, rng, spacing)
                parts += [petal, self._dew(lily, k, rng, spacing)]
            joined = [np.concatenate(f) for f in zip(*parts)]
            # sort by the spread order (last field) for level of detail, then drop it
            rank = np.argsort(joined[-1], kind="stable")
            fields.append([f[rank] for f in joined[:-1]])
            self.chunks.append((start, len(rank), self.origins[lily] + axis * 0.45, 1.30, axis, -0.75))
            start += len(rank)
        (self.lily, self.row, self.step, phi, self.across, self.lift,
         self.tilt_v, self.tilt_s, color, material) = (np.concatenate(f) for f in zip(*fields))
        self.petals = start
        self.cos_phi, self.sin_phi = np.cos(phi), np.sin(phi)

        # one stamen template in lily-local space, referenced by a chunk per lily
        stamen_pos, stamen_nrm, stamen_color, stamen_material, _ = self._stamens(spacing * 1.35)
        self.stamen_pos, self.stamen_nrm = stamen_pos, stamen_nrm
        for lily, axis in enumerate(axes):
            self.chunks.append((start, len(stamen_pos), self.origins[lily] + axis * 0.45, 0.70, axis, -0.75))
            start += len(stamen_pos)
        self.color = np.concatenate([color, np.tile(stamen_color, (self.count, 1))]).astype(np.float32)
        self.material = np.concatenate([material, np.tile(stamen_material, self.count)])
        # owner = lily index of every lily point (tepals first, then each lily's stamens)
        self.owner = np.concatenate([self.lily, np.repeat(np.arange(self.count), len(stamen_pos))])

    # Tepal cross-section at s (base -> tip, 0..1) and v (across, -1..1): the width profile `shape`,
    # `lift` off the centre line (cupped sides, grooved midrib, ruffled edges) and the normal tilts
    # that make those shapes catch the light.
    def _surface(self, s, v, width, wave_phase):
        shape = np.maximum(np.sin(math.pi * (0.07 + 0.93 * s) ** 0.95), 0.0) ** 0.80  # narrow base, pointed tip
        wave = 17 * s + wave_phase + 1.2 * np.sign(v)
        lift = (0.17 * v ** 2 - 0.055 * np.exp(-(v / 0.16) ** 2)) * shape * width / 0.29  # cup + midrib groove
        lift = lift + 0.050 * np.sin(wave) * np.abs(v) ** 2.5 * shape  # ruffled edges
        # normal tilt across: slope of the cup, ridges beside the midrib, fine parallel veins
        tilt_v = -(0.80 * v + 0.55 * np.sign(v) * np.exp(-((np.abs(v) - 0.12) / 0.14) ** 2)
                   + 0.10 * np.sin(v * 30.0) * (1 - v ** 2))
        tilt_s = -0.48 * np.cos(wave) * np.abs(v) ** 2.5
        return shape, lift, tilt_v, tilt_s

    # Lily colouring: white margins, a pink blush inside a wavy border, a deep magenta centre stripe
    # and veins, a paler midrib, and a white then green-yellow throat (nectar guide) at the base.
    def _petal_color(self, s, v):
        edge = 0.80 + 0.06 * np.sin(23 * s + 2.0 * np.sign(v)) - 0.22 * smoothstep(0.55, 1.0, s)
        blush = smoothstep(edge + 0.14, edge - 0.40, np.abs(v)) * (0.25 + 0.75 * smoothstep(1.04, 0.62, s))
        color = mix(rgb(LILY_WHITE), rgb(LILY_PINK), blush)
        heart = np.exp(-(v / (0.46 - 0.22 * s)) ** 2) * smoothstep(1.02, 0.50, s)
        color = mix(color, rgb(LILY_DEEP), 0.80 * heart)
        vein = 0.5 + 0.5 * np.cos(v * 30.0 * (1.0 - 0.15 * s))
        color = mix(color, rgb(LILY_DEEP), 0.20 * vein ** 3 * blush)
        rib = np.exp(-(v / 0.055) ** 2) * smoothstep(0.95, 0.60, s)
        color = mix(color, rgb(LILY_WHITE), 0.28 * rib)
        nectar = smoothstep(0.30, 0.12, s) * np.exp(-(v / 0.30) ** 2)
        color = mix(color, rgb(LILY_WHITE), 0.55 * smoothstep(0.26, 0.10, s))
        color = mix(color, rgb(LILY_THROAT), nectar)
        return color * (0.60 + 0.40 * smoothstep(0.0, 0.20, s))[..., None]

    # One tepal (even k = wide petal, odd k = narrow sepal) sampled on an (s, v) grid, plus dark
    # raised freckles: each point takes its strongest nearby spot as a bump that lifts it, tilts its
    # normal and darkens it.
    def _petal(self, lily: int, k: int, rng, spacing: float):
        kind = k % 2
        width = SEPAL_WIDTH if kind else PETAL_WIDTH
        self.wave_phase = rng.uniform(0, TAU)  # reused by the _dew call for the same tepal
        ns, nv = int(LILY_LENGTH / spacing), max(7, int(2 * width / spacing))
        grids = np.meshgrid(np.linspace(0, 1, ns), np.linspace(-1, 1, nv), indexing="ij")
        order = spread_order(ns, nv).ravel()
        s, v = (g.ravel() for g in grids)
        shape, lift, tilt_v, tilt_s = self._surface(s, v, width, self.wave_phase)
        color = self._petal_color(s, v)
        freckles = 30 if kind else 46
        fs = 0.16 + 0.48 * rng.random(freckles) ** 0.9
        fv = rng.uniform(-0.70, 0.70, freckles)
        size = rng.uniform(0.010, 0.018, freckles)
        ds = (s[:, None] - fs) * LILY_LENGTH / 1.5
        dv = (v[:, None] - fv) * width
        bump = np.exp(-(ds ** 2 + dv ** 2) / size ** 2)  # (points x freckles) Gaussian bumps
        strongest = bump.argmax(axis=1)
        rows = np.arange(len(s))
        peak = bump[rows, strongest]
        lift = lift + 0.014 * peak
        tilt_v = tilt_v + 0.9 * peak * dv[rows, strongest] / size[strongest]
        tilt_s = tilt_s + 0.9 * peak * ds[rows, strongest] / size[strongest]
        color = mix(color, rgb(LILY_SPOT), 0.92 * np.minimum(1.25 * peak, 1.0))
        return self._fields(lily, k, s, v * shape * width, lift, tilt_v, tilt_s, color, LILY_M, order)

    # Dew drops: small discs of points resting on the tepal, lifted into a dome with sphere-like
    # normals and lighter on one side. As DEW_M they also get specular glints in Scene._shade.
    def _dew(self, lily: int, k: int, rng, spacing: float):
        width = SEPAL_WIDTH if k % 2 else PETAL_WIDTH
        at_s, at_v = rng.uniform(0.34, 0.90, DEW_PER_PETAL), rng.uniform(-0.75, 0.75, DEW_PER_PETAL)
        radius = rng.uniform(0.016, 0.034, DEW_PER_PETAL)
        n = max(5, int(2 * 0.034 / (spacing * 0.8)))
        a, b = (g.ravel() for g in np.meshgrid(np.linspace(-1, 1, n), np.linspace(-1, 1, n), indexing="ij"))
        inside = np.hypot(a, b) <= 1.0
        a, b = a[inside], b[inside]
        drop = np.repeat(np.arange(DEW_PER_PETAL), len(a))
        a, b = np.tile(a, DEW_PER_PETAL), np.tile(b, DEW_PER_PETAL)
        s = np.clip(at_s[drop] + a * radius[drop] / LILY_LENGTH, 0, 1)
        shape, lift, _, _ = self._surface(at_s[drop], at_v[drop], width, self.wave_phase)
        dome = np.sqrt(np.maximum(1.0 - a ** 2 - b ** 2, 0.0))
        across = at_v[drop] * shape * width + b * radius[drop]
        color = mix(self._petal_color(at_s[drop], at_v[drop]), rgb((255, 250, 255)), 0.12 + 0.50 * smoothstep(0.2, 1.0, -a))
        color = color * (0.74 + 0.26 * dome)[:, None]
        order = np.linspace(0, 1, len(s), endpoint=False)
        return self._fields(lily, k, s, across, lift + 0.008 + 0.75 * radius[drop] * dome,
                            1.1 * b, 1.1 * a, color, DEW_M, order)

    # Pack the per-point fields: phi = TAU * k / 6 is the tepal's angle around the lily, row =
    # lily * 2 + kind picks its bend profile, step rounds s to one of the centre-line samples.
    def _fields(self, lily, k, s, across, lift, tilt_v, tilt_s, color, material, order):
        n = len(s)
        small = [f.astype(np.float32) for f in (np.full(n, TAU * k / 6), across, lift, tilt_v, tilt_s, color)]
        return (np.full(n, lily), np.full(n, lily * 2 + k % 2), np.rint(s * self.STEPS).astype(np.int64),
                *small, np.full(n, material, np.int8), order)

    # Stamen template in lily-local space (y = lily axis): 6 stamens set between the tepals, each a
    # curved filament with a crosswise anther bar, plus a central pistil with a 3-lobed stigma.
    def _stamens(self, spacing: float):
        points = Points()
        up = np.array([0.0, 1.0, 0.0])
        for k in range(7):
            angle = TAU * (k + 0.5) / 6
            is_pistil = k == 6
            out = np.array([math.cos(angle), 0, math.sin(angle)])
            reach = 0.90 if is_pistil else 0.72
            spread = 0.14 if is_pistil else 0.46
            path = bezier([up * 0.05, up * reach * 0.4 + out * 0.17 * spread,
                           up * reach * 0.8 + out * 0.38 * spread, up * reach + out * spread], 24)
            radius = (0.022, 0.018, 0.020) if is_pistil else (0.018, 0.013, 0.009)
            points.add(*tube(path, radius, spacing * 0.8), rgb(FILAMENT_COLOR), STAMEN_M)
            if is_pistil:
                ball = normalize(np.random.default_rng(2).normal(0, 1, (900, 3)))
                lobes = 1.0 + 0.22 * np.cos(3 * np.arctan2(ball[:, 2], ball[:, 0]))
                points.add(path[-1] + ball * (0.058, 0.035, 0.058) * lobes[:, None], ball, rgb(STIGMA_COLOR), STAMEN_M)
            else:
                along = np.linspace(-1, 1, 14)[:, None]
                tangent = np.cross(up, out)
                bar = path[-1] + 0.100 * along * tangent - 0.030 * along ** 2 * up  # ends sag slightly
                points.add(*tube(bar, (0.016, 0.036, 0.040, 0.036, 0.016), spacing * 0.7), rgb(ANTHER_COLOR), STAMEN_M)
        points.close()
        return points.build()

    # Tepal centre lines for the current bloom, one per (lily, petal/sepal) row. theta(s) is the
    # angle between the tepal and the lily axis along its length (degrees at the knots): in the bud
    # the tips curve inwards, fully open they recurve far backwards. Integrating the unit tangent
    # (sin theta, cos theta) over the length gives radial distance r and height h of the centre line.
    def curves(self, bloom: np.ndarray):
        s = np.linspace(0, 1, self.STEPS + 1)
        knots = np.array((0, 0.2, 0.4, 0.6, 0.8, 1.0))
        closed = np.interp(s, knots, (24, 14, 4, -4, -10, -15))
        opened = np.stack([np.interp(s, knots, (22, 38, 56, 76, 108, 158)),
                           np.interp(s, knots, (26, 43, 64, 88, 124, 176))])
        # blend bud -> open by each lily's bloom: (lilies, 2, samples) -> (lilies * 2, samples)
        theta = np.radians(closed + (opened[None] - closed) * bloom[:, None, None]).reshape(-1, self.STEPS + 1)
        step = LILY_LENGTH / self.STEPS
        r = np.maximum(0.05 + np.cumsum(np.sin(theta), axis=1) * step, 0.01)
        h = np.cumsum(np.cos(theta), axis=1) * step
        return tuple(a.astype(np.float32) for a in (np.sin(theta), np.cos(theta), r, h, bloom))

    # Rebuild tepal points: look up each point's centre-line sample, push it by `lift` along the
    # curve's normal (-cos, sin), add its sideways offset (narrower in the bud), rotate it to the
    # tepal's angle phi around the lily axis, then scale and place the lily.
    def petal_positions(self, ids: np.ndarray, curves, turn: np.ndarray) -> np.ndarray:
        sin, cos, r, h, bloom = curves
        lily, key = self.lily[ids], self.row[ids] * (self.STEPS + 1) + self.step[ids]  # flat index into curves
        lift = self.lift[ids]
        radial = r.ravel()[key] - lift * cos.ravel()[key]
        height = h.ravel()[key] + lift * sin.ravel()[key]
        across = self.across[ids] * (0.55 + 0.45 * bloom)[lily]
        c, s = self.cos_phi[ids], self.sin_phi[ids]
        local = np.stack([radial * c - across * s, height, radial * s + across * c], axis=1)
        return self._place(local * self.size[lily][:, None], lily, turn, True)

    # Matching normals: the centre line's normal (-cos, sin), tilted along the tepal by tilt_s (via the
    # tangent (sin, cos)) and across it by tilt_v, then rotated like the positions.
    def petal_normals(self, ids: np.ndarray, curves, turn: np.ndarray) -> np.ndarray:
        sin, cos, _, _, _ = curves
        key = self.row[ids] * (self.STEPS + 1) + self.step[ids]
        sn, cs, along, side = sin.ravel()[key], cos.ravel()[key], self.tilt_s[ids], self.tilt_v[ids]
        radial, height = along * sn - cs, sn + along * cs
        c, s = self.cos_phi[ids], self.sin_phi[ids]
        local = np.stack([radial * c - side * s, height, radial * s + side * c], axis=1)
        return normalize(self._place(local, self.lily[ids], turn, False))

    # Stamen ids count from the first stamen point: id // template size = lily, id % size = point.
    # Stamens get longer (y) and spread wider (x, z) as their lily opens.
    def stamen_positions(self, ids: np.ndarray, curves, turn: np.ndarray) -> np.ndarray:
        lily, point = np.divmod(ids, len(self.stamen_pos))
        grow = (0.35 + 0.65 * curves[4])[lily]
        local = self.stamen_pos[point] * np.stack([grow ** 2, grow, grow ** 2], axis=1)
        return self._place(local * self.size[lily][:, None], lily, turn, True)

    def stamen_normals(self, ids: np.ndarray, curves, turn: np.ndarray) -> np.ndarray:
        lily, point = np.divmod(ids, len(self.stamen_pos))
        return self._place(self.stamen_nrm[point], lily, turn, False)

    # Lily-local -> camera space with each point's own (lily frame @ camera turn) matrix; positions
    # (moved=True) also get the lily's origin, normals don't.
    def _place(self, local: np.ndarray, lily: np.ndarray, turn: np.ndarray, moved: bool) -> np.ndarray:
        world = np.einsum("ij,ijk->ik", local, (self.frames @ turn)[lily])
        return world + (self.origins @ turn)[lily] if moved else world


# Blue morpho butterfly. The right half-wing is sampled inside a polar outline (fore- and hind-wing
# radius per angle), coloured pale cyan at the body through morpho blue to a dark border with white
# marginal spots; the body is a tube with two antennae. pose() flaps, orients and moves it.
class Butterfly:
    def __init__(self, spacing: float):
        half = BUTTERFLY_SPAN / 2
        g = np.arange(-1.1, 1.1, spacing * 0.75 / half)
        x, z = (a.ravel() for a in np.meshgrid(g[g > 0], g))  # x > 0 only: the left wing is mirrored
        r, a = np.hypot(x, z), np.degrees(np.arctan2(z, x))
        # outline radius per angle (degrees, +z = towards the head) for the fore and hind wing
        fore = np.interp(a, (-12, 2, 22, 42, 58, 72), (0.40, 0.74, 0.96, 1.08, 0.80, 0.0))
        hind = np.interp(a, (-84, -70, -48, -28, -8, 6), (0.0, 0.55, 0.80, 0.80, 0.66, 0.0))
        limit = np.maximum(fore, hind)
        ok = r < limit
        x, z, a, q = x[ok], z[ok], a[ok], r[ok] / limit[ok]  # q: 0 at the body, 1 at the wing edge
        color = mix(rgb(MORPHO_LIGHT), rgb(MORPHO_BLUE), smoothstep(0.10, 0.62, q))
        color = mix(color, rgb(MORPHO_EDGE), smoothstep(0.80, 0.88, q))
        color = mix(color, rgb((230, 240, 255)), smoothstep(0.90, 0.93, q) * (np.sin(a * 0.42) > 0.75))
        self.wing = np.stack([x, z], axis=1) * half
        # body along z (abdomen at -z, head at +z) with a thicker thorax, plus two curved antennae
        parts = [tube(np.array([(0, 0, -0.52), (0, 0.02, 0), (0, 0.02, 0.46)]) * half,
                      np.array([0.02, 0.06, 0.07, 0.10, 0.07, 0.05]) * half, spacing * 0.6)]
        for sign in (-1, 1):
            parts.append(tube(np.array([(0, 0.03, 0.42), (sign * 0.12, 0.12, 0.62), (sign * 0.24, 0.16, 0.80)]) * half,
                              0.012, spacing * 0.6))
        self.body, self.body_n = (np.concatenate([p[i].reshape(-1, 3) for p in parts]) for i in (0, 1))
        body_color = np.tile(rgb((92, 70, 62)), (len(self.body), 1))
        self.color = np.concatenate([color, color, body_color]).astype(np.float32)  # right wing, left wing, body
        self.material = np.full(len(self.color), WING_M, np.int8)

    # Flight path at time `seconds` (< 0 during the intro): a loop-periodic orbit with a gentle bob.
    # It is relative to the camera, not the turning bouquet (render() applies only the tilt). In the
    # intro `early` runs 1 -> 0 and turns it into a swoop that starts far below and to the left,
    # spiralling in with INTRO_TURNS extra turns.
    @staticmethod
    def path(seconds: float) -> np.ndarray:
        phase = TAU * seconds / LOOP_SECONDS
        early = max(0.0, -seconds / INTRO_SECONDS) if INTRO_SECONDS > 0 else 0.0
        orbit = phase - TAU * INTRO_TURNS * early ** 1.6
        height = 2.15 + 0.28 * math.sin(2 * phase + 0.6) + 0.10 * math.sin(5 * phase)
        return np.array([2.30 * math.sin(orbit) - 5.0 * early ** 7, height - 6.6 * early ** 1.4,
                         (1.9 + 0.5 * early) * math.cos(orbit)])

    # Points and normals at time `seconds`: both wings rotate about the body axis with the beat, the
    # left one mirrored; then the body is aimed along the flight direction (from a finite difference
    # of the path, pitch damped, tilted up-vector for a slight bank) and bobs against the beat.
    def pose(self, seconds: float) -> tuple[np.ndarray, np.ndarray]:
        phase = TAU * seconds / LOOP_SECONDS
        beat = math.sin(BUTTERFLY_FLAPS * phase)
        flap = math.radians(24 + 40 * beat)  # wing angle swings between -16 and 64 degrees
        c, s = math.cos(flap), math.sin(flap)
        x, z = self.wing.T
        right = np.stack([x * c, x * s, z], axis=1)
        pos = np.concatenate([right, right * (-1, 1, 1), self.body])
        nrm = np.concatenate([np.tile([-s, c, 0.0], (len(x), 1)), np.tile([s, c, 0.0], (len(x), 1)), self.body_n])
        ahead = normalize((self.path(seconds + 0.04) - self.path(seconds - 0.04)) * (1.0, 0.6, 1.0))
        side = normalize(np.cross([-0.15, 1.0, 0.75], ahead))
        frame = np.stack([side, np.cross(ahead, side), ahead])  # local x, y, z -> side, up, ahead
        where = self.path(seconds) + (0, -0.05 * beat, 0)
        return pos @ frame + where, nrm @ frame


# The assembly intro (all times are intro fractions t in [0, 1]). Every scene point gets an arrival
# time; a weighted subset of points also gets a visible dot that leaves the butterfly's on-screen
# trail INTRO_FLIGHT earlier and flies, eased and along a sagging arc, from dust blue to the
# point's own colour, landing exactly where the point appears.
class Intro:
    def __init__(self, size: tuple[int, int], arrive: np.ndarray, weight: np.ndarray, trail: np.ndarray, dots: int):
        rng = np.random.default_rng(5)
        self.size = size
        jitter = rng.uniform(-0.03, 0.03, len(arrive))
        # squeeze into [INTRO_FLIGHT, 0.98] so even the first dots have a full flight from t = 0
        self.arrive = INTRO_FLIGHT + np.clip(arrive + jitter, 0.0, 1.0) * (0.98 - INTRO_FLIGHT)
        dots = int(dots * min(1.0, 1.2 * size[0] / WIDTH))  # fewer dots in small windows
        # weighted sampling without replacement: a higher weight gives a smaller key, picked sooner
        self.pick = np.argsort(rng.random(len(arrive)) / weight)[:dots]
        launch = self.arrive[self.pick] - INTRO_FLIGHT
        moments = np.linspace(0, 1, len(trail))
        # start where the butterfly was at launch time, scattered a little
        self.start = np.stack([np.interp(launch, moments, trail[:, k]) for k in (0, 1)], axis=1)
        self.start += rng.normal(0, 0.022 * size[0], self.start.shape)
        # per-dot mid-flight offset in px: random sideways wobble and a downward sag (+y is down)
        self.drift = np.stack([rng.normal(0, 0.10, len(self.pick)), rng.uniform(0.02, 0.16, len(self.pick))], axis=1)
        self.drift *= size[0]

    # Seconds since each point arrived (negative = not there yet).
    def age(self, t: float) -> np.ndarray:
        return (t - self.arrive) * INTRO_SECONDS

    # Indices (into pick) of the dots in flight right now, and their progress 0..1.
    def flying(self, t: float) -> tuple[np.ndarray, np.ndarray]:
        p = 1.0 + (t - self.arrive[self.pick]) / INTRO_FLIGHT
        fly = np.flatnonzero((p > 0) & (p < 1))
        return fly, p[fly]

    # Splat the flying dots as small squares straight into the canvas pixels.
    def draw(self, canvas: pygame.Surface, fly: np.ndarray, progress: np.ndarray,
             target: np.ndarray, color: np.ndarray) -> None:
        p = progress[:, None]
        ease = smoothstep(0.0, 1.0, p)
        xy = self.start[fly] * (1 - ease) + target * ease + self.drift[fly] * np.sin(math.pi * p)
        x, y = np.rint(xy).astype(np.int64).T
        shade = mix(color, rgb(DUST_COLOR), 0.85 * (1.0 - p[:, 0]) ** 1.5)
        shade = np.clip(shade, 0, 255).astype(np.uint32)
        packed = (shade[:, 0] << 16) | (shade[:, 1] << 8) | shade[:, 2]  # 0xRRGGBB for pixels2d
        dot = max(1, round(INTRO_DOT_SIZE * self.size[0] / WIDTH))
        ok = (x >= 0) & (y >= 0) & (x < self.size[0] - dot) & (y < self.size[1] - dot)
        x, y, packed = x[ok], y[ok], packed[ok]
        pixels = pygame.surfarray.pixels2d(canvas)
        for dx in range(dot):
            for dy in range(dot):
                pixels[x + dx, y + dy] = packed
        del pixels  # releases the surface lock


# Builds all geometry for one output size and renders frames into a grid of per-cell colours and
# materials (one cell = one character of the final image).
class Scene:
    def __init__(self, width: int, height: int, cell_w: int, cell_h: int):
        self.cell_w, self.cell_h = cell_w, cell_h
        self.cols, self.rows = math.ceil(width / cell_w), math.ceil(height / cell_h)
        self.cx, self.cy = width / 2, height / 2
        # pinhole focal length in px: VIEW_WIDTH world units span the screen at CAMERA_DISTANCE
        self.focal = width * CAMERA_DISTANCE / VIEW_WIDTH
        coarse = 0.80 * cell_w / self.focal * CAMERA_DISTANCE  # point spacing of ~1 per cell at zoom 1
        # sample CLOSEUP_ZOOM times finer so the close-up stays dense; _select thins it when zoomed out
        spacing = coarse / CLOSEUP_ZOOM

        lily_dirs, rose_dirs = arrange()
        rng = np.random.default_rng(SEED + 1)
        points = Points()
        build_paper(points, spacing * PAPER_GRAIN)
        build_ribbon(points, coarse / 1.5)
        build_leaves(points, rng, spacing, np.array(rose_dirs), np.array(lily_dirs))
        kept = rose_visibility(spacing * 1.1)  # hidden-point masks shared by all roses (same spacing!)
        for axis in rose_dirs:
            cream = rng.random() < ROSE_CREAM_RATIO
            light, dark = (ROSE_CREAM, ROSE_CREAM_DARK) if cream else (ROSE_PINK, ROSE_PINK_DARK)
            build_rose(points, axis, light, dark, rng.uniform(0, TAU), spacing * 1.1, np.array(lily_dirs), kept)
        self.pos, self.nrm, color, material, chunks = points.build()
        self.lilies = Lilies(lily_dirs, spacing)
        self.butterfly = Butterfly(coarse / 2.0) if BUTTERFLY else None
        moving = [self.lilies] + ([self.butterfly] if BUTTERFLY else [])
        self.color = np.concatenate([color] + [m.color for m in moving])
        self.material = np.concatenate([material] + [m.material for m in moving])
        # Global point ids: [0, fixed) static points | [fixed, petal_end) lily tepals and dew |
        # [petal_end, bouquet) stamens | [bouquet, end) butterfly. _gather relies on this order.
        self.fixed = len(self.pos)
        self.petal_end = self.fixed + self.lilies.petals
        self.bouquet = self.fixed + len(self.lilies.color)
        chunks = chunks + [(self.fixed + c[0], *c[1:]) for c in self.lilies.chunks]
        self.chunk_start, self.chunk_count, centers, radii, axes, hidden = zip(*chunks)
        self.chunk_center, self.chunk_axis = (np.array(a, np.float32) for a in (centers, axes))
        self.chunk_radius, self.chunk_hidden = np.array(radii), np.array(hidden)
        self.chunk_paper = self.material[np.array(self.chunk_start)] == PAPER_M
        self.pool = ThreadPoolExecutor(WORKERS)
        self.detail = 1.0  # live-preview level of detail, see adapt()
        # close-up target: a point on the axis of lily CLOSEUP_LILY (frames[i, 1] is its axis)
        self.hero = self.lilies.origins[CLOSEUP_LILY] + self.lilies.frames[CLOSEUP_LILY, 1] * 0.45
        self.intro = Intro((width, height), *self._intro_plan(), self._trail(), INTRO_DOTS)

    # The butterfly's screen positions over the intro (240 samples of t in [0, 1]), using the same
    # tilt-only projection that render() gives the butterfly, at zoom 1.
    def _trail(self) -> np.ndarray:
        tilt = math.radians(CAMERA_TILT)
        x, y, z = np.array([Butterfly.path((t - 1.0) * INTRO_SECONDS) for t in np.linspace(0, 1, 240)]).T
        zoom = self.focal / (CAMERA_DISTANCE - y * math.sin(tilt) - z * math.cos(tilt))
        lifted = y * math.cos(tilt) - z * math.sin(tilt) + CENTER_HEIGHT
        return np.stack([self.cx + zoom * x, self.cy - zoom * lifted], axis=1)

    # Arrival time (intro fraction) and dot weight per bouquet point. Arrival follows height, so the
    # bouquet builds bottom-up, with the wrap slightly ahead of the flowers. Lily points use their
    # lily's origin height so each lily lands as a whole; lilies get twice as many flying dots.
    def _intro_plan(self) -> tuple[np.ndarray, np.ndarray]:
        height = np.concatenate([self.pos[:, 1], self.lilies.origins[self.lilies.owner, 1]])
        climb = np.clip((height + 5.2) / 7.0, 0, 1)
        material = self.material[:self.bouquet]
        is_wrap = np.isin(material, (PAPER_M, RIBBON_M))
        is_lily = np.isin(material, (LILY_M, STAMEN_M, DEW_M))
        arrive = np.where(is_wrap, 0.70 * climb, np.where(is_lily, 0.02 + 0.80 * climb, 0.05 + 0.80 * climb))
        return arrive, np.where(is_lily, 2.0, 1.0)

    # Openness 0..1 per lily. Lilies open one after another between BLOOM_START and BLOOM_END of the
    # intro (outer ring first, top three last), then "breathe" a little, twice per loop.
    def bloom(self, phase: float, t: float) -> np.ndarray:
        order = np.linspace(0.30, 0, self.lilies.count)
        opened = smoothstep(0, 1, (t - BLOOM_START) / (BLOOM_END - BLOOM_START) * 1.30 - order)
        return opened * (1.0 - BREATH * (0.5 + 0.5 * np.sin(2 * phase + self.lilies.offset)))

    # Live-preview level of detail: drop the point budget 10% when a frame takes more than ~85% of
    # its time slot, otherwise recover 2%.
    def adapt(self, elapsed: float) -> None:
        change = 0.90 if elapsed > 0.85 / FPS else 1.02
        self.detail = min(1.0, max(PREVIEW_DETAIL, self.detail * change))

    # Close-up amount 0..1 at this point of the loop (never during the intro).
    def closeness(self, phase: float, t: float) -> float:
        if t < 1:
            return 0.0
        begin, full, leave, end = CLOSEUP_TIMES
        u = phase / TAU
        return float(smoothstep(begin, full, u) * smoothstep(end, leave, u))

    # Chunk culling + level of detail. A chunk is kept if its bounding sphere is on screen and its
    # facing axis isn't turned away (while the bouquet is forming, all paper is kept because the
    # front that normally hides the back isn't there yet). From each kept chunk only the first
    # `share` of its points is used, an even subset thanks to the spread ordering. Returns sorted ids.
    def _select(self, turn: np.ndarray, zoom: float, pan: np.ndarray, forming: bool) -> np.ndarray:
        center = self.chunk_center @ turn
        scale = self.focal * zoom / (CAMERA_DISTANCE - center[:, 2])
        reach = self.chunk_radius * scale * 1.15
        seen = np.abs(scale * (center[:, 0] - pan[0])) < self.cx + reach
        seen &= np.abs(scale * (center[:, 1] - pan[1])) < self.cy + reach
        seen &= ((self.chunk_axis @ turn)[:, 2] > self.chunk_hidden) | (forming & self.chunk_paper)
        # density was sampled for the full close-up and the share needed grows with zoom^2; paper was
        # sampled PAPER_GRAIN times coarser, so it needs a bigger share
        grain = np.where(self.chunk_paper, PAPER_GRAIN ** 2, 1.0)
        share = np.minimum(1.0, 0.85 * self.detail * grain * (zoom / CLOSEUP_ZOOM) ** 2)
        ranges = [np.arange(self.chunk_start[i], self.chunk_start[i] + math.ceil(self.chunk_count[i] * share[i]))
                  for i in np.flatnonzero(seen)]
        return np.concatenate(ranges)

    # Positions (or normals) for sorted ids across the id layout: static points are just rotated,
    # lily points are rebuilt from the bloom curves, butterfly points come from its current pose.
    def _gather(self, ids: np.ndarray, fixed: np.ndarray, petals, stamens, fly: np.ndarray | None,
                curves, turn: np.ndarray) -> np.ndarray:
        a, b, c = np.searchsorted(ids, (self.fixed, self.petal_end, self.bouquet))
        parts = [fixed[ids[:a]] @ turn, petals(ids[a:b] - self.fixed, curves, turn),
                 stamens(ids[b:c] - self.petal_end, curves, turn)]
        if fly is not None:
            parts.append(fly[ids[c:] - self.bouquet])
        return np.concatenate(parts).astype(np.float32)

    # Run work() on slices of the arrays in the thread pool (NumPy releases the GIL) when there are
    # enough points to make it worthwhile, then stitch the results back together.
    def _spread(self, work, *arrays: np.ndarray) -> tuple[np.ndarray, ...]:
        workers = min(WORKERS, len(arrays[0]) // POINTS_PER_WORKER)
        if workers < 2:
            return work(*arrays)
        parts = zip(*(np.array_split(a, workers) for a in arrays))
        return tuple(np.concatenate(c) for c in zip(*self.pool.map(lambda part: work(*part), parts)))

    # Pinhole projection of camera-space points: the camera sits at z = CAMERA_DISTANCE looking down
    # -z, and `pan` is the (x, y) shown at the screen centre. Screen y grows downwards, hence the minus.
    def _project(self, pos: np.ndarray, zoom: float, pan: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        depth = CAMERA_DISTANCE - pos[:, 2]
        scale = self.focal * zoom / depth
        return self.cx + scale * (pos[:, 0] - pan[0]), self.cy - scale * (pos[:, 1] - pan[1]), depth

    # One frame. `phase` is the loop angle 0..TAU and `t` the intro progress (t >= 1 once the intro
    # is over). Returns per-cell colours (rows x cols x 3), per-cell materials, yaw in degrees,
    # mean bloom and the intro's flying dots (or None).
    def render(self, phase: float, t: float):
        seconds = (t - 1.0) * INTRO_SECONDS if t < 1 else phase * LOOP_SECONDS / TAU  # < 0 during intro
        # sin term slows the turn around mid-loop (phase ~ pi), where the close-up happens
        yaw = phase + CLOSEUP_SLOWDOWN * math.sin(phase) + math.radians(START_ANGLE)
        tilt = math.radians(CAMERA_TILT)
        cy, sy, cx, sx = math.cos(yaw), math.sin(yaw), math.cos(tilt), math.sin(tilt)
        view = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]])
        # world -> camera for row vectors: pos @ turn == (view @ yaw_matrix @ pos.T).T
        turn = (view @ np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])).T.astype(np.float32)
        close = self.closeness(phase, t)
        zoom = CLOSEUP_ZOOM ** close  # exponential, so the zoom speed feels even
        # pan from the bouquet centre towards the hero lily so that the hero's screen offset shrinks
        # linearly with zoom and it sits exactly at the centre at full close-up
        shift = (1.0 - 1.0 / zoom) / (1.0 - 1.0 / CLOSEUP_ZOOM)
        hero = self.hero @ turn
        pan = np.array([0.0, -CENTER_HEIGHT]) * (1.0 - shift) + hero[:2] * shift
        bloom = self.bloom(phase, t)
        curves = self.lilies.curves(bloom)

        ids = self._select(turn, zoom, pan, t < 1)
        age = self.intro.age(t) if t < 1 else None
        if age is not None:
            ids = ids[age[ids] >= 0]  # during the intro only points that have already arrived
        fly_pos = fly_nrm = None
        if self.butterfly:
            # tilt only, no yaw: the butterfly circles the camera instead of turning with the bouquet
            fly_pos, fly_nrm = (a @ view.T for a in self.butterfly.pose(seconds))
            ids = np.concatenate([ids, np.arange(self.bouquet, len(self.color))])
        lilies = self.lilies

        # positions -> screen cells, dropping points that land off screen
        def place(part: np.ndarray):
            pos = self._gather(part, self.pos, lilies.petal_positions, lilies.stamen_positions, fly_pos, curves, turn)
            screen_x, screen_y, depth = self._project(pos, zoom, pan)
            col = np.floor(screen_x / self.cell_w).astype(np.int64)
            row = np.floor(screen_y / self.cell_h).astype(np.int64)
            shown = np.flatnonzero((col >= 0) & (col < self.cols) & (row >= 0) & (row < self.rows))
            return part[shown], pos[shown], row[shown] * self.cols + col[shown], depth[shown]

        def light(part: np.ndarray, pos: np.ndarray):
            nrm = self._gather(part, self.nrm, lilies.petal_normals, lilies.stamen_normals, fly_nrm, curves, turn)
            return self._shade(part, pos, nrm)

        ids, pos, cell, d = self._spread(place, ids)
        total = self.rows * self.cols
        # per-cell z-buffer: keep only points close to the nearest depth in their cell, so hidden
        # points are never shaded (the tolerance shrinks as the close-up zooms in)
        near = np.full(total, np.inf, np.float32)
        np.minimum.at(near, cell, d)
        front = d <= near[cell] + 0.040 / math.sqrt(zoom)
        ids, pos, cell, d = ids[front], pos[front], cell[front], d[front]
        shade, glint = self._spread(light, ids, pos)
        if age is not None:
            # freshly arrived intro points glow white and cool down over INTRO_GLOW
            fresh = np.zeros(len(ids))
            part = ids < self.bouquet
            fresh[part] = np.exp(-age[ids[part]] / INTRO_GLOW)
            shade = mix(shade, rgb((255, 244, 248)), 0.7 * fresh)
        # cell colour = mean of its surviving points (cheap anti-aliasing); sparkle = brightest dew glint
        count = np.maximum(np.bincount(cell, minlength=total), 1)
        color = np.stack([np.bincount(cell, shade[:, k], minlength=total) / count for k in range(3)], axis=1)
        sparkle = np.zeros(total)
        np.maximum.at(sparkle, cell[glint > 0.2], glint[glint > 0.2])
        # the cell's material (which picks its glyph set) comes from its nearest point
        material = np.zeros(total, np.int64)
        first = d == near[cell]
        material[cell[first]] = self.material[ids[first]]
        material[sparkle > 0.45] = DEW_M
        shape = (self.rows, self.cols)
        color = color.reshape(*shape, 3) * self._contact(near.reshape(shape))[..., None] * BRIGHTNESS
        color = mix(color, rgb((255, 255, 255)), np.minimum(sparkle, 1.0).reshape(shape))
        material = material.reshape(shape)
        self._close_gaps(near.reshape(shape), color, material)
        # during the close-up, darken the bottom quarter of the frame down to 8% brightness
        height = (np.arange(self.rows) + 0.5) / self.rows
        color *= (1.0 - 0.92 * close * smoothstep(0.76, 0.93, height))[:, None, None]

        # Intro dots in flight: each heads for the current screen position of the point it becomes
        # (sorted by that point's id, as _gather requires), in its colour brightened to a peak >= 185.
        dots = None
        if age is not None:
            fly, progress = self.intro.flying(t)
            order = np.argsort(self.intro.pick[fly])
            fly, progress = fly[order], progress[order]
            pick = self.intro.pick[fly]
            target = self._gather(pick, self.pos, lilies.petal_positions, lilies.stamen_positions, None, curves, turn)
            tint = self.color[pick]
            peak = np.maximum(tint.max(axis=1, keepdims=True), 1.0)
            target = np.stack(self._project(target, zoom, pan)[:2], axis=1)
            dots = fly, progress, target, tint * np.maximum(1.0, 185.0 / peak)
        return np.clip(color, 0, 255), material, math.degrees(yaw), float(bloom.mean()), dots

    # Lighting in camera space. Sheets are two-sided: normals are flipped to face the camera. Light is
    # ambient + wrapped Lambert diffuse from KEY_LIGHT + a rim light on grazing edges + a Blinn-Phong
    # highlight. Returns colours and a dew "glint" strength (0 for non-dew points).
    def _shade(self, ids: np.ndarray, pos: np.ndarray, nrm: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        view = normalize(np.array([0.0, 0.0, CAMERA_DISTANCE], np.float32) - pos)
        facing = np.einsum("ij,ij->i", nrm, view)  # row-wise dot product N.V
        nrm = nrm * np.where(facing < 0, -1.0, 1.0)[:, None]
        key = nrm @ KEY_LIGHT
        diffuse = np.maximum((key + 0.35) / 1.35, 0.0)  # "wrap" lighting: light reaches a bit past 90 deg
        rim = np.maximum(nrm @ RIM_LIGHT, 0.0) * (1.0 - np.abs(facing)) ** 2
        mirror = np.maximum(np.einsum("ij,ij->i", nrm, normalize(KEY_LIGHT + view)), 0.0)  # N.H, half vector
        material = self.material[ids]
        # per-material tables, indexed by material id:
        #                  EMPTY  LILY STAMEN ROSE  LEAF PAPER RIBBON WING  DEW
        shine = np.array([0, 0.13, 0.25, 0.04, 0.12, 0.10, 0.38, 0.30, 0.20])[material]
        ambient = np.array([0, 0.50, 0.54, 0.46, 0.38, 0.60, 0.58, 0.66, 0.62])[material]
        light = ambient + (1.10 - ambient) * diffuse + 0.30 * rim
        color = self.color[ids] * light[:, None]
        # tint the shaded parts of white lily petals pink instead of just darkening them to grey
        petal = (material == LILY_M) | (material == DEW_M)
        shadow = np.clip(1.05 - light[petal], 0.0, 0.5) * 2.0
        color[petal] *= 1.0 + shadow[:, None] * (rgb(PETAL_SHADOW) / 255.0 - 1.0)
        color += (255.0 * shine * mirror ** 24)[:, None]
        glint = np.where(material == DEW_M, smoothstep(0.90, 0.985, mirror), 0.0)
        return color, glint

    # Fill one-cell holes (a cell that sees through to something much farther away than both of its
    # row or column neighbours, which agree with each other) with the neighbours' average colour,
    # material and depth. Two passes over rows and columns; empty cells count as depth 99.
    def _close_gaps(self, near: np.ndarray, color: np.ndarray, material: np.ndarray) -> None:
        near = np.where(np.isfinite(near), near, 99.0)
        for _ in range(2):
            for axis in (1, 0):
                before, after = np.roll(near, 1, axis), np.roll(near, -1, axis)
                gap = (near > np.maximum(before, after) + 0.09) & (np.abs(before - after) < 0.16)
                gap &= np.maximum(before, after) < 99.0
                rows, cols = np.nonzero(gap)
                dr, dc = (0, 1) if axis else (1, 0)
                after_row, after_col = (rows + dr) % self.rows, (cols + dc) % self.cols
                color[rows, cols] = 0.5 * (color[rows - dr, cols - dc] + color[after_row, after_col])
                material[rows, cols] = material[rows - dr, cols - dc]
                near[rows, cols] = np.maximum(before, after)[rows, cols]

    # Contact shading: darken cells with a 4-neighbour clearly in front of them, which draws soft dark
    # outlines where one surface passes in front of another. Returns a 0..1 brightness factor.
    def _contact(self, near: np.ndarray) -> np.ndarray:
        filled = np.where(np.isfinite(near), near, 99.0)
        padded = np.pad(filled, 1, constant_values=99.0)
        closest = np.minimum.reduce([padded[:-2, 1:-1], padded[2:, 1:-1], padded[1:-1, :-2], padded[1:-1, 2:]])
        return 1.0 - OUTLINE * smoothstep(0.10, 0.50, filled - closest)


# First installed font from FONT_NAMES (pygame's default font if none is found).
def load_font(size: int, bold: bool = False) -> pygame.font.Font:
    return pygame.font.Font(pygame.font.match_font(FONT_NAMES, bold=bold), size)


# Turns Scene output into pixels: every grid cell becomes one glyph from its material's token set,
# picked by brightness and tinted with the cell colour, plus the intro dots and a small HUD.
class Painter:
    def __init__(self, width: int, height: int):
        self.k = width / WIDTH  # scale factor relative to the reference canvas width
        self.size = (width, height)
        self.canvas = pygame.Surface(self.size, 0, 32)
        size = max(8, round(CHAR_SIZE * self.k))
        font = load_font(size, BOLD)
        self.cell_w = font.size("0")[0]
        self.cell_h = max(1, round(size * LINE_HEIGHT))
        self.hud_font = load_font(max(11, round(HUD_SIZE * self.k)))
        self.scene = Scene(width, height, self.cell_w, self.cell_h)  # rebuilt whenever the size changes
        self.grid_size = (self.scene.cols * self.cell_w, self.scene.rows * self.cell_h)
        self.mask = pygame.Surface(self.grid_size, 0, 32)
        self._build_atlas(font)

    # Pre-render every glyph once into a grey bitmap, as uint32 pixels (gray * 0x010101 = same value
    # in R, G and B). Empty glyph area is CELL_FILL grey, so every cell shows a dim block of colour
    # behind its character. `tokens` holds the glyph indices of each token string, flattened in
    # TOKENS order (material * 3 + brightness level).
    def _build_atlas(self, font: pygame.font.Font) -> None:
        chars = sorted(set("".join(t for group in TOKENS for t in group)))
        self.blank = chars.index(" ")
        self.atlas = np.zeros((len(chars), self.cell_w, self.cell_h), np.uint32)
        for i, ch in enumerate(chars):
            cell = pygame.Surface((self.cell_w, self.cell_h), 0, 32)
            glyph = font.render(ch, True, (255, 255, 255))
            cell.blit(glyph, (0, (self.cell_h - glyph.get_height()) // 2))
            ink = pygame.surfarray.array3d(cell)[:, :, 0] / 255.0
            gray = np.rint(255 * (CELL_FILL + (1 - CELL_FILL) * ink)).astype(np.uint32)
            self.atlas[i] = gray * 0x010101
        flat = [t for group in TOKENS for t in group]
        self.token_len = np.array([len(t) for t in flat])
        self.tokens = np.zeros((len(flat), max(self.token_len)), np.int64)
        for i, text in enumerate(flat):
            self.tokens[i, :len(text)] = [chars.index(c) for c in text]

    # Draw the frame at `seconds` since start (the intro covers [0, INTRO_SECONDS), then the loop).
    def draw(self, seconds: float) -> pygame.Surface:
        # loop phase is 0 when the intro ends; during the intro it runs through the end of a loop,
        # so the bouquet is already turning and arrives smoothly at its start angle
        phase = TAU * ((seconds - INTRO_SECONDS) / LOOP_SECONDS % 1.0)
        t = seconds / INTRO_SECONDS if INTRO_SECONDS > 0 else 1.0
        color, material, angle, bloom, dots = self.scene.render(phase, t)
        rows, cols = np.indices(material.shape)
        # Per cell: luma -> dark/mid/bright token of its material; the character within the token
        # comes from the cell position (the "+ 5 * rows" staggers rows); almost-black cells are blank.
        light = color @ np.array([0.30, 0.59, 0.11])
        token = material * 3 + (light > 52).astype(int) + (light > 118)
        char = self.tokens[token, (cols + 5 * rows) % self.token_len[token]]
        char[light < 6] = self.blank

        # Tile the glyph bitmaps into one (x, y) image: (cols, rows, w, h) -> (cols, w, rows, h).
        pixels = self.atlas[char.T].transpose(0, 2, 1, 3).reshape(self.grid_size)
        pygame.surfarray.blit_array(self.mask, pixels)
        # Colour the grey glyphs: blow the per-cell colours up to cell size (nearest neighbour) and
        # multiply, then combine with the background by per-channel max.
        tint = pygame.surfarray.make_surface(color.astype(np.uint8).transpose(1, 0, 2))
        tint = pygame.transform.scale(tint, self.grid_size).convert(self.mask)
        self.mask.blit(tint, (0, 0), special_flags=pygame.BLEND_RGB_MULT)
        self.canvas.fill(BACKGROUND)
        self.canvas.blit(self.mask, (0, 0), special_flags=pygame.BLEND_RGB_MAX)
        if dots is not None:
            self.scene.intro.draw(self.canvas, *dots)
        self._draw_hud(angle, bloom, int((char != self.blank).sum()))
        return self.canvas

    # Bottom-left caption: username, current rotation and bloom, and how many characters are drawn.
    def _draw_hud(self, angle: float, bloom: float, letters: int) -> None:
        font, margin = self.hud_font, round(HUD_MARGIN * self.k)
        line = round(font.get_linesize() * 1.25)
        lines = ((USERNAME, HUD_COLOR),
                 (f"rotation {angle % 360:06.2f}°   bloom {bloom:4.0%}", HUD_DIM),
                 (f"letters {letters:,}", HUD_DIM))
        top = self.size[1] - margin - line * len(lines)
        for i, (s, color) in enumerate(lines):
            self.canvas.blit(font.render(s, True, color), (margin, top + i * line))


# Writes the intro plus one loop to an MP4 at a fixed 1/FPS timestep, one frame per step(), so the
# result is smooth however slow rendering is. "social" is an H.264 yuv420p file most players and
# sites accept; "lossless" is RGB H.264 at qp 0 (huge, for editing). imageio[ffmpeg] is imported
# only here, so the live preview works without it.
class Exporter:
    MODES = {  # mode: (codec, pixel format, extra ffmpeg arguments)
        "lossless": ("libx264rgb", "rgb24", ["-qp", "0", "-preset", "veryfast"]),
        "social": ("libx264", "yuv420p",
                   ["-crf", "14", "-preset", "medium", "-movflags", "+faststart"]),
    }

    def __init__(self, mode: str):
        import imageio.v2 as imageio
        codec, pixfmt, params = self.MODES[mode]
        self.total = round((INTRO_SECONDS + LOOP_SECONDS) * FPS)
        self.index = 0
        script = Path(__file__).resolve()
        suffix = "" if mode == "social" else f"_{mode}"
        # <repo>/video/lily_bouquet.mp4 (or lily_bouquet_lossless.mp4)
        folder = script.parents[1] / VIDEO_FOLDER
        folder.mkdir(exist_ok=True)
        self.path = folder / f"{script.stem}{suffix}.mp4"
        # write to a .part file and rename when done, so an unfinished video never has the final name
        self.temp = self.path.with_suffix(".part.mp4")
        self.writer = imageio.get_writer(str(self.temp), fps=FPS, codec=codec, quality=None,
                                         pixelformat=pixfmt, macro_block_size=2,
                                         ffmpeg_params=params)

    # Render and write the next frame; returns True once the video is complete.
    def step(self, painter: Painter) -> bool:
        canvas = painter.draw(self.index / FPS)
        # surfarray is indexed (x, y); video frames are (y, x, rgb)
        self.writer.append_data(pygame.surfarray.array3d(canvas).swapaxes(0, 1).copy())
        self.index += 1
        if self.index < self.total:
            return False
        self.writer.close()
        self.temp.replace(self.path)
        return True

    # Abort: close the writer and delete the partial file.
    def cancel(self) -> None:
        self.writer.close()
        self.temp.unlink(missing_ok=True)


# Create an Exporter, or print why it can't start (messages in Turkish: missing imageio[ffmpeg] ->
# install hint, other errors -> "could not start recording") and return None.
def start_export(mode: str) -> Exporter | None:
    try:
        return Exporter(mode)
    except ImportError:
        print('Video kaydı için: py -m pip install "imageio[ffmpeg]"')
    except (OSError, RuntimeError) as err:
        print(f"Kayıt başlatılamadı: {err}")
    return None


# Resizable preview window, shrunk if needed to fit 95% x 88% of the desktop (aspect ratio kept).
def open_window(width: int, height: int) -> pygame.Surface:
    desk_w, desk_h = pygame.display.get_desktop_sizes()[0]
    fit = min(1.0, desk_w * 0.95 / width, desk_h * 0.88 / height)
    return pygame.display.set_mode((round(width * fit), round(height * fit)), pygame.RESIZABLE)


# Largest canvas size with the original aspect ratio that fits the window (with a small minimum).
def fit_size(window: pygame.Surface, width: int, height: int) -> tuple[int, int]:
    w, h = window.get_size()
    fit = min(w / width, h / height)
    return max(160, round(width * fit)), max(284, round(height * fit))


# Show the canvas centred in the window (smoothly scaled if it was rendered at another size).
def present(window: pygame.Surface, canvas: pygame.Surface, size: tuple[int, int]) -> None:
    if canvas.get_size() != size:
        canvas = pygame.transform.smoothscale(canvas, size)
    w, h = window.get_size()
    window.fill(BACKGROUND)
    window.blit(canvas, ((w - size[0]) // 2, (h - size[1]) // 2))
    pygame.display.flip()


# Live preview. The canvas is rendered at the window's size (not the full video size), with an
# adaptive level of detail. Keys: Space pause, R restart (replays the intro), S record lossless,
# Shift+S record "social", Esc cancel a recording or quit. A recording renders every frame at full
# size on a fixed timestep (the window shows the frames as they are written) and ignores other keys.
def run_interactive(width: int, height: int) -> None:
    window = open_window(width, height)
    title = Path(__file__).name
    pygame.display.set_caption(title)
    painter = Painter(*fit_size(window, width, height))
    export_painter: Painter | None = None
    clock = pygame.time.Clock()
    seconds, paused = 0.0, False
    exporter: Exporter | None = None
    clock.tick()

    while True:
        for event in pygame.event.get():
            escape = event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE
            # closing the window always quits (dropping a running recording); Esc quits only when idle
            if event.type == pygame.QUIT or (escape and exporter is None):
                if exporter:
                    exporter.cancel()
                return
            if event.type != pygame.KEYDOWN:
                continue
            if escape:
                exporter.cancel()
                exporter = None
                pygame.display.set_caption(f"{title} - kayıt iptal edildi")  # "recording cancelled"
            elif exporter is None:
                if event.key == pygame.K_SPACE:
                    paused = not paused
                elif event.key == pygame.K_r:
                    seconds = 0.0
                elif event.key == pygame.K_s:
                    exporter = start_export("social" if event.mod & pygame.KMOD_SHIFT else "lossless")
                    if exporter is None:
                        # "could not start recording (see the terminal)"
                        pygame.display.set_caption(f"{title} - kayıt başlatılamadı (terminale bakın)")

        size = fit_size(window, width, height)
        if exporter:
            # recording: one full-size frame per pass; captions say "recording i/n" and "saved: ..."
            export_painter = export_painter or Painter(width, height)
            done = exporter.step(export_painter)
            pygame.display.set_caption(f"{title} - kayıt {exporter.index}/{exporter.total}")
            if done:
                print(f"Kaydedildi: {exporter.path}")
                pygame.display.set_caption(f"{title} - kaydedildi: {exporter.path.name}")
                exporter = None
            present(window, export_painter.canvas, size)
            clock.tick()
            continue

        dt = min(clock.tick(FPS) / 1000.0, 0.1)  # capped so a stall doesn't make the animation jump
        if not paused:
            seconds += dt
        if painter.size != size:
            painter = Painter(*size)  # window resized: rebuild glyphs and scene for the new size
        started = time.perf_counter()
        canvas = painter.draw(seconds)
        painter.scene.adapt(time.perf_counter() - started)
        present(window, canvas, size)


# Headless export (--export): render every frame, show progress ("kare" = frame) and exit. A hidden
# 1x1 window gives pygame a display while it renders off screen. An error or Ctrl+C deletes the
# partial file.
def run_export(width: int, height: int, mode: str) -> None:
    pygame.display.set_mode((1, 1), pygame.HIDDEN)
    exporter = start_export(mode)
    if exporter is None:
        raise SystemExit(1)
    try:
        painter = Painter(width, height)
        while not exporter.step(painter):
            print(f"\rkare {exporter.index}/{exporter.total}", end="", flush=True)
    except BaseException:
        exporter.cancel()
        raise
    print(f"\nKaydedildi: {exporter.path}")


# Command line (help texts are Turkish): --scale multiplies the 1080x1920 base canvas (default 4/3
# = 1440x2560; 2 = 4K), --export lossless|social records the intro + one loop and exits.
def main() -> None:
    parser = argparse.ArgumentParser(description="Dönen lilyum buketi ve mavi kelebek")
    parser.add_argument("--scale", type=float, default=VIDEO_SCALE, help="tuval ölçeği (2 = 4K)")
    parser.add_argument("--export", choices=tuple(Exporter.MODES), help="tam döngüyü kaydet ve çık")
    args = parser.parse_args()
    if not 0.2 <= args.scale <= 4.0:
        parser.error("--scale 0.2 ile 4 arasında olmalı")
    width, height = (2 * round(v * args.scale / 2) for v in (WIDTH, HEIGHT))  # even sizes for H.264

    # opt into per-monitor DPI awareness so Windows doesn't blur the window by upscaling it
    os.environ.setdefault("SDL_WINDOWS_DPI_AWARENESS", "permonitorv2")
    pygame.init()
    try:
        if args.export:
            run_export(width, height, args.export)
        else:
            run_interactive(width, height)
    finally:
        pygame.quit()


if __name__ == "__main__":
    main()
