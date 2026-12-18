# Author: Jaidev B - https://github.com/jaidevxb - https://linkedin.com/in/jaidevb
#
# Tulip bouquet - a procedural "code art" animation made with pygame + NumPy.
#
# What it renders: a portrait (9:16) sunset scene of pink tulips with leaves, small
# blossom sprays, wrapping paper and a ribbon bow, plus loose petals and floating
# dust. Nothing is drawn as polygons: every surface is a 3D point cloud projected
# onto a grid of monospace character cells, and each cell is drawn as part of a
# code-like token ("tulip()", "stem|", "leaf;", ...) tinted with the cell's color.
#
# Pipeline:
#   1. Scene construction (once per canvas size): Bouquet samples every part as
#      points (about one per character cell) with position, bloom offset, normal,
#      color, material and growth order; Petals builds one petal template; Scene
#      precomputes which points can ever be visible so frames only process those.
#   2. Per frame: Bouquet.state/positions animate growth, fly-in, blooming and
#      sway; Petals.points places the swirling/falling petals; Scene.render rotates
#      the camera, projects points to cells, z-buffers them, shades them (diffuse,
#      specular, translucency, drifting sun dapples), averages a color per cell and
#      adds outlines and contact shadows.
#   3. Drawing: Painter.draw picks a glyph per cell from its material and
#      brightness, stamps glyph bitmaps from an atlas, tints them with the cell
#      colors, composites them over painted light rays, then adds dust and a HUD.
#   4. Optional export: Exporter renders the intro plus one seamless loop at a
#      fixed frame rate to an MP4 in the project's video/ folder (imageio-ffmpeg).
#
# Timeline: the first INTRO_SECONDS build the bouquet (paper, tulips, sprays,
# ribbon, blooming); after that all motion is driven by a phase angle that repeats
# every LOOP_SECONDS, so the idle animation loops seamlessly.
#
# Run from the project root (needs numpy + pygame; export also needs imageio[ffmpeg]):
#   py python/tulip_bouquet.py                     interactive window
#   py python/tulip_bouquet.py --export social     H.264 (yuv420p) MP4, then exit
#   py python/tulip_bouquet.py --export lossless   lossless RGB H.264 MP4, then exit
#   py python/tulip_bouquet.py --scale 2           canvas scale 0.2-4 (1 = 1080x1920,
#                                                  2 = 4K, default 4/3 = 1440x2560)
# Window keys: Space pause, R restart, S record lossless, Shift+S record social,
# Esc cancel recording / quit.

from __future__ import annotations

import argparse
import math
import os
from pathlib import Path

import numpy as np
import pygame


# Canvas and timing: base portrait size (multiplied by --scale, default VIDEO_SCALE),
# frame rate, export folder, intro (build-up) length and seamless loop length.
WIDTH, HEIGHT = 1080, 1920
VIDEO_SCALE = 4 / 3
FPS = 30
VIDEO_FOLDER = "video"
INTRO_SECONDS = 4.0
LOOP_SECONDS = 11.0
BACKGROUND = (5, 5, 5)
SEED = 7

# Intro choreography: (start, end) windows as fractions of the intro (0..1). Plants
# fly in from ENTRY_DISTANCE units away along their own stem direction; each flight
# takes ENTRY_FLIGHT of its window and ends with a small settling dip (ENTRY_DIP).
PAPER_TIMES = (0.00, 0.42)
TULIP_TIMES = (0.14, 0.88)
SPRAY_TIMES = (0.26, 0.92)
RIBBON_TIMES = (0.62, 0.97)
BLOOM_TIMES = (0.52, 1.00)
ENTRY_DISTANCE = 8.5
ENTRY_FLIGHT = 0.52
ENTRY_DIP = 0.09

# Bouquet layout: (x, z) of each tulip head (its height comes from dome_height),
# petal size in world units, dew drops per outer petal and filler foliage counts.
TULIPS = ((0.05, -1.05), (-1.00, -0.85), (0.98, -0.72), (-1.60, -0.15), (1.55, -0.15), (-0.52, -0.20),
          (0.55, -0.15), (-1.12, 0.62), (1.08, 0.66), (0.08, 0.62), (-0.45, 1.25), (0.62, 1.30))
TULIP_HEIGHT = 1.24
TULIP_WIDTH = 1.16
DEW_PER_PETAL = 3
LEAF_COUNT = 20
SPRAY_COUNT = 40
BLOSSOMS_PER_SPRAY = 11

# Motion and camera: the camera swings left/right by up to TURN_ANGLE degrees and
# looks down by CAMERA_TILT; VIEW_WIDTH world units span the canvas width at the
# bouquet's depth. SWAY is the idle wobble, BREATH how much the blooms pulse.
TURN_ANGLE = 23.0
SWAY = 0.05
BREATH = 0.22
CAMERA_TILT = 20.0
CAMERA_DISTANCE = 17.0
VIEW_WIDTH = 5.7
CENTER_HEIGHT = -0.55

# Light and atmosphere: depth and drift of the dappled sun bands, floating dust
# motes, background light-ray strength and the glow on freshly grown parts.
SUN_SHADOW = 0.30
SUN_DRIFT = 0.9
DUST_COUNT = 70
DUST_SIZE = 24
RAY_LIGHT = 0.30
GROW_GLOW = 0.95

# Loose petals: how many swirl in the intro vortex, how many keep falling during
# the loop, their size range and the vortex shape/timing.
PETAL_COUNT = 190
FALLING_PETALS = 30
PETAL_SIZE = (0.17, 0.30)
VORTEX_TURNS = 1.6
VORTEX_ARMS = 3
VORTEX_FLIGHT = 0.52

# Character grid look: glyph size (px at 1080 wide) and line spacing, the brightness
# of a cell's background relative to its glyph ink (CELL_FILL), overall gain,
# outline/contact-shadow darkening and light shining through petals and leaves.
CHAR_SIZE = 9
LINE_HEIGHT = 0.95
BOLD = True
CELL_FILL = 0.56
BRIGHTNESS = 1.55
OUTLINE = 0.52
OCCLUSION = 0.62
TRANSLUCENCY = 0.42

# Palette (RGB).
PETAL_PINK, PETAL_DEEP, PETAL_PALE = (246, 112, 146), (206, 30, 86), (255, 230, 226)
PETAL_BASE = (244, 226, 170)
STEM_COLOR = (112, 150, 70)
LEAF_LIGHT, LEAF_DARK = (116, 160, 66), (22, 56, 26)
TWIG_COLOR = (116, 136, 60)
BLOSSOM_COLORS = ((255, 246, 224), (255, 246, 224), (236, 150, 168), (188, 196, 134))
PAPER_LIGHT, PAPER_DARK = (250, 228, 196), (150, 108, 76)
RIBBON_LIGHT, RIBBON_DARK = (255, 176, 180), (176, 78, 92)
SUN_COLOR, SHADE_COLOR = (255, 232, 198), (228, 184, 170)
DUST_COLOR = (255, 206, 130)
RAY_COLOR, GLOW_COLOR = (255, 176, 104), (255, 214, 140)
ANTHER_COLOR, PISTIL_COLOR = (92, 62, 40), (222, 218, 132)

# HUD text in the bottom-left corner and the preferred monospace fonts.
USERNAME = "Jaidev B"
HUD_SIZE = 25
HUD_MARGIN = 56
HUD_COLOR = (190, 190, 190)
HUD_DIM = (130, 130, 130)
FONT_NAMES = "consolas,jetbrainsmono,couriernew,dejavusansmono,menlo,monospace"


# Material ids for points and cells. TOKENS gives each material three code-like
# strings for dark, mid and bright cells; their characters are written one per cell
# across the area of that material.
EMPTY_M, TULIP_M, STEM_M, LEAF_M, BLOSSOM_M, PAPER_M, RIBBON_M, PETAL_M = range(8)
TOKENS = (
    (" ", " ", " "),
    ("(;)", "tulip()", "tulip{}bloom()"),
    ("|;", "stem|", "stem()"),
    (";,", "leaf;", "leaf()"),
    ("*", "*o", "@*"),
    (":;", "wrap=", "paper[]="),
    ("=-", "bow()", "ribbon[]"),
    ("~", "petal", "petal"),
)

# VISIBILITY_VIEWS / INTRO_VIEWS: how many moments are sampled when precomputing
# the visible points. KNOT is where all stems meet (under the ribbon) and KEY_LIGHT
# the unit direction toward the main light (upper left, in front).
TAU = math.tau
VISIBILITY_VIEWS = 20
INTRO_VIEWS = 30
KNOT = np.array([0.0, -2.30, 0.0])
KEY_LIGHT = np.array([-0.62, 0.55, 0.56]) / np.linalg.norm([-0.62, 0.55, 0.56])


# Color tuple -> float32 RGB vector.
def rgb(color) -> np.ndarray:
    return np.array(color, dtype=np.float32)


# Scale vectors along the last axis to unit length (guarding against zero length).
def normalize(v: np.ndarray) -> np.ndarray:
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-9)


# Smooth Hermite ramp from 0 at lo to 1 at hi; lo > hi gives a falling ramp.
def smoothstep(lo, hi, x):
    x = np.clip((x - lo) / (hi - lo), 0.0, 1.0)
    return x * x * (3.0 - 2.0 * x)


# Linear blend of vectors/colors; t (scalar or array) is broadcast over the last axis.
def mix(a, b, t):
    return a + (b - a) * np.asarray(t)[..., None]


# Orthonormal basis (3 rows) whose middle row is `axis`, spun by `spin` around it.
# `points @ frame` maps a model built around local +y onto that axis.
def flower_frame(axis: np.ndarray, spin: float) -> np.ndarray:
    # helper vector that is never parallel to the axis, for the cross product
    ref = np.array([0.0, 0.0, 1.0]) if abs(axis[1]) > 0.9 else np.array([0.0, 1.0, 0.0])
    side = normalize(np.cross(ref, axis))
    other = np.cross(side, axis)
    c, s = math.cos(spin), math.sin(spin)
    return np.stack([c * side + s * other, axis, c * other - s * side])


# Sample n points along a cubic Bezier curve (4 control points, Bernstein form).
def bezier(points, n: int) -> np.ndarray:
    p = np.asarray(points, float)
    t = np.linspace(0, 1, n)[:, None]
    return ((1 - t) ** 3 * p[0] + 3 * t * (1 - t) ** 2 * p[1]
            + 3 * t ** 2 * (1 - t) * p[2] + t ** 3 * p[3])


# Re-sample a polyline to n points by linear interpolation over its point index.
def resample(path: np.ndarray, n: int) -> np.ndarray:
    old = np.linspace(0, 1, len(path))
    return np.stack([np.interp(np.linspace(0, 1, n), old, path[:, k]) for k in range(3)], axis=1)


# Total length of a polyline.
def path_length(path: np.ndarray) -> float:
    return float(np.linalg.norm(np.diff(path, axis=0), axis=1).sum())


# Normals of a parametric surface grid (rows x cols x 3): cross product of its two
# finite-difference tangent directions.
def sheet_normals(grid: np.ndarray) -> np.ndarray:
    return normalize(np.cross(np.gradient(grid, axis=0), np.gradient(grid, axis=1)))


# Sweep a circle along a path: returns points on the tube surface and their outward
# normals. `radius` may be a profile (taper) along the path; ring and segment counts
# follow `spacing`, so the tube gets roughly one point per character cell.
def tube(path: np.ndarray, radius, spacing: float):
    n = max(3, int(path_length(path) / spacing))
    center = resample(path, n)
    profile = np.atleast_1d(radius)
    r = np.interp(np.linspace(0, 1, n), np.linspace(0, 1, len(profile)), profile)
    m = max(6, int(TAU * r.max() / spacing))
    tangent = normalize(np.gradient(center, axis=0))
    # cheap ring frame from a fixed helper vector (fine while the path never runs along it)
    side = normalize(np.cross(tangent, [0.31, 0.22, 0.92]))
    up = np.cross(side, tangent)
    a = np.linspace(0, TAU, m, endpoint=False)[None, :, None]
    nrm = side[:, None] * np.cos(a) + up[:, None] * np.sin(a)
    return center[:, None] + nrm * r[:, None, None], nrm


# Stack broadcastable x, y, z arrays into a (..., 3) grid of points.
def surface_grid(x, y, z) -> np.ndarray:
    return np.stack(np.broadcast_arrays(x, y, z), axis=-1)


# 1D moving-average blur along `axis` via a running (cumulative) sum, so the cost does
# not depend on the radius; edges are padded by repeating the border values.
def box_blur(field: np.ndarray, radius: int, axis: int) -> np.ndarray:
    widths = [(radius + 1, radius) if k == axis else (0, 0) for k in range(2)]
    total = np.cumsum(np.pad(field, widths, mode="edge"), axis=axis, dtype=np.float64)
    size, span = field.shape[axis], 2 * radius + 1
    return (np.take(total, np.arange(span, span + size), axis) - np.take(total, np.arange(size), axis)) / span


# Height of the bouquet's domed top at (x, z): highest in the middle, lower toward
# the sides and the front (+z faces the camera), so the back rows stay visible.
def dome_height(x: float, z: float) -> float:
    return 1.55 - 0.24 * x * x - 0.62 * z


# The whole bouquet as one big point cloud. Every "item" (the paper, the ribbon, each
# tulip, leaf and spray) is built from parts whose points go into flat per-point arrays:
#   offset, local   anchor and position relative to it (rest = KNOT + offset + local)
#   opening         how `local` moves from the closed bud to the fully open flower
#   nrm, nrm_open   normals of the closed and the open shape
#   color, material, item (index of the owning item) and arrive (0..1 reveal order)
# Per-item arrays (kind, delay, heading, phase) drive the intro and idle animation.
class Bouquet:
    def __init__(self, spacing: float):
        self.spacing = spacing
        self.rng = np.random.default_rng(SEED)
        # resolution-dependent draws (point spheres) use their own generator so the
        # layout drawn from `rng` stays identical at every canvas scale
        self.grain = np.random.default_rng(SEED + 2)
        self.parts: list[tuple[np.ndarray, ...]] = []
        self.kinds: list[int] = []
        self.delays: list[float] = []
        self.headings: list[np.ndarray] = []
        self._paper()
        self._ribbon()
        for k, (x, z) in enumerate(TULIPS):
            self._tulip(k, np.array([x, dome_height(x, z), z]))
        for k in range(LEAF_COUNT):
            self._leaf(k)
        for k in range(SPRAY_COUNT):
            self._spray(k)
        # transpose the list of per-part tuples into one concatenated array per field
        fields = (np.concatenate(f) for f in zip(*self.parts))
        self.offset, self.local, self.opening, self.nrm, self.nrm_open, self.color, self.material, self.item, self.arrive = fields
        self.kind, self.delay = np.array(self.kinds), np.array(self.delays)
        self.heading = np.array(self.headings)
        self.phase = self.rng.uniform(0, TAU, len(self.kind))
        # sway weight grows with height above the knot: stems bend while their bases stay put
        self.bend = np.where(np.isin(self.material, (TULIP_M, STEM_M, LEAF_M, BLOSSOM_M)),
                             np.clip(self.offset[:, 1] / 4.0, 0, 1.3) ** 2, 0.0).astype(np.float32)

    # Start a new animated item; parts added afterwards belong to it. `delay` (0..1)
    # staggers it inside its intro window; it flies in along the direction `end`.
    def _item(self, kind: int, delay: float = 0.0, end=(0.0, 1.0, 0.0)) -> None:
        self.headings.append(normalize(np.array(end, float)))
        self.kinds.append(kind)
        self.delays.append(delay)

    # Append one part's points to the current item. offset/local/color may be single
    # values (broadcast to every point); `opened` is the open-bloom version of `local`,
    # `arrive` the per-point reveal order and `keep` an optional mask of points to keep.
    def _add(self, offset, local, nrm, color, material, opened=None, nrm_open=None, arrive=0.0, keep=None):
        nrm = np.asarray(nrm, np.float32).reshape(-1, 3)
        n = len(nrm)
        full = [np.broadcast_to((np.zeros(3) + a).reshape(-1, 3).astype(np.float32), (n, 3)) for a in (offset, local, color)]
        opening = full[1] * 0 if opened is None else np.asarray(opened, np.float32).reshape(-1, 3) - full[1]
        nrm_open = nrm if nrm_open is None else np.asarray(nrm_open, np.float32).reshape(-1, 3)
        arrive = np.broadcast_to(np.asarray(arrive, np.float32).ravel(), n)
        part = (full[0], full[1], opening, nrm, nrm_open, full[2], np.full(n, material, np.int8),
                np.full(n, len(self.kinds) - 1), arrive)
        self.parts.append(part if keep is None else tuple(f[keep.ravel()] for f in part))

    # Wrapping paper: two pleated cone layers (5 and 7 corners on the rim) that are cut
    # low at the front and tall at the back, plus a short skirt below the knot.
    # a = angle around the cone (0 = front, toward the camera), s = 0..1 bottom to rim.
    def _paper(self) -> None:
        self._item(PAPER_M)
        for layer, (corners, turn) in enumerate(((5, 0.5), (7, 0.1))):
            a = np.linspace(-math.pi, math.pi, int(TAU * 2.6 / self.spacing), endpoint=False)[None]
            s = np.linspace(0, 1, int(5.8 / self.spacing))[:, None]
            # side: 0 at the front, 1 at the back; wedge: zigzag that makes pointed rim corners
            side = np.abs(a) / math.pi
            wedge = np.abs(((a / TAU * corners + turn) % 1.0) * 2 - 1)
            # rim height as a fraction of the full height: low in front so the flowers show
            limit = 0.35 + 0.50 * smoothstep(0.0, 0.55, side) + 0.10 * smoothstep(0.5, 1.0, side)
            # q: height up this layer; fold: crinkled pleats; lip: rim curling out and down in front
            q = s * (limit + 0.12 * wedge * smoothstep(0.05, 0.3, side) - 0.05 * layer)
            fold = np.sin(a * 9 + 1.4 * layer) + 0.5 * np.sin(a * 16 + 2.0)
            lip = smoothstep(0.80, 1.0, s) * (1.0 - smoothstep(0.35, 0.75, side))
            # cone radius flares with height, rippled by the pleats
            r = 0.30 + 2.35 * q ** 0.80 + 0.10 * layer * smoothstep(0.1, 0.5, q) + 0.14 * lip
            r = r + 0.055 * fold * smoothstep(0.0, 0.2, q) * (1 - 0.6 * q)
            y = 5.0 * q - 0.16 * lip ** 2
            grid = surface_grid(r * np.sin(a), y, r * np.cos(a))
            # darker deep inside the cone, lighter on pleat crests, plus a bright rim edge
            tone = 0.66 + 0.16 * fold * (1 - 0.6 * q) + 0.10 * s - 0.35 * np.exp(-(q / 0.07) ** 2)
            color = mix(rgb(PAPER_DARK), rgb(PAPER_LIGHT), np.clip(tone, 0, 1))
            color = mix(color, rgb((255, 244, 216)), 0.8 * smoothstep(0.975, 0.99, s))
            # the wider second layer's back panel hides behind the first one; keep only its top
            hidden = (layer == 1) & (side > 0.62) & (s < 0.80) & np.ones(y.shape, bool)
            # the paper unrolls from the bottom up (arrive grows with height)
            self._add(grid, 0, sheet_normals(grid), color, PAPER_M, arrive=0.15 + 0.85 * q, keep=~hidden)
        # skirt: flared paper hanging below the knot (its back half is never seen, so dropped)
        a = np.linspace(0, TAU, int(TAU * 1.4 / self.spacing), endpoint=False)[None]
        s = np.linspace(0, 1, int(2.5 / self.spacing))[:, None]
        fold = np.sin(a * 7) + 0.5 * np.sin(a * 12 + 1.0)
        r = (0.30 + 0.72 * np.sin(math.pi / 2 * s ** 0.8)) * (1 + 0.10 * fold * (1 - 0.4 * s))
        grid = surface_grid(r * np.sin(a), -1.75 * s + 0.05 * fold * s, r * np.cos(a))
        color = mix(rgb(PAPER_DARK), rgb(PAPER_LIGHT), np.clip(0.55 + 0.26 * fold + 0.15 * s, 0, 1))
        self._add(grid, 0, sheet_normals(grid), color, PAPER_M, arrive=0.45 * s * np.ones_like(a),
                  keep=(np.cos(a) > -0.55) & (s >= 0))

    # Ribbon: a band around the stems at the knot, two bow loops and two tails (mirrored
    # left/right) as curved flat strips, and a small ball of points for the knot itself.
    def _ribbon(self) -> None:
        self._item(RIBBON_M)
        a = np.linspace(0, TAU, int(TAU * 0.5 / self.spacing), endpoint=False)[None]
        h = np.linspace(-1, 1, max(6, int(0.30 / self.spacing)))[:, None]
        band = surface_grid(0.40 * np.sin(a), 0.13 * h * np.ones_like(a), 0.40 * np.cos(a))
        tone = 0.6 + 0.3 * np.cos(h * 7) * np.ones_like(a)
        # the band wraps in starting at the front and closing at the back
        self._add(0, band, sheet_normals(band), mix(rgb(RIBBON_DARK), rgb(RIBBON_LIGHT), tone), RIBBON_M,
                  arrive=0.30 * np.abs(((a - math.pi) % TAU) / math.pi - 1.0) * np.ones_like(h))
        # the bow sits just in front of the band
        front = np.array([0.0, 0.02, 0.46])
        for sign in (-1, 1):
            loop = bezier([(0, 0, 0), (sign * 1.25, 0.95, 0.20), (sign * 1.75, -0.70, 0.34), (0, 0, 0.10)], 80)
            tail = bezier([(0, 0, 0.05), (sign * 0.35, -0.50, 0.42), (sign * 0.50, -1.15, 0.75),
                           (sign * 1.05, -2.05, 0.80)], 60)
            for path, width in ((loop, 0.14), (tail, 0.15)):
                n = int(path_length(path) / self.spacing * 1.2)
                t = np.linspace(0, 1, n)
                center = resample(path, n)
                # strip cross direction: perpendicular to the path, turned partly toward the viewer
                flat = normalize(np.cross(np.gradient(center, axis=0), [0.0, 0.0, 1.0]))
                across = normalize(0.8 * flat + [0.0, 0.0, 0.5])
                v = np.linspace(-1, 1, max(7, int(2 * width / self.spacing * 1.2)))
                # width pinched where the strip leaves the knot
                w = width * (0.35 + 0.65 * smoothstep(0, 0.2, t))
                grid = front + center[:, None] + across[:, None] * (w[:, None] * v[None])[..., None]
                # satin sheen bands along the strip and brighter edges
                tone = np.clip(0.55 + 0.35 * np.sin(9 * t + sign)[:, None] + 0.25 * np.abs(v)[None] ** 4, 0, 1)
                self._add(0, grid, sheet_normals(grid), mix(rgb(RIBBON_DARK), rgb(RIBBON_LIGHT), tone), RIBBON_M,
                          arrive=(0.32 + 0.68 * t)[:, None] * np.ones_like(v))
        # knot: random points on a small ellipsoid (normals = their sphere directions)
        ball = normalize(self.grain.normal(0, 1, (900, 3)))
        self._add(0, front + (0, 0, 0.08) + ball * (0.15, 0.14, 0.10), ball, RIBBON_LIGHT, RIBBON_M, arrive=0.28)

    # Tube stem curving from the knot out to the world point `end`; returns its
    # centerline relative to KNOT.
    def _stem(self, end: np.ndarray, radius: float, color, material: int) -> np.ndarray:
        end = end - KNOT
        path = bezier([(0, 0, 0), end * (0.15, 0.35, 0.15), end * (0.75, 0.68, 0.75), end], 40)
        pos, nrm = tube(path, radius, self.spacing)
        self._add(pos, 0, nrm, color, material)
        return path

    # One tulip: stem, six petals (3 outer + 3 inner, alternating), each built both as a
    # closed bud and an open shape, then a pistil and six stamens. Petal grids use
    # s = 0..1 from base to tip and u = -1..1 across the petal.
    def _tulip(self, k: int, base: np.ndarray) -> None:
        self._item(TULIP_M, k / (len(TULIPS) - 1), base - KNOT)
        rng = self.rng
        # random size, amount of deep pink and how far this flower opens
        size, deep, loose = rng.uniform(0.88, 1.10), rng.uniform(0.0, 0.55), rng.uniform(0.35, 1.0)
        path = self._stem(base, 0.055, STEM_COLOR, STEM_M)
        # flower axis: stem tip direction, randomly tilted and nudged toward the camera
        axis = normalize(normalize(path[-1] - path[-6]) + rng.uniform(-0.20, 0.20, 3) + (0, 0, 0.12))
        frame = flower_frame(axis, rng.uniform(0, TAU))
        # cup radius at the heights in `knots` for the bud and the open flower (blended by `loose`)
        knots = np.array((0.0, 0.14, 0.42, 0.75, 1.0))
        closed = np.array((0.04, 0.25, 0.35, 0.27, 0.08))
        opened = closed + loose * (np.array((0.04, 0.29, 0.43, 0.41, 0.35)) - closed)
        s = np.linspace(0, 1, int(1.25 * TULIP_HEIGHT / self.spacing))[:, None]
        u = np.linspace(-1, 1, int(1.15 / self.spacing))[None]
        # petal half-width envelope: narrow base, widest in the middle, closing to a tip
        outline = np.sin(math.pi * (0.15 + 0.62 * s)) ** 0.65 * (1 - s ** 6) ** 0.55
        for petal in range(6):
            outer = petal % 2 == 0
            # per-petal randomness: twist, height, outward lean and edge-ruffle phase
            turn, tall, lean, wave = rng.uniform(-0.10, 0.10), rng.uniform(0.93, 1.06), rng.uniform(-0.03, 0.05), rng.uniform(0, TAU)
            # angle around the axis; u fans each petal over up to +-62 degrees, so neighbours overlap
            angle = TAU * petal / 6 + turn + math.radians(62) * outline * u
            grids = []
            for profile, flare in ((closed, 0.0), (opened, loose)):
                # smooth radius curve through the profile knots (quartic fit)
                r = np.polyval(np.polyfit(knots, profile, 4), s) * TULIP_WIDTH
                # outer petals sit wider; each petal is cupped across its width
                r = r * ((1.07 if outer else 0.90) + 0.060 * u - 0.07 * u ** 2)
                # lean at the tip when open, plus a raised midrib
                r = r + lean * flare * s ** 2 + 0.020 * np.exp(-(u / 0.10) ** 2) * np.sin(math.pi * s)
                # faint lengthwise ribs
                r = r + 0.010 * np.cos(u * 11) * np.sin(math.pi * s)
                # ruffled tip that curls outward when open
                r = r + (0.012 * np.sin(5 * u + wave) * np.abs(u) + 0.05 * flare * (1 - u ** 2)) * s ** 5
                height = TULIP_HEIGHT * tall * s * (1.0 if outer else 1.04) - 0.035 * flare * s ** 6
                # wrap into a cup around local +y, scale, then orient along the flower axis
                grids.append(surface_grid(r * np.cos(angle), height, r * np.sin(angle)) * size @ frame)
            # painted pattern: pale edges around a wavy pink "flame", a deep-pink heart,
            # fine veins, a pale midrib highlight and a creamy base
            border = 0.70 + 0.07 * np.sin(17 * s + wave) + 0.05 * np.sin(31 * s + 2 * wave * np.sign(u)) - 0.30 * smoothstep(0.55, 1.0, s)
            flame = smoothstep(border + 0.20, border - 0.22, np.abs(u))
            color = mix(rgb(PETAL_PALE), rgb(PETAL_PINK), flame * (0.55 + 0.45 * smoothstep(1.0, 0.6, s)))
            heart = np.exp(-(u / (0.48 - 0.22 * s)) ** 2) * smoothstep(0.98, 0.40, s)
            color = mix(color, rgb(PETAL_DEEP), np.clip(0.72 * heart + deep * 0.45 * flame, 0, 1))
            vein = (0.5 + 0.5 * np.cos(u * 14 * (1 - 0.2 * s) + 0.5 * np.sin(5 * s + wave))) ** 3
            color = mix(color, rgb(PETAL_DEEP), 0.30 * vein * flame)
            color = mix(color, rgb(PETAL_PALE), 0.35 * np.exp(-(u / 0.07) ** 2) * smoothstep(0.95, 0.5, s) * smoothstep(0.1, 0.3, s))
            color = mix(color, rgb(PETAL_BASE), 0.85 * smoothstep(0.22, 0.02, s) * np.ones_like(u))
            if not outer:
                # inner petals sit in the shade of the cup, darker toward their edges
                color = color * (0.92 - 0.34 * smoothstep(0.35, 0.95, np.abs(u)) * smoothstep(0.98, 0.70, s))[..., None]
            for _ in range(DEW_PER_PETAL if outer else 0):
                # dew drop: a dark shadow just below a bright highlight (Gaussians in petal space)
                ds = (s - rng.uniform(0.25, 0.85)) * TULIP_HEIGHT
                du = (u - rng.uniform(-0.7, 0.7)) * 0.42
                drop = rng.uniform(0.026, 0.040)
                color = color * (1.0 - 0.30 * np.exp(-((ds + 0.9 * drop) ** 2 + du ** 2) / drop ** 2))[..., None]
                color = mix(color, rgb((255, 255, 255)), 0.92 * np.exp(-(ds ** 2 + du ** 2) / (0.75 * drop) ** 2))
            # anchored at the stem tip; local = bud shape, opened = open shape
            self._add(path[-1], grids[0], sheet_normals(grids[0]), color, TULIP_M, grids[1], sheet_normals(grids[1]))
        # j = 0..5: stamens in a ring with dark anthers at their tips; j = 6: the central pistil
        for j in range(7):
            out = np.array([math.cos(TAU * j / 6), 0.0, math.sin(TAU * j / 6)]) * (0.0 if j == 6 else 0.13)
            tall = 0.46 if j == 6 else 0.50
            line = np.array([out * 0.4, out + (0, tall * 0.5, 0), out * 1.15 + (0, tall, 0)]) * size @ frame
            pos, nrm = tube(line, (0.05, 0.05, 0.07) if j == 6 else (0.014, 0.018, 0.036), self.spacing)
            tint = np.where(np.linspace(0, 1, len(pos))[:, None, None] > 0.45, rgb(ANTHER_COLOR), rgb(PISTIL_COLOR))
            tint = rgb(PISTIL_COLOR) if j == 6 else tint
            self._add(path[-1], pos, nrm, np.broadcast_to(tint, pos.shape), STEM_M)

    # A long leaf blade from the knot out past the dome. Leaves are spread around the
    # bouquet in golden-ratio azimuth steps; t runs along the leaf, v across it.
    def _leaf(self, k: int) -> None:
        rng = self.rng
        azimuth = TAU * k * 0.618
        reach = rng.uniform(0.7, 1.75)
        x, z = reach * math.sin(azimuth), reach * math.cos(azimuth) * 0.8
        end = np.array([x, dome_height(x, z) - rng.uniform(0.0, 0.55), z]) - KNOT
        self._item(LEAF_M, k / LEAF_COUNT, end)
        path = resample(bezier([(0, 0, 0), end * (0.2, 0.35, 0.2), end * (0.6, 0.75, 0.6), end], 60),
                        int(5.0 / self.spacing))
        t = np.linspace(0, 1, len(path))[:, None]
        v = np.linspace(-1, 1, int(0.55 / self.spacing))[None]
        # horizontal outward direction, and a (randomly twisted) sideways one for the blade width
        out = normalize(np.array([x, 0.0, z]) + 1e-6)
        side = normalize(np.cross([0.0, 1.0, 0.0], out) + rng.uniform(-0.5, 0.5) * out)
        # pointed blade: zero width at both ends
        width = rng.uniform(0.17, 0.25) * np.sin(math.pi * np.clip(t, 0.0, 1.0) ** 1.5) ** 0.8
        # spread across the blade, folded along the midrib (the v ** 2 term)
        grid = path[:, None] + side * (width * v)[..., None] + out * (0.10 * v ** 2 * np.ones_like(t))[..., None]
        # darker toward the base, a dark midrib groove and parallel vein stripes
        tone = np.clip(0.20 + 0.60 * t - 0.30 * np.exp(-(v / 0.16) ** 2) + 0.12 * np.cos(v * 16), 0, 1)
        self._add(grid, 0, sheet_normals(grid), mix(rgb(LEAF_DARK), rgb(LEAF_LIGHT), tone), LEAF_M)

    # Filler spray: a thin twig with BLOSSOMS_PER_SPRAY side twigs, each ending in a tiny
    # ball of points. Sprays sit on a golden-angle (sunflower) spiral whose sqrt radius
    # spreads them evenly over a squashed disk.
    def _spray(self, k: int) -> None:
        rng = self.rng
        azimuth, reach = TAU * k * 0.618, 1.85 * math.sqrt((k + 0.5) / SPRAY_COUNT)
        x, z = reach * math.sin(azimuth), reach * math.cos(azimuth) * (0.55 if math.cos(azimuth) > 0 else 0.85)
        x *= 0.82 if z > 0 else 1.0
        # back sprays stand taller so they peek over the flowers
        lift = 0.75 + 0.35 * rng.random() if z < -0.3 else 0.30 * rng.random() + 0.42
        end = np.array([x, dome_height(x, z) + lift, z])
        self._item(BLOSSOM_M, k / SPRAY_COUNT, end - KNOT)
        path = self._stem(end, 0.014, TWIG_COLOR, STEM_M)
        color = rgb(BLOSSOM_COLORS[rng.integers(len(BLOSSOM_COLORS))])
        # unit-sphere points shared by this spray's blossoms; count ~ 1/spacing^2 keeps the density
        ball = normalize(self.grain.normal(0, 1, (max(30, int(0.10 / self.spacing ** 2)), 3)))
        for j in range(BLOSSOMS_PER_SPRAY):
            # short side twig from near the stem top, pointing mostly upward
            root = path[int(len(path) * rng.uniform(0.80, 0.99))]
            end = root + normalize(rng.normal(0, 1, 3) + (0, 0.9, 0)) * rng.uniform(0.16, 0.44)
            twig = root + (end - root) * np.linspace(0, 1, max(4, int(0.5 / self.spacing)))[:, None]
            # the twig is just a line of points with a fixed made-up normal
            self._add(twig, 0, np.broadcast_to([0.0, 0.5, 0.8], twig.shape), rgb(TWIG_COLOR) * 0.9, STEM_M)
            self._add(end, ball * rng.uniform(0.032, 0.054), ball, color * rng.uniform(0.85, 1.05), BLOSSOM_M)

    # Per-item animation state at intro progress t (0..1, stays 1 during the loop) and
    # loop phase (radians). Returns grow (reveal amount), bloom (0 bud .. 1 open),
    # sway (small idle offset) and entry (fly-in offset).
    def state(self, t: float, phase: float) -> tuple[np.ndarray, ...]:
        # each kind's intro window; leaves arrive together with the tulips
        spans = {PAPER_M: PAPER_TIMES, RIBBON_M: RIBBON_TIMES, TULIP_M: TULIP_TIMES,
                 LEAF_M: TULIP_TIMES, BLOSSOM_M: SPRAY_TIMES}
        begin, end = np.array([spans[k] for k in self.kind]).T
        # plants fly in; each flight is a slice of the window, its start staggered by `delay`
        plant = np.isin(self.kind, (TULIP_M, LEAF_M, BLOSSOM_M))
        length = np.where(plant, ENTRY_FLIGHT, 1.0) * (end - begin)
        begin = begin + self.delay * (end - begin - length)
        grow = np.clip((t - begin) / length, 0, 1)
        # glide: remaining fly-in distance (fast start, eased landing); dip: a small settle at the end
        glide = np.where(plant, (1.0 - grow) ** 2.4, 0.0)
        dip = np.where(plant, ENTRY_DIP * np.sin(math.pi * np.clip((grow - 0.62) / 0.38, 0, 1)) ** 2, 0.0)
        # start pushed outward along the item's heading, with a sideways wobble on the way in
        entry = self.heading * (ENTRY_DISTANCE * glide - dip)[:, None]
        entry[:, 0] += 0.16 * glide * np.sin(5.0 * grow + self.phase)
        # plants appear whole once their flight starts; paper unrolls eased; the ribbon linearly
        grow = np.where(plant, grow > 0, np.where(self.kind == PAPER_M, smoothstep(0, 1, grow), grow))
        # tulips open one after another within BLOOM_TIMES, then gently "breathe" in the loop
        late = BLOOM_TIMES[0] + 0.35 * self.delay * (BLOOM_TIMES[1] - BLOOM_TIMES[0])
        bloom = smoothstep(0, 1, (t - late) / (0.65 * (BLOOM_TIMES[1] - BLOOM_TIMES[0])))
        bloom = bloom * (1.0 - BREATH * (0.5 - 0.5 * np.cos(phase + self.phase * 0.3)))
        # idle sway (periodic in phase, so it loops); muted while an item is still gliding in
        sway = SWAY * np.stack([np.sin(2 * phase + self.phase), 0 * self.phase, np.cos(phase + self.phase)], axis=1)
        return grow, bloom, (sway * (1.0 - glide)[:, None]).astype(np.float32), entry.astype(np.float32)

    # World positions of the `chosen` point ids at (t, phase). During the intro, points
    # that have not appeared yet are dropped. Returns the surviving ids, positions,
    # per-point bloom, glow amount and the mean tulip bloom (shown in the HUD).
    def positions(self, t: float, phase: float, chosen: np.ndarray):
        grow, bloom, sway, entry = self.state(t, phase)
        grow_one = grow.astype(np.float32)[self.item]
        ids = chosen
        if t < 1:
            # reveal points in `arrive` order; the 1.25 factor finishes before grow reaches 1
            part = grow_one[ids]
            ids = ids[(part > 0.0) & (self.arrive[ids] <= 1.25 * part)]
        item, part = self.item[ids], grow_one[ids][:, None]
        offset = self.offset[ids]
        paper = self.material[ids] == PAPER_M
        rise = 1.0
        if t < 1:
            # the paper starts narrow and spreads out horizontally as it unrolls
            spread = (0.30 + 0.70 * part[:, 0]) * paper + ~paper
            rise = np.stack([spread, np.ones_like(spread), spread], axis=1)
        opened = bloom.astype(np.float32)[item][:, None]
        pos = KNOT.astype(np.float32) + offset * rise + (self.local[ids] + self.opening[ids] * opened)
        pos += sway[item] * self.bend[ids][:, None]
        if t < 1:
            pos += entry[item]
        fresh = np.zeros(len(ids), np.float32)
        if t < 1:
            # glow: a bright band at the paper's growing edge, and on tulips while they open
            edge = np.exp(-(1.25 * part[:, 0] - self.arrive[ids]) / 0.07) * smoothstep(1.0, 0.8, part[:, 0])
            inner = 0.75 * opened[:, 0] * (1.0 - opened[:, 0]) * (self.material[ids] == TULIP_M)
            fresh = GROW_GLOW * np.where(paper, edge, inner * smoothstep(1.0, 0.85, t))
        return ids, pos.astype(np.float32), opened, fresh, float(bloom[self.kind == TULIP_M].mean())


# Loose petals: one curled petal template (ROWS x COLS points) instanced many times.
# In the intro they spiral up in a vortex around the bouquet; during the loop a few
# keep falling past it. Their positions are already in camera space (no view rotation).
class Petals:
    ROWS, COLS = 13, 10

    def __init__(self):
        rng = np.random.default_rng(SEED + 3)
        n = PETAL_COUNT
        # template petal around the origin: width profile along s, cupped across u, curved lengthwise
        s, u = np.linspace(0, 1, self.ROWS)[:, None], np.linspace(-1, 1, self.COLS)[None]
        width = 0.40 * np.sin(math.pi * (0.10 + 0.82 * s)) ** 0.7
        grid = surface_grid(width * u, 0.16 * u ** 2 + 0.22 * (s - 0.5) ** 2, s - 0.5)
        self.shape = grid.reshape(-1, 3).astype(np.float32)
        self.normal = sheet_normals(grid).reshape(-1, 3).astype(np.float32)
        # creamy base to pink with pale edges, plus a brightness jitter per petal
        tone = mix(rgb(PETAL_BASE), rgb(PETAL_PINK), smoothstep(0.0, 0.35, s) * np.ones_like(u))
        tone = mix(tone, rgb(PETAL_PALE), 0.7 * np.abs(u) ** 2 * np.ones_like(s)).reshape(-1, 3)
        self.color = (tone[None] * rng.uniform(0.82, 1.05, (n, 1, 1))).reshape(-1, 3).astype(np.float32)
        # per petal: size, tumble axis, start angle, flutter phase and a whole number of
        # spins per loop (keeps the rotation seamless)
        self.size = rng.uniform(*PETAL_SIZE, n)
        self.axis = normalize(rng.normal(0, 1, (n, 3)))
        self.angle, self.drift = rng.uniform(0, TAU, (2, n))
        self.spin = rng.integers(2, 5, n)
        # vortex: shuffled launch times (every flight ends by t = 1), spiral arm (+ jitter), radius jitter
        self.launch = np.linspace(0.0, 1.0 - VORTEX_FLIGHT, n)[rng.permutation(n)]
        self.around = TAU * (np.arange(n) % VORTEX_ARMS) / VORTEX_ARMS + rng.normal(0, 0.16, n)
        self.spread = rng.uniform(0.92, 1.14, n)
        # falling loop: golden-ratio start offsets, x lanes alternating left/right and biased
        # toward the edges, and every fourth petal in front of the bouquet (the rest behind)
        self.start = (np.arange(n) * 0.618) % 1.0
        side = np.where(np.arange(n) % 2 == 0, 1.0, -1.0)
        self.home = side * rng.uniform(0.2, 1.0, n) ** 0.6 * VIEW_WIDTH * 0.52
        self.depth = np.where(np.arange(n) % 4 == 0, 2.7, -3.2)

    # Petal points at (t, phase): ids (into the petal color table), positions and normals.
    def points(self, t: float, phase: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        # all petals swirl during the intro; only the falling ones remain afterwards
        count = PETAL_COUNT if t < 1 else FALLING_PETALS
        pick = np.arange(count)
        # each petal falls from the top to the bottom exactly once per loop
        fall = (self.start[:count] + phase / TAU) % 1.0
        # side-to-side flutter (two frequencies)
        x = self.home[:count] + 0.40 * np.sin(phase + self.drift[:count]) + 0.14 * np.sin(3 * phase + self.drift[:count])
        pos = np.stack([x, 5.7 - 11.6 * fall, self.depth[:count]], axis=1)
        # fade in at the top and out at the bottom so petals don't pop when wrapping
        size = self.size[:count] * smoothstep(0.0, 0.03, fall) * smoothstep(1.0, 0.97, fall)
        angle = self.angle[:count] + self.spin[:count] * phase
        if t < 1:
            # vortex: spiral up and outward around the bouquet; built upright and then tilted
            # by CAMERA_TILT by hand, because petals skip the camera rotation
            p = np.clip((t - self.launch) / VORTEX_FLIGHT, 0.0, 1.0)
            orbit = self.around + TAU * VORTEX_TURNS * p ** 0.85
            radius = self.spread * (1.30 + 2.30 * p ** 0.75)
            tilt, height, toward = math.radians(CAMERA_TILT), -5.4 + 11.6 * p ** 1.15, radius * np.cos(orbit)
            swirl = np.stack([radius * np.sin(orbit), height * math.cos(tilt) - toward * math.sin(tilt),
                              height * math.sin(tilt) + toward * math.cos(tilt)], axis=1)
            # in the second half of the intro the falling petals blend from the vortex onto
            # their fall path, shrinking to nothing mid-blend to hide the jump
            settle = smoothstep(0.50, 1.0, t) * (pick < FALLING_PETALS)
            pos = mix(swirl, pos, settle)
            size = size * settle + self.size * smoothstep(0.0, 0.08, p) * smoothstep(1.0, 0.94, p) * (1 - settle)
            size = size * np.where(pick < FALLING_PETALS, smoothstep(0.15, 0.9, np.abs(2 * settle - 1)), 1.0)
            angle = angle + 5.0 * p
        # keep petals out of the bottom-left corner, where the HUD text sits
        size = size * (1.0 - smoothstep(0.2, -0.5, pos[:, 0]) * smoothstep(-4.0, -4.7, pos[:, 1]))
        pick = np.flatnonzero(size > 0.01)
        # Rodrigues' rotation, one matrix per petal: R = I cos + [axis]x sin + axis axis^T (1 - cos)
        axis, c, s = self.axis[pick], np.cos(angle[pick])[:, None, None], np.sin(angle[pick])[:, None, None]
        zero = np.zeros(len(pick))
        cross = np.array([[zero, -axis[:, 2], axis[:, 1]], [axis[:, 2], zero, -axis[:, 0]],
                          [-axis[:, 1], axis[:, 0], zero]]).transpose(2, 0, 1)
        spin = np.eye(3) * c + cross * s + axis[:, :, None] * axis[:, None, :] * (1 - c)
        # rotate, scale and place every petal's template points
        world = (self.shape @ spin.transpose(0, 2, 1)) * size[pick][:, None, None] + pos[pick][:, None]
        normal = self.normal @ spin.transpose(0, 2, 1)
        ids = (pick[:, None] * len(self.shape) + np.arange(len(self.shape))).ravel()
        return ids, world.reshape(-1, 3).astype(np.float32), normal.reshape(-1, 3).astype(np.float32)


# Camera, projection and shading. The screen is a grid of character cells
# (cols x rows); render() turns the 3D points into one color and one material per cell.
class Scene:
    def __init__(self, width: int, height: int, cell_w: int, cell_h: int):
        self.cell_w, self.cell_h = cell_w, cell_h
        self.cols, self.rows = math.ceil(width / cell_w), math.ceil(height / cell_h)
        self.cx, self.cy = width / 2, height / 2
        # focal length in pixels: VIEW_WIDTH world units at the origin fill the canvas width
        self.focal = width * CAMERA_DISTANCE / VIEW_WIDTH
        # sample the bouquet slightly finer than one cell's world size so no cell is left empty
        self.bouquet = Bouquet(0.97 * cell_w / self.focal * CAMERA_DISTANCE)
        self.petals = Petals()
        # bouquet points come first; petal points are indexed after them in color/material
        self.fixed = len(self.bouquet.item)
        self.color = np.concatenate([self.bouquet.color, self.petals.color])
        self.material = np.concatenate([self.bouquet.material, np.full(len(self.petals.color), PETAL_M, np.int8)])
        # precompute the points that ever reach the front at sampled loop angles and intro
        # moments (using the same phase draw() would); frames only process those
        turns = np.linspace(0, TAU, VISIBILITY_VIEWS, endpoint=False)
        self.visible = self._find_visible([(1.0, phase) for phase in turns], 0.12)
        moments = np.linspace(0.04, 1.0, INTRO_VIEWS)
        self.forming = self._find_visible([(t, TAU * (t - 1.0) * INTRO_SECONDS / LOOP_SECONDS) for t in moments], 0.22)

    # Ids of points within `slack` of the nearest depth in their cell at any of the moments.
    def _find_visible(self, moments: list[tuple[float, float]], slack: float) -> np.ndarray:
        seen = np.zeros(self.fixed, bool)
        for t, phase in moments:
            ids, pos, *_ = self.bouquet.positions(t, phase, np.arange(self.fixed))
            cell, depth, inside = self._cells(pos @ self.view(phase))
            near = self._nearest(cell[inside], depth[inside])
            seen[ids[inside & (depth <= near[cell] + slack)]] = True
        return np.flatnonzero(seen)

    # Project camera-space points to flat (row-major) cell indices, depths and an on-screen mask.
    def _cells(self, pos: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        x, y, depth = self.project(pos)
        col, row = np.floor(x / self.cell_w).astype(np.int64), np.floor(y / self.cell_h).astype(np.int64)
        inside = (col >= 0) & (col < self.cols) & (row >= 0) & (row < self.rows)
        return np.where(inside, row * self.cols + col, 0), depth, inside

    # Per-cell z-buffer: the smallest depth landing in each cell (inf where none does).
    # np.minimum.at is an unbuffered scatter, so repeated cell indices are all honoured.
    def _nearest(self, cell: np.ndarray, depth: np.ndarray) -> np.ndarray:
        near = np.full(self.rows * self.cols, np.inf, np.float32)
        np.minimum.at(near, cell, depth)
        return near

    # Camera rotation: a yaw that swings back and forth with sin(phase) (so it loops),
    # then a downward tilt. Transposed so row-vector points rotate as `pos @ view`.
    def view(self, phase: float) -> np.ndarray:
        yaw, tilt = math.radians(TURN_ANGLE) * math.sin(phase), math.radians(CAMERA_TILT)
        cy, sy, cx, sx = math.cos(yaw), math.sin(yaw), math.cos(tilt), math.sin(tilt)
        pitch = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]])
        return (pitch @ np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])).T.astype(np.float32)

    # Pinhole perspective: the camera sits on +z at CAMERA_DISTANCE looking toward -z;
    # screen y points down and CENTER_HEIGHT is the world height at the screen center.
    def project(self, pos: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        depth = CAMERA_DISTANCE - pos[..., 2]
        scale = self.focal / depth
        return self.cx + scale * pos[..., 0], self.cy - scale * (pos[..., 1] - CENTER_HEIGHT), depth

    # Render one frame into per-cell arrays: color (rows x cols x 3, 0..255), material id,
    # plus the mean tulip bloom.
    def render(self, phase: float, t: float):
        bouquet, turn = self.bouquet, self.view(phase)
        ids, pos, opened, fresh, bloom = bouquet.positions(t, phase, self.visible if t >= 1 else self.forming)
        loose_ids, loose_pos, loose_nrm = self.petals.points(t, phase)
        solid = len(ids)
        # only bouquet points are rotated; petals are already in camera space
        pos = np.concatenate([pos @ turn, loose_pos])
        ids = np.concatenate([ids, self.fixed + loose_ids])
        # petals glow faintly during the intro
        fresh = np.concatenate([fresh, np.full(len(loose_ids), 0.14 * (1.0 - smoothstep(0.6, 1.0, t)))])
        cell, depth, inside = self._cells(pos)
        total = self.rows * self.cols
        near = self._nearest(cell[inside], depth[inside])
        # keep only a thin shell of points at the front of each cell
        front = np.flatnonzero(inside & (depth <= near[cell] + 0.045))
        # `front` is sorted and bouquet points come first, so this splits bouquet / petal points
        edge = np.searchsorted(front, solid)
        held, loose = front[:edge], front[edge:] - solid
        ids, pos, cell, depth, fresh = ids[front], pos[front], cell[front], depth[front], fresh[front]
        own = ids[:edge]
        # normals blend from the bud to the open shape with the bloom, then rotate with the camera
        nrm = (bouquet.nrm[own] + (bouquet.nrm_open[own] - bouquet.nrm[own]) * opened[held]) @ turn
        shade = self._shade(ids, pos, normalize(np.concatenate([nrm, loose_nrm[loose]])), phase)
        shade = shade + rgb(GLOW_COLOR) * fresh[:, None]
        # average the shaded colors of all front points in each cell (weighted bincount)
        count = np.maximum(np.bincount(cell, minlength=total), 1)
        color = np.stack([np.bincount(cell, shade[:, k], minlength=total) / count for k in range(3)], axis=1)
        # each cell takes the material of its nearest point
        material = np.zeros(total, np.int64)
        first = depth == near[cell]
        material[cell[first]] = self.material[ids[first]]
        shape = (self.rows, self.cols)
        near = near.reshape(shape)
        color = color.reshape(*shape, 3) * self._contact(near, material.reshape(shape) == PETAL_M)[..., None] * BRIGHTNESS
        # fade in from 55% brightness during the intro
        color *= 0.55 + 0.45 * smoothstep(0.0, 0.7, t)
        # where a channel exceeds 255, scale the whole color down instead of clipping (keeps the hue)
        color *= 255.0 / np.maximum(color.max(axis=2, keepdims=True), 255.0)
        return np.clip(color, 0, 255), material.reshape(shape), bloom

    # Shade camera-space points: wrapped diffuse and specular from KEY_LIGHT, light shining
    # through thin petals/leaves, and drifting bands of warm sun vs. cooler shade.
    def _shade(self, ids: np.ndarray, pos: np.ndarray, nrm: np.ndarray, phase: float) -> np.ndarray:
        view = normalize(np.array([0.0, 0.0, CAMERA_DISTANCE], np.float32) - pos)
        facing = np.einsum("ij,ij->i", nrm, view)
        # surfaces are two-sided: flip normals that point away from the camera
        nrm = nrm * np.where(facing < 0, -1.0, 1.0)[:, None]
        # "wrapped" Lambert: light reaches a little past the terminator for a softer look
        diffuse = np.maximum((nrm @ KEY_LIGHT + 0.30) / 1.30, 0.0)
        # Blinn-Phong specular via the half vector between light and view
        mirror = np.maximum(np.einsum("ij,ij->i", nrm, normalize(KEY_LIGHT + view)), 0.0)
        material = self.material[ids]
        # per-material specular strength and ambient level, indexed by material id
        shine = np.array([0, 0.10, 0.08, 0.12, 0.05, 0.08, 0.40, 0.10])[material]
        ambient = np.array([0, 0.50, 0.42, 0.36, 0.66, 0.42, 0.50, 0.60])[material]
        # dappled sunlight: soft diagonal stripes that slide back and forth with the phase
        across = pos[:, 0] * 0.80 + pos[:, 1] * 0.60 - pos[:, 2] * 0.25 + SUN_DRIFT * math.sin(phase)
        sun = smoothstep(-0.35, 0.35, np.sin(across * 1.55 + 0.9) + 0.45)
        # translucency: key light hitting the back of petals and leaves shows through
        through = np.maximum(-(nrm @ KEY_LIGHT), 0.0) * np.isin(material, (TULIP_M, PETAL_M, LEAF_M))
        light = (ambient + (1.12 - ambient) * diffuse + TRANSLUCENCY * through) * (1.0 - SUN_SHADOW * (1.0 - sun))
        color = self.color[ids] * light[:, None] * mix(rgb(SHADE_COLOR), rgb(SUN_COLOR), sun) / 255.0
        # specular highlights only where the sun falls
        return color + (255.0 * shine * sun * mirror ** 20)[:, None]

    # Screen-space contact shading on the cell depth buffer: darken cells that lie deeper
    # than their blurred surroundings (cheap ambient occlusion) and cells just behind a
    # neighbour's silhouette (outlines). Petal cells are left untouched.
    def _contact(self, near: np.ndarray, loose: np.ndarray) -> np.ndarray:
        # empty and petal cells count as far away
        filled = np.where(np.isfinite(near) & ~loose, near, 99.0)
        padded = np.pad(filled, 1, constant_values=99.0)
        # nearest depth among the 4 neighbours
        closest = np.minimum.reduce([padded[:-2, 1:-1], padded[2:, 1:-1], padded[1:-1, :-2], padded[1:-1, 2:]])
        depth = np.minimum(filled, CAMERA_DISTANCE + 3.0)
        # blur radius ~0.16 world units in cells; the vertical radius accounts for the cell aspect
        radius = max(2, round(0.16 / VIEW_WIDTH * self.cols))
        around = box_blur(box_blur(depth, radius, 1), max(1, round(radius * self.cell_w / self.cell_h)), 0)
        soft = 1.0 - OCCLUSION * smoothstep(0.02, 0.85, depth - around)
        return np.where(loose, 1.0, soft * (1.0 - OUTLINE * smoothstep(0.06, 0.35, filled - closest)))


# First installed font from FONT_NAMES (pygame's default font if none is found).
def load_font(size: int, bold: bool = False) -> pygame.font.Font:
    return pygame.font.Font(pygame.font.match_font(FONT_NAMES, bold=bold), size)


# Turns Scene output into pixels: picks a glyph per cell, stamps glyph bitmaps from a
# pre-rendered atlas, tints them with the cell colors and composites them over the
# light-ray background, then adds dust and the HUD. Each Painter owns a Scene sized to
# its own character grid, so it is rebuilt when the output size changes.
class Painter:
    def __init__(self, width: int, height: int):
        # scale relative to the 1080-wide base layout
        self.k = width / WIDTH
        self.size = (width, height)
        self.canvas = pygame.Surface(self.size, 0, 32)
        size = max(8, round(CHAR_SIZE * self.k))
        font = load_font(size, BOLD)
        # a cell is one monospace character: the width of "0" by the line height
        self.cell_w = font.size("0")[0]
        self.cell_h = max(1, round(size * LINE_HEIGHT))
        self.hud_font = load_font(max(11, round(HUD_SIZE * self.k)))
        self.scene = Scene(width, height, self.cell_w, self.cell_h)
        # the cell grid may overhang the canvas by part of a cell; it is clipped when blitted
        self.grid_size = (self.scene.cols * self.cell_w, self.scene.rows * self.cell_h)
        self.mask = pygame.Surface(self.grid_size, 0, 32)
        self._build_atlas(font)
        rng = np.random.default_rng(SEED + 1)
        # low-resolution noise added to the background to break up gradient banding
        self.grain = rng.random((108, 192, 1))
        # background maps, indexed (x, y) like pygame surfaces with aspect-correct coordinates:
        # angle and falloff around a light source off the top-left corner, and a soft halo
        # behind the bouquet
        x, y = np.meshgrid(np.linspace(0, 1, 108), np.linspace(0, HEIGHT / WIDTH, 192), indexing="ij")
        self.ray_map = (np.arctan2(y + 0.20, x + 0.25), smoothstep(2.0, 0.25, np.hypot(x + 0.25, y + 0.20)),
                        np.exp(-((x - 0.5) ** 2 / 0.16 + (y - 0.72) ** 2 / 0.30)))
        # dust motes: x, y, sway phase, twinkle phase/glyph; speed = whole rises per loop
        self.dust = rng.random((DUST_COUNT, 4))
        self.dust_speed = rng.integers(1, 3, DUST_COUNT)
        dust_font = load_font(max(8, round(DUST_SIZE * self.k)))
        self.dust_glyphs = [dust_font.render(ch, True, DUST_COLOR).convert_alpha() for ch in ".+*"]

    # Pre-render every character used in TOKENS into a cell-sized grayscale bitmap packed as
    # 0xRRGGBB, and store each token string as a padded array of atlas indices.
    def _build_atlas(self, font: pygame.font.Font) -> None:
        chars = sorted(set("".join(t for group in TOKENS for t in group)))
        self.blank = chars.index(" ")
        self.atlas = np.zeros((len(chars), self.cell_w, self.cell_h), np.uint32)
        for i, ch in enumerate(chars):
            cell = pygame.Surface((self.cell_w, self.cell_h), 0, 32)
            glyph = font.render(ch, True, (255, 255, 255))
            cell.blit(glyph, (0, (self.cell_h - glyph.get_height()) // 2))
            ink = pygame.surfarray.array3d(cell)[:, :, 0] / 255.0
            # CELL_FILL lifts the cell background, so each cell reads as a colored block with brighter ink
            gray = np.rint(255 * (CELL_FILL + (1 - CELL_FILL) * ink)).astype(np.uint32)
            # copy the gray byte into R, G and B
            self.atlas[i] = gray * 0x010101
        flat = [t for group in TOKENS for t in group]
        self.token_len = np.array([len(t) for t in flat])
        self.tokens = np.zeros((len(flat), max(self.token_len)), np.int64)
        for i, text in enumerate(flat):
            self.tokens[i, :len(text)] = [chars.index(c) for c in text]

    # Render the frame `seconds` after the start (the intro first, then the endless loop).
    def draw(self, seconds: float) -> pygame.Surface:
        # phase is negative during the intro and 0 when the loop starts; t is intro progress
        phase = TAU * (seconds - INTRO_SECONDS) / LOOP_SECONDS
        t = seconds / INTRO_SECONDS if INTRO_SECONDS > 0 else 1.0
        color, material, bloom = self.scene.render(phase, min(t, 1.0))
        rows, cols = np.indices(material.shape)
        # luminance picks the dark / mid / bright token of each cell's material
        light = color @ np.array([0.30, 0.59, 0.11])
        token = material * 3 + (light > 52).astype(int) + (light > 118)
        # walk through the token's characters along each row, shifted by 5 per row so the
        # text doesn't line up in columns
        char = self.tokens[token, (cols + 5 * rows) % self.token_len[token]]
        char[light < 6] = self.blank

        # stamp glyph bitmaps: (cols, rows, cw, ch) -> (cols, cw, rows, ch) -> one pixel array
        pixels = self.atlas[char.T].transpose(0, 2, 1, 3).reshape(self.grid_size)
        pygame.surfarray.blit_array(self.mask, pixels)
        # one pixel per cell, scaled up (nearest neighbour) and multiplied into the glyphs to color them
        tint = pygame.surfarray.make_surface(color.astype(np.uint8).transpose(1, 0, 2))
        tint = pygame.transform.scale(tint, self.grid_size).convert(self.mask)
        self.mask.blit(tint, (0, 0), special_flags=pygame.BLEND_RGB_MULT)
        self._draw_rays(phase, min(t, 1.0))
        # "lighten" blend: black empty cells let the rays behind show through
        self.canvas.blit(self.mask, (0, 0), special_flags=pygame.BLEND_RGB_MAX)
        self._draw_dust(phase, min(t, 1.0), material)
        self._draw_hud(bloom, int((char != self.blank).sum()))
        return self.canvas

    # Background: warm light shafts fanning from the top-left plus a halo behind the bouquet,
    # computed at low resolution and smooth-scaled onto the canvas (fades in during the intro).
    def _draw_rays(self, phase: float, t: float) -> None:
        angle, fade, halo = self.ray_map
        # two angular frequencies that wobble with the phase give slowly shifting shafts
        shafts = 0.5 + 0.28 * np.sin(angle * 23 + 0.9 * np.sin(phase)) + 0.22 * np.sin(angle * 41 - 1.3 * np.sin(phase + 1.0))
        beams = np.clip(shafts, 0, 1) ** 2 * fade
        glow = RAY_LIGHT * float(smoothstep(0.15, 0.95, t)) * (0.75 * beams + 0.55 * halo)
        color = np.maximum(glow[..., None] * rgb(RAY_COLOR), rgb(BACKGROUND)) + self.grain
        small = pygame.surfarray.make_surface(np.clip(color, 0, 255).astype(np.uint8)).convert(self.canvas)
        pygame.transform.smoothscale(small, self.size, self.canvas)

    # Twinkling dust motes rising through the empty background (never drawn over the bouquet).
    def _draw_dust(self, phase: float, t: float, material: np.ndarray) -> None:
        turn = phase / TAU
        for (x, y, offset, glow), speed in zip(self.dust, self.dust_speed):
            # rises `speed` times per loop, wrapping from the top back to the bottom
            at = (y - speed * turn) % 1.0
            px = (x + 0.02 * math.sin(phase + TAU * offset)) * self.size[0]
            py = at * self.size[1]
            row, col = int(py // self.cell_h), int(px // self.cell_w)
            if not (0 <= row < material.shape[0] and 0 <= col < material.shape[1]) or material[row, col]:
                continue
            # twinkle, faded near the top/bottom edges and in during the intro
            shine = (0.5 + 0.5 * math.sin(3 * phase + TAU * glow)) ** 2 * math.sin(math.pi * at)
            glyph = self.dust_glyphs[int(glow * 3)]
            glyph.set_alpha(int(255 * shine * smoothstep(0.3, 1.0, t)))
            self.canvas.blit(glyph, glyph.get_rect(center=(round(px), round(py))))

    # Bottom-left text: username, tulip count with the mean bloom, and how many glyphs were drawn.
    def _draw_hud(self, bloom: float, letters: int) -> None:
        font, margin = self.hud_font, round(HUD_MARGIN * self.k)
        line = round(font.get_linesize() * 1.25)
        lines = ((USERNAME, HUD_COLOR),
                 (f"tulips {len(TULIPS)}   bloom {bloom:4.0%}", HUD_DIM),
                 (f"letters {letters:,}", HUD_DIM))
        top = self.size[1] - margin - line * len(lines)
        for i, (s, color) in enumerate(lines):
            self.canvas.blit(font.render(s, True, color), (margin, top + i * line))


# Writes the intro plus one full loop (a clip that loops seamlessly) to MP4 through
# imageio's ffmpeg plugin, rendering at exact frame times rather than real time.
# Output: <project>/video/<script name>.mp4 (social) or <script name>_lossless.mp4.
class Exporter:
    # mode -> (codec, pixel format, extra ffmpeg args): true-lossless RGB, or widely
    # playable yuv420p H.264 with "faststart" for web/social uploads
    MODES = {
        "lossless": ("libx264rgb", "rgb24", ["-qp", "0", "-preset", "veryfast"]),
        "social": ("libx264", "yuv420p",
                   ["-crf", "20", "-preset", "medium", "-movflags", "+faststart"]),
    }

    def __init__(self, mode: str):
        # optional dependency, only needed for export
        import imageio.v2 as imageio
        codec, pixfmt, params = self.MODES[mode]
        self.total = round((INTRO_SECONDS + LOOP_SECONDS) * FPS)
        self.index = 0
        script = Path(__file__).resolve()
        suffix = "" if mode == "social" else f"_{mode}"
        folder = script.parents[1] / VIDEO_FOLDER
        folder.mkdir(exist_ok=True)
        self.path = folder / f"{script.stem}{suffix}.mp4"
        # write to a .part file and rename at the end, so a finished video only appears when complete
        self.temp = self.path.with_suffix(".part.mp4")
        # macro_block_size=2 stops imageio from resizing frames to multiples of 16 (sizes are even)
        self.writer = imageio.get_writer(str(self.temp), fps=FPS, codec=codec, quality=None,
                                         pixelformat=pixfmt, macro_block_size=2,
                                         ffmpeg_params=params)

    # Render and append the next frame; returns True once the last frame is written and saved.
    def step(self, painter: Painter) -> bool:
        canvas = painter.draw(self.index / FPS)
        # pygame arrays are (width, height, 3); video frames are (height, width, 3)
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


# Create an Exporter, or print a hint (in Turkish) and return None when imageio/ffmpeg
# is missing or the output can't be opened.
def start_export(mode: str) -> Exporter | None:
    try:
        return Exporter(mode)
    except ImportError:
        print('Video kaydı için: py -m pip install "imageio[ffmpeg]"')
    except (OSError, RuntimeError) as err:
        print(f"Kayıt başlatılamadı: {err}")
    return None


# Open a resizable window with the canvas aspect ratio, shrunk to fit the desktop if needed.
def open_window(width: int, height: int) -> pygame.Surface:
    desk_w, desk_h = pygame.display.get_desktop_sizes()[0]
    fit = min(1.0, desk_w * 0.95 / width, desk_h * 0.88 / height)
    return pygame.display.set_mode((round(width * fit), round(height * fit)), pygame.RESIZABLE)


# Largest size with the canvas aspect ratio that fits the current window (with a minimum).
def fit_size(window: pygame.Surface, width: int, height: int) -> tuple[int, int]:
    w, h = window.get_size()
    fit = min(w / width, h / height)
    return max(160, round(width * fit)), max(284, round(height * fit))


# Scale the canvas if needed and center it (letterboxed) in the window.
def present(window: pygame.Surface, canvas: pygame.Surface, size: tuple[int, int]) -> None:
    if canvas.get_size() != size:
        canvas = pygame.transform.smoothscale(canvas, size)
    w, h = window.get_size()
    window.fill(BACKGROUND)
    window.blit(canvas, ((w - size[0]) // 2, (h - size[1]) // 2))
    pygame.display.flip()


# Interactive window. The on-screen Painter renders at window size for speed (rebuilt on
# resize); recording uses a separate full-size Painter. Keys while not recording: Space
# pause, R restart, S record lossless, Shift+S record social. Esc cancels a recording,
# otherwise it quits. Window-title status messages are in Turkish.
def run_interactive(width: int, height: int) -> None:
    window = open_window(width, height)
    title = Path(__file__).name
    pygame.display.set_caption(title)
    painter = Painter(*fit_size(window, width, height))
    export_painter: Painter | None = None
    clock = pygame.time.Clock()
    seconds, paused = 0.0, False
    exporter: Exporter | None = None
    # reset the clock so the first frame's dt ignores the setup time
    clock.tick()

    while True:
        for event in pygame.event.get():
            # Esc quits only when not recording; during a recording it cancels it instead
            escape = event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE
            if event.type == pygame.QUIT or (escape and exporter is None):
                if exporter:
                    exporter.cancel()
                return
            if event.type != pygame.KEYDOWN:
                continue
            if escape:
                exporter.cancel()
                exporter = None
                pygame.display.set_caption(f"{title} - kayıt iptal edildi")
            elif exporter is None:
                if event.key == pygame.K_SPACE:
                    paused = not paused
                elif event.key == pygame.K_r:
                    seconds = 0.0
                elif event.key == pygame.K_s:
                    exporter = start_export("social" if event.mod & pygame.KMOD_SHIFT else "lossless")
                    if exporter is None:
                        pygame.display.set_caption(f"{title} - kayıt başlatılamadı (terminale bakın)")

        size = fit_size(window, width, height)
        if exporter:
            # recording: render one full-size frame per iteration (as fast as possible) and preview it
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

        # cap dt so a stall (e.g. dragging the window) doesn't jump the animation ahead
        dt = min(clock.tick(FPS) / 1000.0, 0.1)
        if not paused:
            seconds += dt
        if painter.size != size:
            # window resized: rebuild (the point density depends on the cell grid)
            painter = Painter(*size)
        canvas = painter.draw(seconds)
        present(window, canvas, size)


# Headless export (--export): render every frame with a progress counter, then exit.
# A hidden 1x1 display is still needed for pygame's convert() calls.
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
        # also on Ctrl+C: delete the partial file before re-raising
        exporter.cancel()
        raise
    print(f"\nKaydedildi: {exporter.path}")


# Parse the CLI (help texts are Turkish: "pink tulip bouquet at sunset", --scale "canvas
# scale (2 = 4K)", --export "record the full loop and exit") and start the window or export.
def main() -> None:
    parser = argparse.ArgumentParser(description="Gün batımında pembe lale buketi")
    parser.add_argument("--scale", type=float, default=VIDEO_SCALE, help="tuval ölçeği (2 = 4K)")
    parser.add_argument("--export", choices=tuple(Exporter.MODES), help="tam döngüyü kaydet ve çık")
    args = parser.parse_args()
    if not 0.2 <= args.scale <= 4.0:
        parser.error("--scale 0.2 ile 4 arasında olmalı")
    # round the canvas to even dimensions (required by H.264 with yuv420p)
    width, height = (2 * round(v * args.scale / 2) for v in (WIDTH, HEIGHT))

    # render at native resolution on high-DPI Windows displays instead of being upscaled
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
