#!/usr/bin/env python3
"""Cragspire: an original castle pen holder, built as one printable solid.

Units are millimetres, Z is up and the front faces -Y. Angles are degrees
round the cup, with 270 at the front.

    pip install -r requirements.txt
    python build.py                 # writes ./out/cragspire.stl
"""
import argparse
import base64
import json
from pathlib import Path

import numpy as np
import trimesh
from manifold3d import CrossSection, Manifold, OpType
from PIL import Image, ImageDraw
from scipy.ndimage import gaussian_filter, map_coordinates

SIZE = (110.0, 115.0, 150.0)
BORE, WALL, FLOOR, RIM = 33.0, 36.2, 10.0, 104.0  # cup radius, outer radius, inside floor, lip
rng = np.random.default_rng(8)


# ---------------------------------------------------------------- primitives
def union(solids):
    return Manifold.batch_boolean(list(solids), OpType.Add)


def polar(r, deg, z=0.0):
    a = np.radians(deg)
    return np.array([r * np.cos(a), r * np.sin(a), z])


def cyl(p, r, z0, z1, r1=None, seg=48):
    return Manifold.cylinder(z1 - z0, r, r if r1 is None else r1, seg).translate((p[0], p[1], z0))


def ball(p, r, seg=20):
    return Manifold.sphere(r, seg).translate(tuple(p))


def lathe(p, profile, seg=48):
    """Revolve (r, z) points, bottom to top, about a vertical axis at p."""
    pts = [(0, profile[0][1])] + [(max(r, 0), z) for r, z in profile] + [(0, profile[-1][1])]
    return Manifold.revolve(CrossSection([pts]), seg).translate((p[0], p[1], 0))


def sector(r0, r1, a0, a1, z0, z1):
    n = max(2, int(abs(a1 - a0) / 2.5) + 1)
    a = np.radians(np.linspace(a0, a1, n))
    outer, inner = np.c_[np.cos(a), np.sin(a)] * r1, np.c_[np.cos(a), np.sin(a)][::-1] * r0
    return Manifold.extrude(CrossSection([np.vstack([outer, inner])]), z1 - z0).translate((0, 0, z0))


def plate(outline, y0, y1):
    """Extrude an (x, z) outline along Y."""
    cs = outline if isinstance(outline, CrossSection) else CrossSection([outline])
    return Manifold.extrude(cs, y1 - y0).rotate((90, 0, 0)).translate((0, y1, 0))


def face(m, r, deg, z=0.0, centre=(0, 0)):
    """Mount something modelled facing -Y onto a wall of radius r at an angle."""
    p = polar(r, deg, z)
    return m.rotate((0, 0, deg + 90)).translate((p[0] + centre[0], p[1] + centre[1], z))


def arch(w, h):
    """A pointed gothic arch outline, sitting on z = 0."""
    s = max(h - 0.866 * w, 0.01)
    a = np.radians(np.linspace(0, 60, 9))
    right = np.c_[-w / 2 + w * np.cos(a), s + w * np.sin(a)]
    left = np.c_[-right[::-1, 0], right[::-1, 1]][1:]
    return CrossSection([np.vstack([[-w / 2, 0], [w / 2, 0], right, left])])


def joints(r, z0, z1, course=4.4, length=7.5, depth=0.45, gap=0.55, keep=0.72):
    """Mortar lines for a round wall: what to carve away."""
    out, n = [], max(6, round(2 * np.pi * r / length))
    for i, z in enumerate(np.arange(z0, z1, course)):
        out.append(cyl((0, 0), r + 2, z, z + gap, seg=96) - cyl((0, 0), r - depth, z - 1, z + 2, seg=96))
        for k in range(n):
            if rng.random() < keep:
                bar = Manifold.cube((gap, depth + 2, course), True)
                a = 360 * (k + 0.5 * (i % 2) + rng.uniform(-0.12, 0.12)) / n
                out.append(face(bar.translate((0, depth - (depth + 2) / 2, course / 2)), r, a, z))
    return union(out)


def window(w, h, mullion=False, depth=1.4, proud=0.7):
    """A recessed lancet and its raised surround: (carve, add)."""
    carve = plate(arch(w, h), -3, depth)
    surround = arch(w + 1.8, h + 0.9) - arch(w, h)
    sill = Manifold.batch_hull([Manifold.cube((w + 2.6, 0.02, z), True).translate((0, y, -z / 2 + 0.2))
                                for y, z in ((1.0, 2.6), (-1.1, 0.9))])
    add = [plate(surround, -proud, depth), sill]
    if mullion:
        add.append(Manifold.cube((0.9, depth, h * 0.93), True).translate((0, depth / 2 + 0.1, h * 0.465)))
        add.append(plate(arch(w, h) ^ CrossSection.square((w, 0.9), True).translate((0, h * 0.55)), 0.1, depth))
    return carve, union(add)


def roof(p, r, z0, z1, curve=1.22, tiers=None, seg=48, ball_r=1.3):
    """A swept spire with shingle courses, self-supporting eaves and a ball."""
    tiers = tiers or max(5, int((z1 - z0) / 2.6))
    top = z1 - 2 * ball_r
    prof, t = [(r - 1.9, z0 - 1.9)], np.linspace(0, 1, tiers + 1)
    rad = np.maximum(r * (1 - t) ** curve, 0.75)
    for k in range(tiers):
        prof += [(rad[k] + 0.35, z0 + (top - z0) * t[k]), (rad[k + 1], z0 + (top - z0) * t[k + 1])]
    return union([lathe(p, prof, seg), cyl(p, 0.75, top - 1, top + ball_r), ball((p[0], p[1], z1 - ball_r), ball_r)])


def merlons(p, r0, r1, z0, z1, n, fill=0.58, phase=0.0):
    step = 360 / n
    one = [sector(r0, r1, k * step + phase - fill * step / 2, k * step + phase + fill * step / 2, z0 - 0.3, z1) for k in range(n)]
    return union(one).translate((p[0], p[1], 0))


def tower(p, r, z0, z1, tip, eave=1.7, windows=(), seg=48, course=4.0, z_brick=None, curve=1.22):
    """Round tower with mortar lines, a string course, lancets and a spire."""
    body = cyl(p, r, z0, z1, seg=seg)
    cut = [joints(r, z_brick or z0, z1 - 3, course, 5.0).translate((p[0], p[1], 0))]
    add = [lathe(p, [(r - 0.2, z1 - 4.6), (r + 0.8, z1 - 3.6), (r + 0.8, z1 - 2.8), (r - 0.2, z1 - 2.2)], seg)]
    for deg, z, w, h in windows:
        c, a = window(w, h, depth=1.2)
        cut.append(face(c, r, deg, z, p))
        add.append(face(a, r, deg, z, p))
    return union([body - union(cut), *add, roof(p, r + eave, z1, tip, curve, seg=seg)])


# ------------------------------------------------------------------- terrain
def crag():
    """Broken strata: low at the front for the viaduct, a high shelf behind."""
    def stratum(z0, z1, k, n, rough=0.09):
        a = np.linspace(0, 360, n, endpoint=False) + rng.uniform(-0.32, 0.32, n) * 360 / n
        f = k * rng.uniform(1 - rough, 1.0, n)
        if z0 == 0:  # touch the full footprint on all four sides
            a, f = np.r_[a, 0, 90, 180, 270], np.r_[f, 1, 1, 1, 1]
            order = np.argsort(a % 360)
            a, f = a[order], f[order]
        pts = np.c_[55.0 * f * np.cos(np.radians(a)), 57.5 * f * np.sin(np.radians(a))]
        slab = Manifold.extrude(CrossSection([pts]), z1 - z0, 0, 0, (0.955, 0.955)).translate((0, 0, z0))
        if z0 < 2:
            return slab
        drop = min(z0, 6.0)  # sloped underside, so ledges print without support
        k = 1 - drop / 58
        return slab + Manifold.extrude(CrossSection([pts * k]), drop, 0, 0, (1 / k, 1 / k)).translate((0, 0, z0 - drop))
    low = [stratum(0, 3.4, 1.0, 26, 0.05), stratum(2, 5.6, 0.965, 24, 0.05)]
    high = [stratum(4, 9, 0.99, 25), stratum(8, 14, 0.96, 22), stratum(13, 18.5, 0.93, 21), stratum(17.5, 23, 0.90, 20), stratum(22, 26.5, 0.89, 19)]
    shelf = union(high) ^ sector(0, 80, 8, 203, 0, 40)
    rocks = []
    for deg in np.r_[np.arange(10, 202, 6.0), np.arange(205, 368, 6.5)]:
        back = deg < 203
        for _ in range(2 if back else 1):
            s = rng.uniform(3.4, 7.0) if back else rng.uniform(2.6, 4.6)
            q = rng.normal(size=(11, 3))
            q = q / np.linalg.norm(q, axis=1, keepdims=True) * s * [1, 1, 1.15]
            z = rng.uniform(0, 19) if back else rng.uniform(0.5, 2.5)
            if 170 < deg < 192:
                z *= 0.25  # keep the chapel door clear
            r = (56.0 - 0.40 * z if back else 54.5) - s * 0.45
            turn = deg + rng.uniform(-4, 4)
            root = [polar(r - 6, turn, z - 1.6 * s - 5), polar(r - 1, turn, min(0, z - 9))]
            rocks.append(Manifold.hull_points(np.vstack([q + polar(r, turn, z), root])))
    return union(low + [shelf] + rocks)


def pine(p, h, r):
    neck, z = 1.2, p[2] + 1.4
    prof = [(neck, p[2] - 12), (neck, z)]
    for k in range(3):
        rim = r * (1 - 0.24 * k)
        top = z + (rim - neck) * 1.1  # undersides stay steeper than 45 degrees
        neck, z = rim * 0.55, top + h * 0.2
        prof += [(rim, top), (neck, z)]
    prof += [(0.5, p[2] + h)]
    return lathe(p, prof, 9)


# -------------------------------------------------------------------- castle
RAMP = (207.0, 340.0, 8.0, 32.0)  # start angle, end angle, start height, end height
STEPS = 30


def ramp_height(deg):
    a0, a1, h0, h1 = RAMP
    return h0 + (h1 - h0) * np.clip((deg - a0) / (a1 - a0), 0, 1)


def viaduct():
    a0, a1, h0, h1 = RAMP
    da, outer = (a1 - a0) / STEPS, 50.2
    steps, parapet = [], []
    for k in range(STEPS):
        lo, hi = a0 + k * da, a0 + (k + 1) * da + 0.05
        h = h0 + (h1 - h0) * (k + 1) / STEPS
        steps.append(sector(30, outer, lo, hi, 0, h))
        parapet.append(sector(outer - 2.2, outer, lo, hi, h - 1, h + 2.6))
        if k % 2 == 0:
            parapet.append(sector(outer - 2.2, outer, lo + da * 0.35, hi + da * 0.35, h, h + 5.0))
    court = [sector(30, outer, a1, 377, 0, h1), sector(outer - 2.2, outer, a1, 377, h1 - 1, h1 + 3.4)]
    court += [sector(outer - 2.2, outer, a, a + 4.4, h1, h1 + 5.6) for a in (357.5, 365, 372.4)]
    body = union(steps + parapet + court) - joints(outer, 5, 40, 4.0, 6.4)

    # Blind arches that grow with the climb.
    cut, add = [], []
    for deg in np.arange(238, 336, 15.4):
        h = ramp_height(deg - 5) - 6.2
        cut.append(face(plate(arch(8.2, h), -4, 4.2), outer, deg, 4.0))
        add.append(face(plate(arch(10.2, h + 1.0) - arch(8.2, h), -0.7, 3), outer, deg, 4.0))
        add.append(face(Manifold.batch_hull([plate([(-5.4, 0.6), (5.4, 0.6), (4.6, 2.2), (-4.6, 2.2)], -1.2, 3)]), outer, deg, 2.6))
    posts = []
    for r in (39.8, 49.6):
        p = polar(r, a0 - 1.0)
        posts += [cyl(p, 2.5, 0, h0 + 7, seg=8), cyl(p, 2.5, h0 + 7, h0 + 8, 3.3, 8), cyl(p, 3.3, h0 + 8, h0 + 9, seg=8),
                  cyl(p, 3.3, h0 + 9, h0 + 10.6, 1.4, 8), ball((*p[:2], h0 + 11.8), 1.9)]
    return union([body - union(cut)] + add + posts)


def gatehouse():
    """Twin towers and an arch across the top of the ramp."""
    deg = 345.0
    outer, inner = polar(49.4, deg), polar(38.6, deg)
    wall = Manifold.cube((13, 5, 58)).translate((0, -2.5, 0))
    wall = wall + union([Manifold.cube((2.1, 5, 4.4)).translate((x, -2.5, 57)) for x in (3.2, 6.8)])
    passage = Manifold.extrude(arch(5.6, 14.5), 12).rotate((90, 0, 0)).translate((5.4, 6, 32))
    hood = Manifold.extrude(arch(7.4, 15.4) - arch(5.6, 14.5), 6.6).rotate((90, 0, 0)).translate((5.4, 3.3, 32))
    shield = plate([(-1.9, 4.6), (-1.9, 1.8), (0, 0), (1.9, 1.8), (1.9, 4.6)], -3.4, 3.4).translate((5.4, 0, 50))
    place = lambda m: m.rotate((0, 0, deg)).translate(tuple(inner))
    return union([
        place((wall - passage) + hood + shield),
        tower(outer, 4.9, 0, 62, 85, windows=[(345, 44, 2.4, 9), (255, 44, 2.4, 9), (300, 14, 2.2, 8), (75, 44, 2.4, 9)], z_brick=6),
        tower(inner, 4.4, 20, 72, 96, windows=[(280, 56, 2.2, 9), (10, 56, 2.2, 9)], z_brick=33),
    ])


def keep():
    """The cup: buttressed wall, rose window and corbelled battlements."""
    body = cyl((0, 0), WALL, 0, RIM - 6, seg=144)
    cut, add = [joints(WALL, 9, RIM - 13)], []

    def put(pair, deg, z):
        cut.append(face(pair[0], WALL, deg, z))
        add.append(face(pair[1], WALL, deg, z))

    # Rose window over a tall traceried light.
    ring = lambda R, w, p=(0, 0): (CrossSection.circle(R, 40) - CrossSection.circle(R - w, 40)).translate(p)
    tracery = ring(3.0, 0.9)
    for k in range(8):
        a = np.pi * k / 4
        tracery = tracery + ring(2.35, 0.8, (5.5 * np.cos(a), 5.5 * np.sin(a)))
        spoke = CrossSection.square((5.4, 0.8), True).translate((5.4, 0)).rotate(45 * k + 22.5)
        tracery = tracery + spoke
    tracery = tracery ^ CrossSection.circle(8.2, 48)
    put((plate(CrossSection.circle(8.0, 64), -4, 1.9),
         plate(ring(9.7, 1.8), -0.8, 3) + plate(tracery, 0.4, 2.2)), 270, 81)
    lights = arch(3.7, 25).translate((-4.4, 0)) + arch(3.7, 29).translate((0, 0)) + arch(3.7, 25).translate((4.4, 0))
    put((plate(lights, -3, 1.9), plate(arch(15.6, 37.5) - arch(13.6, 36), -0.9, 2)), 270, 29)
    add.append(face(Manifold.batch_hull([Manifold.cube((17, 0.02, z), True).translate((0, y, -z / 2 + 0.2))
                                         for y, z in ((1, 4.2), (-2.0, 1.2))]), WALL, 270, 29))

    for deg in (238, 324, 16, 62, 90, 118, 183):
        put(window(5.4, 19, True), deg, 66)
    for deg in (62, 90, 118, 308):
        put(window(4.4, 14), deg, 40)

    # The keep door opens on the courtyard behind the gate.
    door = plate(arch(7, 13.6), 0.7, 1.6) - union([plate([(x, 0), (x + 0.5, 0), (x + 0.5, 20), (x, 20)], 0, 1.1) for x in (-2.0, -0.25, 1.5)])
    put((plate(arch(7, 13.6), -3, 1.6), plate(arch(9.6, 15.2) - arch(7, 13.6), -1.1, 2) + door), 4, 32)

    # Two-stage buttresses with sloped weatherings.
    for deg in (249, 291, 334, 76, 104, 132, 196):
        prof = [(2, 0), (-3.4, 0), (-3.4, 52), (-1.6, 57), (-1.6, 84), (0.6, 89), (2, 89)]
        side = Manifold.extrude(CrossSection([prof[::-1]]), 4.2).translate((0, 0, -2.1))  # x is outward
        add.append(face(side.rotate((90, 0, 0)).rotate((0, 0, 90)), WALL, deg))

    # Corbels, then a flared parapet; the lip inside stays smooth for pens.
    corbel = Manifold.hull_points(np.array([(x, y, z) for x in (-0.95, 0.95) for y, z in ((1, 88.8), (1, 95), (-2.6, 93.6), (-2.6, 95), (0, 89.6))]))
    add += [face(corbel, WALL, k * 9.0) for k in range(40)]
    add.append(lathe((0, 0), [(WALL - 0.5, 91.8), (39.2, 95), (39.2, 96.4), (38.6, 97), (38.6, RIM - 0.6), (39.2, RIM), (WALL - 0.5, RIM)], 144))
    add.append(cyl((0, 0), WALL, RIM - 8, RIM, seg=144))
    add.append(merlons((0, 0), WALL, 39.2, RIM, RIM + 5.6, 24, phase=7.5))
    return union([body - union(cut)] + add)


def great_tower():
    p, r = polar(44.8, 155), 9.4
    seen = (155, 215, 95)
    cut = [joints(r, 32, 98, 4.2, 5.6).translate((p[0], p[1], 0)), joints(r + 1.6, 4, 23, 4.8, 7.0).translate((p[0], p[1], 0))]
    add = []
    for deg, z in [(d, z) for d in seen for z in (40, 74)]:
        c, a = window(3.4, 15)
        cut.append(face(c, r, deg, z, p))
        add.append(face(a, r, deg, z, p))
    shaft = lathe(p, [(r + 1.6, 0), (r + 1.6, 24), (r, 30), (r, 104)])
    gallery = lathe(p, [(r - 0.5, 98.6), (r + 2.4, 101.5), (r + 2.4, 106), (r - 3, 106)])
    lantern = cyl(p, 7.0, 100, 123, seg=8)
    for k in range(8):
        c, a = window(2.8, 11, depth=1.2, proud=0.45)
        cut_at = 22.5 + 45 * k
        lantern = lantern - face(c, 7.0 * np.cos(np.pi / 8), cut_at, 108.5, p)
        add.append(face(a, 7.0 * np.cos(np.pi / 8), cut_at, 108.5, p))
    return union([shaft - union(cut), gallery, merlons(p, r + 0.5, r + 2.4, 106, 110, 12), lantern, *add,
                  roof(p, 9.0, 123, SIZE[2], 1.3, 10, 8, 1.6)])


def chapel():
    """A steep-roofed chapel on the shelf beside the ramp."""
    w, d, h, ridge = 10.5, 14.0, 13.0, 12.5
    walls = Manifold.cube((w, d, h + 22)).translate((-w / 2, 0, -22))
    gable = plate([(-w / 2, h), (w / 2, h), (0, h + ridge)], 0, d)
    slabs = plate(CrossSection([[(-w / 2 - 1.5, h - 1.6), (-w / 2, h - 3.6), (0, h + ridge - 1.8), (w / 2, h - 3.6), (w / 2 + 1.5, h - 1.6), (0, h + ridge + 1.6)]]), -0.9, d)
    ribs = union([plate([(-w / 2 - 2, h - 2 + z), (w / 2 + 2, h - 2 + z), (w / 2 + 2, h - 1.6 + z), (-w / 2 - 2, h - 1.6 + z)], 0.8, d + 1) for z in np.arange(3, 14, 2.6)])
    inside = plate([(-w / 2 - 0.9, h - 1.8), (w / 2 + 0.9, h - 1.8), (0, h + ridge + 1.0)], 0, d + 2)
    c, a = window(3.6, 10.5)
    eye = plate(CrossSection.circle(1.7, 24), -2, 1.2).translate((0, 0, 15.6))
    side = window(2.4, 8)
    m = union([walls, gable, slabs]) - (ribs - inside) - c.translate((0, 0, 1.2)) - eye
    m = m + a.translate((0, 0, 1.2))
    for s in (-1, 1):
        for y in (4.4, 9.4):
            t = lambda q: q.rotate((0, 0, 90 * s)).translate((s * w / 2, y, 2.4))
            m = m - t(side[0]) + t(side[1])
    cote = union([cyl((0, 1.6), 1.7, h + ridge - 3, h + ridge + 4, seg=8), roof((0, 1.6), 2.7, h + ridge + 5, h + ridge + 13, 1.1, 4, 8, 0.9)])
    return face(m + cote, 50.0, 181, 22)


def bartizan(deg, z0, z1, tip, r=5.2):
    """A corner turret carried on a stepped corbel."""
    p = polar(WALL + 2.2, deg)
    seen = [(deg - 48, z0 + 12, 2.4, 9.5), (deg + 48, z0 + 12, 2.4, 9.5), (deg, z0 + 12, 2.4, 9.5)]
    tip_at = polar(WALL - 1.2, deg, z0 - 11)
    foot = Manifold.batch_hull([ball(tip_at, 0.8, 12), cyl(p, 2.6, z0 - 4.9, z0 - 4.5, seg=32)])
    foot = foot + lathe(p, [(2.6, z0 - 4.6), (2.6, z0 - 3.8), (4.2, z0 - 1.8), (4.2, z0 - 1), (r + 0.7, z0 + 0.8), (r + 0.7, z0 + 2), (r, z0 + 2.8)])
    return foot + tower(p, r, z0 + 1.5, z1, tip, windows=seen, z_brick=z0 + 4)


def castle():
    shelf = 26.0
    parts = [
        crag(), viaduct(), gatehouse(), keep(), great_tower(), chapel(),
        tower(polar(38.4, 220), 6.0, 0, 82, 108, windows=[(225, 60, 2.8, 11), (270, 40, 2.6, 10), (190, 40, 2.6, 10)], z_brick=14),
        bartizan(305, 72, 101, 126),
        tower(polar(44.2, 38), 7.6, 0, 84, 114, 2.0, windows=[(d, z, 3.0, 12) for d in (38, 330, 100) for z in (36, 62)], z_brick=28),
        bartizan(100, 76, 100, 122, 4.8),
    ]
    for deg, r, h, w in ((58, 42.6, 17, 4.4), (69, 42.2, 22, 4.8), (82, 43.6, 15, 4.2), (109, 42.2, 20, 4.6), (121, 43.4, 16, 4.2), (132, 42.0, 12, 3.6), (18, 43.6, 15, 4.0)):
        parts.append(pine(polar(r, deg, shelf), h, w))
    whole = union(parts)
    whole = whole - cyl((0, 0), BORE, FLOOR, RIM + 1, seg=144) - cyl((0, 0), BORE, RIM - 1.2, RIM + 0.1, BORE + 1.3, 144)
    whole = whole - cyl((0, 0), BORE + 0.6, RIM, 160, seg=144)  # nothing may lean over the cup
    box = Manifold.cube(SIZE).translate((-SIZE[0] / 2, -SIZE[1] / 2, 0))
    return (whole ^ box).mirror((1, 0, 0))


# -------------------------------------------------------------------- export
def thinnest_wall(m):
    """Largest shell round the bore that is still completely solid."""
    for gap in np.arange(0.2, WALL - BORE + 0.05, 0.1):
        shell = cyl((0, 0), BORE + gap, FLOOR, RIM - 2, seg=144) - cyl((0, 0), BORE + 0.1, 0, 200, seg=144)
        if (shell - m).volume() > 0.01:
            return gap - 0.1
    return WALL - BORE


def overhang_report(t, limit=50):
    """Area of undersides flatter than `limit` degrees from vertical, off the bed."""
    down = -t.face_normals[:, 2]
    bad = (down > np.sin(np.radians(limit))) & (t.triangles_center[:, 2] > 0.05)
    comps = trimesh.graph.connected_components(t.face_adjacency[bad[t.face_adjacency].all(axis=1)], nodes=np.flatnonzero(bad))
    big = sorted(((t.area_faces[c].sum(), t.triangles[c].reshape(-1, 3)) for c in comps), key=lambda x: -x[0])[:8]
    print(f"undersides past {limit} deg: {t.area_faces[bad].sum():.0f} mm2 of {t.area:.0f} in {len(comps)} patches; largest:")
    for area, pts in big:
        print(f"   {area:6.1f} mm2  span {np.round(np.ptp(pts, axis=0), 1)}  at {np.round(pts.mean(0), 0)}")


def shade(m, pts, normals, cell=0.5):
    """Soft occlusion from a blurred voxel copy, so carving reads in one colour."""
    lo = np.array([-SIZE[0] / 2 - 6, -SIZE[1] / 2 - 6, -6])
    nx, ny, nz = ((np.array(SIZE) + 12) / cell).astype(int)
    vox = np.zeros((nz, ny, nx), np.float32)
    for k in range(nz):
        z = lo[2] + (k + 0.5) * cell
        if not 0 < z < SIZE[2]:
            continue
        img = np.zeros((ny, nx), bool)
        for poly in m.slice(z).to_polygons():
            layer = Image.new("1", (nx, ny))
            ImageDraw.Draw(layer).polygon([tuple(q) for q in (np.asarray(poly) - lo[:2]) / cell], fill=1)
            img ^= np.asarray(layer)
        vox[k] = img
    total = np.zeros(len(pts))
    for sigma, weight in ((1.0, 0.5), (4.0, 0.5)):
        at = ((pts + normals * sigma * 1.1 - lo) / cell - 0.5)[:, ::-1].T
        total += weight * map_coordinates(gaussian_filter(vox, sigma / cell), at, order=1)
    return np.clip(1.22 - 1.55 * total, 0.12, 1)


def creased(m, angle=32):
    """Per-corner normals that smooth curves but keep hard edges."""
    mesh = m.to_mesh()
    v, f = np.asarray(mesh.vert_properties)[:, :3].astype(float), np.asarray(mesh.tri_verts)
    fn = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
    area = np.linalg.norm(fn, axis=1)
    f, fn, area = f[area > 1e-9], fn[area > 1e-9], area[area > 1e-9]
    unit = fn / area[:, None]
    corner, owner = f.ravel(), np.repeat(np.arange(len(f)), 3)
    order = np.argsort(corner, kind="stable")
    normals, limit = np.zeros((len(corner), 3)), np.cos(np.radians(angle))
    for group in np.split(order, np.flatnonzero(np.diff(corner[order])) + 1):
        fs = owner[group]
        n = ((unit[fs] @ unit[fs].T > limit) * area[fs]) @ unit[fs]
        normals[group] = n / np.linalg.norm(n, axis=1, keepdims=True)
    uniq, idx = np.unique(np.round(np.hstack([v[corner], normals]), 3), axis=0, return_inverse=True)
    return uniq[:, :3], uniq[:, 3:], idx.ravel()


def write_viewer(m, path):
    p, n, idx = creased(m)
    b64 = lambda a: base64.b64encode(a.tobytes()).decode()
    path.write_text("[\n" + json.dumps({
        "position": b64(np.round(p * 100).astype("<i2")), "normal": b64(np.round(n * 127).astype("i1")),
        "shade": b64(np.round(shade(m, p, n) * 255).astype("u1")), "index": b64(idx.astype("<u4"))}) + "\n]\n")
    print(f"viewer {len(idx) // 3} triangles, {path.stat().st_size / 1e6:.1f} MB")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=Path(__file__).parent / "out")
    ap.add_argument("--viewer", type=Path, help="also write the web viewer's model file here")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    m = castle().simplify(0.01)
    bodies = sorted(m.decompose(), key=lambda b: -b.volume())
    for b in bodies[1:]:
        print("  loose body", round(b.volume(), 2), "mm3 at", np.round(b.bounding_box(), 1))
    m = bodies[0]
    mesh = m.to_mesh()
    t = trimesh.Trimesh(np.asarray(mesh.vert_properties)[:, :3], np.asarray(mesh.tri_verts), process=False)
    t.export(args.out / "cragspire.stl")
    print(f"size {np.round(t.extents, 2)} mm, {len(t.faces)} triangles, watertight={t.is_watertight}, {t.volume / 1000:.0f} cm3")
    print(f"cup {2 * BORE:.0f} mm across, {RIM - FLOOR:.0f} mm deep, thinnest wall {thinnest_wall(m):.1f} mm")
    overhang_report(t)
    if args.viewer:
        write_viewer(m, args.viewer)


if __name__ == "__main__":
    main()
