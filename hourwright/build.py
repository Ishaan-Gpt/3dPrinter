#!/usr/bin/env python3
"""The Hourwright: an original bronze clockwork sorcerer, built as printable solids.

Units are millimetres, Z is up and the figure faces -Y.

    pip install -r requirements.txt
    python build.py                 # writes ./out
    python build.py --height 200    # same figure, scaled to 200 mm tall
"""
import argparse
import base64
import json
from pathlib import Path

import numpy as np
import trimesh
from manifold3d import CrossSection, JoinType, Manifold, Mesh, OpType
from scipy.interpolate import PchipInterpolator

# Colour name -> RGB. Listed in priority order: where two colours overlap,
# the earlier one keeps the volume, so the parts tile without intersecting.
COLOURS = {
    "crystal": (190, 130, 255),
    "brass": (222, 172, 84),
    "ink": (30, 20, 44),
    "bronze": (150, 94, 48),
    "violet": (84, 34, 138),
}

parts = []  # (colour, solid, motion or None)


def add(colour, *solids, motion=None):
    parts.append((colour, union(solids), motion))


# ---------------------------------------------------------------- primitives
def union(solids):
    solids = list(solids)
    return solids[0] if len(solids) == 1 else Manifold.batch_boolean(solids, OpType.Add)


def frame(origin, direction):
    """3x4 transform taking +Z to `direction`, placed at `origin`."""
    w = np.asarray(direction, float)
    w /= np.linalg.norm(w)
    ref = np.array([0, 0, 1.0]) if abs(w[2]) < 0.9 else np.array([1.0, 0, 0])
    u = np.cross(ref, w)
    u /= np.linalg.norm(u)
    return np.column_stack([u, np.cross(w, u), w, np.asarray(origin, float)])


def ball(p, r, seg=32):
    s = Manifold.sphere(1.0, seg)
    return s.scale((r, r, r) if np.isscalar(r) else tuple(r)).translate(tuple(p))


def rod(p0, p1, r0, r1=None, seg=28):
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
    c = Manifold.cylinder(np.linalg.norm(p1 - p0), r0, r0 if r1 is None else r1, seg)
    return c.transform(frame(p0, p1 - p0))


def capsule(p0, p1, r0, r1=None, seg=20):
    return Manifold.batch_hull([ball(p0, r0, seg), ball(p1, r0 if r1 is None else r1, seg)])


def torus(p, axis, R, r, seg=56, tube=14):
    ring = CrossSection.circle(r, tube).translate((R, 0))
    return Manifold.revolve(ring, seg).transform(frame(p, axis))


def tube(p0, p1, ro, ri, seg=64):
    d = (np.asarray(p1, float) - p0) * 0.02
    return rod(p0, p1, ro, seg=seg) - rod(p0 - d, p1 + d, ri, seg=seg)


def gear(p, axis, r, teeth, thick, hole=0.0, spokes=0, depth=None):
    """A gear centred on `p`, with an optional spoked web."""
    depth = depth or r * 0.17
    pitch = 2 * np.pi / teeth
    pts = []
    for k in range(teeth):
        for f, rad in ((-0.30, r - depth), (-0.16, r), (0.16, r), (0.30, r - depth)):
            a = (k + f) * pitch
            pts.append((rad * np.cos(a), rad * np.sin(a)))
    cs = CrossSection([pts])
    if spokes:
        rim, hub = (r - depth) * 0.80, max(r * 0.28, hole + 0.8)
        web = CrossSection.circle(rim, 48) - CrossSection.circle(hub, 32)
        for k in range(spokes):
            bar = CrossSection.square((2 * r, r * 0.17), True)
            web = web - bar.rotate(180.0 * k / spokes)
        cs = cs - web
    if hole:
        cs = cs - CrossSection.circle(hole, 24)
    return Manifold.extrude(cs, thick).translate((0, 0, -thick / 2)).transform(frame(p, axis))


def crystal(p, direction, length, r, twist=0.0):
    """A six-sided shard: narrow foot, wide shoulder, pointed tip."""
    pts = []
    for z, rad in ((0, r * 0.72), (length * 0.62, r)):
        for k in range(6):
            a = k * np.pi / 3 + twist
            pts.append((rad * np.cos(a), rad * np.sin(a), z))
    pts.append((r * 0.15, 0, length))
    return Manifold.hull_points(np.array(pts)).transform(frame(p, direction))


def plate(points, y0, y1):
    """Extrude an (x, z) outline along Y."""
    lo, hi = min(y0, y1), max(y0, y1)
    cs = points if isinstance(points, CrossSection) else CrossSection([points])
    return Manifold.extrude(cs, hi - lo).rotate((90, 0, 0)).translate((0, hi, 0))


def solid(verts, faces):
    m = Manifold(Mesh(np.asarray(verts, np.float32), np.asarray(faces, np.uint32)))
    if m.volume() < 0:
        m = Manifold(Mesh(np.asarray(verts, np.float32), np.asarray(faces, np.uint32)[:, ::-1]))
    assert not m.is_empty(), m.status()
    return m


def lathe_fn(radius, z0, z1, nz=60, nt=312, sy=1.0):
    """A capped solid whose radius is any function of height and angle."""
    zs, th = np.linspace(z0, z1, nz), np.linspace(0, 2 * np.pi, nt, endpoint=False)
    Z, T = np.meshgrid(zs, th, indexing="ij")
    R = radius(Z, T)
    v = np.stack([R * np.cos(T), R * np.sin(T) * sy, Z], -1).reshape(-1, 3)
    v = np.vstack([v, [0, 0, z0], [0, 0, z1]])
    f, lo, hi = [], nz * nt, nz * nt + 1
    j = np.arange(nt)
    k = (j + 1) % nt
    for i in range(nz - 1):
        a, b = i * nt, (i + 1) * nt
        f += [np.c_[a + j, a + k, b + k], np.c_[a + j, b + k, b + j]]
    top = (nz - 1) * nt
    f += [np.c_[np.full(nt, lo), k, j], np.c_[np.full(nt, hi), top + j, top + k]]
    return solid(v, np.vstack(f))


def sheet(surface, thick, u0, u1, v0, v1, nu=120, nv=14):
    """Thicken surface(u, v) -> (point, normal) into a closed slab."""
    U, V = np.meshgrid(np.linspace(u0, u1, nu), np.linspace(v0, v1, nv), indexing="ij")
    P, N = surface(U, V)
    n = nu * nv
    v = np.vstack([(P + N * thick / 2).reshape(-1, 3), (P - N * thick / 2).reshape(-1, 3)])
    idx = np.arange(n).reshape(nu, nv)
    a, b, c, d = (x.ravel() for x in (idx[:-1, :-1], idx[1:, :-1], idx[1:, 1:], idx[:-1, 1:]))
    f = [np.c_[a, b, c], np.c_[a, c, d], np.c_[c, b, a] + n, np.c_[d, c, a] + n]
    loop = np.concatenate([idx[:, 0], idx[-1, 1:], idx[-2::-1, -1], idx[0, -2:0:-1]])
    nxt = np.roll(loop, -1)
    f += [np.c_[nxt, loop, loop + n], np.c_[nxt, loop + n, nxt + n]]
    return solid(v, np.vstack(f))


# -------------------------------------------------------------------- figure
def base():
    """A clock-face plinth with a gear-cut rim."""
    add("bronze", gear((0, 0, 2.5), (0, 0, 1), 44, 60, 5, depth=2.2))
    add("ink", rod((0, 0, 4), (0, 0, 8), 40.5, 39.5, 120))
    add("brass", tube((0, 0, 5), (0, 0, 8.6), 40.4, 38.6, 120))
    for h in range(12):
        big = h % 3 == 0
        mark = Manifold.cube((2.4 if big else 1.3, 5.0 if big else 3.2, 2), True)
        add("brass", mark.translate((0, 35.4, 7.8)).rotate((0, 0, 30 * h)))


HEM, WAIST = 8.0, 77.0


def robe_radius(offset=0.0):
    def r(z, th):
        t = np.clip((z - HEM) / (WAIST - HEM), 0, 1)
        fold = np.cos(15 * th + 0.9 * np.sin(2 * th) + 0.5 * t)
        return 12.2 + 18.3 * (1 - t) ** 1.55 + 2.0 * (1 - t) ** 0.8 * fold + offset
    return r


def robe():
    gap = CrossSection([[(-11.5, 0), (11.5, 0), (8.6, 34), (4.2, 62), (0, 72), (-4.2, 62), (-8.6, 34)]])
    opening = plate(gap, -50, 0)
    border = plate(gap.offset(1.9, JoinType.Round), -50, 0) - opening
    core = lathe_fn(lambda z, th: 9.5 + 10.0 * ((WAIST - z) / (WAIST - HEM)) ** 1.3 + 0 * th, HEM - 1, WAIST, 40, 96)

    add("violet", lathe_fn(robe_radius(), HEM - 0.5, WAIST) - opening)
    add("ink", core)
    trimmed = lathe_fn(robe_radius(0.7), HEM - 0.5, WAIST)
    add("brass", trimmed ^ border)
    for lo, hi in ((HEM - 0.5, 12.0), (14.2, 15.6)):
        add("brass", (lathe_fn(robe_radius(0.7), lo, hi, 6)) - opening)

    # Small gears sewn along the crests of the folds.
    th = np.linspace(0, 2 * np.pi, 3600, endpoint=False)
    r = robe_radius()(np.full_like(th, 22.5), th)
    for i in np.flatnonzero((r > np.roll(r, 1)) & (r >= np.roll(r, -1))):
        out = np.array([np.cos(th[i]), np.sin(th[i]), 0])
        if out[1] < -0.86:  # leave the front opening clear
            continue
        axis = out + [0, 0, 0.42]
        axis /= np.linalg.norm(axis)
        p = r[i] * out + [0, 0, 22.5]
        add("brass", gear(p - 1.4 * axis, axis, 3.7, 10, 4.6))
        add("bronze", ball(p + 0.9 * axis, 1.3, 18))

    # Vertical ribs behind the pendulum read as an open clock case.
    for x in (-7.5, -5.0, 5.0, 7.5):
        add("bronze", capsule((x, -15.6, 9), (x * 0.42, -10.0, 60), 0.8, 0.6))

    pivot, bob = np.array([0, -11.6, 66.0]), np.array([0, -18.6, 27.0])
    normal = np.cross([1, 0, 0], bob - pivot)
    normal = normal / np.linalg.norm(normal)
    normal *= -np.sign(normal[1])
    swing = {"kind": "swing", "pivot": pivot.tolist(), "axis": normal.tolist()}
    add("brass", capsule(pivot, bob, 1.0), ball(pivot, 1.9),
        rod(bob - 2.6 * normal, bob + 1.3 * normal, 6.0, seg=48),
        torus(bob + 1.3 * normal, normal, 5.2, 0.8), motion=swing)
    add("crystal", ball(bob + 1.2 * normal, 2.9), motion=swing)

    for s in (-1, 1):
        toe = [ball((s * 5.2, -21, 10), (3.9, 5, 3.4)), ball((s * 5.8, -31.5, 9), (1.5, 1.5, 1.5))]
        add("bronze", Manifold.batch_hull(toe).trim_by_plane((0, 0, 1), 7.5))


TORSO = PchipInterpolator([74, 80, 88, 96, 102, 106, 109, 112], [11.0, 11.6, 13.8, 16.4, 17.0, 15.0, 10.5, 6.0])
FLAT = 0.76


def torso():
    body = lambda o: lathe_fn(lambda z, th: TORSO(z) + o + 0 * th, 74, 112, 48, 120, FLAT)
    centre = np.array([0.0, 0, 92.5])
    at = lambda y: centre + [0, y, 0]

    add("bronze", body(0) - rod(at(-30), at(-6.2), 7.4, seg=64))
    add("ink", rod(at(-6.6), at(-5), 7.6, seg=64))
    add("brass", tube(at(-13.0), at(-7), 9.0, 7.2))
    for k in range(8):
        a = k * np.pi / 4 + np.pi / 8
        add("bronze", ball(at(-13.0) + [8.1 * np.cos(a), 0, 8.1 * np.sin(a)], 0.75, 16))

    # Three meshing wheels around a crystal mainspring.
    for x, z, r, n, speed in ((-1.9, -1.7, 4.7, 16, 1.0), (3.6, 2.6, 2.9, 10, -1.6), (-2.6, 4.4, 2.3, 8, -2.0)):
        c = at(-8.3) + [x, 0, z]
        spin = {"kind": "spin", "pivot": c.tolist(), "axis": [0, -1, 0], "speed": speed}
        add("brass" if n != 10 else "bronze", gear(c, (0, -1, 0), r, n, 2.4, spokes=2 if n > 10 else 0), motion=spin)
        add("crystal" if n == 16 else "bronze", ball(c + [0, -1.2, 0], r * 0.32, 20), motion=spin)
        add("bronze", rod(c + [0, 3, 0], c, 0.9))

    neckline = CrossSection([[(-7, 70), (7, 70), (10.8, 85), (10.8, 98), (7.6, 114), (-7.6, 114), (-10.8, 98), (-10.8, 85)]])
    front = plate(neckline, -40, 0)
    add("violet", body(1.3) - front)
    add("brass", body(1.9) ^ (plate(neckline.offset(1.5, JoinType.Round), -40, 0) - front))

    # Belt with a gear buckle.
    belt = lambda o, a, b: lathe_fn(lambda z, th: 14.1 + o + 0 * z * th, a, b, 2, 96, 0.92)
    add("ink", belt(0, 73.5, 80.5))
    add("brass", belt(0.5, 73.0, 74.4), belt(0.5, 79.6, 81.0))
    c = np.array([0, -13.9, 77.0])
    spin = {"kind": "spin", "pivot": c.tolist(), "axis": [0, -1, 0], "speed": 0.5}
    add("brass", gear(c, (0, -1, 0), 5.8, 14, 2.6, spokes=3), motion=spin)
    add("crystal", ball(c + [0, -1.2, 0], 1.9, 24), motion=spin)
    add("bronze", rod(c + [0, 2.4, 0], c + [0, 0.6, 0], 4.6))


def collar():
    """A flared fan collar, cut to five points."""
    def surface(u, v):
        peak = 15 + 9.5 * np.abs(np.cos(2.5 * u)) ** 0.7 + 3.0 * np.cos(u)
        h = v * peak
        r = 9.8 + 0.50 * h + 0.006 * h * h
        a = np.pi / 2 + u
        P = np.stack([r * np.cos(a), r * np.sin(a) * 0.92, 106 + h], -1)
        s = 0.55
        N = np.stack([np.cos(a), np.sin(a), np.full_like(a, -s)], -1) / np.hypot(1, s)
        return P, N
    lim = np.radians(108)
    add("violet", sheet(surface, 2.0, -lim, lim, 0, 0.93))
    add("brass", sheet(surface, 2.9, -lim, lim, 0.90, 1.0, nv=4))
    for a in (-lim, -np.pi / 2.5, 0, np.pi / 2.5, lim):
        u = np.full((1, 1), a)
        (p0, _), (p1, _) = surface(u, np.full((1, 1), 0.05)), surface(u, np.full((1, 1), 0.95))
        add("brass", capsule(p0[0, 0], p1[0, 0], 1.35, 1.1))


HEAD = np.array([0.0, 0.0, 124.0])


def head():
    at = lambda x, y, z: HEAD + [x, y, z]
    face = (0, -1, 0)
    add("bronze", rod((0, 0, 107), (0, 0, 118), 4.4))
    for z in (109.5, 112, 114.5):
        add("brass", torus((0, 0, z), (0, 0, 1), 4.4, 0.9))
    add("bronze", ball(HEAD, (9.8, 9.6, 11), 64))

    add("brass", rod(at(0, -5, 0), at(0, -10.4, 0), 9.6, seg=72))
    add("bronze", tube(at(0, -4, 0), at(0, -11.6, 0), 11.0, 9.2, 72))
    for h in range(12):
        tick = Manifold.cube((0.9 if h % 3 else 1.4, 1.2, 1.6), True).translate((0, 0, 7.9)).rotate((0, 30 * h, 0))
        add("ink", tick.translate(tuple(at(0, -10.4, 0))))

    for s in (-1, 1):
        add("ink", rod(at(s * 3.7, -9, 2.4), at(s * 3.7, -11.2, 2.4), 2.7, 2.5, 32))
        add("crystal", ball(at(s * 3.7, -11.0, 2.4), (1.8, 1.2, 1.8), 28))
        brow = [(s * 0.9, 3.4), (s * 7.4, 6.6), (s * 6.6, 7.7), (s * 0.9, 5.4)]
        add("bronze", plate(brow[::s], -13.4, -9.5).translate(tuple(HEAD)))
        # The clock hands, set to 8:20, are his moustache.
        hand = [(0, -0.9), (4.2, -0.65), (5.3, -1.7), (8.8, 0), (5.3, 1.7), (4.2, 0.65), (0, 0.9)]
        m = Manifold.extrude(CrossSection([hand]), 1.7).rotate((90, 0, 0)).rotate((0, 24, 0))
        m = m if s > 0 else m.mirror((1, 0, 0))
        add("ink", m.translate(tuple(at(0, -10.2, -1.5))))
        add("bronze", gear(at(s * 10.2, 0, 0), (s, 0, 0), 4.6, 12, 3))
        add("brass", ball(at(s * 11.4, 0, 0), (1.6, 2.4, 2.4)))
    add("brass", rod(at(0, -9, -1.5), at(0, -13, -1.5), 1.9, 1.3))
    for x in (-1.8, 0, 1.8):
        add("ink", Manifold.cube((0.9, 1.4, 2.0), True).translate(tuple(at(x, -10.2, -5.6))))

    # Chime tubes for a beard.
    for x, end in ((-6.0, 111.0), (-3.0, 107.2), (0, 104.0), (3.0, 107.2), (6.0, 111.0)):
        top = 124 - np.sqrt(10.2 ** 2 - x * x)
        add("bronze" if abs(x) == 3 else "brass", capsule((x, -9.6, top + 1), (x, -9.6, end), 1.45, 1.45))
        add("ink", torus((x, -9.6, end + 1.2), (0, 0, 1), 1.35, 0.4, 24, 8))


def crown():
    c = np.array([0, 1.2, 133.0])
    add("ink", rod(c - [0, 0, 5], c + [0, 0, 2.4], 9.0, seg=64))
    add("brass", tube(c, c + [0, 0, 3.8], 11.0, 8.6))
    add("bronze", torus(c, (0, 0, 1), 10.6, 1.0), torus(c + [0, 0, 3.8], (0, 0, 1), 10.4, 1.0))
    lengths = [21, 12, 17, 11, 15, 15, 11, 17, 12]
    for k, length in enumerate(lengths):
        a = -np.pi / 2 + k * 2 * np.pi / 9
        out = np.array([np.cos(a), np.sin(a), 0])
        big = length > 14
        add("crystal", crystal(c + 7.7 * out + [0, 0, 1.2], out * 0.2 + [0, 0, 1], length, 2.7 if big else 2.0, a))
        add("brass", ball(c + 10.9 * out + [0, 0, 1.9], 1.3, 18))
    for k, (x, y, length) in enumerate(((0, 0, 15), (3.8, 2, 11), (-3.8, 2, 11), (0, -4, 11))):
        add("crystal", crystal(c + [x, y, 1], (x * 0.03, y * 0.03, 1), length, 2.5, k))


def pauldrons():
    for s in (-1, 1):
        axis = np.array([s * 0.62, -0.12, 0.78])
        axis /= np.linalg.norm(axis)
        p = np.array([s * 18.6, 0, 105.4])
        add("bronze", gear(p, axis, 10.2, 16, 3.2))
        add("brass", gear(p + 2.6 * axis, axis, 7.2, 12, 2.6))
        add("bronze", ball(p + 3.4 * axis, 4.6))
        add("crystal", crystal(p + 6.4 * axis, axis, 7, 2.0))


def sleeve(shoulder, elbow, wrist):
    """Upper arm plus a bell cuff that hangs below the wrist."""
    shoulder, elbow, wrist = (np.asarray(p, float) for p in (shoulder, elbow, wrist))
    d = (wrist - elbow) / np.linalg.norm(wrist - elbow)
    sag = np.array([0, 0, -1.0]) + d * d[2]
    sag /= np.linalg.norm(sag)
    mouth = lambda back, r: [ball(wrist - d * back, r * 0.8, 24), ball(wrist - d * back + sag * 6.5, r * 0.55, 24)]
    bell = Manifold.batch_hull([ball(elbow, 5.2, 24)] + mouth(1.0, 6.6))
    cut = lambda m, back: m.trim_by_plane(tuple(-d), float(np.dot(-d, wrist - d * back)))
    hollow = Manifold.batch_hull([ball(elbow + d * 7, 2.2, 20)] + mouth(0.0, 4.6))
    add("violet", capsule(shoulder, elbow, 6.4, 5.2, 28), cut(bell, 1.0) - hollow)
    band = Manifold.batch_hull([ball(elbow, 5.9, 24)] + mouth(1.0, 7.6))
    add("brass", cut(band, 0.8) - cut(band, 2.8) - hollow)
    add("bronze", capsule(elbow, wrist + d * 1.0, 2.7, 2.3))
    return d


STAFF = np.array([-31.5, -18.5, 0.0])


def staff_arm():
    at = lambda z: STAFF + [0, 0, z]
    grip = at(93.0)
    d = sleeve((-18, 0, 103), (-28.5, 0.5, 89.5), (-31.2, -12.4, 92.4))

    add("bronze", rod(at(6), at(133), 1.9))
    for z, r in ((10.5, 3.4), (30, 2.7), (60, 2.7), (106, 2.9), (128, 3.2)):
        add("brass", ball(at(z), (r, r, r * 0.8), 28))
    for z in (28, 32, 58, 62, 104, 108):
        add("brass", torus(at(z), (0, 0, 1), 1.9, 0.7, 32, 10))

    add("bronze", ball(grip + [0, 3.4, 0], (2.4, 2.6, 4.4), 28))
    for k in range(4):
        add("bronze", torus(grip + [0, 0, 3.6 - 2.4 * k], (0, 0.05, 1), 2.6, 1.25, 32, 12))
    add("bronze", capsule(grip + [2.6, 3, 3], grip + [2.4, -2.2, 5.2], 1.3, 1.1))

    # Armillary head: nested rings around a captive crystal.
    c = at(143.0)
    add("crystal", crystal(c - [0, 0, 1], (0, 0, 1), 8.5, 3.4), crystal(c + [0, 0, 1], (0, 0, -1), 8.5, 3.4))
    add("bronze", torus(c, (0, 1, 0), 10.2, 1.25), rod(c - [0, 0, 10.5], c - [0, 0, 6], 1.3), rod(c + [0, 0, 6], c + [0, 0, 10.5], 1.3))
    turn = {"kind": "spin", "pivot": c.tolist(), "axis": [0, 0, 1], "speed": 0.7}
    add("brass", torus(c, (1, 0, 0), 9.6, 1.1), torus(c, (0.45, 0, 1), 9.6, 1.1), motion=turn)
    add("crystal", crystal(c + [0, 0, 10.6], (0, 0, 1), 7, 1.9))


def spell_arm():
    d = sleeve((18, 0, 103), (30, 0.5, 91.5), (33.0, -12.0, 99.5))
    palm = np.array([33.6, -16.5, 102.0])
    add("bronze", ball(palm, (4.0, 4.4, 1.9), 32), capsule((33.0, -12.0, 99.5), palm, 2.3, 2.0))
    for k, a in enumerate(np.radians([-150, -112, -74, -36, 60])):
        out = np.array([np.cos(a), np.sin(a), 0])
        p0, p1 = palm + 3.4 * out, palm + 7.4 * out + [0, 0, 2.6]
        p2 = palm + 6.8 * out + [0, 0, 7.2]
        add("bronze", capsule(p0, p1, 1.35, 1.2), capsule(p1, p2, 1.2, 0.85))
        add("brass", ball(p1, 1.45, 18))

    # The stolen hour: a shard in a turning ring.
    c = palm + [0, 0, 12.5]
    add("crystal", crystal(c - [0, 0, 2], (0, 0, 1), 13, 4.0), crystal(c + [0, 0, 1], (0, 0, -1), 13.5, 4.0))
    axis = np.array([0.5, 0.1, 1.0])
    pin = np.cross(axis, [0, 1, 0])
    pin /= np.linalg.norm(pin)
    turn = {"kind": "spin", "pivot": c.tolist(), "axis": [0, 0, 1], "speed": -0.8}
    add("brass", torus(c, axis, 7.8, 1.1), rod(c - 7.8 * pin, c + 7.8 * pin, 1.0), motion=turn)


def key():
    """The wind-up key in his back."""
    c = np.array([0, 24.0, 92.0])
    turn = {"kind": "spin", "pivot": c.tolist(), "axis": [0, 1, 0], "speed": 0.35}
    add("brass", rod((0, 10, 92), (0, 15.5, 92), 4.6, 4.0))
    lobe = lambda s: rod(c + [s * 7, -1.6, 0], c + [s * 7, 1.6, 0], 6.4, seg=48) - rod(c + [s * 7.4, -3, 0], c + [s * 7.4, 3, 0], 3.3, seg=36)
    add("bronze", rod((0, 12, 92), c, 2.2), lobe(-1), lobe(1), ball(c, (3.2, 2.4, 3.2)), motion=turn)


# -------------------------------------------------------------------- export
def to_trimesh(m, scale=1.0):
    mesh = m.to_mesh()
    t = trimesh.Trimesh(np.asarray(mesh.vert_properties)[:, :3] * scale, np.asarray(mesh.tri_verts), process=False)
    return t


def creased(m, angle=38):
    """Per-corner normals that smooth curves but keep hard edges."""
    mesh = m.to_mesh()
    v, f = np.asarray(mesh.vert_properties)[:, :3].astype(float), np.asarray(mesh.tri_verts)
    _, inv = np.unique(np.round(v, 4), axis=0, return_inverse=True)
    fn = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
    area = np.linalg.norm(fn, axis=1)
    keep = area > 1e-9
    f, fn, area = f[keep], fn[keep], area[keep]
    unit = fn / area[:, None]
    corner_v, corner_f = inv.ravel()[f].ravel(), np.repeat(np.arange(len(f)), 3)
    order = np.argsort(corner_v, kind="stable")
    normals, limit = np.zeros((len(corner_v), 3)), np.cos(np.radians(angle))
    cuts = np.flatnonzero(np.diff(corner_v[order])) + 1
    for group in np.split(order, cuts):
        fs = corner_f[group]
        w = (unit[fs] @ unit[fs].T > limit) * area[fs]
        n = w @ unit[fs]
        normals[group] = n / np.linalg.norm(n, axis=1, keepdims=True)
    data = np.hstack([v[f].reshape(-1, 3), normals])
    uniq, idx = np.unique(np.round(data, 3), axis=0, return_inverse=True)
    return uniq[:, :3], uniq[:, 3:], idx.ravel()


def write_viewer(path):
    """One record per line: quantised positions and normals, by colour and motion."""
    groups, taken = {}, Manifold()
    for colour in COLOURS:
        still = union(m for c, m, motion in parts if c == colour and not motion)
        groups[colour, "null"] = [still - taken]  # no coincident faces to flicker
        taken = taken + still
    for colour, m, motion in parts:
        if motion:
            groups.setdefault((colour, json.dumps(motion)), []).append(m)
    b64 = lambda a: base64.b64encode(a.tobytes()).decode()
    rows, tris = [], 0
    for (colour, motion), solids in groups.items():
        p, n, idx = creased(union(solids))
        tris += len(idx) // 3
        rows.append(json.dumps({
            "colour": colour, "motion": json.loads(motion),
            "position": b64(np.round(p * 100).astype("<i2")),
            "normal": b64(np.round(n * 127).astype("i1")),
            "index": b64(idx.astype("<u4")),
        }))
    path.write_text("[\n" + ",\n".join(rows) + "\n]\n")
    print(f"viewer      {tris:>7} triangles  {path.stat().st_size / 1e6:.1f} MB")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--height", type=float, help="overall height in mm (default: as modelled)")
    ap.add_argument("--out", type=Path, default=Path(__file__).parent / "out")
    ap.add_argument("--viewer", type=Path, help="also write the web viewer's model file here")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    for section in (base, robe, torso, collar, head, crown, pauldrons, staff_arm, spell_arm, key):
        section()

    whole = union(m for _, m, _ in parts)
    lo, hi = np.array(whole.bounding_box()[:3]), np.array(whole.bounding_box()[3:])
    scale = args.height / (hi[2] - lo[2]) if args.height else 1.0
    pieces = whole.decompose()
    print("size (mm)  ", np.round((hi - lo) * scale, 1), " separate bodies:", len(pieces))
    for p in pieces[1:]:
        b = p.bounding_box()
        print("  loose body", round(p.volume(), 2), "mm3 at", np.round(b, 1))

    mesh = to_trimesh(whole, scale)
    mesh.export(args.out / "hourwright.stl")
    print(f"whole       {len(mesh.faces):>7} triangles  watertight={mesh.is_watertight}  {mesh.volume / 1000:.0f} cm3")

    scene, taken = trimesh.Scene(), None
    for colour, rgb in COLOURS.items():
        m = union(s for c, s, _ in parts if c == colour)
        body = m if taken is None else m - taken
        taken = m if taken is None else taken + m
        t = to_trimesh(body, scale)
        t.visual = trimesh.visual.ColorVisuals(t, face_colors=[*rgb, 255])
        t.export(args.out / f"hourwright-{colour}.stl")
        scene.add_geometry(t, geom_name=colour, node_name=colour)
        print(f"{colour:<11} {len(t.faces):>7} triangles  watertight={t.is_watertight}  {t.volume / 1000:.1f} cm3")
    scene.export(args.out / "hourwright.3mf")

    if args.viewer:
        write_viewer(args.viewer)


if __name__ == "__main__":
    main()
