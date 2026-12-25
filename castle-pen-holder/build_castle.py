"""Castle pen holder, built from one product photo. Millimetres, Z up, the camera side is -Y.
Usage: python3 build_castle.py [out.stl]"""
import math, random, sys
import numpy as np, trimesh
from manifold3d import Manifold as M, CrossSection as CS, Mesh, OpType
random.seed(11)
G = 0.42                                  # mortar groove width (one 0.4 mm nozzle line)
GD = 0.42                                 # mortar groove depth
ZT = 46.0                                 # terrace floor
CUP = (4.7, 6.0); RI, RC, RR = 31.0, 33.8, 36.0; ZR = 101.5   # cup centre, inner / wall / rim radius, rim height

U = lambda L: M.batch_boolean([m for m in L if m is not None], OpType.Add)
def cut(a, L): return M.batch_boolean([a] + list(L), OpType.Subtract) if L else a
def box(x0, x1, y0, y1, z0, z1): return M.cube((x1-x0, y1-y0, z1-z0)).translate((x0, y0, z0))
def rev(p, n=64): return M.revolve(CS([p] if area(p) > 0 else [p[::-1]]), n)
def area(p): return sum(a[0]*b[1]-b[0]*a[1] for a, b in zip(p, p[1:]+p[:1]))
def cyl(r, z0, z1, n=64, r2=None): return M.cylinder(z1-z0, r, r if r2 is None else r2, n).translate((0, 0, z0))
def plate(p, y_out, y_in):                # polygon in (x, z), thickness from y_in (inside) to y_out (towards viewer)
    p = p if area(p) > 0 else p[::-1]
    return M.extrude(CS([p]), y_in-y_out).rotate((90, 0, 0)).translate((0, y_in, 0))
def put(m, x, y, z=0, a=0): return m.rotate((0, 0, a)).translate((x, y, z))
def on_wall(m, c, r, a, z): t = math.radians(a); return put(m, c[0]+r*math.sin(t), c[1]-r*math.cos(t), z, a)
def lancet(w, h, z0=0, x=0, k=0.95):      # pointed arch outline
    s = h - w*k; n = 5; L = []
    for i in range(n+1):
        q = i/n; L.append((x + w/2*(1-q**1.35), z0 + s + (h-s)*math.sin(q*math.pi/2)))
    return [(x-w/2, z0), (x+w/2, z0)] + L[:-1] + [(x, z0+h)] + [(2*x-a, b) for a, b in L[:-1][::-1]]
def round_arch(w, spring, z0, n=20):
    return [(-w/2, z0), (w/2, z0)] + [(w/2*math.cos(math.pi*i/n), spring + w/2*math.sin(math.pi*i/n)) for i in range(n+1)]

def bricks(r, z0, z1, course=2.7, length=5.0, n=64):
    out = []; k = max(3, round(2*math.pi*r/length)); rows = max(1, round((z1-z0)/course)); c = (z1-z0)/rows
    for i in range(rows):
        z = z0 + i*c
        if i: out.append(rev([(r-GD, z-G/2), (r+1, z-G/2), (r+1, z+G/2), (r-GD, z+G/2)], n))
        for j in range(k):
            a = 360*(j + .5*(i % 2))/k + random.uniform(-2, 2)
            out.append(box(-G/2, G/2, -r-1, -r+GD, z, z+c).rotate((0, 0, a)))
    return out
def drum(r, z0, z1, n=64, **k): return cut(cyl(r, z0, z1, n), bricks(r, z0, z1, n=n, **k))
def flat_bricks(w, z0, z1, y=0, course=2.7, length=4.6):   # grooves for a flat face at y, facing -Y
    out = []; rows = max(1, round((z1-z0)/course)); c = (z1-z0)/rows; k = max(1, round(w/length))
    for i in range(rows):
        if i: out.append(box(-w/2-1, w/2+1, y-1, y+GD, z0+i*c-G/2, z0+i*c+G/2))
        for j in range(k+1):
            x = -w/2 + w*(j + .5*(i % 2))/k
            if abs(x) < w/2-.6: out.append(box(x-G/2, x+G/2, y-1, y+GD, z0+i*c, z0+i*c+c))
    return out
def brick_box(w, d, z0, z1):
    b = box(-w/2, w/2, -d/2, d/2, z0, z1); g = []
    for a, ww, dd in ((0, w, d), (90, d, w), (180, w, d), (270, d, w)): g += [m.rotate((0, 0, a)) for m in flat_bricks(ww, z0, z1, -dd/2)]
    return cut(b, g)
def moulding(r, z, h=1.1, o=1.0, n=64):   # band with a 45 degree underside, prints without support
    return rev([(max(r-2, .01), z-o), (r-.05, z-o), (r+o, z), (r+o+.12, z+h*.5), (r+o, z+h), (r-.05, z+h+.35), (max(r-2, .01), z+h+.35)], n)
def arcade(r, z0, h, count, depth=1.0, n=96, inner=4):     # row of little arches between two lips
    p = 2*math.pi*r/count
    ring = rev([(r-inner, z0), (r, z0), (r, z0+h), (r-inner, z0+h)], n)
    nic = plate(lancet(p*.60, h*.90, z0+h*.03, k=.6), -r-1, -r*math.cos(math.pi/n)+depth)
    return cut(ring, [nic.rotate((0, 0, 360*(i+.5)/count)) for i in range(count)])

def window(w=6, h=8.5, gable=True, corbels=True, d=1.1):
    g = w*.95; P = [plate([(-w/2, 0), (w/2, 0), (w/2, h), (0, h+g*.92), (-w/2, h)] if gable else [(-w/2, 0), (w/2, 0), (w/2, h), (-w/2, h)], -d, 1.6)]
    lw = (w-2.0)/2
    P = [cut(P[0], [plate(lancet(lw, h*.96, .35, s*(lw/2+.32)), -d-1, -d+1.25) for s in (-1, 1)] + ([plate([(w*.13*math.cos(t), h+g*.27+w*.13*math.sin(t)) for t in np.linspace(0, 2*math.pi, 14)[:-1]], -d-1, -d+.8)] if gable else []))]
    if gable:
        o = .85; e = w/2+.75; sl = g/(w/2)
        for s in (-1, 1):
            P.append(plate([(0, h+g+.35), (s*e, h+g+.35-sl*e), (s*e, h+g+.35-sl*e-1.3), (0, h+g+.35-1.55)], -d-.65, 1.2))
    P.append(box(-w/2-.55, w/2+.55, -d-.75, 1.4, -.9, .05))
    if corbels: P += [plate([(x-.45, -2.6), (x+.45, -2.6), (x+.45, -.8), (x-.45, -.8)], -d+.05, 1.4) for x in (-w*.36, 0, w*.36)]
    return U(P)

def roof(re, z, zt, n=8, tip=.8, knob=.8, eave=.9):
    H = zt-z; p = [(0, z-eave), (re-eave, z-eave), (re, z), (re, z+.55), (re*.80, z+H*.10), (re*.66, z+H*.20), (tip, zt-knob), (0, zt-knob)]
    m = rev(p, n).rotate((0, 0, 180/n)); return U([m, M.sphere(knob, 16).translate((0, 0, zt-knob))])
def gallery(r, z0, z1, n=8, depth=.9, colon=True):
    R = r/math.cos(math.pi/n); side = 2*r*math.tan(math.pi/n)
    m = cyl(R, z0, z1, n).rotate((0, 0, 180/n))
    nic = plate(lancet(side*.56, (z1-z0)*.80, z0+(z1-z0)*.08), -r-1, -r+depth)
    m = cut(m, [nic.rotate((0, 0, 360*i/n)) for i in range(n)])
    if colon: m = U([m] + [cyl(.42, z0, z1, 10).translate((0, -R+.12, 0)).rotate((0, 0, 360*(i+.5)/n)) for i in range(n)])
    return m
def turret(x, y, z0, zg, ze, zt, r, rg=None, re=None, extra=(), knob=.8):
    rg = rg or r; re = re or rg*1.22
    return put(U([drum(r, z0, zg, 48, length=3.6), moulding(r, zg, o=max(.7, rg-r+.75), n=48), gallery(rg, zg+.8, ze-.3),
                  roof(re, ze, zt, knob=knob)] + list(extra)), x, y)
def house(w, d, hb, hr, win=(4.2, 6.0), zwin=None, finial=True):   # gable end faces -Y at y=0
    body = plate([(-w/2, 0), (w/2, 0), (w/2, hb), (0, hb+hr), (-w/2, hb)], 0, d)
    side = [m.rotate((0, 0, a)).translate((x, d/2, 0)) for a, x in ((90, w/2), (-90, -w/2)) for m in flat_bricks(d, 0, hb, 0)]
    P = [cut(body, side)]; sl = hr/(w/2); e = w/2+.9; t = 1.15
    for s in (-1, 1):
        q = lambda x, dz: (s*x, hb+hr-sl*x+dz)
        r = plate([q(0, t), q(e, t), q(e, -.35), q(0, -.9)], -.55, d+.2)
        steps = [plate([q(x, t+.6), q(x+.4, t+.6), q(x+.4, t-.32), q(x, t-.32)], .6, d+1) for x in np.arange(1.3, e-.5, 1.35)]
        P += [cut(r, steps), plate([q(0, t+.35), q(e+.15, t+.35), q(e+.15, -.7), q(0, -1.2)], -1.0, .5)]
    if win: P.append(put(window(win[0], win[1], corbels=False, d=.75), 0, 0, zwin if zwin is not None else hb*.18))
    if finial: P.append(M.sphere(.85, 14).translate((0, -.2, hb+hr+t+.8))); P.append(cyl(.5, hb+hr, hb+hr+t+.8, 10).translate((0, -.2, 0)))
    return U(P)
def pier(w, z0, z1, cap=1.6, niche=True, d=None):
    d = d or w; b = brick_box(w, d, z0, z1-cap)
    if niche: b = cut(b, [plate(lancet(w*.30, min(5, (z1-z0)*.4), z1-cap-min(5, (z1-z0)*.4)-1.2), -d/2-1, -d/2+.8)])
    c = .7; return U([b, M.hull(U([box(-w/2, w/2, -d/2, d/2, z1-cap-c, z1-cap), box(-w/2-c, w/2+c, -d/2-c, d/2+c, z1-cap, z1-.35), box(-w/2-c+.35, w/2+c-.35, -d/2-c+.35, d/2+c-.35, z1-.35, z1)]))])

# ------------------------------------------------------------------ plan
A = (CUP, 42.8); B = ((-18.6, -8.4), 31.4)            # the terrace is two overlapping rounds
def ray(c, r, t):
    dx, dy = math.sin(t), -math.cos(t); b = dx*c[0]+dy*c[1]; q = b*b - (c[0]**2+c[1]**2-r*r); return b+math.sqrt(q) if q > 0 else 0
terr = lambda t: max(ray(*A, t), ray(*B, t))
base = lambda t: 1/math.sqrt((math.sin(t)/54.6)**2 + (math.cos(t)/57.2)**2)
ring_pts = lambda f, z, n=72: [(f(2*math.pi*i/n)*math.sin(2*math.pi*i/n), -f(2*math.pi*i/n)*math.cos(2*math.pi*i/n), z) for i in range(n)]

# rock: rings of rough-cut stone blocks stepping up from the rim to the terrace wall
def stone(w, d, h, z=0):                 # rough cube with worn edges, front face at y=0
    c = min(.8, w*.14); return M.hull(U([box(-w/2+c, w/2-c, 0, d, z+c*.8, z+h-c), box(-w/2, w/2, c, d, z+c*.8, z+h-c), box(-w/2+c, w/2-c, c, d-c, z, z+h)]))
def joints(w, h, z):                      # a fine brick joint or two across a big stone
    o = [box(-w, w, -1, .38, z+h*.5-.2, z+h*.5+.2)]; x = random.uniform(-.2, .2)*w; o += [box(x-.2, x+.2, -1, .38, z+h*.5, z+h+1), box(-x-w*.12-.2, -x-w*.12+.2, -1, .38, z-1, z+h*.5)]; return o
def stack(w, d, z0, z1, joint=True):      # pile of stones, slightly turned against each other
    n = max(1, round((z1-z0)/5.6)); h = (z1-z0)/n; P = [box(-w/2+.7, w/2-.7, -d/2+.7, d/2-.7, 0, z1-.8)]
    for i in range(n):
        q = stone(w+random.uniform(-.5, .5), d+random.uniform(-.5, .5), h+.02, z0+i*h)
        P.append(q.translate((random.uniform(-.25, .25), -d/2+random.uniform(-.25, .25), 0)).rotate((0, 0, random.uniform(-3, 3))))
    return U(P)
TIERS = [(0, 7.4, 34), (.20, 13.4, 31), (.42, 19.4, 29), (.64, 25.4, 27), (.86, 31.0, 26)]
rad = lambda t, q: base(t)*(1-q)+(terr(t)+1.0)*q
rock, low = [], 0.0
for k, (q, zt, n) in enumerate(TIERS):
    rock.append(M.extrude(CS([[(x, y) for x, y, _ in ring_pts(lambda t: rad(t, q)-1.5, 0, 120)]]), zt-1.6))
    a = random.uniform(0, 1); end = a+2*math.pi
    while a < end-.02:
        w = min(random.uniform(.6, 1.45)*2*math.pi/n, end-a); t = a+w/2; R = rad(t, q); wm = w*R*1.0; z0 = max(0, low-2.2)
        h = zt-z0+random.choice((-2.2, -1.2, -.4, .3, 1.2, 2.4)); dr = random.uniform(-.7, .9) if k else random.uniform(-.8, 0)
        st = stone(wm-.12, 8.5, h, z0)
        if wm > 6 and random.random() < .7: st = cut(st, joints(wm, h, z0))
        rock.append(put(st.rotate((0, 0, random.uniform(-4, 4))), (R+dr)*math.sin(t), -(R+dr)*math.cos(t), 0, math.degrees(t))); a += w
    low = zt
rock = U(rock)

# terrace walls, brick below and an arcade band along the top
def terrace(c, r, n):
    return U([put(drum(r, 20, ZT-5.0, 128, length=5.4), *c), put(moulding(r, ZT-5.0, .7, .8, 128), *c), put(arcade(r+.55, ZT-4.4, 4.4, n, n=128, inner=6), *c), put(cyl(r-2, ZT-6, ZT, 128), *c), put(cut(moulding(r+.4, ZT, 1.5, .9, 128), [cyl(r-2.2, ZT+.01, ZT+9, 128)]), *c)])
def inside(c, r, z): return put(cyl(r, z, 200, 128), *c)
ta = cut(terrace(A[0], A[1], 74), [inside(B[0], B[1]-2.3, ZT)]); tb = cut(terrace(B[0], B[1], 54), [inside(A[0], A[1]-2.3, ZT)])
ground = U([rock, ta, tb])

# staircase: 15 curved steps cut into the rock
SY = [-31, -35.5, -38, -42, -46, -50, -53.5, -57]
SL = [-15.5, -15.8, -18.2, -20.0, -17.8, -13.0, -11.0, -11.5]; SR = [-1.8, -2.6, -5.4, -6.0, -3.8, 1.8, 7.6, 12.0]     # left / right edge at each depth
edge = lambda T, y: float(np.interp(-y, [-v for v in SY], T))
def region(y1, bulge=1.0, y0=-31, grow=0):
    ys = np.linspace(y0, y1, 12); a, b = edge(SL, y1)-grow, edge(SR, y1)+grow
    return [(edge(SL, y)-grow, y) for y in ys] + [(a+(b-a)*q, y1-bulge*4*q*(1-q)) for q in np.linspace(0, 1, 13)[1:-1]] + [(edge(SR, y)+grow, y) for y in ys[::-1]]
N = 15; air, steps = [], []
for i in range(1, N+1):
    y = -36.2 - 20.2*((i-1)/(N-1)); zi = ZT*(1-(i-1)/N)
    steps += [M.extrude(CS([region(y)]), zi-.7), M.extrude(CS([region(y-.4)]), .75).translate((0, 0, zi-.75))]
    air.append(M.extrude(CS([region(y-1.6 if i < N else -70, y0=y+(1.8 if i > 1 else 4))]), 60).translate((0, 0, zi)))
ground = cut(ground, air)
parts = [ground, U(steps)]

# balustrades beside the stairs: sloping solid parapet with a handrail and little arches
def parapet(pts, z0, z1, wall=2.0, rail=3.0, n=16, arches=True, zb=0):
    P = np.array(pts, float); s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]; at = lambda q: np.array([np.interp(q*s[-1], s, P[:, 0]), np.interp(q*s[-1], s, P[:, 1])]); out, niches = [], []
    for i in range(n):
        a, b = at(i/n), at((i+1)/n); za, zc = z0+(z1-z0)*i/n, z0+(z1-z0)*(i+1)/n; an = math.degrees(math.atan2(*(b-a)[::-1]))
        post = lambda p, z, w, lo, hi: put(box(-.05, .05, -w/2, w/2, z+lo, z+hi), *p, 0, an)
        out += [M.hull(U([put(box(-.05, .05, -wall/2, wall/2, zb, za-1.2), *a, 0, an), put(box(-.05, .05, -wall/2, wall/2, zb, zc-1.2), *b, 0, an)])), M.hull(U([post(a, za, rail, -1.3, 0), post(b, zc, rail, -1.3, 0)])), M.hull(U([post(a, za, rail*.92, -6.6, -5.7), post(b, zc, rail*.92, -6.6, -5.7)]))]
        if arches:
            mid = (a+b)/2; w = np.linalg.norm(b-a); m = plate(lancet(w*.60, 3.5, (za+zc)/2-5.4, k=.6), -5, -wall/2+.6)
            niches += [put(m, *mid, 0, an), put(m, *mid, 0, an+180)]
    body = U([o for j, o in enumerate(out) if j % 3 == 0]); return U([cut(body, niches)] + [o for j, o in enumerate(out) if j % 3])
parts += [parapet([(-4.2, -39.5), (-3.6, -44), (.2, -48.2), (5.6, -49.6), (12.6, -49.4)], 35, 20.5, n=11, wall=2.2, rail=3.3),
          parapet([(-21.4, -40), (-21.4, -45), (-19.2, -50)], 41, 25, wall=2.6, n=8, arches=False)]
# piers
parts += [put(pier(6.4, 0, 44.5), -2.0, -38.2, 0, 8), put(pier(3.6, 30, 51, niche=False), 4.2, -33.6), put(pier(3.2, 30, 54, niche=True), -15.6, -34.0),
          put(pier(6.6, 0, 47, niche=False), -25.2, -40.4), put(window(3.6, 4.6, corbels=False), -24.6, -43.6, 33, 0),
          put(pier(7.8, 0, 22.5), -17.8, -48.6, 0, -4), put(pier(8.0, 0, 30.2), 16.4, -47.8, 0, 4)]
for x, y, h, w in ((8.2, -41.6, 26, 6), (13.4, -42.6, 22, 5.4), (18.3, -42.0, 21, 5), (5.2, -44.2, 20, 4.6), (10.4, -46.0, 16, 5), (33.6, -42.0, 19, 8.5), (38.2, -36.6, 23, 9), (43.4, -28.8, 25, 9), (46.4, -17.0, 31, 9), (47.0, -8.0, 28, 9), (45.6, 1.5, 34, 9), (-40.6, -31.5, 23, 9)):
    parts.append(put(stack(w, w*.95, max(0, h-9), h), x, y, 0, math.degrees(math.atan2(x, -y))+random.uniform(-6, 6)))
balls = [(0, 0, 0)] + [(2.0*math.cos(a), 2.0*math.sin(a), -.5) for a in np.linspace(0, 2*math.pi, 7)[:-1]] + [(1.15*math.cos(a), 1.15*math.sin(a), 1.7) for a in (0.4, 2.5, 4.6)] + [(0, 0, 3.4)]
parts += [M.sphere(1.35, 18).translate((16.4+a, -47.8+b, 30.9+c)) for a, b, c in balls]

# ------------------------------------------------------------------ the cup
cup = [drum(RC, 40, ZR-9.6, 160, course=2.9, length=6.2), drum(RC+1.1, 40, 61, 160, course=2.9, length=6.2), moulding(RC+1.0, 61, 1.8, .9, 160),
       cyl(RC, ZR-9.7, ZR, 160), moulding(RC, ZR-8.6, 1.2, 1.7, 160), arcade(RC+1.2, ZR-7.2, 5.4, 56, n=160, inner=5), moulding(RC+.6, ZR-1.75, 1.35, 1.5, 160)]
wl = lambda m, a, z, r=RC: on_wall(m, CUP, r-.25, a, z)
oriel = U([cut(cyl(2.9, 0, 8.2, 8).rotate((0, 0, 22.5)), [plate(lancet(1.35, 5.0, 1.6), -5, -1.9).rotate((0, 0, a)) for a in (-45, 0, 45)]), rev([(0, -4), (.6, -4), (2.9, 0), (0, 0)], 8).rotate((0, 0, 22.5)), roof(3.7, 8.6, 16.4, tip=.6, knob=.6), moulding(2.5, 0, .6, .7, 24)])
cup += [wl(oriel, 44, 77.5), wl(window(4.2, 7.2), 62, 79)] + [wl(window(5.4, 8), a, 76) for a in (100, 140, 180, 220, 262)] + [wl(window(5, 7), a, 50.5, RC+1.1) for a in (120, 160, 200, 240)]
parts += [put(U(cup[:7]), *CUP)] + cup[7:]

# portal with stepped arch, steep gable and shoulders
px, py = -2.9, -35.0
arch = lambda w, d, top: plate(round_arch(w, top-w/2, ZT-.01), py-3, py+d)
gab = [(-8.6, 40), (8.6, 40), (8.6, 74.5), (0, 90), (-8.6, 74.5)]
por = cut(plate(gab, py, -20), [arch(14.6, .7, 76.2), arch(13.0, 1.5, 75.3), arch(11.3, 7.5, 74.4)])
sl = 15.5/8.6
por = U([por] + [plate([(0, 91.5), (s*10.2, 91.5-sl*10.2), (s*10.2, 91.5-sl*10.2-2.2), (0, 91.5-2.9)], py-1.2, -22) for s in (-1, 1)]
        + [box(s*8.2-.9, s*8.2+.9, py-.9, -22, ZT-2, 73.2) for s in (-1, 1)] + [box(s*8.2-1.25, s*8.2+1.25, py-1.3, -22, 71.6, 73.0) for s in (-1, 1)] + [box(s*8.2-1.25, s*8.2+1.25, py-1.3, -22, ZT-1, ZT+1.5) for s in (-1, 1)]
        + [plate([(2.4*math.cos(a), 81.6+2.4*math.sin(a)) for a in np.linspace(0, 2*math.pi, 29)[:-1]], py-.8, -25), M.sphere(1.0, 14).translate((0, py-.4, 86.2)), M.sphere(1.0, 14).translate((0, py-.6, 92))])
por = cut(por, [plate([(1.55*math.cos(a), 81.6+1.55*math.sin(a)) for a in np.linspace(0, 2*math.pi, 25)[:-1]], py-3, py+.5)])
for s in (-1, 1):
    por = U([por, plate([(s*5, 69), (s*10.6, 74.5), (s*10.6, 80.6), (s*5, 80.6)], py+1.4, -18), M.hull(U([box(min(s*4, s*11.4), max(s*4, s*11.4), py+.6, -18, 80.2, 81.5), box(min(s*4, s*10.8), max(s*4, s*10.8), py+5, -18, 85.2, 85.7)]))])
parts.append(put(por, px, 0))

# ------------------------------------------------------------------ towers
# main tower: octagonal belfry, dormers and the ball finial, 150 mm
R1 = 7.7
main = [drum(R1, 40, 106, 64, length=4.6), moulding(R1, 104.2, 1.5, 1.6, 64), cyl(R1+.6, 104, 106.5, 64), gallery(8.3, 105.6, 114, 12, 1.1), rev([(0, 112.2), (8.4, 112.2), (10.2, 114.2), (10.2, 115.3), (8.6, 116.6), (7.5, 119), (0, 119)], 72), rev([(0, 115), (7.75, 115), (7.75, 118.4), (6.0, 126.5), (1.95, 142.2), (1.95, 144.8), (0, 144.8)], 8).rotate((0, 0, 22.5)), moulding(1.7, 142.0, .5, .5, 24), M.sphere(2.9, 32).translate((0, 0, 147.1))]
main += [put(rev([(3, z), (r+.22, z), (r+.22, z+.5), (3, z+.5)], 8).rotate((0, 0, 22.5)), 0, 0) for z, r in ((127.5, 5.8), (134.5, 3.98))]
dorm = cut(U([plate([(-1.25, 0), (1.25, 0), (1.25, 2.6), (0, 5.9), (-1.25, 2.6)], -.9, 4)] + [plate([(0, 6.9), (s*1.75, 2.2), (s*1.75, 1.2), (0, 5.5)], -1.4, 4) for s in (-1, 1)]), [plate(lancet(1.0, 2.7, .6), -3, -.1)])
main += [on_wall(dorm, (0, 0), 6.9, 45*i-18, 116.8) for i in range(8)]
main += [on_wall(window(4.7, 7.6), (0, 0), R1-.35, a, 87.5) for a in (-4, -95)] + [on_wall(window(4.6, 6.5), (0, 0), R1-.35, -60, 64)]
T1 = (-22.0, -22.2); parts.append(put(U(main), *T1))
# slim stair tower behind it
parts.append(turret(-30.4, -.5, 40, 102.5, 113.5, 128, 4.0, 3.8, 5.2, [moulding(4.0, z, .9, .8, 48) for z in (66, 80, 92)]))
# front right turret with pinnacles
ex = [on_wall(cut(U([plate([(-1.6, 0), (1.6, 0), (1.6, 1.3), (0, 5.0), (-1.6, 1.3)], -.7, 3.2)] + [plate([(0, 5.9), (s*2.2, .8), (s*2.2, -.2), (0, 4.6)], -1.2, 3.2) for s in (-1, 1)]), [plate(lancet(1.1, 2.4, .4), -3, -.05)]), (0, 0), 5.9, 90*i, 80.0) for i in range(4)]
ex += [on_wall(U([cyl(.8, 79, 84, 8), M.cylinder(2.0, 1.0, .4, 8).translate((0, 0, 84))]), (0, 0), 6.55, 45+90*i, 0) for i in range(4)]
parts += [turret(15.0, -28.9, 40, 70.4, 79.8, 104.5, 6.0, 5.8, 7.1, ex), on_wall(window(4.2, 6.4), (15.0, -28.9), 5.75, -2, 57.5)]
# left group: corner turret, flared turret, chapel
parts += [turret(-44.2, -17.0, 40, 64, 73.5, 89.5, 4.0, 4.0, 5.3)]
parts += [put(U([drum(6.4, 40, 57, 56, length=4.2), rev([(0, 55.6), (5.9, 55.6), (7.6, 57.3), (7.6, 58), (5.9, 60.2), (4.7, 63.2), (4.2, 66), (0, 66)], 40)]), -27.6, -32.4), turret(-27.6, -32.4, 60, 66, 77, 90, 4.0, 3.9, 5.2), on_wall(window(4.3, 5.6, corbels=False), (-27.6, -32.4), 6.1, 14, 47.5)]
parts += [put(house(9.6, 13, 15, 9.2, (4.8, 7.4)), -38.8, -33.0, ZT-.5, -10)]
# front left chapel, standing on the rock
parts += [put(U([house(9.2, 14, 19, 9.0, (4.6, 8)), box(-5.3, 5.3, -.8, 8, -22, .8)]), -33.2, -41.0, 22.3, -14), put(U([cyl(1.5, 40, 50, 8, .9), roof(2.0, 49.5, 56, tip=.6, knob=.6)]), -32.8, -36.4)]
# right group
parts += [put(U([brick_box(14.5, 13, 0, 26), box(-7.9, 7.9, -7.1, 7.1, 25.0, 27.0)]), 26.4, -39.0, 0, 14), put(house(7.6, 11.5, 7.2, 6.8, (3.9, 3.8), 1.1), 27.2, -44.2, 26.8, 26)]
parts += [turret(31.6, -34.6, 20, 44.8, 52.3, 66, 3.7, 3.6, 4.8, [moulding(3.7, 34.5, .8, .7, 40)])]
bat = U([brick_box(10.2, 10.2, 10, 47.5), M.hull(U([box(-5.1, 5.1, -5.1, 5.1, 45.4, 46), box(-5.9, 5.9, -5.9, 5.9, 46.8, 48.2)]))] + [box(x-1.05, x+1.05, y-1.05, y+1.05, 48, 50.4) for x in (-4.8, -1.6, 1.6, 4.8) for y in (-4.8, -1.6, 1.6, 4.8) if max(abs(x), abs(y)) > 4])
parts += [put(bat, 41.0, -20.5, 0, 12), put(window(4.2, 5.4, corbels=False), 42.3, -25.6, 36, 12), turret(40.6, -20.2, 46, 49.2, 56, 69.5, 3.4, 3.5, 4.8)]
parts += [turret(43.0, -5.0, 20, 60, 68.5, 83, 3.7, 3.7, 4.9)]
parts += [on_wall(window(5.6, 6.4), A[0], A[1]-.2, 8, 29.5)]
# back (not visible in the photo): same vocabulary, quieter
parts += [turret(28.5, 37.5, 20, 58, 67, 81, 4.2, 4.1, 5.4), turret(-21.0, 36.0, 20, 66, 75.5, 91, 4.6, 4.4, 5.8), put(house(9.6, 12, 14, 8.6, (4.8, 6.8)), 4.5, 47.6, ZT-9, 180), put(brick_box(12, 9, 0, ZT-8.6), 4.5, 44.0)]
parts += [on_wall(window(5.2, 6.2), A[0], A[1]-.2, a, 28) for a in (95, 128, 207)]

# ------------------------------------------------------------------ join, hollow, trim
body = U(parts)
body = cut(body, [put(plate(round_arch(11.3, 74.4-5.65, ZT+.01), py-2, -27.5), px, 0), put(cyl(RI, 4.0, ZR-.9, 160), *CUP), put(cyl(RI, ZR-.91, ZR+.01, 160, RI+.7), *CUP), box(-99, 99, -99, 99, -50, 0)])
pcs = sorted(body.decompose(), key=lambda p: -p.volume()); print('pieces', len(pcs), [round(p.volume(), 2) for p in pcs[1:8]])
k = pcs[0].to_mesh(); t = trimesh.Trimesh(k.vert_properties[:, :3], k.tri_verts, process=False)
print('size', t.extents.round(2), 'faces', len(t.faces), 'watertight', t.is_watertight, 'volume cm3', round(t.volume/1000, 1))
t.apply_translation([-(t.bounds[0][0]+t.bounds[1][0])/2, -(t.bounds[0][1]+t.bounds[1][1])/2, 0]); f = np.array([110, 115, 150])/t.extents; print('fit', f.round(4)); t.apply_transform(np.diag([*f, 1])); print('final', t.extents.round(2), t.is_watertight)
# close edges where two stones only touch, and drop sealed air pockets
def as_saved(t): u = trimesh.Trimesh(t.vertices.astype(np.float32), t.faces, process=False); u.merge_vertices(); return u
for _ in range(6):
    u = as_saved(t); e, c = np.unique(np.sort(u.edges, axis=1), axis=0, return_counts=True); bad = u.vertices[e[c != 2]]
    if not len(bad): break
    m = M(Mesh(t.vertices.astype(np.float32), t.faces.astype(np.uint32)))
    m = U([m] + [M.hull_points(np.vstack([b+d for b in q for d in .45*np.array([(x, y, z) for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)])])) for q in bad])
    k = m.to_mesh(); t = trimesh.Trimesh(k.vert_properties[:, :3], k.tri_verts, process=False)
t = max(as_saved(t).split(only_watertight=False), key=lambda p: p.volume)
print('saved', t.extents.round(2), 'watertight', t.is_watertight, 'shells', t.body_count, 'faces', len(t.faces), 'cm3', round(t.volume/1000, 1))
out = sys.argv[1] if len(sys.argv) > 1 else 'castle-pen-holder.stl'
t.export(out); t.export(out.replace('.stl', '.3mf'))
