"""Blend the best takes into one figure.
  python3 assemble.py full.ply top.ply groom.ply bride.ply figure.ply [voxel_mm]
Every source becomes a signed distance field in mm; fields are cross-faded at the waist and necks, so there are no cut lines."""
import sys, math, time, numpy as np, trimesh
from scipy.spatial import cKDTree
from skimage import measure
from manifold3d import Manifold as M, Mesh, OpType
H, PH, CX, TOP = 171.0, 483.0, 246.0, 75.0                       # figure height mm; photo: height px, centre x, top y
mmz = lambda y: H*(1-(y-TOP)/PH); mmx = lambda x: (x-CX)/PH*H
t0 = time.time(); say = lambda *a: print('%4ds' % (time.time()-t0), *a, flush=True)
class Part:
    def __init__(s, p):
        t = trimesh.load(p, process=False); b = M(Mesh(np.asarray(t.vertices, np.float32), np.asarray(t.faces, np.uint32))); assert b.status().name == 'NoError', p
        k = max(b.decompose(), key=lambda m: m.volume()).to_mesh(); t = trimesh.Trimesh(np.asarray(k.vert_properties)[:, :3], k.tri_verts, process=False)
        s.v = np.asarray(t.vertices, float); s.n = np.asarray(t.vertex_normals, float)
    def move(s, R, k, t): s.v = s.v@R.T*k+t; s.n = s.n@R.T
    def place(s, x, y, w, h):                                    # put on its rectangle in the photo
        a, b = s.v.min(0), s.v.max(0); k = h/PH*H/(b[2]-a[2]); s.move(np.eye(3), k, -k*np.array([(a[0]+b[0])/2, (a[1]+b[1])/2, a[2]])+[mmx(x+w/2), 0, mmz(y+h)])
    def fit(s, o, zlo, x0, x1, rots=(-12, 0, 12), srange=(.93, 1.12), keep=.8, n=12000, turn=True):   # trimmed similarity ICP onto o
        r = np.random.default_rng(0); pick = lambda P: P[r.permutation(len(P))[:n]]
        T = pick(o.v[(o.v[:, 2] > zlo) & (o.v[:, 0] > x0) & (o.v[:, 0] < x1)]); S = pick(s.v[s.v[:, 2] > zlo+1]); kd = cKDTree(T); best = None
        for a in np.radians(rots):
            R = np.array([[math.cos(a), -math.sin(a), 0], [math.sin(a), math.cos(a), 0], [0, 0, 1]]); k = 1.; t = T.mean(0)-R@S.mean(0)
            for _ in range(60):
                d, i = kd.query(S@R.T*k+t, workers=4); g = d <= np.quantile(d, keep); A, B = S[g], T[i[g]]; ca, cb = A.mean(0), B.mean(0)
                u, D, vt = np.linalg.svd((B-cb).T@(A-ca)); E = np.array([1, 1, np.sign(np.linalg.det(u@vt))]); R = u@np.diag(E)@vt if turn else np.eye(3); k = float(np.clip(((B-cb)*((A-ca)@R.T)).sum()/((A-ca)**2).sum(), *srange)); t = cb-k*R@ca
            if best is None or d[g].mean() < best[0]: best = (d[g].mean(), R, k, t)
        e, R, k, t = best; s.move(R, k, t); say('fit %.2f mm, scale %.3f, turn %.1f' % (e, k, math.degrees(math.acos(min(1, (np.trace(R)-1)/2)))))
    def sdf(s, P):                                               # negative inside; smooth, from the 4 nearest surface points
        if not hasattr(s, 'kd'): s.kd = cKDTree(s.v)
        d, i = s.kd.query(P, k=4, workers=4); near = d[:, 0] < 1.2; out = np.empty(len(P), np.float32)
        e = np.einsum('nki,nki->nk', P[:, None]-s.v[i], s.n[i]); w = 1/(d**2+.01); f = (e*w).sum(1)/w.sum(1); out[:] = np.where(near, f, np.sign(f)*d[:, 0]); return out
step = lambda a, b, x: (lambda q: q*q*(3-2*q))(np.clip((x-a)/(b-a), 0, 1))
def main(full, top, groom, bride, out, vox=.3):
    F, T, G, B = map(Part, (full, top, groom, bride)); F.place(122, 75, 248, 483); T.place(122, 75, 247, 278); T.fit(F, mmz(345), -99, 99, (0,), (.9, 1.1), .75)
    G.place(150, 75, 78, 130); G.fit(T, mmz(184), mmx(146), mmx(234), (0,), turn=False); B.place(252, 109, 85, 117); B.fit(T, mmz(205), mmx(250), mmx(345), (0,), turn=False)
    def field(P):
        x, z = P[:, 0], P[:, 2]; q = step(mmx(236), mmx(250), x); lo_, hi_ = mmz(319)+(mmz(347)-mmz(319))*q, mmz(299)+(mmz(313)-mmz(299))*q
        wt = step(lo_, hi_, z); right = step(mmx(240), mmx(246), x)
        wg = step(mmz(191), mmz(185), z)*(1-right); hand = step(mmz(190), mmz(183), z); wb = step(mmz(221), mmz(209), z)*(hand*right+(1-hand)*step(mmx(257), mmx(263), x))
        W = {F: 1-wt, T: wt*(1-wg)*(1-wb), G: wt*wg, B: wt*wb*(1-wg)}; r = np.zeros(len(P), np.float32)
        for p, w in W.items():
            m = w > 1e-3
            if m.any(): r[m] += w[m]*p.sdf(P[m])
        return r
    lo = np.array([min(p.v[:, i].min() for p in (F, T, G, B)) for i in range(3)])-2; hi = np.array([max(p.v[:, i].max() for p in (F, T, G, B)) for i in range(3)])+2
    C = 4; n = (np.ceil((hi-lo)/(vox*C)).astype(int)+1); g = np.stack(np.meshgrid(*[np.arange(k) for k in n], indexing='ij'), -1).reshape(-1, 3); f = field(lo+g*vox*C).reshape(n); say('coarse', n)
    N = (n-1)*C+1; V = np.repeat(np.repeat(np.repeat(f, C, 0), C, 1), C, 2)[:N[0], :N[1], :N[2]].astype(np.float32); cells = np.argwhere(np.abs(f) < vox*C*1.5)
    o = np.stack(np.meshgrid(*[np.arange(C)]*3, indexing='ij'), -1).reshape(-1, 3)
    for ch in np.array_split(cells, max(1, len(cells)*C**3//1500000)):
        I = (ch[:, None]*C+o).reshape(-1, 3); I = I[(I < N).all(1)]; V[I[:, 0], I[:, 1], I[:, 2]] = field(lo+I*vox)
    say('fine', N, len(cells)*C**3); v, fc, _, _ = measure.marching_cubes(V, 0); v = v*vox+lo
    t = trimesh.Trimesh(v, fc, process=False)
    if t.volume < 0: t.invert()
    trimesh.smoothing.filter_taubin(t, iterations=6); m = M(Mesh(np.asarray(t.vertices, np.float32), np.asarray(t.faces, np.uint32))); L = sorted(m.decompose(), key=lambda q: -q.volume()); say('figure parts', len(L), [round(q.volume(), 1) for q in L[:5]])
    bb = L[0].bounding_box(); k = L[0].translate((7.5, -20-bb[1], 5.7-bb[2])).to_mesh(); trimesh.Trimesh(np.asarray(k.vert_properties)[:, :3], k.tri_verts, process=False).export(out); say('saved', out)
if __name__ == '__main__': main(*sys.argv[1:6], *(float(a) for a in sys.argv[6:7]))
