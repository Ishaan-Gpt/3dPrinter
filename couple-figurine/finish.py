"""Turn painted detail in the photo into shallow relief, then join lamp and base.
  python3 finish.py figure.ply photo.png proj.json lamp-and-base.stl out.stl [masks.png]"""
import sys, json, numpy as np, cv2, trimesh
from scipy.ndimage import map_coordinates
from manifold3d import Manifold as M, Mesh, OpType
fig, photo, pj, stand, out = sys.argv[1:6]; S = 4
im = cv2.resize(cv2.imread(photo), None, fx=S, fy=S, interpolation=cv2.INTER_CUBIC); L, A, B = [c.astype(float) for c in cv2.split(cv2.cvtColor(im, cv2.COLOR_BGR2LAB))]
Bl, Gr, Rd = [c.astype(float) for c in cv2.split(im)]
def poly(*P): m = np.zeros(L.shape, np.uint8); [cv2.fillPoly(m, [(np.array(p)*S).round().astype(np.int32)], 1) for p in P]; return m > 0
def clean(m, mn=30): n, l, st, _ = cv2.connectedComponentsWithStats(m.astype(np.uint8)); return np.isin(l, [i for i in range(1, n) if st[i, 4] >= mn])
soft = lambda m, s=2.6: cv2.GaussianBlur(m.astype(np.float32), (0, 0), s)
yy, xx = np.mgrid[:L.shape[0], :L.shape[1]]/S
beard = clean(poly([(156, 144), (163, 152), (169, 157), (188, 157), (207, 160), (218, 154), (218, 170), (204, 190), (180, 190), (163, 180)]) & ~poly([(175, 160), (204, 161), (201, 169.5), (178, 168.5)]) & (L < 105), 60)
hair = .8+.2*np.sin(2*np.pi*(xx*.42+1.1*np.sin(yy*.35)))                       # fine strands in the beard
brow = {'groom': poly([(166, 123), (192, 126), (192, 132), (166, 133)], [(194, 129), (216, 133), (216, 140), (194, 134)]) & (L < 95),
        'bride': poly([(267, 147), (285, 149), (285, 156), (267, 156)], [(291, 151), (309, 155), (309, 163), (291, 158)]) & (L < 95)}
eye = {'groom': poly([(170, 131.5), (187, 132.5), (187, 140), (170, 140)], [(197, 137), (214, 138.5), (214, 146), (197, 145)]) & (L < 92),
       'bride': poly([(266, 156), (285, 157), (285, 165), (266, 165)], [(291, 160.5), (310, 162), (310, 170), (291, 169)]) & (L < 92)}
vest = poly([(137, 208), (166, 193), (206, 193), (231, 208), (222, 250), (206, 296), (192, 316), (176, 312), (161, 296), (147, 250)], [(142, 330), (164, 334), (178, 356), (142, 356)], [(212, 326), (237, 326), (237, 354), (205, 354)])
flowers = clean(vest & (Rd-Bl > 12) & (L > 70), 120)                        # pink and gold on the blue vest
gold = clean(poly([(306, 232), (318, 222), (342, 222), (335, 240), (300, 300), (244, 378), (238, 374), (240, 350), (264, 300)], [(228, 515), (346, 505), (346, 558), (228, 558)], [(338, 496), (370, 496), (370, 514), (338, 514)], [(336, 250), (366, 250), (366, 278), (336, 278)]) & (Gr-Bl > 58) & (Rd-Gr < 95) & (L > 105), 160)
bindi = poly([(285.5, 147), (290.5, 147), (290.5, 156), (285.5, 156)]) & (L < 125)
chain = clean(poly([(255, 213), (268, 213), (269, 240), (276, 268), (268, 272), (258, 250)]) & (Rd-Bl > 60) & (Gr-Bl > 45) & (Rd-Gr < 95) & (L > 95), 60)     # left strand of the necklace
LAY = [('body', .65*soft(chain, 2.2)), ('groom', .50*soft(beard)*hair), ('bride', .55*soft(bindi, 1.6)), ('groom', .35*soft(brow['groom'], 2)), ('bride', .30*soft(brow['bride'], 2)), ('groom', -.42*soft(eye['groom'], 1.8)), ('bride', -.40*soft(eye['bride'], 1.8)), ('body', .50*soft(flowers)), ('body', .32*soft(gold))]
if len(sys.argv) > 6: g = im.copy()*.45; [g.__setitem__(np.abs(m) > .12, c) for (_, m), c in zip(LAY, [(255, 255, 0), (0, 200, 255), (0, 0, 255), (0, 255, 0), (0, 255, 0), (255, 0, 255), (255, 0, 255), (80, 80, 255), (0, 220, 220)])]; cv2.imwrite(sys.argv[6], g[60*S:600*S, 110*S:400*S].astype(np.uint8))
t = trimesh.load(fig, process=False); v = np.asarray(t.vertices, float); n = np.asarray(t.vertex_normals); P = json.load(open(pj)); disp = np.zeros(len(v))
for reg in P:
    a, e, s, cx, cy = P[reg]; a, e = np.radians([a, e]); x = v[:, 0]*np.cos(a)+v[:, 1]*np.sin(a); y = -v[:, 0]*np.sin(a)+v[:, 1]*np.cos(a)
    q = np.c_[cx+s*x, cy-s*(v[:, 2]*np.cos(e)+y*np.sin(e))]*S; d = y*np.cos(e)-v[:, 2]*np.sin(e); view = np.array([-np.sin(a)*np.cos(e), np.cos(a)*np.cos(e), -np.sin(e)])
    k = np.round(q/4).astype(int); hh, ww = L.shape[0]//4+2, L.shape[1]//4+2; ok = (k >= 0).all(1) & (k[:, 0] < ww) & (k[:, 1] < hh); Z = np.full((hh, ww), 1e9); np.minimum.at(Z, (k[ok, 1], k[ok, 0]), d[ok])
    vis = np.zeros(len(v)); vis[ok] = (d[ok] < Z[k[ok, 1], k[ok, 0]]+1.3); f = -(n@view); w = vis*np.clip((f-.2)/.25, 0, 1)
    for r, m in LAY:
        if r == reg: disp += w*map_coordinates(m, [q[:, 1], q[:, 0]], order=1, mode='constant')
adj = trimesh.graph.edges_to_coo(t.edges, count=len(v)).tocsr().astype(float); adj.data[:] = 1; adj = adj.maximum(adj.T); deg = np.asarray(adj.sum(1)).ravel(); disp = .4*disp+.6*(adj@disp)/deg
v = v+n*disp[:, None]; print('relief mm', disp.min().round(2), disp.max().round(2), 'vertices', int((np.abs(disp) > .05).sum()))
man = lambda v, f: M(Mesh(np.asarray(v, np.float32), np.asarray(f, np.uint32)))
b = man(v, t.faces); assert b.status().name == 'NoError'; st = trimesh.load(stand, process=False); st.merge_vertices(); r = (b.simplify(.015)+man(st.vertices, st.faces)); D = sorted(r.decompose(), key=lambda q: -q.volume())
k = D[0].to_mesh(); u = trimesh.Trimesh(np.asarray(k.vert_properties)[:, :3].astype(np.float32), k.tri_verts, process=False); u.merge_vertices(); u.update_faces(u.nondegenerate_faces(height=0) if False else np.ones(len(u.faces), bool))
u = max(u.split(only_watertight=False), key=lambda p: p.volume); print('parts', len(D), 'size', u.extents.round(1), 'watertight', u.is_watertight, 'shells', u.body_count, 'faces', len(u.faces), 'cm3', round(u.volume/1000, 1)); u.export(out); u.export(out.replace('.stl', '.3mf'))
