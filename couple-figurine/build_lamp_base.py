"""Lamp post and round plinth for the couple figurine. Millimetres, Z up, viewer at -Y. Sizes read off the photo at 2.78 px/mm."""
import math, sys
import numpy as np, trimesh
from manifold3d import Manifold as M, CrossSection as CS, OpType
def rev(p, n=96):
    a = sum(u[0]*v[1]-v[0]*u[1] for u, v in zip(p, p[1:]+p[:1])); return M.revolve(CS([p if a > 0 else p[::-1]]), n)
U = lambda L: M.batch_boolean(L, OpType.Add)
BASE_R, BASE_H = 57.5, 6.5
base = rev([(0, 0), (BASE_R-1.2, 0), (BASE_R, 1.2), (BASE_R, 3.2), (BASE_R-.7, 3.9), (BASE_R-.7, 4.5), (BASE_R-2.6, BASE_H), (0, BASE_H)], 200)
P = [(0, -1), (9.2, -1), (9.2, 3.6), (8.6, 4.6), (8.6, 5.6), (7.4, 7.2), (7.4, 37.6), (8.0, 38.4), (8.0, 40), (6.6, 41.4), (6.0, 43.0), (6.0, 43.8), (5.0, 45), (4.1, 46.6), (4.0, 143.6), (5.1, 145), (5.1, 146), (4.4, 146.8), (4.4, 148), (6.9, 150.6), (6.9, 152.4), (6.1, 153.2), (0, 153.2)]
lantern = rev([(0, 152), (6.3, 152), (10.2, 173.6), (0, 173.6)], 8).rotate((0, 0, 22.5))
panes = []
for i in range(8):                          # recessed glass between eight ribs
    c = math.cos(math.pi/8); q = [(-1.75, 154.6), (1.75, 154.6), (3.0, 172), (-3.0, 172)]
    m = M.extrude(CS([q]), 6).rotate((90, 0, 0)); ang = math.degrees(math.atan2((10.2-6.3)*c, 21.6))
    m = m.translate((0, 0, -152)).rotate((ang, 0, 0)).translate((0, -6.3*c+.75, 152)); panes.append(m.rotate((0, 0, 45*i)))
lantern = M.batch_boolean([lantern]+panes, OpType.Subtract)
top = rev([(0, 171), (9.6, 171), (12.9, 174.4), (12.9, 175.6), (11.4, 176.6), (11.0, 178.4), (9.6, 179.4), (9.0, 181.2), (7.2, 182.6), (5.2, 185), (4.4, 188.6), (4.5, 190), (5.5, 191.1), (5.5, 192), (3.2, 193.0), (1.5, 193.6), (0, 193.6)])
knob = U([M.sphere(1.9, 40).translate((0, 0, 194.9)), M.sphere(1.0, 24).translate((0, 0, 196.9))])
lamp = U([rev(P), lantern, top, knob])
lamp = lamp.scale((1, 1, (200-BASE_H)/(197.9))).translate((-41.5, 13, BASE_H))
m = U([base, lamp]); k = m.to_mesh(); t = trimesh.Trimesh(k.vert_properties[:, :3], k.tri_verts, process=False)
print('pieces', len(m.decompose()), 'size', t.extents.round(2), 'watertight', t.is_watertight, 'cm3', round(t.volume/1000, 1)); t.export(sys.argv[1])
