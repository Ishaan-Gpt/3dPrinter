"""Photo cutout (RGBA PNG) -> 3D mesh with TripoSG (MIT) on a plain CPU.
  python photo_to_mesh.py shape  cutout.png out_prefix --seeds 1 2 --steps 30     # saves out_prefix_s1.pt ...
  python photo_to_mesh.py mesh   out_prefix_s1.pt out.ply --depth 9
Needs the TripoSG code (TRIPOSG_CODE) and weights (TRIPOSG_WEIGHTS)."""
import argparse, os, sys, time
import numpy as np, torch
sys.path.insert(0, os.environ.get('TRIPOSG_CODE', '/home/user/vast-ai-research/triposg'))
W = os.environ.get('TRIPOSG_WEIGHTS', '/home/user/weights/TripoSG')
BF = torch.bfloat16

def load_image(path, pad=.1):
    from PIL import Image
    im = np.asarray(Image.open(path).convert('RGBA')).astype(np.float32)/255; a = im[..., 3:]
    ys, xs = np.where(a[..., 0] > .02); rgb = im[..., :3]*a + (1-a); rgb = rgb[ys.min():ys.max()+1, xs.min():xs.max()+1]
    h, w = rgb.shape[:2]; s = int(max(h, w)*(1+2*pad)); out = np.ones((s, s, 3), np.float32)
    out[(s-h)//2:(s-h)//2+h, (s-w)//2:(s-w)//2+w] = rgb
    return Image.fromarray((out*255).round().astype(np.uint8))

@torch.inference_mode()
def shape(a):
    from transformers import Dinov2Model, BitImageProcessor
    from triposg.models.transformers import TripoSGDiTModel
    from triposg.schedulers import RectifiedFlowScheduler
    img = load_image(a.image); t0 = time.time()
    enc = Dinov2Model.from_pretrained(W+'/image_encoder_dinov2', torch_dtype=torch.float32).eval()
    px = BitImageProcessor.from_pretrained(W+'/feature_extractor_dinov2')(img, return_tensors='pt').pixel_values
    c = enc(px).last_hidden_state; del enc; cond = torch.cat([torch.zeros_like(c), c]).to(BF); print('image', tuple(px.shape), 'tokens', tuple(c.shape), flush=True)
    dit = TripoSGDiTModel.from_pretrained(W+'/transformer', torch_dtype=BF, low_cpu_mem_usage=True).eval(); print('loaded', round(time.time()-t0), 's', flush=True)
    for seed in a.seeds:
        sch = RectifiedFlowScheduler.from_pretrained(W+'/scheduler'); sch.set_timesteps(a.steps); t0 = time.time()
        x = torch.randn((1, a.tokens, dit.config.in_channels), generator=torch.Generator().manual_seed(seed))
        for i, t in enumerate(sch.timesteps):
            v = dit(torch.cat([x, x]).to(BF), t.expand(2), encoder_hidden_states=cond, return_dict=False)[0].float(); u, w = v.chunk(2)
            x = sch.step(u + a.guidance*(w-u), t, x, return_dict=False)[0]
            if i in (0, 4) or i == a.steps-1: print(f'seed {seed} step {i+1}/{a.steps} {time.time()-t0:.0f}s', flush=True)
            if a.bench and i == 2: return
        torch.save(x, f'{a.out}_s{seed}.pt')

@torch.inference_mode()
def mesh(a):
    import trimesh
    from skimage import measure
    from triposg.models.autoencoders import TripoSGVAEModel
    vae = TripoSGVAEModel.from_pretrained(W+'/vae', torch_dtype=torch.float32).eval(); z = torch.load(a.image, weights_only=True).float(); t0 = time.time(); B = 1.005
    kv = {}
    def f(q, fine=False):                      # field at points, positive inside; full precision only for the last level
        out = []
        with torch.autocast('cpu', BF, enabled=not fine):
            for c in q.split(40000): o, kv[fine] = vae.decoder(vae.post_quant(z), vae.embedder(c[None]), kv.get(fine)); out.append(-o.float().reshape(-1))
        return torch.cat(out)
    pts = lambda idx, n: (idx.float()/(n-1)*2-1)*B
    n = 129; g = torch.stack(torch.meshgrid(*[torch.arange(n)]*3, indexing='ij'), -1).reshape(-1, 3); v = f(pts(g, n)).view(n, n, n); print('coarse', round(time.time()-t0), 's', flush=True)
    for lv in range(a.depth-7):                 # refine only where the surface passes
        m = 2*n-1; up = torch.nn.functional.interpolate(v[None, None], size=(m, m, m), mode='trilinear', align_corners=True)[0, 0]
        s = (v > 0).float()[None, None]; P = torch.nn.functional.max_pool3d; near = (P(s, 3, 1, 1)-(1-P(1-s, 3, 1, 1)))[0, 0] > 0
        near = torch.nn.functional.interpolate(near.float()[None, None], size=(m, m, m), mode='trilinear', align_corners=True)[0, 0] > .5
        idx = near.nonzero(); print('level', m, 'points', len(idx), flush=True); up[idx[:, 0], idx[:, 1], idx[:, 2]] = f(pts(idx, m), lv == a.depth-8); v, n = up, m
        print(' ', round(time.time()-t0), 's', flush=True)
    v[0], v[-1], v[:, 0], v[:, -1], v[:, :, 0], v[:, :, -1] = (-1,)*6
    V, F, _, _ = measure.marching_cubes(v.numpy(), 0); V = (V/(n-1)*2-1)*B
    t = trimesh.Trimesh(V[:, [0, 2, 1]]*[1, -1, 1], F[:, ::-1] if a.flip else F, process=False)       # Y-up -> Z-up, front to -Y
    if t.volume < 0: t.invert()
    t.export(a.out); print(a.out, len(t.faces), 'faces', t.extents.round(3), 'watertight', t.is_watertight, round(time.time()-t0), 's')

p = argparse.ArgumentParser(); p.add_argument('mode', choices=['shape', 'mesh']); p.add_argument('image'); p.add_argument('out')
p.add_argument('--seeds', type=int, nargs='+', default=[1]); p.add_argument('--steps', type=int, default=30); p.add_argument('--tokens', type=int, default=2048)
p.add_argument('--guidance', type=float, default=7.0); p.add_argument('--depth', type=int, default=9); p.add_argument('--bench', action='store_true'); p.add_argument('--flip', action='store_true')
a = p.parse_args(); torch.set_num_threads(int(os.environ.get('THREADS', os.cpu_count()))); (shape if a.mode == 'shape' else mesh)(a)
