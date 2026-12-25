"""Find how the photo was looking at the figure, per region, by matching outlines. Writes proj.json and an overlay."""
import sys, json, numpy as np, cv2, trimesh
from scipy.optimize import minimize
t=trimesh.load(sys.argv[1],process=False); v=np.asarray(t.vertices); mask=cv2.imread('mask.png',0)>127; im=cv2.imread('ref.png'); K=2
M2=cv2.resize(mask.astype(np.uint8),None,fx=K,fy=K,interpolation=cv2.INTER_NEAREST)
def proj(p,P): a,e,s,cx,cy=p; a,e=np.radians([a,e]); x=P[:,0]*np.cos(a)+P[:,1]*np.sin(a); y=-P[:,0]*np.sin(a)+P[:,1]*np.cos(a); return np.c_[cx+s*x, cy-s*(P[:,2]*np.cos(e)+y*np.sin(e))], y*np.cos(e)-P[:,2]*np.sin(e)
def raster(p,P):
    q=np.round(proj(p,P)[0]*K).astype(int); m=np.zeros(M2.shape,np.uint8); k=(q>=0).all(1)&(q[:,0]<m.shape[1])&(q[:,1]<m.shape[0]); m[q[k,1],q[k,0]]=1; return cv2.morphologyEx(m,cv2.MORPH_CLOSE,np.ones((5,5),np.uint8))
H=v[:,2].max()-v[:,2].min(); s0=483/H; p0=[0,6,s0,246-s0*7.5,75+s0*v[:,2].max()]
regs={'body':(0,0,497,607),'groom':(140,60,241,186),'bride':(243,95,350,205)}; out={}
for n,(x0,y0,x1,y1) in regs.items():
    c=proj(out.get('body',p0),v)[0]; P=v[(c[:,0]>x0-8)&(c[:,0]<x1+8)&(c[:,1]>y0-8)&(c[:,1]<y1+14)]; P=P[np.random.default_rng(0).permutation(len(P))[:160000]]; W=np.zeros(M2.shape,bool); W[y0*K:y1*K,x0*K:x1*K]=1
    f=lambda p: ((raster(p,P)!=M2)&W).sum()/(M2[W].sum())+(0 if n=='body' else .0006*((p[0]-out['body'][0])**2+(p[1]-out['body'][1])**2))
    b=np.array(out.get('body',p0),float); r=minimize(f,b,method='Nelder-Mead',options=dict(initial_simplex=np.vstack([b]+[b+d for d in np.diag([5,5,.06,4,4])]),maxiter=160,xatol=.02,fatol=1e-4)); out[n]=r.x.tolist(); print(n,np.round(r.x,2),'mismatch %.3f'%r.fun)
json.dump(out,open('proj.json','w'))
def shade(p,S=4):                         # z-buffered normal shading in photo coordinates
    q,d=proj(p,v); q=np.round(q*S).astype(int); n=np.asarray(t.vertex_normals); l=np.clip(n@np.array([-.45,-.75,.48]),0,1); o=np.argsort(-d); h,w=607*S,497*S; k=(q[o]>=0).all(1)&(q[o,0]<w)&(q[o,1]<h); o=o[k]; I=np.zeros((h,w),np.float32); I[q[o,1],q[o,0]]=40+215*l[o]; return cv2.morphologyEx(I,cv2.MORPH_CLOSE,np.ones((3,3))).astype(np.uint8)
R=cv2.resize(im,None,fx=4,fy=4,interpolation=cv2.INTER_CUBIC); rows=[]
for n,(x0,y0,x1,y1) in (('groom',(140,65,245,200)),('bride',(245,100,350,235)),('body',(115,190,265,383))):
    a=R[y0*4:y1*4,x0*4:x1*4]; b=cv2.cvtColor(shade(out[n])[y0*4:y1*4,x0*4:x1*4],cv2.COLOR_GRAY2BGR); e=cv2.dilate(cv2.Canny(a,60,150),np.ones((2,2))); c=b.copy(); c[e>0]=(0,0,255); z=np.hstack([a,b,c]); rows.append(cv2.resize(z,(int(z.shape[1]*540/z.shape[0]),540)))
cv2.imwrite('overlay.png',np.hstack(rows))
