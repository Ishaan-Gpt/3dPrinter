import cv2, numpy as np
im=cv2.imread('ref.png'); lab=cv2.cvtColor(im,cv2.COLOR_BGR2LAB).astype(np.float32); L,A,B=lab[...,0],lab[...,1],lab[...,2]
def poly(p): m=np.zeros(L.shape,np.uint8); cv2.fillPoly(m,[np.array(p,np.int32)],1); return m>0
def soften(img,mask,keep,grow=1):
    m=cv2.dilate(mask.astype(np.uint8),np.ones((3,3),np.uint8),iterations=grow); fill=cv2.inpaint(img,m*255,4,cv2.INPAINT_TELEA); w=cv2.GaussianBlur(m.astype(np.float32),(0,0),.7)[...,None]
    return np.clip(img*(1-w)+w*(fill*(1-keep)+img.astype(np.float32)*keep),0,255).astype(np.uint8)
out=im.copy()
beard=poly([(156,146),(166,150),(170,156),(207,158),(219,152),(218,172),(204,190),(180,190),(164,181),(156,166)])&(L<105)
sk0=im[135:145,180:196].reshape(-1,3).mean(0); mk=cv2.imread('mask.png',0)<128; tmp=out.copy(); tmp[mk]=(sk0*.8).astype(np.uint8)
yy=np.arange(im.shape[0])[:,None]; tmp=soften(tmp,beard,.30); shade=np.clip(1-.25*np.clip((yy-176)/10,0,1),0,1)[...,None]   # chin turns under
w=cv2.GaussianBlur(cv2.dilate(beard.astype(np.uint8),np.ones((3,3),np.uint8)).astype(np.float32),(0,0),.7)[...,None]; tmp=tmp*(1-w+w*shade); tmp[mk]=out[mk]; out=np.clip(tmp,0,255).astype(np.uint8)
# lips: keep light and shade, move colour to skin
def lips(out,p,amt,skin):
    l=cv2.cvtColor(out,cv2.COLOR_BGR2LAB).astype(np.float32); w=cv2.GaussianBlur(poly(p).astype(np.float32),(0,0),1.)*amt
    for c,v in ((1,skin[0]),(2,skin[1])): l[...,c]=l[...,c]*(1-w)+v*w
    return cv2.cvtColor(np.clip(l,0,255).astype(np.uint8),cv2.COLOR_LAB2BGR)
sk=lab[135:145,180:196].reshape(-1,3).mean(0); out=lips(out,[(172,158),(206,161),(205,174),(173,172)],.8,sk[1:])
sb=lab[128:140,280:296].reshape(-1,3).mean(0); red=poly([(270,177),(298,181),(296,193),(270,190)])&(A>158)
l=cv2.cvtColor(out,cv2.COLOR_BGR2LAB).astype(np.float32); w=cv2.GaussianBlur(red.astype(np.float32),(0,0),.7); l[...,0]+=w*38; l[...,1]=l[...,1]*(1-.75*w)+.75*w*sb[1]; l[...,2]=l[...,2]*(1-.75*w)+.75*w*sb[2]
out=cv2.cvtColor(np.clip(l,0,255).astype(np.uint8),cv2.COLOR_LAB2BGR); 
# teeth: bring white down to lip tone so the smile reads as one gentle form
mouth=poly([(270,178),(297,182),(294,192),(272,189)]); l=cv2.cvtColor(out,cv2.COLOR_BGR2LAB).astype(np.float32); lipL=np.percentile(l[...,0][red],55)
w=cv2.GaussianBlur((mouth&(l[...,0]>lipL+12)).astype(np.float32),(0,0),.8)*.62
for c,v in ((0,lipL+6),(1,sb[1]+4),(2,sb[2])): l[...,c]=l[...,c]*(1-w)+v*w
out=cv2.cvtColor(np.clip(l,0,255).astype(np.uint8),cv2.COLOR_LAB2BGR)
cv2.imwrite('ref_soft.png',out)
