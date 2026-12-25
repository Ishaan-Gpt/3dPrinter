import cv2, numpy as np
im=cv2.imread('ref_soft.png'); a=cv2.imread('mask.png',0)
def crop(name,poly,S=6):
    m=np.zeros_like(a); cv2.fillPoly(m,[np.array(poly,np.int32)],255); m=cv2.bitwise_and(m,a); x,y,w,h=cv2.boundingRect(m); p=4
    x0,y0,x1,y1=max(0,x-p),max(0,y-p),x+w+p,y+h+p; I=cv2.resize(im[y0:y1,x0:x1],None,fx=S,fy=S,interpolation=cv2.INTER_LANCZOS4); M=cv2.GaussianBlur(cv2.resize(m[y0:y1,x0:x1],None,fx=S,fy=S,interpolation=cv2.INTER_CUBIC),(0,0),3)
    O=np.dstack([I,M]); cv2.imwrite(name+'.png',O); g=M[...,None]/255.; print(name,'box',x,y,w,h); return (I*g+255*(1-g)).astype(np.uint8)
A=crop('groom_soft',[(140,65),(240,65),(240,150),(222,174),(202,181),(199,195),(190,204),(180,196),(163,186),(150,168),(140,150)])
B=crop('bride_soft',[(250,100),(345,100),(345,232),(318,218),(302,214),(290,218),(268,213),(262,204),(257,196),(252,180)])
C=crop('top_soft',[(100,60),(400,60),(400,352),(100,352)],4)
crop('full_soft',[(0,0),(400,0),(400,600),(0,600)],3)
h=700; r=lambda I: cv2.resize(I,(int(I.shape[1]*h/I.shape[0]),h)); cv2.imwrite('soft_view.png',np.hstack([r(A),r(B),r(C)]))
