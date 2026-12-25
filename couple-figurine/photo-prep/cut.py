import cv2, numpy as np, sys
im=cv2.imread(sys.argv[1]); h,w=im.shape[:2]; m=np.full((h,w),cv2.GC_BGD,np.uint8)
hull=np.array([(150,125),(150,85),(165,72),(228,72),(236,130),(240,185),(255,130),(275,105),(315,105),(338,150),(342,225),(372,262),(374,290),(350,310),(374,500),(368,514),(346,512),(346,553),(300,562),(235,552),(218,562),(180,560),(178,520),(195,520),(150,440),(133,440),(130,340),(121,290),(122,225),(150,195),(146,150)],np.int32)
cv2.fillPoly(m,[hull],cv2.GC_PR_FGD)
sure=lambda p: cv2.fillPoly(m,[np.array(p,np.int32)],cv2.GC_FGD)
sure([(162,85),(222,85),(226,115),(160,115)]); sure([(145,350),(232,350),(236,425),(145,428)]); sure([(130,225),(150,205),(215,205),(238,230),(238,300),(210,340),(160,340),(128,290)]); sure([(255,230),(320,230),(335,350),(338,540),(240,540),(238,400),(248,320)]); sure([(265,130),(320,130),(330,210),(265,200)])
C=lambda q:[(int(round((x-512)/1.893+246)),int(round((y-512)/1.893+316.5))) for x,y in q]
no=lambda q: cv2.fillPoly(m,[np.array(C(q),np.int32)],cv2.GC_BGD)
no([(509,468),(512,500),(500,540),(486,510)]); no([(480,730),(493,730),(487,825),(472,800),(470,760)]); no([(270,398),(281,425),(294,470),(270,470)])
sure([(182,527),(205,527),(214,547),(205,557),(188,556)])
b=np.zeros((1,65)); f=np.zeros((1,65)); cv2.grabCut(im,m,None,b,f,6,cv2.GC_INIT_WITH_MASK)
a=((m==1)|(m==3)).astype(np.uint8)*255; n,l,st,_=cv2.connectedComponentsWithStats(a); a=(l==1+np.argmax(st[1:,4])).astype(np.uint8)*255
cv2.imwrite('mask.png',a); x0,y0,bw,bh=cv2.boundingRect(a); print('box',x0,y0,bw,bh)
s=1024/(max(bw,bh)*1.12); big=cv2.resize(im,None,fx=s,fy=s,interpolation=cv2.INTER_LANCZOS4); A=cv2.GaussianBlur(cv2.resize(a,None,fx=s,fy=s,interpolation=cv2.INTER_CUBIC),(0,0),1.5)
cx,cy=int((x0+bw/2)*s),int((y0+bh/2)*s); O=np.zeros((1024,1024,4),np.uint8); pad=600
P=cv2.copyMakeBorder(np.dstack([big,A]),pad,pad,pad,pad,cv2.BORDER_CONSTANT,value=(0,0,0,0)); O=P[cy+pad-512:cy+pad+512,cx+pad-512:cx+pad+512]; cv2.imwrite('cut.png',O)
g=O[...,3:]/255.; cv2.imwrite('cut_view.png',(O[...,:3]*g+np.array([90,200,90])*(1-g)).astype(np.uint8))
