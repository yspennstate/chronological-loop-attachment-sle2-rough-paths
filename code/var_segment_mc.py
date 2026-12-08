# End-to-end Campbell-formula check of Var(S_eps) for a horizontal segment [0,L]x{0}
# hit is decided geometrically on discretized bridges (not via the R_y approximation)
import os
os.environ["OMP_NUM_THREADS"]="2"
import numpy as np
rng=np.random.default_rng(2026)
L=1.0; eps=1e-4; n=1500; batch=1000; M=200000; W=6.0
vals=[]
for _ in range(M//batch):
    # t ~ density (3/2) t^{1/2} / eps^{3/2} on (0,eps]
    t=eps*rng.random(batch)**(2/3)
    f=1.5*np.sqrt(t)/eps**1.5
    st=np.sqrt(t)
    x0=rng.uniform(-W*st,L+W*st); y0=rng.uniform(-W*st,W*st)
    box=(L+2*W*st)*(2*W*st)
    dB=rng.standard_normal((batch,n,2))/np.sqrt(n)
    B=np.cumsum(dB,1); u=np.arange(1,n+1)/n
    b=B-u[None,:,None]*B[:,-1:,:]
    b=np.concatenate([np.zeros((batch,1,2)),b],1)
    A=0.5*np.sum(b[:,:-1,0]*b[:,1:,1]-b[:,1:,0]*b[:,:-1,1],1)
    X=x0[:,None]+st[:,None]*b[:,:,0]; Y=y0[:,None]+st[:,None]*b[:,:,1]
    y1=Y[:,:-1];y2=Y[:,1:];x1=X[:,:-1];x2=X[:,1:]
    cross=(y1*y2<=0)&(y1!=y2)
    with np.errstate(divide='ignore',invalid='ignore'):
        xc=np.where(cross,x1+(x2-x1)*(-y1)/(y2-y1),np.nan)
    hit=np.any(cross&(xc>=0)&(xc<=L),1)
    vals.append(box*A**2*hit/(2*np.pi*f))
v=np.concatenate(vals)/eps**1.5
print("Var(S_eps)/eps^1.5 MC = %.5f +- %.5f  (eps=%g, n=%d)"%(v.mean(),v.std()/np.sqrt(len(v)),eps,n))
print("claimed leading coefficient L/(32 sqrt(2pi)) = %.5f"%(L/(32*np.sqrt(2*np.pi))))
