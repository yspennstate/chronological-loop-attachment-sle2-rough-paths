import os
os.environ["OMP_NUM_THREADS"]="2"
import numpy as np
rng=np.random.default_rng(1)
def sig(P):
    # P: (n,2) sampled piecewise-linear path; cumulative level1, level2 at sample points
    d=np.diff(P,axis=0)
    x=np.concatenate([[np.zeros(2)],np.cumsum(d,0)])
    X=np.zeros((len(P),2,2))
    for i in range(1,len(P)):
        X[i]=X[i-1]+np.outer(x[i-1],d[i-1])+0.5*np.outer(d[i-1],d[i-1])
    return x,X
def incr(x,X):
    # all-pairs increments
    dx=x[None,:,:]-x[:,None,:]
    dX=X[None,:,:,:]-X[:,None,:,:]-np.einsum('ia,ijb->ijab',x,dx)
    return dx,dX
def pvar_from_pairs(c,p):
    # c[i,j] = cost |increment(i,j)| ; sup over partitions of sum c^p (indices restricted to sample points)
    n=c.shape[0]; V=np.zeros(n); cp=c**p
    for j in range(1,n):
        V[j]=np.max(V[:j]+cp[:j,j])
    return V[-1]**(1/p)
def build(spine_pts,loops,keep,sub=4):
    # spine_pts: polyline vertices; loops: dict vertex index -> closed polygon (relative, starts/ends at 0)
    path=[];tags=[]   # tag: -1 spine/K point, j loop interior
    for v in range(len(spine_pts)):
        if v>0:
            a,b=spine_pts[v-1],spine_pts[v]
            for s in range(1,sub+1):
                path.append(a+(b-a)*s/sub); tags.append(-1)
        else:
            path.append(spine_pts[0]); tags.append(-1)
        if v in loops:
            L=loops[v]; base=spine_pts[v]
            for k in range(1,len(L)):
                if v in keep: path.append(base+L[k])
                else: path.append(base.copy())
                tags.append(v if k<len(L)-1 else -1)
    return np.array(path),np.array(tags)
def loop_poly(r):
    m=rng.integers(3,6)
    Q=rng.normal(size=(m,2))*r
    Q=np.concatenate([[np.zeros(2)],Q,[np.zeros(2)]])
    # subdivide edges
    out=[Q[0]]
    for i in range(1,len(Q)):
        for s in (1,2): out.append(Q[i-1]+(Q[i]-Q[i-1])*s/2)
    return np.array(out)
worst=0;viol=0;T=2000
for trial in range(T):
    p=rng.uniform(2.05,2.95);q=p/2
    nv=rng.integers(6,10)
    spine=np.cumsum(rng.normal(size=(nv,2))*0.5,0)
    H=sorted(rng.choice(np.arange(1,nv-1),size=rng.integers(2,nv-2),replace=False))
    loops={v:loop_poly(rng.uniform(0.1,0.8)) for v in H}
    F=set([v for v in H if rng.random()<0.5])
    E=[v for v in H if v not in F]
    PH,tags=build(spine,loops,set(H)); PF,_=build(spine,loops,F)
    xH,XH=sig(PH); xF,XF=sig(PF)
    dxH,dXH=incr(xH,XH); dxF,dXF=incr(xF,XF)
    D1=pvar_from_pairs(np.abs(dxH-dxF).max(-1),p)
    D2=pvar_from_pairs(np.abs(dXH-dXF).max((-1,-2)),q)
    def hj(L):
        x,X=sig(L);dx,dX=incr(x,X)
        return max(pvar_from_pairs(np.abs(dx).max(-1),p),pvar_from_pairs(np.abs(dX).max((-1,-2)),q)**0.5)
    def area(L):
        return 0.5*np.sum(L[:-1,0]*L[1:,1]-L[1:,0]*L[:-1,1])
    h={v:hj(loops[v]) for v in H}
    u=sum(h[v]**p for v in E)**(1/p); M=sum(h[v]**p for v in H)**(1/p)
    xs,Xs=sig(np.array([spine[0]]+[spine[v-1]+(spine[v]-spine[v-1])*s/4 for v in range(1,nv) for s in range(1,5)]))
    dxs,_=incr(xs,Xs); B=pvar_from_pairs(np.abs(dxs).max(-1),p)
    # V: q-variation of C_E on K points
    Kidx=np.where(tags==-1)[0]
    # C_E at each K index: areas of deleted loops completed before
    C=np.zeros(len(PH));acc=0
    order=[]
    pos=0
    # recompute by scanning: completed loop vertices
    Cv=[];cur=0;loopdone=set()
    # map: a K point after loop v at the loop's last sample
    idx=0
    for v in range(nv):
        idx+= (0 if v==0 else 4)
        if v in loops:
            idx+=len(loops[v])-1
            if v in E: cur+=area(loops[v])
        Cv.append((idx,cur))
    Cfull=np.zeros(len(PH))
    for (i,c) in Cv: Cfull[i:]=c
    CK=Cfull[Kidx]
    Vq=pvar_from_pairs(np.abs(CK[None,:]-CK[:,None]),q)
    ub2=Vq+2*u*u+2*(B+M)*u
    ok1=D1<=2*u+1e-9; ok2=(Vq<=D2+1e-9) and (D2<=ub2+1e-9)
    if not(ok1 and ok2): viol+=1; print("VIOL",trial,D1,2*u,Vq,D2,ub2)
    worst=max(worst,D2/ub2 if ub2>0 else 0)
print("trials",T,"violations",viol,"max D2/upper",round(worst,3))
# sanity on last trial: on K x K the level-2 difference must be (Delta C_E) J
Dk=(dXH-dXF)[np.ix_(Kidx,Kidx)]
dC=CK[None,:]-CK[:,None]
print("max |D12 - dC|, |D21 + dC|, |D11|:",np.abs(Dk[...,0,1]-dC).max(),np.abs(Dk[...,1,0]+dC).max(),np.abs(Dk[...,0,0]).max(), "nK",len(Kidx),"n",len(PH))
