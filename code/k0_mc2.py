import os
os.environ["OMP_NUM_THREADS"]="2"
import numpy as np
rng=np.random.default_rng(7)
n=1024; dt=1.0/n; batch=2000; M=300000
acc=[]
for _ in range(M//batch):
    dW=rng.standard_normal((batch,n,2))*np.sqrt(dt)
    W=np.cumsum(dW,axis=1); u=np.arange(1,n+1)/n
    B=W-u[None,:,None]*W[:,-1:,:]
    B=np.concatenate([np.zeros((batch,1,2)),B],axis=1)
    X=B[:,:,0];Y=B[:,:,1]
    A=0.5*np.sum(X[:,:-1]*Y[:,1:]-X[:,1:]*Y[:,:-1],axis=1)
    a=Y[:,:-1];b=Y[:,1:]
    U1=rng.random(a.shape);U2=rng.random(a.shape)
    mx=(a+b+np.sqrt((b-a)**2-2*dt*np.log(U1)))/2
    mn=(a+b-np.sqrt((b-a)**2-2*dt*np.log(U2)))/2
    Ry=mx.max(1)-mn.min(1)
    acc.append(A**2*Ry)
acc=np.concatenate(acc)
print("MC E[A^2 R_y] (exact piece extrema, n=1024): %.5f +- %.5f"%(acc.mean(),acc.std()/np.sqrt(len(acc))))
print("claimed %.5f"%(3*np.sqrt(2*np.pi)/64))
