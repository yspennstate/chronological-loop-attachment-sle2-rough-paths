import os
os.environ["OMP_NUM_THREADS"]="2"
import numpy as np
from scipy import integrate
# E[Y_u^2 max Y] for standard Brownian bridge on [0,1], via conditional max law given Y_u=y
def inner(y,u):
    yp=max(y,0.0)
    f=lambda m: 1.0-(1-np.exp(-2*m*(m-y)/u))*(1-np.exp(-2*m*(m-y)/(1-u)))
    val,_=integrate.quad(f,yp,yp+12,limit=200)
    return yp+val
def Eu(u):
    s=np.sqrt(u*(1-u))
    g=lambda z: np.exp(-z*z/2)/np.sqrt(2*np.pi)*(s*z)**2*inner(s*z,u)
    v,_=integrate.quad(g,-9,9,limit=200)
    return v
K,err=integrate.quad(Eu,0,1,limit=100)
print("K0 quadrature =",K,"+-",err)
print("claimed      =",3*np.sqrt(2*np.pi)/64)
print("E[int Y^2]*E[max] =",(1/6)*np.sqrt(np.pi/8))
# coefficient check
print("c L K0/(3 pi) vs cL/(32 sqrt(2pi)):",K/(3*np.pi),1/(32*np.sqrt(2*np.pi)))
