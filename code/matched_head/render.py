"""Display the prescribed target, paired mechanical runs and their individual errors."""
import numpy as np,pandas as pd,subprocess,ctypes as C
from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
root=Path(__file__).resolve().parent
lib=root/'rendercolor.so'
subprocess.run(['c++','-std=c++17','-O2','-shared','-fPIC',str(root/'rendercolor.cpp'),'-o',str(lib)],check=True)
draw=C.CDLL(str(lib)).draw
def unit(x):return x/np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1e-12)
def ptr(x):return C.c_void_p(x.ctypes.data)
def render(x,f):
 n=unit(np.array([.56,-.055,.83]));right=unit(np.cross([0,1,0],n));v=np.ascontiguousarray(x@np.column_stack((right,np.cross(n,right),n)))
 t=v[f];normal=np.zeros_like(v);cross=np.cross(t[:,1]-t[:,0],t[:,2]-t[:,0])
 for j in range(3):np.add.at(normal,f[:,j],cross)
 light=(.34+.60*np.maximum(0,unit(normal)@[-.46,.45,.76])+.12*np.maximum(0,unit(normal)@[.8,.04,.5])).clip(0,1)
 rgb=np.ascontiguousarray(light[:,None]*[241,212,182]);v[:,0]=190+135*v[:,0];v[:,1]=205-135*v[:,1]
 img=np.full((385,380,3),255,dtype=np.uint8);f=np.ascontiguousarray(f,dtype='int32');draw(ptr(img),380,385,ptr(v),ptr(rgb),ptr(f),len(f))
 return img
