from pathlib import Path
import sys,subprocess,ctypes
import numpy as np
src=Path('supplement/human_scan');sys.path.insert(0,str(src.resolve()))
from geometry import glb
s=(src/'scan_rays.cpp').read_text().replace('out[k]=hits.empty()?NAN:hits.back();','out[k]=hits.size();')
Path('multiplicity.cpp').write_text(s)
subprocess.run(['c++','-O3','-fPIC','-shared','multiplicity.cpp','-o','multiplicity.so'],check=True)
z=np.load('fine/scoring.npz');d=np.ascontiguousarray(z['directions']);v,f=glb();center=np.load(src/'target.npz')['center'];tri=np.ascontiguousarray((v-center)[f]);a=np.zeros(len(d))
ptr=lambda x:x.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
ctypes.CDLL(str(Path('multiplicity.so').resolve())).sample(len(d),ptr(d),len(f),ptr(tri),ptr(a))
for name,mask in [('all',np.ones(len(d),bool)),('ear',(abs(d[:,0])>.85)&(abs(d[:,1])<.36)&(abs(d[:,2])<.5)),('jaw',(d[:,1]<-.42)&(d[:,2]>.18))]: print(name,int((a[mask]>1).sum()),int(mask.sum()),'max',a[mask].max())
