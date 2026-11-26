from benchmark import chain
from reverse_model import *
from forward import U
from server import build
import ctypes as ct
import benchmark,pickle
lib=ct.CDLL(str(build()))
def valid(x,e):
 f=np.ascontiguousarray(faces(e),dtype=np.int32);a,b,c=x[f].transpose(1,0,2);n=np.cross(b-a,c-a);mag=np.linalg.norm(n,axis=1);q=np.sqrt(3)*mag/(((b-a)**2+(c-a)**2-(b-a)*(c-a)).sum(1))
 if q.min()<.12 or (a*n).sum()<=0:return False
 x=np.ascontiguousarray(x,dtype=float)
 return bool(lib.valid_embedding(len(x),len(f),x.ctypes.data_as(ct.POINTER(ct.c_double)),f.ctypes.data_as(ct.POINTER(ct.c_int))))
benchmark.valid=valid
if __name__=='__main__':
 m=fit(load(range(2000,2024)));pickle.dump(m,open(root/'model.pkl','wb'))
 for i in range(8):
  seed=2024+i;rng=np.random.default_rng(517+seed);start=(R,unit(rng.normal(size=U.shape)),np.zeros(len(P),bool))
  seq=chain(m,start,518+seed);print(i,seq['retries'],flush=True);np.savez_compressed(root/f'sample{i}.npz',**seq)
