from test import init
import numpy as np
rng=np.random.default_rng(23);v=rng.normal(size=(642,3));v/=np.linalg.norm(v)
for law in (4,5):
 def evaluate(h):
  s=init(400,law,73,h*v).output();return s['stats'][6],np.array(s['gradX'])
 _,g=evaluate(0);ep,_=evaluate(1e-6);em,_=evaluate(-1e-6);fd=(ep-em)/2e-6;exact=(g*v).sum()
 print(law,fd,exact,abs(fd-exact),flush=True)
 assert abs(fd-exact)<1e-4*max(1,abs(fd))

u=np.load('coarse/fit.npz')['u'];du=rng.normal(size=u.shape);du-=u*(du*u).sum(1)[:,None];du/=np.linalg.norm(du)
for law in (4,5):
 def evaluate(h):
  s=init(400,law,73,du=h*du).output();return s['stats'][7],np.array(s['gradU'])
 _,g=evaluate(0);ep,_=evaluate(1e-6);em,_=evaluate(-1e-6);fd=(ep-em)/2e-6;exact=(g*du).sum()
 print('material',law,fd,exact,abs(fd-exact),flush=True)
 assert abs(fd-exact)<1e-4*max(1,abs(fd))
