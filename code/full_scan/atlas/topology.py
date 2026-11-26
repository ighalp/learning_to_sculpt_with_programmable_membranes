import numpy as np, vtk,sys
from pathlib import Path
from vtk.util.numpy_support import numpy_to_vtk,numpy_to_vtkIdTypeArray,vtk_to_numpy
base=Path(__file__).resolve().parent
def poly(v,f):
 p=vtk.vtkPoints();p.SetData(numpy_to_vtk(np.ascontiguousarray(v,dtype=float),deep=1));c=vtk.vtkCellArray();c.SetData(numpy_to_vtkIdTypeArray(np.arange(0,3*len(f)+1,3,dtype=np.int64),deep=1),numpy_to_vtkIdTypeArray(np.ascontiguousarray(f,dtype=np.int64).ravel(),deep=1));m=vtk.vtkPolyData();m.SetPoints(p);m.SetPolys(c);return m
def arrays(m):return vtk_to_numpy(m.GetPoints().GetData()).copy(),vtk_to_numpy(m.GetPolys().GetConnectivityArray()).reshape(-1,3).copy()
def stats(v,f):
 edges,count=np.unique(np.sort(f[:,[0,1,1,2,2,0]].reshape(-1,2),1),axis=0,return_counts=True);print(len(v),len(f),'Euler',len(v)-len(edges)+len(f),'edge multiplicity',np.unique(count,return_counts=True),flush=True);return edges[count==1]
def surface():
 sys.path.insert(0,str(base.parent/'improved/supplement/human_scan'));from geometry import glb,root
 v,f=glb();norm=np.load(root/'target.npz')
 plane=vtk.vtkPlane();plane.SetOrigin(0,-.8,0);plane.SetNormal(0,1,0)
 cut=vtk.vtkClipPolyData();cut.SetInputData(poly(v,f));cut.SetClipFunction(plane);cut.Update()
 cl=vtk.vtkCleanPolyData();cl.SetInputConnection(cut.GetOutputPort());cl.SetAbsoluteTolerance(1e-7);cl.ToleranceIsAbsoluteOn();cl.Update()
 v,f=arrays(cl.GetOutput());v,inv=np.unique(v.round(7),axis=0,return_inverse=True);f=inv[f];f=f[np.array([len(set(t))==3 for t in f])]
 bd=stats(v,f);from scipy.sparse import coo_matrix
 from scipy.sparse.csgraph import connected_components
 used=np.unique(bd);idx=np.searchsorted(used,bd);adj=coo_matrix((np.ones(len(idx)),idx.T),shape=(len(used),len(used)));n,l=connected_components(adj,directed=False)
 for i in range(n):
  pts=v[used[l==i]];print('boundary',len(pts),pts.min(0),pts.max(0))
 # triangulate contours (possibly nonconvex) in the neck plane.
 lines=vtk.vtkCellArray()
 for a,b in bd:lines.InsertNextCell(2);lines.InsertCellPoint(a);lines.InsertCellPoint(b)
 mesh=poly(v,f);cont=vtk.vtkPolyData();cont.SetPoints(mesh.GetPoints());cont.SetLines(lines)
 tr=vtk.vtkContourTriangulator();tr.SetInputData(cont);tr.Update();_,cap=arrays(tr.GetOutput())
 cap=cap.copy();bad=np.cross(v[cap[:,1]]-v[cap[:,0]],v[cap[:,2]]-v[cap[:,0]])[:,1]>0;cap[bad]=cap[bad][:,[0,2,1]]
 v=(v-norm['center'])*norm['scale'];allf=np.r_[f,cap];stats(v,allf)
 return v,allf,len(f)
if __name__=='__main__':v,f,n=surface();np.savez(base/'scan.npz',v=v,f=f,n=n)
