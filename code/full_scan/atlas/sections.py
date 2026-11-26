"""Sections of the measured and retrieved triangles in their common physical frame."""
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
base=Path(__file__).parent
scan=np.load(base/'scan.npz');old=base.parent/'improved/high1000';new=base/'run'
data=[(scan['v'],scan['f']),(np.load(old/'uniform_0.npz')['X'][-1],np.load(old/'target.npz')['F']),(np.load(new/'sample0.npz')['X'][-1],np.load(new/'target.npz')['F'])]
def cut(x,f,axis,value):
 t=x[f];d=t[:,:,axis]-value;keep=(d.min(1)<0)&(d.max(1)>0);t=t[keep];d=d[keep];seg=[]
 for p,h in zip(t,d):
  pts=[]
  for i,j in [(0,1),(1,2),(2,0)]:
   if (h[i]<0)!=(h[j]<0):pts.append(p[i]+h[i]/(h[i]-h[j])*(p[j]-p[i]))
  if len(pts)==2:seg.append(pts)
 return np.array(seg)
fig,axs=plt.subplots(2,3,figsize=(10.4,6.4),layout='constrained')
for j,((x,f),label) in enumerate(zip(data,['Measured scan','Radial retrieval','Patch-registered retrieval'])):
 for row,(axis,val,ind,xx,yy,title) in enumerate([(1,-.02,[0,2],(.61,.85),(-.22,.06),'Ear region'),(0,.007,[2,1],(-.67,.94),(-1.10,-.37),'Jaw and neck')]):
  ax=axs[row,j];ref=cut(*data[0],axis,val)[:,:,ind];actual=cut(x,f,axis,val)[:,:,ind]
  for lines,col,width in [(ref,'#acb8b8',3.5),(actual,'#153e4d' if j==0 else '#bc4a24',1.6)]:ax.add_collection(LineCollection(lines,colors=col,linewidths=width))
  ax.set(xlim=xx,ylim=yy,aspect='equal',xlabel=['Lateral position','Anterior position'][row])
  if not j:ax.set_ylabel(['Anterior position','Vertical position'][row]);ax.text(.02,.96,title,transform=ax.transAxes,va='top',fontsize=10)
  if not row:ax.set_title(label,fontsize=12)
  ax.spines[['top','right']].set_visible(False)
fig.savefig(base/'Full_scan_sections.png',dpi=190)
