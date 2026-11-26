"""Three-panel comparison of the recorded forward and reverse trajectories."""
import ctypes as C, subprocess
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw,ImageFont
from matplotlib import font_manager
base=Path(__file__).resolve().parent
lib=base/'raster.so'
subprocess.run(['c++','-O2','-std=c++17','-shared','-fPIC',str(base/'render.cpp'),'-o',str(lib)],check=True)
draw=C.CDLL(str(lib)).draw
def ptr(x):return C.c_void_p(x.ctypes.data)
def unit(x):return x/np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1e-16)
def render(x,f,angle):
 n=unit(np.array([np.sin(angle),-.055,np.cos(angle)]));right=unit(np.cross([0,1,0],n));v=np.ascontiguousarray(x@np.column_stack((right,np.cross(n,right),n)),dtype=float)
 t=v[f];normal=np.zeros_like(v);cross=np.cross(t[:,1]-t[:,0],t[:,2]-t[:,0])
 for j in range(3):np.add.at(normal,f[:,j],cross)
 light=np.ascontiguousarray(.33+.61*np.maximum(0,unit(normal)@[-.46,.45,.76])+.13*np.maximum(0,unit(normal)@[.8,.04,.5]))
 v[:,0]=215+v[:,0]*146;v[:,1]=197-v[:,1]*146
 img=np.full((395,430,3),[249,248,245],dtype=np.uint8);f=np.ascontiguousarray(f,dtype='int32')
 draw(ptr(img),430,395,ptr(v),ptr(light),ptr(f),len(f));return Image.fromarray(img)
def font(size,b=False):return ImageFont.truetype(font_manager.findfont(font_manager.FontProperties(family='DejaVu Sans',weight='bold' if b else 'normal')),size)
class PathData:
 def __init__(self,d,new):
  z=np.load(d/'target.npz');self.f,self.r,self.p=z['F'],z['R'],np.load(d/'flips.npy')
  self.data=[dict(np.load(d/'data/2024.npz')),dict(np.load(d/('sample0.npz' if new else 'uniform_0.npz')))]
 def surface(self,phase,k):
  z=self.data[phase];f=self.f.copy()
  for a,b,c,d,i,j in self.p[z['e'][k]]:f[i]=[c,d,a];f[j]=[d,c,b]
  a,b,c=self.r[f].transpose(1,0,2);bad=(np.cross(b-a,c-a)*a).sum(1)<0;f[bad]=f[bad][:,[0,2,1]];return z['X'][k],f
if __name__=='__main__':
 old=PathData(base.parent/'improved/high1000',False);new=PathData(base/'run',True);scan=np.load(base/'registered.npz');ref=scan['v'],scan['f']
 bg='#f9f8f5';ink='#18343b'
 ff=subprocess.Popen(['ffmpeg','-y','-loglevel','error','-f','rawvideo','-pix_fmt','rgb24','-s','1290x522','-r','8','-i','-','-c:v','libx264','-threads','2','-crf','16','-pix_fmt','yuv420p','-movflags','+faststart',str(base/'Full_scan_retrieval.mp4')],stdin=subprocess.PIPE)
 still=Image.new('RGB',(1290,1290),bg);sd=ImageDraw.Draw(still)
 steps=[(p,k,.77,4) for p in (0,1) for k in range(17)]+[(1,16,a,2) for a in np.linspace(.77,1.57,15)]
 for idx,(phase,k,angle,count) in enumerate(steps):
  img=Image.new('RGB',(1290,522),bg);d=ImageDraw.Draw(img);lab=['Forward corruption','Retrieval from a fresh sphere'][phase];d.text((15,9),f'{lab}   ·   step {k:02d} / 16',font=font(27,True),fill=ink)
  for i,(title,mesh) in enumerate(zip(['Measured head','Radial membrane','Patch-registered membrane'],[ref,old.surface(phase,k),new.surface(phase,k)])):
   pic=render(*mesh,angle);img.paste(pic,(430*i,81));d.text((215+430*i,52),title,anchor='ma',font=font(19,True),fill=ink)
   if idx in [17,31,33]:
    row=[17,31,33].index(idx);still.paste(pic,(430*i,430*row+34));sd.text((430*i+215,430*row+6),f'{title}  ·  {k}/16',anchor='ma',font=font(17,True),fill=ink)
  d.text((18,484),'1,000 particles  •  9,600 moving triangles  •  matched camera and scale  •  scan: Lee Perry-Smith / Infinite-Realities (CC BY 3.0)',font=font(16),fill=ink)
  for _ in range(count):ff.stdin.write(img.tobytes())
 ff.stdin.close();assert ff.wait()==0;still.save(base/'Full_scan_stages.png')
