"""Six independent joint reversals of the same terminal tuple, with frozen physical charges."""
from pathlib import Path
import pickle,sys,subprocess,ctypes as C
import numpy as np
from matplotlib import colormaps,colors,font_manager
from PIL import Image,ImageDraw,ImageFont
root=Path(__file__).resolve().parent
sys.path.insert(0,str(root/'solver'))
from experiment import chain
from forward import R,F,root as modeldir,unit
model=pickle.load(open(modeldir/'model.pkl','rb'))
with np.load(modeldir/'terminal_bank.npz') as bank:
 start=tuple(bank[k][0].copy() for k in ('X','u','e'))
ends=[]
for seed in range(4400,4406):
 seq=chain(model,start,seed);assert not seq['e'][-1].any();ends.append(seq['X'][-1])
ends=np.array(ends);average=ends.mean(0)
diff=((ends-average)*R).sum(2)
lim=.0025
np.savez_compressed(root/'Six_heads_endpoints.npz',X=ends,F=F,R=R,seeds=np.arange(4400,4406),displacement=diff,terminal_index=0)
lib=root/'rendercolor.so'
subprocess.run(['c++','-O2','-std=c++17','-shared','-fPIC',str(root/'rendercolor.cpp'),'-o',str(lib)],check=True)
draw=C.CDLL(str(lib)).draw
def ptr(x):return C.c_void_p(x.ctypes.data)
bg=(250,249,246);ink='#18343b'
def view(x,delta=None):
 n=unit(np.array([.63,-.055,.78]));h=unit(np.cross([0.,1.,0.],n));v=np.ascontiguousarray(x@np.column_stack((h,np.cross(n,h),n)));t=v[F];normal=np.zeros_like(v);cross=np.cross(t[:,1]-t[:,0],t[:,2]-t[:,0])
 for j in range(3):np.add.at(normal,F[:,j],cross)
 light=(.34+.60*np.maximum(0,unit(normal)@[-.46,.45,.76])+.12*np.maximum(0,unit(normal)@[.8,.04,.5])).clip(0,1)
 rgb=light[:,None]*np.array([241,212,182]) if delta is None else colormaps['RdBu_r']((.5+.5*delta/lim).clip(0,1))[:,:3]*255
 rgb=np.ascontiguousarray(rgb);v[:,0]=245+v[:,0]*193;v[:,1]=265-v[:,1]*193
 img=np.full((504,484,3),bg,dtype=np.uint8);f=np.ascontiguousarray(F,dtype='int32');draw(ptr(img),484,504,ptr(v),ptr(rgb),ptr(f),len(f));return Image.fromarray(img)
def font(sz,b=False):return ImageFont.truetype(font_manager.findfont(font_manager.FontProperties(family='DejaVu Sans',weight='bold' if b else 'normal')),sz)
canvas=Image.new('RGB',(1600,1000),bg);p=ImageDraw.Draw(canvas)
p.text((42,18),'Six reconstructions from the same terminal state',font=font(39,True),fill=ink)
p.text((43,75),'One registered head   •   1,000 frozen particle charges   •   9,600 moving triangles   •   independent reverse noise',font=font(22),fill=ink)
for i,x in enumerate(ends):
 x0=20+(i%3)*526;y0=123+(i//3)*385
 pic=view(x).resize((339,353),Image.Resampling.LANCZOS);small=view(x,diff[i]).resize((189,197),Image.Resampling.LANCZOS)
 canvas.paste(pic,(x0,y0+22));canvas.paste(small,(x0+326,y0+108));p.text((x0+21,y0),f'{chr(65+i)}   Draw {i+1}',font=font(23,True),fill=ink)
 p.text((x0+420,y0+306),'Deviation',font=font(16),fill=ink,anchor='ma')
x0=120;y0=925
for j in range(300):
 c=tuple((np.array(colormaps['RdBu_r'](j/299)[:3])*255).astype(int));p.line((x0+j,y0,x0+j,y0+14),fill=c)
for xx,txt in [(x0,'−0.0025'),(x0+150,'0'),(x0+300,'+0.0025')]:p.text((xx,y0+20),txt,font=font(16),anchor='ma',fill=ink)
p.text((477,911),'Insets show signed displacement along the material direction from the six-draw mean.',font=font(22),fill=ink)
p.text((477,948),'Units are reference-sphere radii. The main surfaces share a camera, scale and lighting.',font=font(20),fill=ink)
canvas.save(root/'Six_generated_heads.png');print('colour saturation',np.mean(abs(diff)>lim),'RMS signed deviation',np.sqrt(np.mean(diff**2)))
