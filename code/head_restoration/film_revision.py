"""Render the measured scan and recorded 1,000-vector/particle experiments at matched poses."""
from pathlib import Path
import sys,subprocess
import numpy as np
from PIL import Image,ImageDraw,ImageFont
from matplotlib import font_manager,colormaps
from matplotlib.backends.backend_agg import RendererAgg
from matplotlib.transforms import IdentityTransform
base=Path(__file__).resolve().parent
mode=sys.argv[1];joint=mode=='joint'
sys.path.insert(0,str(base/'high1000'))
from reverse_model import faces
from forward import unit
from scipy.special import sph_harm_y
def font(s,b=False):return ImageFont.truetype(font_manager.findfont(font_manager.FontProperties(family='DejaVu Sans',weight='bold' if b else 'normal')),s)
bg='#f7f6f2';fg='#182f37';sub='#45616b'
def basis(angle):
 n=unit(np.array([np.sin(angle),.055,np.cos(angle)]));x=unit(np.cross([0,1,0],n));return np.column_stack((x,np.cross(n,x),n))
def surface(x,f,angle):
 v=x@basis(angle);t=v[f];normal=np.zeros_like(v);n=np.cross(t[:,1]-t[:,0],t[:,2]-t[:,0])
 for j in range(3):np.add.at(normal,f[:,j],n)
 normal=unit(normal);light=np.clip(.30+.66*(normal@[-.48,.50,.72]).clip(0,1)+.12*(normal@[.64,.02,.62]).clip(0,1),0,1)
 rgba=np.ones((len(x),4));rgba[:,:3]=light[:,None]*[.95,.87,.74]
 ren=RendererAgg(460,425,100);order=t[:,:,2].mean(1).argsort();ren.draw_gouraud_triangles(ren.new_gc(),(v[:,:2]*151+[230,196])[f[order]],rgba[f[order]],IdentityTransform())
 img=Image.fromarray(np.asarray(ren.buffer_rgba()));paper=Image.new('RGB',img.size,bg);paper.paste(img,mask=img.getchannel('A'));return paper
scan=np.load(base/'scan_view.npz');v,f=scan['v'],scan['f']
if joint:
 fw=np.load(base/'high1000/data/2024.npz');rv=np.load(base/'high1000/uniform_0.npz');trace=np.load(base/'fit1000/charge_history.npz');last=len(trace['q'])-1;maxstep=16
 cmap=colormaps['viridis'];vmax=np.linalg.norm(trace['q'],axis=-1).max()
 def charge(j):
  im=Image.new('RGB',(460,425),bg);d=ImageDraw.Draw(im);cx,cy,rr=230,195,155;d.ellipse((cx-rr,cy-rr,cx+rr,cy+rr),fill='#e9edeb',outline='#899f9c')
  p=trace['u'][j]@basis(.4)
  for i in np.argsort(p[:,2]):
   if p[i,2]<=0:continue
   x,y=cx+rr*p[i,0],cy-rr*p[i,1];h=tuple((np.array(cmap(np.linalg.norm(trace['q'][j,i])/vmax)[:3])*255).astype(int));d.ellipse((x-2.7,y-2.7,x+2.7,y+2.7),fill=h)
  for i in range(170):d.line((145+i,377,145+i,385),fill=tuple((np.array(cmap(i/169)[:3])*255).astype(int)))
  d.text((126,370),'0',font=font(14),fill=fg);d.text((323,370),f'{vmax:.1f}',font=font(14),fill=fg)
  d.text((230,389),'Charge magnitude',font=font(15),fill=fg,anchor='ma');return im
else:
 z=np.load(base/'supplement/human_scan/fine.npz');d,F=z['dirs'],z['F'];saved=np.load(base/'supplement/geometric_head/refit1000.npz')
 last=len(saved['steps'])-1;maxstep=40
 def path(end,forward,seed):
  th=np.arccos(d[:,1]);ph=np.arctan2(d[:,0],d[:,2]);modes=[]
  for l in range(1,7):
   for m in range(-l,l+1):
    val=sph_harm_y(l,abs(m),th,ph);modes.append((val.real if m>=0 else val.imag)/(1+l))
  A=np.stack(modes,1);A/=np.sqrt((A*A).sum(1).mean());rng=np.random.default_rng(seed);x=end.copy() if forward else np.zeros_like(end);goal=end*0 if forward else end;values=[]
  for k in range(41):
   values.append(np.exp(x));n=40-k
   if n:x+=(goal-x)/n+.1*np.sqrt((1-1/n)/40)*(A@rng.normal(size=A.shape[1]))
  return values
 fw=path(np.log(z['scan']),True,302);rv=path(np.log(saved['pred']),False,875)
W,H=1440,626
out=base/('Joint_1000.mp4' if joint else 'Geometric_1000.mp4')
ff=subprocess.Popen(['ffmpeg','-y','-loglevel','error','-f','rawvideo','-pix_fmt','rgb24','-s',f'{W}x{H}','-r','6','-i','-','-threads','2','-c:v','libx264','-crf','16','-pix_fmt','yuv420p','-movflags','+faststart',str(out)],stdin=subprocess.PIPE)
steps=[('fit',k,.48) for k in np.unique(np.linspace(0,last,18,dtype=int))]+[('forward',k,.48) for k in range(maxstep+1)]+[('reverse',k,.48) for k in range(maxstep+1)]+[('profile',maxstep,a) for a in np.linspace(.48,1.58,20)]
offset=0;marks={}
for phase,j,a in steps:
 img=Image.new('RGB',(W,H),bg);dr=ImageDraw.Draw(img)
 title='Joint particle and membrane retrieval' if joint else 'Encoding facial relief with 1,000 vectors'
 dr.text((26,14),title,font=font(31,True),fill=fg)
 stage={'fit':'Preparing the head','forward':'Forward corruption','reverse':'Reverse retrieval','profile':'Retrieved profile'}[phase]
 panels=[surface(v,f,a)];jj=j if phase=='fit' else last
 panels.append(charge(jj) if joint else surface(d*saved['snap'][jj,:,None],F,a))
 traj=fw if phase in ['fit','forward'] else rv;k=0 if phase=='fit' else j
 panels.append(surface(traj['X'][k],faces(traj['e'][k]),a) if joint else surface(d*traj[k][:,None],F,a))
 if joint:
  px=ImageDraw.Draw(panels[-1]);rad=35;cx,cy=414,367;px.ellipse((cx-rad,cy-rad,cx+rad,cy+rad),fill='white',outline=sub)
  for x,y,_ in (pts:=traj['u'][k]@basis(a))[pts[:,2]>0]:
   xx,yy=cx+rad*x,cy-rad*y;px.point((int(xx),int(yy)),fill='#12636d')
 texts=['Measured scan','Fitting the particle charges' if joint else 'Geometric encoding',stage]
 labels=['Lee Perry-Smith / Infinite-Realities',f'Optimization iteration {jj} / {last}' if joint else f'{saved["steps"][jj]} of 1,000 sites', f'Step {k} / {maxstep}' if phase!='fit' else 'Prepared surface']
 for c,pic in enumerate(panels):
  x=12+c*480;dr.text((x+230,65),texts[c],anchor='ma',font=font(21,True),fill=fg);img.paste(pic,(x,104));dr.text((x+230,534),labels[c],anchor='ma',fill=sub,font=font(17))
 dr.text((26,586),('9,600 moving faces   |   1,000 mobile particles   |   Inset: particle directions' if joint else 'Gaussian bridge on log radius   |   Prescribed decoded endpoint')+'    •    Scan: CC BY 3.0',font=font(17),fill=fg)
 if phase=='fit' and jj==0:marks['scan']=(offset,0)
 if phase=='fit' and jj==last:marks['fit']=(offset,1)
 if phase=='forward' and j==maxstep//2:marks['forward']=(offset,2)
 if phase=='reverse' and j==0:marks['sphere']=(offset,2)
 if phase=='reverse' and j==(14 if joint else 27):marks['mid']=(offset,2)
 if phase=='reverse' and j==maxstep:marks['end']=(offset,2)
 if phase=='profile' and a>1.57:marks['refprofile']=(offset,0);marks['profile']=(offset,2)
 count=4 if phase in ['forward','reverse'] and j in [0,maxstep] else (3 if joint and phase in ['forward','reverse'] else 2)
 for _ in range(count):ff.stdin.write(img.tobytes())
 offset+=count
ff.stdin.close();assert ff.wait()==0
import io
fig=Image.new('RGB',(1440,786),bg);dr=ImageDraw.Draw(fig)
for j,(key,label) in enumerate(zip(['scan','fit','forward','refprofile','sphere','mid','end','profile'],['Measured scan','Fitted charges' if joint else 'Fitted surface','Forward midpoint','Measured profile','Fresh sphere','Reverse step 14' if joint else 'Reverse step 27','Retrieved face','Retrieved profile'])):
 k,c=marks[key];buf=subprocess.check_output(['ffmpeg','-loglevel','error','-i',str(out),'-vf',f'select=eq(n\\,{k})','-frames:v','1','-f','image2pipe','-vcodec','png','-threads','1','-'])
 pic=Image.open(io.BytesIO(buf)).crop((12+c*480,104,472+c*480,529));pic.thumbnail((352,349))
 x,y=(j%4)*360,(j//4)*393;fig.paste(pic,(x+(360-pic.width)//2,y+42));dr.text((x+180,y+8),label,anchor='ma',font=font(22),fill=fg)
fig.save(base/(out.stem+'_frames.png'))
