from PIL import Image,ImageDraw,ImageFont
from geometry import glb
from physical import root,X,F,R
import numpy as np,subprocess
fontpath='/usr/share/fonts/truetype/dejavu/'
def font(size,bold=False):return ImageFont.truetype(fontpath+'DejaVuSans'+('-Bold' if bold else '')+'.ttf',size)
def head(x,f,bust=False):
 cam=np.array([.32,.06,.945]);cam/=np.linalg.norm(cam);right=np.cross([0.,1.,0.],cam);right/=np.linalg.norm(right);up=np.cross(cam,right)
 v=x@np.column_stack((right,up,cam));t=v[f];norm=np.cross(t[:,1]-t[:,0],t[:,2]-t[:,0]);norm/=np.maximum(1e-10,np.linalg.norm(norm,axis=1)[:,None])
 from matplotlib.backends.backend_agg import RendererAgg
 from matplotlib.transforms import IdentityTransform
 vn=np.zeros_like(v);cr=np.cross(t[:,1]-t[:,0],t[:,2]-t[:,0])
 for k in range(3):np.add.at(vn,f[:,k],cr)
 vn/=np.maximum(1e-12,np.linalg.norm(vn,axis=1)[:,None])
 light=np.clip(.36+.62*np.maximum(0,vn@[-.45,.55,.70])+.10*np.maximum(0,vn@[.72,.21,.44]),0,1)
 colors=np.ones((len(v),4));colors[:,:3]=light[:,None]*np.array([.90,.84,.73])
 sc=49 if bust else 96
 pts=v[:,:2]*sc+[360,210];order=np.argsort(t[:,:,2].mean(1))
 ren=RendererAgg(720,416,100);ren.draw_gouraud_triangles(ren.new_gc(),pts[f[order]],colors[f[order]],IdentityTransform())
 rgba=Image.fromarray(np.asarray(ren.buffer_rgba()))
 img=Image.new('RGB',(720,416),'#f5f6f3');img.paste(rgba,mask=rgba.getchannel('A'))
 return img.resize((360,208),Image.Resampling.LANCZOS)
def main():
 v,fs=glb();raw=head(v,fs,True);tar=head(X,F);z=np.load(root/'bridge.npz');h=np.load(root/'hold_71.npz');p=np.load(root/'recall_81.npz')
 fine=np.load(root/'fine.npz');fb=np.load(root/'fine_bridge.npz');dirs=fine['dirs'];faces=fine['F'];tar=head(dirs*fine['scan'][:,None],faces);target=root/'Human_scan_learning.mp4';enc=subprocess.Popen(['ffmpeg','-loglevel','error','-y','-f','rawvideo','-pixel_format','rgb24','-video_size','1180x660','-framerate','3','-i','-','-c:v','libx264','-crf','17','-pix_fmt','yuv420p','-movflags','+faststart',str(target)],stdin=subprocess.PIPE)
 for i in range(41):
  k=min(round(i*10/40),len(h['t'])-1);kp=min(round(i*10/40),len(p['t'])-1);im=Image.new('RGB',(1180,660),'#f5f6f3');d=ImageDraw.Draw(im)
  d.text((28,12),'Can a sphere recover a scanned human head?',fill='#18323b',font=font(29,True))
  d.text((30,54),f'400 mobile particles  ·  1,280 mechanical faces  ·  bridge progress {i/40:.0%}  ·  physical time {h["t"][k]:.1f}',font=font(17),fill='#394f53')
  cells=[('Original head scan',raw),('Scan after closing the neck',tar),('Prepared head, charges frozen',head(h['X'][k],h['F'][k])),('Forward noising: head to sphere',head(dirs*fb['forward'][i,:,None],faces)),('Reverse bridge: encoded charges',head(dirs*fb['reverse'][i,:,None],faces)),('Free sphere: force-fitted charges',head(p['X'][kp],p['F'][kp]))]
  for j,(title,pic) in enumerate(cells):
   row,col=divmod(j,3);a=20+col*385;b=88+row*252
   d.text((a+180,b),title,anchor='ma',font=font(16,True),fill='#213c44');im.paste(pic,(a,b+23))
  d.text((30,607),'The bridge decodes geometry from the charges. The mechanical releases use only frozen pair forces and membrane elasticity.',font=font(15),fill='#304850')
  d.text((30,633),'Scan: Lee Perry-Smith / Infinite-Realities (CC BY 3.0), via Three.js. Cropped and remeshed for simulation.',font=font(13),fill='#536872')
  enc.stdin.write(im.tobytes())
  if i==40:im.save(root/'Human_scan_comparison.png')
 enc.stdin.close();assert enc.wait()==0
if __name__=='__main__':main()
