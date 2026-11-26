from render import render,root,plt
from metrics import measure_surface
import numpy as np,pandas as pd
from PIL import Image,ImageDraw,ImageFont
from matplotlib import font_manager
import subprocess
def main():
 s=np.load(root/'scoring.npz');dirs,truth=s['directions'],s['truth'];target=np.load(root/'target.npz');R,F,H=[target[k] for k in ('R','F','X')]
 scan=np.load(root/'registered_scan.npz')
 results=[]
 def score(name,seed,k,x,f):
  d=measure_surface(x,f,dirs)-truth
  results.append((name,seed,k,np.mean(d*d)**.5,np.mean(d[dirs[:,2]>.6]**2)**.5))
 score('prepared',0,0,H,F)
 for seed in (2024,2025):
  for c in (0,1):
   r=np.load(root/f'run_{seed}_{c}.npz');assert len(r['X'])==49
   for k in (0,4,8,12,16,32,48):score(('spring','balanced')[c],seed,k,r['X'][k],r['F'][k])
  r=np.load(root/f'uniform_{seed-2024}.npz');assert not r['e'][-1].any()
  score('reverse',seed,16,r['X'][-1],F)
 df=pd.DataFrame(results,columns=['method','seed','step','whole','front'])
 df.to_csv(root/'results.csv',index=False);print(df[df.step.isin([16,48])].to_string(index=False))
 r=np.load(root/'run_2024_1.npz');unc=np.load(root/'run_2024_0.npz');rev=np.load(root/'uniform_0.npz')
 fig,axs=plt.subplots(2,3,figsize=(9,6),layout='constrained')
 for ax,(name,x,f) in zip(axs.flat,[('Measured scan',scan['v'],scan['f']),('Prepared target',H,F),('Initial sphere',R,F),('Spring · step 48',unc['X'][-1],unc['F'][-1]),('Load-corrected spring · step 48',r['X'][-1],r['F'][-1]),('Learned reversal · step 16',rev['X'][-1],F)]):
  ax.imshow(render(x,f));ax.set_title(name);ax.axis('off')
 fig.savefig(root/'Matched_head_comparison.png',dpi=220);plt.close(fig)
 patches=np.load(root/'flips.npy')
 pipe=subprocess.Popen(['ffmpeg','-y','-loglevel','error','-f','rawvideo','-pix_fmt','rgb24','-s','1520x490','-r','2','-i','-','-c:v','libx264','-pix_fmt','yuv420p','-movflags','+faststart',str(root/'Matched_head_retrieval.mp4')],stdin=subprocess.PIPE)
 font=ImageFont.truetype(font_manager.findfont('DejaVu Sans'),19)
 for k in range(49):
  jrev=min(k,16)
  frame=Image.new('RGB',(1520,490),'white');d=ImageDraw.Draw(frame);d.text((15,8),f'Retrieval update {k} / 48    ·    9,600 faces and 1,000 particles',fill='black',font=font)
  f=F.copy()
  for a,b,c,h,i,j in patches[rev['e'][jrev]]: f[i]=[c,h,a];f[j]=[h,c,b]
  tri=R[f];bad=(np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0])*tri[:,0]).sum(1)<0;f[bad]=f[bad][:,[0,2,1]]
  for j,(name,x,faces) in enumerate([('Measured scan',scan['v'],scan['f']),('Registered spring',unc['X'][k],unc['F'][k]),('Spring + load correction',r['X'][k],r['F'][k]),(f'Learned reversal · step {jrev}'+(' (endpoint)' if k>16 else ''),rev['X'][jrev],f)]):
   frame.paste(Image.fromarray(render(x,faces)),(380*j,75));d.text((380*j+190,44),name,anchor='ma',fill='black',font=font)
  d.text((15,461),'Matched update index; the two samplers have different clocks. Scan adapted from Lee Perry-Smith / Infinite-Realities (CC BY 3.0).',fill='black',font=font)
  pipe.stdin.write(frame.tobytes())
 pipe.stdin.close();assert pipe.wait()==0
if __name__=='__main__':main()
