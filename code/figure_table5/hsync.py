from pathlib import Path
import subprocess as sp,numpy as np
from PIL import Image,ImageDraw,ImageFont
from matplotlib.font_manager import findfont
b=Path('matched9600')
with np.load(b/'run_2024_1.npz') as a,np.load(b/'uniform_0.npz') as r:
 for key in ('X','u'):assert np.allclose(a[key][0],r[key][0],atol=1e-12,rtol=0)
movie=Path('/mnt/data/Head_retrieval_matched_time.mp4')
def font(size):return ImageFont.truetype(findfont('DejaVu Sans'),size)
raw=sp.check_output(['ffmpeg','-v','error','-i',str(b/'Matched_head_retrieval.mp4'),'-frames:v','17','-f','rawvideo','-pix_fmt','rgb24','-threads','1','-'])
arr=np.frombuffer(raw,np.uint8).reshape(17,490,1520,3)
pipe=sp.Popen(['ffmpeg','-y','-loglevel','error','-f','rawvideo','-pix_fmt','rgb24','-s','1140x526','-r','1','-i','-','-vf','fps=24','-c:v','libx264','-crf','17','-pix_fmt','yuv420p','-movflags','+faststart',str(movie)],stdin=sp.PIPE)
for k,frame in enumerate(arr):
 im=Image.new('RGB',(1140,526),'white');d=ImageDraw.Draw(im)
 d.text((18,9),f'Head retrieval     |     elapsed schedule time {k*4e-6:.6f}',font=font(24),fill='#193450')
 for j,(col,title) in enumerate([(2,'Forward Langevin'),(3,'Learned reverse diffusion'),(0,'Measured scan')]):
  im.paste(Image.fromarray(frame[75:460,380*col:380*(col+1)]),(380*j,78))
  d.text((380*j+190,55),title,anchor='mm',font=font(22),fill='#192a36')
 d.text((15,451),f'Update {k} / 16     •     1,000 particles     •     9,600 moving faces',font=font(20),fill='#192a36')
 d.text((15,484),'One reverse stage per forward thermal interval (Δt = 0.000004). Scan: Lee Perry-Smith / Infinite-Realities, CC BY 3.0.',font=font(17),fill='#344350')
 pipe.stdin.write(im.tobytes())
pipe.stdin.close();assert pipe.wait()==0
