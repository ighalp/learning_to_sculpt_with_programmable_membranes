from PIL import Image,ImageDraw,ImageFont
from matplotlib.font_manager import findfont
import subprocess as sp
im=Image.new('RGB',(1900,890),'white');d=ImageDraw.Draw(im)
font=ImageFont.truetype(findfont('DejaVu Sans'),31)
small=ImageFont.truetype(findfont('DejaVu Sans'),25)
for row,title in enumerate(['A   Forward Langevin retrieval with the registered guide','B   Learned joint reverse diffusion']):
 y=row*445;d.text((12,y+1),title,font=font,fill='#183047')
 for j,(k,c,label) in enumerate(([(0,2,'Initial sphere'),(4,2,'Update 4'),(8,2,'Update 8'),(16,2,'Update 16'),(48,2,'Update 48')] if row==0 else [(0,3,'Initial sphere'),(4,3,'Stage 4'),(8,3,'Stage 8'),(16,3,'Stage 16 (final)'),(0,0,'Measured scan')])):
  buf=sp.check_output(['ffmpeg','-v','error','-ss',str(k/2),'-i','matched9600/Matched_head_retrieval.mp4','-frames:v','1','-vf',f'crop=380:380:{c*380}:75','-f','rawvideo','-pix_fmt','rgb24','-threads','1','-']);assert len(buf)==380*380*3
  im.paste(Image.frombytes('RGB',(380,380),buf),(380*j,y+38));d.text((380*j+190,y+410),label,anchor='mt',fill='#263746',font=small)
im.save('revbuild/Registered_head_movie_stages.png')
