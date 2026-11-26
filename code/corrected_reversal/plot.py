"""Marginal and two-time tests in forward time; one observation per trajectory."""
from pathlib import Path
import numpy as np,pandas as pd
import matplotlib.pyplot as plt
root=Path(__file__).resolve().parent
d=pd.read_csv(root/'corrected.csv')
fig,axs=plt.subplots(1,2,figsize=(9,3.7),layout='constrained')
for name,color,style in [('forward','#222222','-'),('matched terminal','#117c77','--'),('empirical prior','#8a57a3','-.'),('fresh sphere','#ca5726',':')]:
 for ax,col in zip(axs,['links','lag']):
  g=d[d.group==name].groupby('k')[col]
  ave=g.mean();se=g.std()/np.sqrt(g.count())
  if col=='lag':ave,se=ave.iloc[1:],se.iloc[1:]
  ax.plot(ave.index,ave,color=color,ls=style,lw=2,label=name.capitalize())
  ax.fill_between(ave.index,ave-se,ave+se,color=color,alpha=.09)
for ax,name in zip(axs,['Changed diagonals (of 80)','One-step particle direction correlation']):
 ax.set(xlabel='Forward step k',ylabel=name,xticks=[0,4,8,12,16]);ax.spines[['top','right']].set_visible(False)
axs[0].legend(fontsize=8,frameon=False);fig.savefig(root/'Reverse_validation.png',dpi=210)
