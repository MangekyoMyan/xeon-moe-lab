"""Render block-level effects in milliseconds, without clipping negative changes."""
import json
from pathlib import Path
from statistics import median
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
def main():
    root=Path(__file__).resolve().parent
    v=json.loads((root/'evidence/timing-summary.json').read_bytes())
    fig,ax=plt.subplots(figsize=(8,4),layout='constrained')
    keys=(('F-R','Fresh union minus retained union','#005e84','o',.11),('A-R','Ordinary minus retained union','#a3420a','D',-.11))
    for key,label,color,marker,dy in keys:
        data=v['paired'][key]['prefill_ms']['differences_ms']
        ax.scatter(data,[float(i)+dy for i in range(1,7)],s=34,color=color,marker=marker,label=label)
        ax.axvline(median(data),lw=1,ls=':',color=color,alpha=.8)
    ax.axvline(0,lw=1,color='0.25')
    ax.set_yticks(range(1,7),[''.join(block) for block in v['orders']])
    ax.invert_yaxis();ax.grid(axis='x',alpha=.2);ax.spines[['right','top']].set_visible(False)
    ax.set_xlabel('Paired prefill reduction when using retention (ms)');ax.set_ylabel('Request order')
    ax.legend(loc='lower center',bbox_to_anchor=(.5,1.01),ncol=2,frameon=False,fontsize=9)
    fig.savefig(root/'paired-time.png',dpi=165)
if __name__=='__main__':main()
