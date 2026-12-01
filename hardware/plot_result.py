"""Draw block-paired latency changes and the corresponding device-traced layer-7 transfers."""
from pathlib import Path
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from statistics import median
R=Path(__file__).resolve().parent
def get(name):return json.loads((R/'evidence'/name).read_text())
def main():
    t=get('timing-recomputed.json');g=get('trace-recomputed.json')
    fig,(ax,ay)=plt.subplots(1,2,figsize=(9.5,3.4),gridspec_kw={'width_ratios':[1.55,1]},layout='constrained')
    # Positive y means the measured choice took more time than its own comparison arm.
    for offset,key,color,label in [(-.08,'A-U','#8F431D','Reuse minus ordinary'),(.08,'S-U','#286581','Reuse minus resend')]:
        ms=[-v for v in t['paired'][key]['native_ms']['block_differences']]
        ax.scatter([i+1+offset for i in range(len(ms))],ms,color=color,s=33,label=label,zorder=3)
        ax.axhline(median(ms),color=color,alpha=.46,linewidth=1,linestyle='--')
    ax.axhline(0,color='0.32',lw=.9)
    ax.set(xticks=range(1,7),xlabel='Matched block',ylabel='Prefill time change (ms)',title='Whole-model latency, 256 new tokens')
    ax.legend(fontsize=8,frameon=False,loc='upper left');ax.set_ylim(-230,405)
    ax.grid(axis='y',alpha=.17);ax.set_axisbelow(True)
    labels=['Ordinary','Pair / resend','Pair / reuse']
    counts=[g[k]['routed_HtoD']/1e9 for k in 'ASU']
    bars=ay.bar(labels,counts,color=['#676E77','#9AA6AD','#286581'],width=.63)
    ay.bar_label(bars,fmt='%.3f',padding=4,fontsize=9)
    ay.set(ylabel='Routed host-to-device weights (GB)',title='Device-traced layer 7',ylim=(0,max(counts)*1.19))
    ay.grid(axis='y',alpha=.17);ay.set_axisbelow(True)
    for p in (ax,ay):p.spines[['top','right']].set_visible(False)
    fig.savefig(R/'pair-full-model.png',dpi=160)
if __name__=='__main__':main()
