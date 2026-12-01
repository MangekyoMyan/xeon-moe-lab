"""Plot per-request paired savings, and the separate, order-reversed CUPTI observations."""
import json
import statistics
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
root=Path(__file__).resolve().parent
def run():
    t=json.loads((root/'evidence/timing-summary.json').read_text())
    tr=json.loads((root/'evidence/trace-summary.json').read_text())
    fig,(left,right)=plt.subplots(1,2,figsize=(10,3.65),layout='constrained',gridspec_kw={'width_ratios':[1.25,1]})
    for dx,key,label,color in [(-.08,'A-U','Ordinary minus reuse','#85441F'),(.08,'S-U','Resend minus reuse','#1F647C')]:
        x=t['paired'][key]['prefill_ms']['differences_ms']
        left.scatter([i+1+dx for i in range(6)],x,s=33,label=label,color=color,zorder=3)
        left.axhline(statistics.median(x),color=color,alpha=.55,ls='--',lw=1)
    left.set(xticks=list(range(1,7)),xlabel='Matched block',ylabel='Time saved by reuse (ms)',title='Full-model prefill without tracing')
    left.margins(y=.24);left.legend(frameon=False,fontsize=8)
    items=[tr['paired_diagnostics'][s] for s in ('A1-U1','A2-U2')]
    axes=[(0,'Ordinary first'),(1,'Reuse first')]
    for dx,key,sign,label,color in [(-.25,'L7_saved_ms',1,'Layer 7','#427691'),(0,'remaining_U_minus_A_ms',-1,'Other transfers','#B48C62'),(.25,'all_HtoD_saved_ms',1,'All HtoD','#3E6454')]:
        values=[row[key]*sign for row in items]
        right.bar([i+dx for i,_ in axes],values,width=.23,label=label,color=color)
    right.set(xticks=[0,1],xticklabels=[l for _,l in axes],ylabel='GPU copy time saved (ms)',title='Transfer time in the CUPTI run')
    right.margins(y=.25);right.legend(loc='best',frameon=False,fontsize=8)
    for a in (left,right):
        a.axhline(0,color='0.35',lw=.85);a.grid(axis='y',alpha=.18);a.set_axisbelow(True)
        a.spines[['top','right']].set_visible(False)
    fig.savefig(root/'paired-time.png',dpi=155)
if __name__=='__main__':run()
