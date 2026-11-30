"""Static visualization of measured local overlap and untraced full-layer timing blocks."""
from layer_metrics import R,E,j
import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
import math
def main():
    s=j(R/'SUMMARY.json');tr=s['trace']['modes']['overlap'];c=s['confirmation']['blocks'];fig,(a,b)=plt.subplots(2,1,figsize=(10.5,6.6),gridspec_kw={'height_ratios':[1,1.55]})
    fig.subplots_adjust(left=.212,right=.968,top=.795,bottom=.14,hspace=.9)
    fig.text(.07,.943,"Shared-expert overlap on the dual-Xeon / V100 system",fontsize=19,weight='bold',color='#173447')
    fig.text(.07,.89,"Layer 7 · 128 real tokens · identical routed weights and merged FP32 output",fontsize=11,color='#405461')
    starts=[u[0] for u in tr['gate_intervals_relative_ns']+tr['shared_intervals_relative_ns']];anchor=min(starts)
    for key,level,color in [('gate_intervals_relative_ns',0,'#327d9c'),('shared_intervals_relative_ns',1,'#df8c3c')]:
        bars=[]
        for x,y in tr[key]:
            lo=max(0,(x-anchor)/1e6);hi=min(1,(y-anchor)/1e6)
            if hi>lo:bars.append((lo,hi-lo))
        a.broken_barh(bars,(level-.24,.48),facecolors=color,linewidth=0)
    a.set_ylim(-.5,1.5);a.set_yticks([0,1],['Routed gate HtoD','Shared kernels']);a.set_xlim(0,1);a.set_xlabel("Milliseconds from first target activity")
    a.set_title("First 1 ms of the candidate   ·   actual CUPTI device intervals",fontsize=12,loc='left',weight='bold')
    for i,(k,label,color) in enumerate([('native_vs_overlap','Single-stream vs candidate','#327d9c'),('matched_order','Matched order vs candidate','#cc7b28'),('same_mode','Identical-mode control','#8b949a')]):
        v=c[k]['per_block'];vals=list(v.values())
        for idx,z in enumerate(vals):
            offset=((idx*7)%len(vals)-(len(vals)-1)/2)/len(vals)*.46
            b.scatter(z,2-i+offset,s=27,color=color,alpha=.75,linewidths=0)
        med=c[k]['savings_ms']['median'];b.plot([med,med],[2-i-.29,2-i+.29],color='#132d3b',linewidth=2.7)
    b.axvline(0,color='#4a5056',lw=1,ls='--');b.set_ylim(-.55,2.55);b.set_yticks([0,1,2],['Identical-mode control','Matched order vs candidate','Single-stream vs candidate'])
    b.set_xlabel('Block mean time difference (ms; positive favors candidate)');b.set_title('Untraced complete FFN   ·   one point per four-run block, line at median',loc='left',fontsize=12,weight='bold')
    b.grid(axis='x',alpha=.18)
    for ax in (a,b):
        ax.spines[['top','right']].set_visible(False);ax.tick_params(labelsize=9.5,colors='#334b58')
    fig.text(.07,.035,"Overlap totals 0.326 ms across the target kernels. Timing blocks include all three weight uploads and the final shared/routed add.",fontsize=9.3,color='#435863')
    fig.savefig(R/'layer-overlap.png',dpi=150,facecolor='white');plt.close(fig)
if __name__=='__main__':main()
