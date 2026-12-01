"""Plot matched completion times and actual routed-transfer bytes; figure generation is optional for replay."""
from paired_metrics import R,j
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.patches import Patch
from matplotlib.lines import Line2D

def main():
    summary=j(R/'SUMMARY.json');primary=summary['timing']['primary'];flows=summary['trace']['trials']
    a_color='#a35321';b_color='#136c87';panel='#203a49'
    fig,(ax,bar)=plt.subplots(2,1,figsize=(10.9,6.8),gridspec_kw={'height_ratios':[1.2,1]})
    fig.subplots_adjust(left=.215,right=.9,top=.765,bottom=.145,hspace=.9)
    fig.text(.07,.945,'Reusing expert weights across two 128-token groups',fontsize=20,weight='bold',color=panel)
    fig.text(.07,.894,'DeepSeek-V4.1-Flash-1017  ·  layer 7  ·  80 routed experts in common  ·  both merged outputs are bit-exact',fontsize=11,color='#4b606a')
    common=[Line2D([0],[0],color=a_color,marker='o',linestyle='',label='Complete each group'),
            Line2D([0],[0],color=b_color,marker='s',linestyle='',label='Reuse per projection')]
    fig.legend(handles=common,loc='upper left',bbox_to_anchor=(.204,.861),frameon=False,ncol=2,handlelength=1.2,columnspacing=2.2)
    for y,key in [(1,'group0_device_ms'),(0,'wall_ms')]:
        row=primary[key];a=row['reference']['median'];b=row['candidate']['median']
        ax.plot([a,b],[y,y],lw=3,color='#bac7cd');ax.scatter([a],[y],s=85,color=a_color,zorder=4)
        ax.scatter([b],[y],s=74,color=b_color,marker='s',zorder=4)
        for v,c in ((a,a_color),(b,b_color)):
            ax.text(v,y+.13,f'{v:.1f} ms',ha='center',color=c,fontsize=10,weight='bold')
    ax.set_yticks([1,0],['First group ready','Both groups ready']);ax.set_xlim(140,370);ax.set_ylim(-.36,1.45)
    ax.set_xlabel('Completion time (ms)')
    ax.set_title('Untraced elapsed time   ·   medians across 12 order-balanced blocks',loc='left',weight='bold',fontsize=12)
    shades=['#abcbd9','#5798b1','#175f7d'];projections=('gate','up','down')
    for y,mode in [(1,'serial'),(0,'union')]:
        so=flows[mode];offset=0
        for c,p in zip(shades,projections):
            gb=sum(o['bytes'] for o in so['ops'] if o['kind']=='copy' and o['projection']==p)/1e9
            bar.barh(y,gb,left=offset,height=.48,color=c);offset+=gb
        bar.text(offset+.035,y,f'{offset:.3f} GB',va='center',fontsize=10)
    bar.set_title('Actual routed weights sent to the GPU   ·   one stream in both modes',loc='left',weight='bold',fontsize=12)
    bar.set_yticks([1,0],['Complete each group','Reuse per projection'])
    bar.set_xlim(0,3.3);bar.set_ylim(-.43,1.45);bar.set_xlabel('Host-to-device payload (decimal GB, including padding)')
    bar.legend(handles=[Patch(facecolor=c,label=p) for c,p in zip(shades,projections)],loc='lower right',bbox_to_anchor=(1,-.01),ncol=3,frameon=False,fontsize=9,handlelength=.8,columnspacing=.8)
    for a in (ax,bar):
        a.spines[['top','right','left']].set_visible(False);a.tick_params(labelsize=10,colors='#3c545f')
    fig.text(.07,.034,'First result: device event. Both results: host wall clock, including range construction and the final GPU wait. Input preparation is outside the timer.',
             fontsize=9,color='#455c67')
    fig.savefig(R/'paired-experts.png',dpi=150,facecolor='white');plt.close(fig)
if __name__=='__main__':main()
