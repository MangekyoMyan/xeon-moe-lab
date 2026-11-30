"""Make a shareable static figure from actual CUPTI intervals. Matplotlib is optional for replay."""
from trace_analysis import *
import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.patches import Patch
from matplotlib.ticker import MultipleLocator

def main():
    v=read(BASE/"TIMELINE.json");meta=read(E/"trace-complete.json");names=meta["types"]
    lo=v["lo"];hi=v["hi"];span=hi-lo;bins=v["one_second_bins"]
    colors={"copy_only":"#267799","kernel_only":"#dc8c36","both":"#49816c","neither":"#d4dce1"}
    labels={"copy_only":"Copy only","kernel_only":"Kernel only","both":"Both","neither":"Neither"}
    fig,(ax,zoom)=plt.subplots(2,1,figsize=(11.6,6.7),gridspec_kw={"height_ratios":[2.0,1.15]})
    fig.subplots_adjust(left=.12,right=.975,top=.737,bottom=.13,hspace=.74)
    fig.text(.12,.945,"GPU activity during a 1,024-token prefill",fontsize=22,weight="semibold",color="#152b39")
    fig.text(.12,.892,"98,304 cached tokens  ·  DeepSeek-V4.1-Flash-1017  ·  one V100-class GPU  ·  all CUDA streams",
             fontsize=11.5,color="#405461")
    edges=[r["offset_ns"]/1e9 for r in bins]+[span/1e9];bottom=[0.]*len(bins)
    for key in colors:
        top=[prev+100*r[key]/r["span_ns"] for prev,r in zip(bottom,bins)]
        ax.stairs(top,edges,baseline=bottom,fill=True,color=colors[key],linewidth=0)
        bottom=top
    handles=[Patch(facecolor=colors[k],edgecolor="none",label=f"{labels[k]}   {v['activity_ns'][k]/1e9:.2f} s") for k in colors]
    fig.legend(handles=handles,loc="upper left",bbox_to_anchor=(.111,.86),ncol=4,frameon=False,fontsize=10.5,
               handlelength=1.3,columnspacing=1.8)
    ax.set_xlim(0,span/1e9);ax.set_ylim(0,100);ax.set_ylabel("Share of each\n1-second bin (%)",fontsize=10)
    ax.set_yticks([0,25,50,75,100]);ax.xaxis.set_major_locator(MultipleLocator(10));ax.set_xlabel("Seconds from native prefill start")
    mid=lo+span//2;start,end=mid-125_000_000,mid+125_000_000
    for_zoom={"copy_only":[],"kernel_only":[]}
    for r in records():
        if r[0]==names["kernel"]:key="kernel_only"
        elif r[0] in (names["copy"],names["peer"]):key="copy_only"
        else:continue
        a,b=max(r[8],start),min(r[9],end)
        if a<b:for_zoom[key].append((a,b))
    for key,level in (("copy_only",0),("kernel_only",1)):
        merged=union(for_zoom[key])
        zoom.broken_barh([((a-start)/1e6,(b-a)/1e6) for a,b in merged],(level-.28,.56),facecolors=colors[key],linewidth=0)
    zoom.set_title(f"Middle 250 ms in detail   ·   {(start-lo)/1e9:.3f}–{(end-lo)/1e9:.3f} s",loc="left",fontsize=12.5,pad=8,weight="semibold")
    zoom.set_xlim(0,250);zoom.set_ylim(-.6,1.6);zoom.set_yticks([0,1],["GPU copies","CUDA kernels"]);zoom.set_xlabel("Milliseconds within this detail view")
    zoom.xaxis.set_major_locator(MultipleLocator(25))
    for a in (ax,zoom):
        a.spines[["top","right"]].set_visible(False);a.spines[["left","bottom"]].set_color("#70828c");a.tick_params(colors="#405461",labelsize=9.5)
    fig.text(.12,.033,"Upper panel shows time shares per bin. Lower panel shows the union of actual intervals on each lane.",fontsize=9.5,color="#526572")
    fig.savefig(BASE/"prefill-timeline.png",dpi=150,facecolor="white",metadata={"Title":"GPU copy and kernel time in a 1,024-token prefill"})
    plt.close(fig)
if __name__=="__main__":main()
