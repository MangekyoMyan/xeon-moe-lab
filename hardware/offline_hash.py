"""Preflight controls on the exact independent tmpfs files during the model restart."""
from types import SimpleNamespace
from scratch import *
from resident import ResidentImages
from bench_server import control

def main():
    put(E/"offline-env.json",control(SimpleNamespace(store=SimpleNamespace(root=SCRATCH)),{"op":"trial-env"}))
    with contextlib.closing(ro(SCRATCH)) as db:
        ram=ResidentImages(SCRATCH,SCRATCH/"images",db)
        for size in SIZES:
            p=point(SCRATCH,"s"+str(size))
            store=SimpleNamespace(root=SCRATCH,ram=ram,branch=lambda:{"head":p["id"]},snap=lambda sid:p)
            fake=SimpleNamespace(store=store,native=SimpleNamespace(limit=G.context))
            prep=control(fake,dict(op="trial-prepare",length=size))
            append(E/"offline-prepare.jsonl",prep)
            for group,order in enumerate(("RHF","HFR","FRH","FHR")):
                for i,kind in enumerate(order):
                    v=control(fake,dict(op="trial-component",length=size,component=kind))
                    append(E/"offline-components.jsonl",dict(length=size,group=group,index=i,kind=kind,result=v))
            control(fake,{"op":"trial-free"})
if __name__=="__main__":main()
