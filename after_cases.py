"""Repeat the review's two inputs on the revised manager; compare plans and native fixture receipts."""
import json,sys,tempfile
from pathlib import Path
from contextlib import closing
R=Path(__file__).resolve().parent
D=R/"checkout/current/experiments/state-branches"
if not D.is_dir():D=R/"source"
sys.path.insert(0,str(D))
from manager import Manager
from native import pack
from storage import Store
from test_checkpoints import Slot,Linear

def op(m,k,**kw):return m.handle({"op":k,"ticket":m.store.stamp(),**kw})
def cases():
    class Known(Linear):
        def image_size(self,p):return 33+4*p
        def add(self,*_):pass
    with tempfile.TemporaryDirectory() as t:
        p=Path(t);n=Slot(p);s=Store(p,n,2**20)
        with closing(s.db):
            def msg(x):return [{"role":"user","content":x}]
            m=Manager(s,"fixed",99);op(m,"recover");seed="abcdefghijklmnopqrstuvwx"
            op(m,"turn",messages=msg(seed),max_tokens=1);m=Manager(s,"auto",4);m.cp.model=Known()
            op(m,"turn",messages=msg(seed+"y"),max_tokens=1);edited=msg("abcdefghijkZYXWVUTSRQPON")
            ids=n.render(edited);q=m.cp.preview(s.branch(),len(ids),start=0,prefix=pack(ids))
            v=op(m,"turn",messages=edited,max_tokens=1)["checkpoint"]
            a=dict(common=q["common_prefix"],return_interval=v["return_interval"],forward_interval=v["interval_tokens"],
                same_id=q["plan_id"]==v["plan_id"],preview=q["after_plan_forecast"]["attempt_positions"],
                attempts=v["attempt_positions"],saved=[e["position"] for e in v["events"] if e["status"]=="saved"])
            assert a["same_id"] and a["preview"]==a["attempts"]==a["saved"]==[4,8,12]
    with tempfile.TemporaryDirectory() as t:
        p=Path(t);n=Slot(p);s=Store(p,n,8*2**20)
        with closing(s.db):
            m=Manager(s,"auto",4);op(m,"recover");v=op(m,"turn",text="a"*799,max_tokens=1)
            q=m.cp.preview(s.branch(),history=808);last=v["checkpoint"]["events"][-1]
            b=dict(saved=sum(e["status"]=="saved" for e in v["checkpoint"]["events"]),last_position=last["position"],
                last_actual_bytes=last["bytes"],image_estimate=m.cp.model.image_size(800),
                observations=m.cp.model.basis()["observations"],size_known=q["after_plan_forecast"]["size_known"],
                global_prediction=q["current"]["target_met"],selection_evidence=q["selection_evidence"])
            assert b["saved"]==200 and b["last_actual_bytes"]==b["image_estimate"]==3233 and b["size_known"]
    return dict(two_intervals=a,long_profile=b)
if __name__=="__main__":print(json.dumps(cases(),ensure_ascii=False,indent=2))
