"""Low-frequency system-wide DRAM measurements for this single timed prefill."""
import json
import sys
import time
from pathlib import Path
R=Path(__file__).resolve().parent
sys.path.insert(0,str(R.parent))
from xeon_imc import ImcReader

def main():
    d=json.loads((R/"DEADLINE.json").read_bytes())
    r=ImcReader();out=R/"evidence/dram.jsonl"
    try:
        while time.monotonic()<d["hard_end_mono"]-260 and not (R/"runs/live/STOP.json").exists():
            time.sleep(10);v=r.sample()
            with out.open("a") as f:f.write(json.dumps(v,separators=(",",":"))+"\n")
            if v['status']=='unavailable':break
    finally:r.close()
if __name__=="__main__":main()
