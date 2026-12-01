"""Record exact deployed identity plus read-only validation of all existing owners and images."""
import subprocess,sys,json
from constants import *
sys.path.insert(0,str(PRIOR))
import inventory as inv
from study_common import assert_pins_preserved
P=LAB/'checkpoint-long-context-20261130'
def audit(tag):
    out=R/('BEFORE.json' if tag=='before' else 'FINAL_LIVE.json')
    subprocess.run([sys.executable,'-I',str(LAB/'results-review-20261124/tools/check_live_identity.py'),str(out),'--expected',str(LAB/'results-review-20261124/reference/EXPECTED_NORMAL_24_24.json')],check=True,stdout=subprocess.DEVNULL,timeout=90)
    a=j(out); assert a['API_health']=='ok' and not a['active_alerts'] and not a['monitor_errors']
    owner=R.stat()
    pins=json.loads(subprocess.check_output([str(P/'branch'),'--json','ram','status','--verify'],cwd=P,user=owner.st_uid,group=owner.st_gid,extra_groups=[],timeout=90))
    before=j(PRIOR/'evidence/pins-final.json')
    assert_pins_preserved(before,pins);assert_pins_preserved(pins,before)
    assert pins['resident_file_bytes']==801099760
    iv=inv.inventory(); old=j(PRIOR/'evidence/inventory-final.json')
    assert iv==old and sum(sum(bool(b['resident']) for b in c['blobs']) for c in iv.values())==14
    put(E/(tag+'-inventory.json'),iv);put(E/(tag+'-pins.json'),pins)
    print(tag,a['pid'],a['API_health'],len([m for cat in pins['catalogs'] for m in cat['marks']]),flush=True)
if __name__=='__main__':audit(sys.argv[1])
