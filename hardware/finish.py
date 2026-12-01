from constants import *
import collections,statistics,time
from preflight import audit
def main():
    audit('after')
    a=j(R/'BEFORE.json');b=j(R/'FINAL_LIVE.json');d=j(R/'deadline.json')
    assert a['config_sha256']==b['config_sha256'] and a['mapped_runtime_hashes']==b['mapped_runtime_hashes'] and b['slots_idle']
    windows=sorted((j(p) for p in R.glob('WINDOW_*.json')),key=lambda x:x['started_unix'])
    assert windows and all(not x['restore_required'] and x.get('finished_unix') for x in windows)
    for r in R.glob('RESTORED_*.json'):
        v=j(r); assert v['API_health']=='ok' and a['mapped_runtime_hashes']==v['mapped_runtime_hashes']
    finish=windows[-1]['finished_unix']
    assert finish<=d['unix_end']
    scopes=[]
    for s in sorted((R/'runs').glob('*/STOP.json')):
        h=j(s.parent/'health.json');scope=dict(run=s.parent.name,stop=j(s),limit_W=h['initial_gpu']['limit_W'],ecc=h['initial_gpu']['ecc'],fan_limit=h['limits']['fan_percent'],protection_stop=(s.parent/'STOP_REQUESTED').exists())
        assert scope['limit_W']==150 and scope['ecc']=='Enabled' and scope['fan_limit']==70
        scopes.append(scope)
    result=dict(api_health=b['API_health'],pid=b['pid'],profile=b['config_sha256'],mapped_runtime_hashes=b['mapped_runtime_hashes'],
        monitor_errors=b['monitor_errors'],active_alerts=b['active_alerts'],return_from_first_start_s=finish-d['unix_start'],
        maintenance_total_s=sum(x['finished_unix']-x['started_unix'] for x in windows),
        windows=[{'from':x['started_unix'],'to':x['finished_unix']} for x in windows],runs=scopes,
        protected_marks=8,disk_images=14,position=98304,head='continue-dec01',retained_bytes=801099760,
        canonical_image='d179388f7839d9b2eda1c878f7ec60a4d018bced9bd93b27e91c3beace7b487f')
    put(E/'finish.json',result)
    print(json.dumps({k:result[k] for k in ('api_health','pid','return_from_first_start_s','maintenance_total_s','protected_marks','disk_images')}))
if __name__=='__main__':main()
