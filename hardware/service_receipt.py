"""Compare each private maintenance window against the original service and GPU/host guards."""
from pathlib import Path
import json
import re
R=Path(__file__).resolve().parent
def read(p):return json.loads(p.read_bytes())
def main():
    before=read(R/'BEFORE.json');windows=[];runs=[]
    for p in sorted(R.glob('WINDOW_*.json')):
        v=read(p)
        assert v['restore_required'] is False,(p.name,v.get('restore_exception'))
        if v.get('initial_normal_state')=='inactive':
            windows.append(dict(label=p.stem,initial='inactive',final=v['final_normal_state']))
            continue
        end=read(R/p.name.replace('WINDOW_','RESTORED_'))
        assert end['API_health']=='ok' and end['slots_idle'] and end['config_sha256']==before['config_sha256']
        assert end['mapped_runtime_hashes']==before['mapped_runtime_hashes'] and not end['monitor_errors'] and not end['active_alerts']
        windows.append(dict(label=p.stem,started=v['started_unix'],finished=v['finished_unix'],normal_pid=end['pid'],
            health=end['API_health'],idle=end['slots_idle'],monitor_errors=end['monitor_errors'],alarms=end['active_alerts']))
    for run in sorted((R/'runs').iterdir()):
        stop=run/'STOP.json'
        if not stop.is_file():continue
        h=read(run/'health.json');v=read(stop)
        assert h['limits']['fan_percent']<=70 and h['initial_gpu']['ecc']=='Enabled' and abs(h['initial_gpu']['limit_W']-150)<.5
        if (v['status'],v['returncode'],v['child_returncode'])!=('stopped_by_request',0,0):
            assert not h.get('error') and not (run/'READY.json').exists() and v['child_returncode']!=0,v
            assert any(x['run']==run.name and not x['success'] and x['native_allocation_errors'] for x in
                       map(json.loads,(R/'evidence/allocations.jsonl').read_text().splitlines())),v
        else:assert v['child_returncode']==v['returncode']==0
        if (run/'READY.json').exists():
            j=read(run/'READY.json');identity=j['identity'];assert identity['threads']==[24,24] and identity['offload_thresholds']==[128,128]
        else:identity=None
        native_log=(run/"server.stderr.log").read_text(errors="replace")
        iq=re.search(r"IQ plan: complete (\d+) tensors, (\d+) selected expert projections, (\d+) bytes",native_log)
        budget=re.search(r"single-token layout, budget (\d+) MiB",native_log)
        context=re.search(r"n_ctx_slot = (\d+)",native_log)
        iq_record=dict(budget_MiB=int(budget[1]) if budget else None,
                       tensors=int(iq[1]) if iq else None,projections=int(iq[2]) if iq else None,
                       actual_packed_bytes=int(iq[3]) if iq else None)
        ss=h['recent_samples'];first=h['initial_gpu']
        runs.append(dict(run=run.name,stop=v,identity=identity,limits=h['limits'],native_slot_context=int(context[1]) if context else None,iq=iq_record,sample_count_in_final_health=len(ss),
            gpu_ecc_delta=[ss[-1]['gpu'][k]-first[k] for k in ('ecc_single','ecc_double')] if ss else None,
            gpu_monitor_timeouts=h['gpu_monitor']['timeout_count']))
    windows.sort(key=lambda r:r.get('finished',0))
    (R/'SERVICE.json').write_text(json.dumps(dict(original_normal_pid=before['pid'],normal_config_sha256=before['config_sha256'],
        normal_libraries=before['mapped_runtime_hashes'],final_normal_pid=windows[-1]['normal_pid'],
        guard_memavailable_GiB=64,windows=windows,runs=runs),indent=2)+'\n')
if __name__=='__main__':main()
