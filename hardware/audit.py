"""Read-only audit of the real named images, original catalog heads, API and all service windows."""
from capture_run import *
from inventory import inventory
def main():
    before=read(R/'BEFORE.json');windows=[]
    for p in sorted(R.glob("WINDOW_*.json")):
        v=read(p);assert v['restore_required'] is False,p.name
        restored=read(p.with_name(p.name.replace('WINDOW_','RESTORED_')))
        assert restored['config_sha256']==before['config_sha256'] and restored['mapped_runtime_hashes']==before['mapped_runtime_hashes']
        assert restored['API_health']=='ok' and restored['slots_idle'] and not restored['active_alerts']
        windows.append(dict(name=p.name,start=v['started_unix'],end=v['finished_unix'],pid=restored['pid']))
    assert len(windows)>=2;windows.sort(key=lambda x:x['start'])
    old=read(E/'pins-start.json');owner=R.stat()
    now=json.loads(subprocess.check_output([str(P/'branch'),'--json','ram','status','--verify'],cwd=P,user=owner.st_uid,group=owner.st_gid,extra_groups=[],text=True,timeout=60))
    assert_pins_preserved(old,now);assert_pins_preserved(now,old);assert old['resident_file_bytes']==now['resident_file_bytes']==801099760
    put(E/'pins-final.json',now)
    orig=read(E/'inventory-start.json');iv=inventory();assert set(orig)==set(iv)
    for k in iv:
        for field in ('usage','marks','branches','compat'):assert orig[k][field]==iv[k][field]
        key=lambda o: [(m['sha'],m['bytes'],m['resident'],m['positions']) for m in o['blobs']]
        assert key(orig[k])==key(iv[k])
    put(E/'inventory-final.json',iv)
    a=active(LIVE);s=point(LIVE,MARK);assert a['name']=='continue-dec01' and a['head']==s['id'] and a['tokens']==s['tokens'] and len(s['tokens'])//4==98304
    p=R/('live-'+str(time.time_ns())+'.json');subprocess.run(['/usr/bin/python3','-I',str(R.parent/'results-review-20261124/tools/check_live_identity.py'),
          str(p),'--expected',str(R.parent/'results-review-20261124/reference/EXPECTED_NORMAL_24_24.json')],check=True,stdout=subprocess.DEVNULL)
    live=read(p);assert live['API_health']=='ok' and live['slots_idle'] and live['config_sha256']==before['config_sha256'] and live['mapped_runtime_hashes']==before['mapped_runtime_hashes']
    assert not live['active_alerts'] and not live['monitor_errors'];p.replace(R/'FINAL_LIVE.json')
    jobs=[]
    for run in [*sorted((R/'runs').iterdir()),*sorted((R/'local-runs').iterdir())]:
        health=read(run/'health.json')
        assert health['limits']['fan_percent']==70 and health['initial_gpu']['limit_W']==150 and health['initial_gpu']['ecc']=='Enabled'
        fail=health['child_returncode']!=0
        assert not fail,run.name
        if run.parent.name=='runs':
            st=read(run/'STOP.json');assert st['returncode']==st['child_returncode']==0 and st['status']=='stopped_by_request'
        else:assert health['status']=='exited'
        sm=health['recent_samples']
        jobs.append(dict(run=run.name,child=health['child_returncode'],guard=health['status'],failed_during_setup=fail,limits=health['limits'],
               power_limit_W=health['initial_gpu']['limit_W'],ecc=health['initial_gpu']['ecc'],samples=len(sm),
               gpu_C=max((v['gpu']['gpu_C'] for v in sm),default=None),vram_MiB=max((v['gpu']['vram_used_MiB'] for v in sm),default=None)))
    d=read(R/'deadline.json');end=windows[-1]['end'];assert end<d['deadline']
    result=dict(health='ok',normal_pid=live['pid'],config_sha256=live['config_sha256'],libraries=live['mapped_runtime_hashes'],alerts={},
          active=a['name'],mark=MARK,sha=s['sha'],n=98304,ram_bytes=now['resident_file_bytes'],ram_pins=sum(len(c['marks']) for c in now['catalogs']),
          initial_disk_images=sum(len(c['usage']['blobs']) for c in orig.values()),new_disk_images=0,
          all_branch_heads_bases_and_ids_preserved=True,windows=windows,normal_return_seconds=end-d['start'],total_window_seconds=sum(v['end']-v['start'] for v in windows),
          limits_and_jobs=jobs,deadline=d)
    put(E/'final.json',result);print(result['normal_pid'],result['ram_pins'],result['initial_disk_images'],round(result['normal_return_seconds'],2))
if __name__=='__main__':
    if sys.argv[1:]==['--after-window']:
        while remaining()>0:
            try:
                wins=list(R.glob('WINDOW_TWO-GROUP-REUSE*'))
                if wins and all(read(x).get('restore_required') is False for x in wins):break
            except json.JSONDecodeError:pass
            time.sleep(2)
        else:raise TimeoutError("operator deadline before final audit")
    main()
