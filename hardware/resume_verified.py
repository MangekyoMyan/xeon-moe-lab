"""Resume using the initial deadline after the provisional worker has closed."""
from lab import *
import time
import suite
def main():
    deadline=load(ROOT/'deadline.json')
    if not (0<deadline['monotonic_end']-time.monotonic()<=3600):
        raise TimeoutError('original window expired')
    builds=load(PHYSICAL/'BUILD.json')
    changes={Path(v['object']).name for v in builds['compile_units'] if v['sha256']!=v['parent_object_sha256']}
    assert changes=={'llama-context.cpp.o','llama-graph.cpp.o'} and len(builds['compile_units'])==31
    assert load(ROOT/'PLAN.json')['libllama']==builds['library_sha256']==digest(PHYSICAL/'libllama.so.0.8.0')
    assert 'pass' in load(E/'loan-unit.json')['stdout']
    tag=sys.argv[1] if len(sys.argv)>1 else 'PAIR-META-RETAIN-1796152302093352678'
    assert tag.startswith('PAIR-META-RETAIN-') and tag.removeprefix('PAIR-META-RETAIN-').isdigit()
    status=ROOT/('WINDOW_'+tag+'.json');restored=ROOT/('RESTORED_'+tag+'.json')
    started=time.monotonic()
    while time.monotonic()-started<190:
        old=load(status)
        if old.get('finished_unix') and not old['restore_required'] and restored.is_file():break
        time.sleep(1)
    else:raise RuntimeError('previous restore not confirmed')
    baseline=load(ROOT/'BEFORE.json');returned=load(restored)
    assert returned['API_health']=='ok' and returned['config_sha256']==baseline['config_sha256'] and returned['mapped_runtime_hashes']==baseline['mapped_runtime_hashes']
    print('Original API rechecked, verified candidate admitted; initial deadline preserved.',flush=True)
    if tag=='PAIR-META-RETAIN-1796152667377095069':
        excluded=ROOT/'quality-harness-excluded'
        note=load(E/'quality-harness-retry.json')
        assert note['build']==builds['library_sha256'] and not note['scored_primary'] and len(note['valid_raw_matches'])==8
        trials=E/'trials'
        if trials.exists():
            assert {v.name for v in trials.iterdir()}=={'quality-24dbb99c5d0ab'}
            assert not (excluded/'trials').exists()
            trials.rename(excluded/'trials')
        anchors=E/'anchors-quality.json'
        if anchors.is_file():anchors.rename(excluded/anchors.name)
    suite.main()
if __name__=='__main__':main()
