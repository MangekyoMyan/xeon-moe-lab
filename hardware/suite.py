"""Use one exclusive maintenance window and the original three-way numerical and timing controls."""
from driver import *
import signal
import subprocess
import quality
import performance
STAGES={'stock':quality.stock,'quality':quality.quality,'discard':quality.interrupted,'recovery':quality.recovery,
        'timing':performance.timed,'trace':performance.traced,'allocations':performance.allocations}
def main():
    if os.geteuid()!=0 or not __debug__:raise RuntimeError('guard owner required')
    plan=load(ROOT/'PLAN.json')
    assert digest(PHYSICAL/'libllama.so.0.8.0')==plan['libllama'] and digest(PHYSICAL/'libggml-base.so.0.28.0')==BASE_FIXED
    expected=plan['observer_libraries'].copy()
    if (ROOT/'DIAGNOSTIC_PIN.json').exists():
        update=load(ROOT/'DIAGNOSTIC_PIN.json')
        assert expected['trace-hooks.so']==update['previous_observer']
        expected['trace-hooks.so']=update['expected_observer']
    for k,h in expected.items():assert digest(ROOT/k)==h
    assert load(ROOT/'BEFORE.json')['API_health']=='ok' and load(E/'before-pins.json')['resident_file_bytes']==801099760
    assert pilot.study.adopt.unit()['ActiveState']=='active'
    deadline=ROOT/'deadline.json'
    if not deadline.exists():
        assert not list((ROOT/'runs').glob('*'))
        now=time.monotonic();wall=time.time()
        save(deadline,dict(monotonic_start=now,monotonic_end=now+3600,unix_start=wall,unix_end=wall+3600,
                           boot=Path('/proc/sys/kernel/random/boot_id').read_text().strip()))
    assert load(deadline)['boot']==Path('/proc/sys/kernel/random/boot_id').read_text().strip()
    require_time(230)
    def cutoff(*_):raise TimeoutError('one hour including ordinary API recovery')
    signal.signal(signal.SIGALRM,cutoff)
    sensor=subprocess.Popen([sys.executable,'-B',str(ROOT/'sensors.py')])
    try:
        with pilot.window(ROOT,'PAIR-FIXED-ACCEPTANCE'):
            signal.setitimer(signal.ITIMER_REAL,remaining()-245)
            try:
                for name,fn in STAGES.items():
                    receipt=E/(name+'-pass.json')
                    if receipt.is_file():
                        existing=load(receipt);assert existing['build']==plan['libllama'] and existing['plan_sha256']==digest(ROOT/'PLAN.json')
                        continue
                    if name=='allocations' and remaining()<560:
                        save(E/'allocation-admission.json',{'executed':False,'remaining_s':remaining()});continue
                    save(ROOT/'stage.json',dict(stage=name,begin_ns=time.monotonic_ns(),remaining_s=remaining()))
                    fn()
                    assert receipt.is_file()
            finally:signal.setitimer(signal.ITIMER_REAL,0)
    finally:
        sensor.terminate();sensor.wait(timeout=8)
    save(ROOT/'stage.json',dict(stage='hardware_complete',closed_ns=time.monotonic_ns(),remaining_s=remaining()))
if __name__=='__main__':main()
