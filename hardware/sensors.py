"""Half-second, read-only process/NVML samples for the bounded maintenance window."""
from lab import *
import ctypes as C
import os
import signal
import time
class Mem(C.Structure):_fields_=[('total',C.c_ulonglong),('free',C.c_ulonglong),('used',C.c_ulonglong)]
class Util(C.Structure):_fields_=[('gpu',C.c_uint),('memory',C.c_uint)]

def main():
    lib=C.CDLL('libnvidia-ml.so.1');handle=C.c_void_p()
    assert lib.nvmlInit_v2()==0 and lib.nvmlDeviceGetHandleByIndex_v2(0,C.byref(handle))==0
    running=True
    def end(*_):
        nonlocal running
        running=False
    signal.signal(signal.SIGTERM,end)
    until=load(ROOT/'deadline.json')['monotonic_end']
    with (E/'sensors.jsonl').open('a',buffering=1) as out:
        while running and time.monotonic()<until:
            sample={'ns':time.monotonic_ns()};m=Mem();u=Util()
            if lib.nvmlDeviceGetMemoryInfo(handle,C.byref(m))==0:
                sample.update(device_total_B=m.total,device_used_B=m.used,device_free_B=m.free)
            if lib.nvmlDeviceGetUtilizationRates(handle,C.byref(u))==0:sample.update(gpu_busy_pct=u.gpu,memory_busy_pct=u.memory)
            for key,symbol,extra in [('sm_MHz','nvmlDeviceGetClockInfo',(1,)),('memory_MHz','nvmlDeviceGetClockInfo',(2,)),('power_mW','nvmlDeviceGetPowerUsage',()),('gpu_C','nvmlDeviceGetTemperature',(0,)),('pcie_generation','nvmlDeviceGetCurrPcieLinkGeneration',()),('pcie_width','nvmlDeviceGetCurrPcieLinkWidth',())]:
                val=C.c_uint();fn=getattr(lib,symbol,None)
                if fn and fn(handle,*extra,C.byref(val))==0:sample[key]=val.value
            for d in (ROOT/'runs').glob('*/health.json'):
                if (d.parent/'STOP.json').exists():continue
                try:
                    h=load(d);pid=h.get('pid')
                    if not pid:continue
                    status=Path(f'/proc/{pid}/status').read_text().splitlines()
                    sample.update(run=d.parent.name,pid=pid,**{k:int(l.split()[1])*1024 for l in status for k in ('VmRSS','VmHWM','VmLck','VmPin') if l.startswith(k+':')})
                    break
                except (FileNotFoundError,PermissionError,json.JSONDecodeError):continue
            out.write(json.dumps(sample,separators=(',',':'))+'\n')
            time.sleep(.5)
    lib.nvmlShutdown()
if __name__=='__main__':main()
