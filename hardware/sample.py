"""Read-only NVML and process-memory samples. Run only for the bounded scratch study."""
from constants import *
import ctypes as C,os,time
lib=C.CDLL('libnvidia-ml.so.1')
U=C.c_ulonglong
class Memory(C.Structure):_fields_=[('total',U),('free',U),('used',U)]
def main():
    until=j(R/'deadline.json')['monotonic_end']; assert lib.nvmlInit_v2()==0
    h=C.c_void_p();assert lib.nvmlDeviceGetHandleByIndex_v2(0,C.byref(h))==0
    with (E/'samples.jsonl').open('a',buffering=1) as out:
        while time.monotonic()<until and not (R/'samples.stop').exists():
            r={'ns':time.monotonic_ns()}
            m=Memory()
            if lib.nvmlDeviceGetMemoryInfo(h,C.byref(m))==0:r.update(vram_used=m.used,vram_free=m.free)
            for p in (R/'runs').glob('*/READY.json'):
                if (p.parent/'STOP.json').exists():continue
                try:
                    pid=j(p)['pid'];rows=Path(f'/proc/{pid}/status').read_text().splitlines()
                    r.update(run=p.parent.name,pid=pid,**{k:int(s.split()[1])*1024 for s in rows for k in ('VmRSS','VmHWM','VmLck','VmPin') if s.startswith(k+':')})
                except (FileNotFoundError,ValueError,KeyError):continue
            out.write(json.dumps(r,separators=(',',':'))+'\n')
            time.sleep(.5)
    lib.nvmlShutdown()
if __name__=='__main__':main()
