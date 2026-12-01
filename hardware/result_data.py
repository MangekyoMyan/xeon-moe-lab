"""Collect the actual current-build results, sources and interval-specific summaries after the runs."""
from lab import *
import struct
import statistics
import shutil
from outcome import timing, all_sensors
from trace_report import activities
from memory_report import report as allocation_report

def main():
    fixed=load(E/'quality-pass.json');base=ROOT/fixed['reference_q1']
    routes=[list(struct.unpack('<768i',(base/f'layer7-{p}.ids').read_bytes())) for p in (639,767)]
    save(E/'route-input.json',{'first':routes[0],'second':routes[1],'source':str(base.relative_to(E))})
    t=timing(ROOT);save(E/'timing-summary.json',t)
    ss=all_sensors(ROOT);save(E/'sensors-summary.json',ss)
    tr=activities(ROOT,E,load(ROOT/'PLAN.json'),set(routes[0]),set(routes[1]));save(E/'trace-summary.json',tr)
    if (E/'allocations-pass.json').is_file():save(E/'allocation-summary.json',allocation_report(ROOT))
    return t,tr
if __name__=='__main__':
    t,tr=main();print(t['arms']);print([(k,v['target']['bytes'],v['all_HtoD']['bytes']) for k,v in tr['cases'].items()])
