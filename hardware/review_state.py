from constants import *
import statistics
def summarize():
    failures=[];profiles=[]
    for run in sorted((R/'runs').glob('*')):
        if not (run/'server.stderr.log').exists(): continue
        raw=(run/'server.stderr.log').read_text(errors='replace')
        faults=[s.split('pair7 rejected: ',1)[1] for s in raw.splitlines() if 'pair7 rejected: ' in s]
        if 'GGML_ASSERT(n_outputs_max <= cparams.n_outputs_max) failed' in raw:faults.append('diagnostic output row cap 1, attempted multiple output rows')
        if faults:
            failures.append(dict(run=run.name,observed=faults,child=j(run/'STOP.json')['child_returncode'] if (run/'STOP.json').exists() else None))
        d=E/(run.name+'-ready.json')
        if d.exists():profiles.append({'run':run.name,'dso':j(d)['identity']['arithmetic_libraries'],'quality_cap':(run/'quality-cap.log').read_text().strip() if (run/'quality-cap.log').exists() else 'ordinary cap 1'})
    out={'failures':failures,'profiles':profiles}
    put(E/'diagnosis.json',out);return out
if __name__=='__main__':print(summarize()['failures'])
