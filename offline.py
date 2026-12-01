"""Verify this CPU screen and optionally repeat both outside reviews against the separate base bundle."""
import argparse,hashlib,json,subprocess,sys
from pathlib import Path
from cpu_results import summarize

def digest(path):
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def read(p):return json.loads(p.read_bytes())
def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--base-bundle',type=Path,help='Optional unpacked ae43cf8 dataset for a complete review replay')
    args=ap.parse_args();root=Path(__file__).resolve().parent;e=root/'evidence'
    if not __debug__:raise RuntimeError('Run without -O')
    m=read(root/'MANIFEST.json')
    found={str(p.relative_to(root)) for p in root.rglob('*') if p.is_file() and '.git' not in p.parts and '__pycache__' not in p.parts and p!=root/'MANIFEST.json'}
    assert found==set(m)
    for n,v in m.items():
        f=root/n;assert f.stat().st_size==v['bytes'] and digest(f)==v['sha256'],n
    results=summarize(root);assert results==read(e/'results.json')
    raw=read(e/'cpu-interleaved.json');assert len(raw['cases'])==16
    for b in raw['cases']:
        for r in b['rows']:
            assert r['limit']==raw['limit']*(2 if r['slot']==2 else 1) and r['capacity']==r['bytes']
    for name,proc in read(e/'cpu-providers.json').items():
        assert proc['affinity']==[0] and 'interleave:0-1' in proc['area_policies']
    proof=read(e/'review-verified.json')
    assert digest(e/'recomputed-review.json')==proof['independent_replays']['audit.py']['output_sha256']
    assert digest(e/'recomputed-placement.json')==proof['independent_replays']['audit_placement.py']['output_sha256']
    assert digest(root/'source/llama-graph.cpp')==proof['constructor_source_sha256']
    if args.base_bundle:
        base=args.base_bundle.resolve()
        for script,target in [('audit.py','recomputed-review.json'),('audit_placement.py','recomputed-placement.json')]:
            actual=subprocess.check_output([sys.executable,'-I','-B',str(root/'review-code'/script),str(base)])
            assert actual==(e/target).read_bytes()
    print(json.dumps({'files':len(m),'linked_constructor_interleaved_processes':8,'diagnostic_processes':8,'residency_processes':4,
                      'cpu_only':True,'source_replays_verified_at_intake':2,'source_replays_rerun_now':2 if args.base_bundle else 0,
                      'aggregate_buffer_bytes':results['interleave']['unmodified-fresh']['subsequent']['construct']['bytes']}))
if __name__=='__main__':main()
