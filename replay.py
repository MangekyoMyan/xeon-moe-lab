"""CPU-only replay of the published local timing, numerical, trace and review evidence."""
from layer_metrics import *
import unittest
from test_metrics import Intervals
from old_phase_check import analyze
def main():
    manifest=j(R/'MANIFEST.json')
    actual={str(p.relative_to(R)) for p in R.rglob('*') if p.is_file() and '.git' not in p.parts and '__pycache__' not in p.parts and p.name!='MANIFEST.json'}
    assert actual==set(manifest)
    for name,meta in manifest.items():
        p=R/name;assert p.stat().st_size==meta['bytes']
        with p.open('rb') as f:assert hashlib.file_digest(f,'sha256').hexdigest()==meta['sha256'],name
    assert unittest.TextTestRunner(verbosity=0).run(unittest.defaultTestLoader.loadTestsFromTestCase(Intervals)).wasSuccessful()
    s=results();assert json.loads(json.dumps(s))==j(R/'SUMMARY.json')
    o=analyze(E/'previous-trace');assert o==j(E/'submission-check.json')
    returned=j(E/'review-values.json')
    assert o['counts']['kernel']==returned['groups']['kernel'] and o['counts']['copy']==returned['groups']['size_compatible_HtoD']
    assert all(v==0 for v in returned['overlap_ns'].values()) and o['submission_to_GPU_end_overlap_ns']==0 and o['totals']['positive_gap']==o['totals']['switches']==1776
    for tag,k in [('kernel','after_kernel'),('copy','after_size_compatible_HtoD')]:
        assert o['phase_gap_ns'][tag]==returned['group_transitions'][k]['gap_ns']
    assert len(o['layer7_size_signatures'])==24 and all(x['match'] for x in o['layer7_size_signatures'])
    def pins(r):return {(c['catalog'],m['name'],m['sid'],m['sha'],m['position'],m['bytes']) for c in r['catalogs'] for m in c['marks']}
    a=j(E/'pins-start.json');b=j(E/'pins-final.json');assert pins(a)==pins(b) and len(pins(b))==8
    for c in b['catalogs']:
        assert all(m['ram_image_verified'] and m['disk_backup_verified'] and m['resident_pages']==m['total_pages'] for m in c['marks'])
    before=j(E/'inventory-start.json');after=j(E/'inventory-final.json')
    assert before.keys()==after.keys()
    for k in before:assert all(before[k][f]==after[k][f] for f in ('usage','branches','marks','compat'))
    end=j(E/'final.json');assert end['new_disk_images']==0 and end['health']=='ok' and end['windows'][-1]['end']<end['deadline']['deadline']
    print(json.dumps(dict(files=len(manifest),prior_records=o['trace_rows'],old_phase_switches=o['totals']['switches'],capture_groups=s['capture']['groups'],
        untraced_trials=s['initial']['trials']+s['confirmation']['trials'],full_output_values=s['correctness']['ffn_out-7.bin']['values'],
        overlap_ns=s['trace']['modes']['overlap']['target_overlap_ns'],positive_control_ns=s['positive']['overlap_ns'],
        reuse_candidate_bytes=s['reuse']['possible_saved_with_padding'],protected_marks=len(pins(a)))))
if __name__=='__main__':main()
