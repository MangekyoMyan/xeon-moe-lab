"""CPU-only integrity, GPU activity, allocation, numerical and timing verification for this bundle."""
from paired_metrics import *
from prior_check import verify
import unittest
from test_ranges import Ranges
def pins(obj):
    return {(c['catalog'],m['name'],m['sid'],m['sha'],m['position'],m['bytes']) for c in obj['catalogs'] for m in c['marks']}
def main():
    m=j(R/'MANIFEST.json')
    on_disk={str(p.relative_to(R)) for p in R.rglob('*') if p.is_file() and '.git' not in p.parts and '__pycache__' not in p.parts and p.name!='MANIFEST.json'}
    assert on_disk==set(m)
    for n,v in m.items():
        p=R/n;assert p.stat().st_size==v['bytes'] and sha(p)==v['sha256'],n
    assert unittest.TextTestRunner(verbosity=0).run(unittest.defaultTestLoader.loadTestsFromTestCase(Ranges)).wasSuccessful()
    s=results();assert json.loads(json.dumps(s))==j(R/'SUMMARY.json')
    assert verify()==j(E/'previous-independent.json')
    code=j(R/'CODE.json')
    for name,v in code['archived_source_sha256'].items():assert sha(R/name)==v
    a=j(E/'pins-start.json');b=j(E/'pins-final.json')
    assert pins(a)==pins(b) and len(pins(b))==8 and a['resident_file_bytes']==b['resident_file_bytes']==801099760
    assert all(x['disk_backup_verified'] and x['ram_image_verified'] and x['resident_pages']==x['total_pages'] for c in b['catalogs'] for x in c['marks'])
    a=j(E/'inventory-start.json');b=j(E/'inventory-final.json');assert a.keys()==b.keys()
    for k in a:assert all(a[k][v]==b[k][v] for v in ('branches','compat','marks','usage'))
    f=j(E/'final.json');assert f['health']=='ok' and not f['alerts'] and f['new_disk_images']==0 and f['windows'][-1]['end']<f['deadline']['deadline']
    normal=j(E/'normal-profile.json')
    assert normal['config_sha256']==f['config_sha256'] and normal['libraries']==f['libraries']
    assert all(not w['failed_during_setup'] for w in f['limits_and_jobs'])
    assert s['trace']['raw_records']==j(E/'trace/complete.json')['rows']
    print(json.dumps(dict(files=len(m),joined_FP32_per_group=[s['quality'][str(g)]['joined']['values'] for g in (0,1)],
                timed_trials=len(j(E/'timed/measurements.json')),hardware_weight_bytes_removed=s['trace']['bytes_removed'],
                actual_extra_device_allocation_peak=s['memory']['added_DEVICE_peak'],
                prior_review_identical=j(E/'review-verified.json')['independent_programs']['check_layer.py']['byte_equal'],
                original_pins=8,disk_images=14,safety_time_bound_met=True)))
if __name__=='__main__':main()
