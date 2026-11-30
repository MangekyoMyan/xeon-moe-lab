"""Offline review replay: material hashes, original counts, full FP32 rows and regressions."""
from pathlib import Path
import hashlib
import json
import subprocess
import sys
R=Path(__file__).resolve().parent
from summarize_study import summary

def main():
    contents=json.loads((R/'MANIFEST.json').read_bytes())
    for path,expected in contents.items():
        f=R/path
        with f.open('rb') as source:
            assert f.stat().st_size==expected['bytes'] and hashlib.file_digest(source,'sha256').hexdigest()==expected['sha256'],path
    assert summary()==json.loads((R/'SUMMARY.json').read_bytes())
    from after_cases import cases
    assert cases()==json.loads((R/'evidence/after-cases.json').read_bytes())
    resident=json.loads((R/'evidence/final-pins.json').read_bytes())
    assert sum({(p['store'],p['sha256']):p['bytes'] for p in resident['marks']}.values())==resident['total_actual_RAM_bytes']
    assert all(p['resident_pages']==p['total_pages'] and p['disk_device']!=p['ram_device'] and p['full_disk_sha_and_ids'] and p['full_ram_sha_and_ids'] for p in resident['marks'])
    user=json.loads((R/'evidence/actual-entry.json').read_bytes())
    assert user['active']['processed']==32768 and user['recovery']['replayed']==0
    assert user['known_id_replay']['replayed']>0 and user['known_id_replay']['from_position']==32768
    subprocess.run([sys.executable,'-B','-m','unittest','discover','-q'],cwd=R/'source',check=True)
    print(json.dumps(dict(manifest_files=len(contents),persisted_images=resident['unique_images'],
                          archive_verified=True,model_needed=False)))
if __name__=='__main__':main()
