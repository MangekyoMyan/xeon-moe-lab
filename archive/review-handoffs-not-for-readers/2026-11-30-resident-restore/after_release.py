"""Re-evaluate the two reviewed faults on ephemeral images, including actual zero-replay recovery."""
from pathlib import Path
import json
import sys
R=Path(__file__).resolve().parent
F=R/"checkout/current/experiments/state-branches"
sys.path.insert(0,str(F if F.is_dir() else R/"source"))
from test_release import Release
from native import Error

def cases():
    results=[]
    for fault in ("missing_disk_file","same_size_corrupt_disk_payload"):
        t=Release("run");t.setUp()
        try:
            if fault.startswith("missing"):t.disk.unlink()
            else:
                raw=t.disk.read_bytes();t.disk.chmod(0o600);t.disk.write_bytes(raw[:-1]+bytes([raw[-1]^1]));t.disk.chmod(0o400)
            renewed=t.do("ram-keep",name="first");status=t.do("ram-status",verify=True)["marks"][0]
            before=t.s.stamp()
            try:t.do("ram-release",name="first")
            except Error as e:
                assert e.code=="ram_release_blocked";error=dict(code=e.code,reason=e.details["disk"]["status"])
            else:raise AssertionError("lost the last RAM registration")
            assert t.s.stamp()==before and t.s.ram.registered(t.sha) and t.ram.exists()
            t.n.erase();recovery=t.do("recover")
            assert (recovery["restore_tier"],recovery["from_position"],recovery["replayed"])==("host_ram",8,0)
            assert status["ram_image_verified"] and not status["disk_backup_verified"]
            results.append(dict(fault=fault,error=error,ram_image_verified=status["ram_image_verified"],
                   disk_backup_present=status["disk_backup_present"],disk_sha256_verified=status["disk_sha256_verified"],
                   disk_token_ids_verified=status["disk_token_ids_verified"],disk_backup_verified=status["disk_backup_verified"],
                   mark_still_pinned=bool(t.s.db.execute("SELECT pin FROM marks WHERE name='first'").fetchone()[0]),
                   renewed_copy_bytes=renewed["ram"]["copied_bytes"],unchanged_ticket_after_refusal=True,
                   verified_restore={k:recovery[k] for k in ("restore_tier","from_position","replayed")}))
        finally:t.doCleanups()
    return results
if __name__=="__main__":print(json.dumps(cases(),indent=2))
