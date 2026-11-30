"""Offline correctness checks for the experimental SHA backend; all images are disposable."""
import contextlib
import os
import sys
import unittest
from pathlib import Path
from unittest.mock import patch
R=Path(__file__).resolve().parent
feature=R/"checkout/current/experiments/state-branches"
sys.path.insert(0,str(feature if feature.is_dir() else R/"source"))
from stream_sha_candidate import Gcrypt,selftest
import native
from test_release import Release

def run():
    results=[]
    g=Gcrypt()
    suite=unittest.defaultTestLoader.loadTestsFromTestCase(Release)
    with patch.object(native,'hashlib',g):
        result=unittest.TextTestRunner(verbosity=2).run(suite)
        assert result.wasSuccessful()
        for variant in ("stock","candidate"):
            t=Release("run");t.setUp()
            try:
                api=__import__("hashlib") if variant=="stock" else g
                original=api.file_digest
                def fail_after_first_read(stream,algorithm):
                    name=os.readlink(f"/proc/self/fd/{stream.fileno()}")
                    if Path(name)==t.disk:
                        assert stream.read(16);raise OSError("injected short device read")
                    return original(stream,algorithm)
                with patch.object(native,'hashlib',api),patch.object(api,'file_digest',side_effect=fail_after_first_read):
                    try:t.do("ram-release",name="first")
                    except native.Error as e:
                        assert e.code=="ram_release_blocked" and e.details['disk']['status']=="unreadable"
                    else:raise AssertionError("last RAM reference was released")
                    assert t.ram.exists() and t.s.ram.registered(t.sha)
                resumed=t.do("recover")
                assert resumed["restore_tier"]=="host_ram" and resumed["replayed"]==0
                results.append(dict(backend=variant,error="unreadable",retained=True,old_replayed=0))
            finally:t.doCleanups()
    return dict(gcrypt=selftest(),fixture_release_tests=result.testsRun,partial_read=results)
if __name__=="__main__":
    import json
    print(json.dumps(run()))
