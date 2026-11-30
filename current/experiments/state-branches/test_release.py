"""A failed release must leave the last usable full image recoverable."""

from contextlib import ExitStack
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from manager import Manager
from native import Error, image_tokens
from resident import HOST_RESERVE
from storage import Store
from test_branches import SmallSlot


class Slot(SmallSlot):
    def restore(self, sha, tokens, size, *, resident=False):
        file = self.images / ((".ram-" if resident else "") + sha + ".slot")
        self.live = image_tokens(file, self.limit)
        if self.live != tokens or file.stat().st_size != size:
            raise AssertionError("wrong full image")
        return {"filename": file.name, "n_restored": len(self.live) // 4, "n_read": size}


class Release(unittest.TestCase):
    def setUp(self):
        self.stack = ExitStack()
        self.addCleanup(self.stack.close)
        self.root = Path(self.stack.enter_context(tempfile.TemporaryDirectory()))
        n = self.n = Slot(self.root)
        self.s = Store(self.root, n, 4096)
        self.stack.callback(self.s.db.close)
        self.s.ram.directory = self.root / "test-ram" / "private"
        self.s.ram.directory.parent.mkdir(mode=0o700)
        self.stack.enter_context(patch("resident.swap_free_tmpfs", return_value=True))
        self.stack.enter_context(
            patch("resident.memory_available", return_value=HOST_RESERVE + 4096)
        )
        self.m = Manager(self.s)
        self.do("recover")
        self.do("turn", text="sample")
        rec = self.do("mark", name="first", resident=True)
        self.point = self.s.snap(rec["snapshot"]["id"])
        self.sha = self.point["sha"]
        self.disk = n.images / (self.sha + ".slot")
        self.ram = self.s.ram.path(self.sha)

    def do(self, op, **args):
        return self.m.handle(dict(op=op, ticket=self.s.stamp(), **args))

    def assert_still_hot(self):
        self.assertTrue(self.ram.is_file())
        self.assertTrue(self.s.ram.registered(self.sha))
        self.assertEqual(
            self.s.db.execute("SELECT pin FROM marks WHERE name='first'").fetchone()[0], 1
        )
        self.n.erase()
        recovered = self.do("recover")
        self.assertEqual(
            (recovered["from_position"], recovered["replayed"], recovered["restore_tier"]),
            (8, 0, "host_ram"),
        )

    def refused(self, reason):
        before = self.s.stamp()
        with self.assertRaises(Error) as err:
            self.do("ram-release", name="first")
        self.assertEqual(err.exception.code, "ram_release_blocked")
        self.assertEqual(err.exception.details["disk"]["status"], reason)
        self.assertEqual(self.s.stamp(), before)
        self.assert_still_hot()

    def test_missing_disk_and_shared_reference(self):
        self.do("mark", name="second", resident=True)
        self.disk.unlink()
        shared = self.do("ram-release", name="second")
        self.assertEqual(shared["remaining_ram_references"], 1)
        self.assertIsNone(shared["disk_backup_verified"])
        self.assertIsNone(shared["durable_mark_retained"])
        self.assertTrue(shared["named_mark_retained"])
        self.refused("missing")
        status = self.do("ram-status", verify=True)["marks"][0]
        self.assertTrue(status["ram_image_verified"])
        self.assertFalse(status["disk_backup_verified"])

    def test_same_size_damage_distinct_status_and_zero_replay(self):
        raw = self.disk.read_bytes()
        self.disk.chmod(0o600)
        self.disk.write_bytes(raw[:-1] + bytes([raw[-1] ^ 1]))
        status = self.do("ram-status", verify=True)["marks"][0]
        self.assertTrue(status["ram_sha256_verified"] and status["ram_token_ids_verified"])
        self.assertTrue(status["disk_backup_present"] and status["disk_token_ids_verified"])
        self.assertFalse(status["disk_sha256_verified"] or status["disk_backup_verified"])
        self.refused("sha_mismatch")
        self.disk.chmod(0o600)
        self.disk.write_bytes(raw)
        self.disk.chmod(0o400)
        result = self.do("ram-release", name="first")
        self.assertTrue(result["disk_backup_verified"])
        recovered = self.do("recover")
        self.assertEqual((recovered["restore_tier"], recovered["replayed"]), ("disk", 0))

    def test_durable_check_and_transaction_failures_leave_pin(self):
        with patch("native.sync_dir", side_effect=OSError("injected sync failure")):
            self.refused("sync_failed")
        self.s.db.execute(
            "CREATE TRIGGER refuse_delete BEFORE DELETE ON ram_marks BEGIN SELECT RAISE(ABORT,'test catalog write failure'); END"
        )
        with self.assertRaises(Error):
            self.do("ram-release", name="first")
        self.assert_still_hot()
        self.s.db.execute("DROP TRIGGER refuse_delete")
        result = self.do("ram-release", name="first")
        self.assertTrue(result["disk_backup_verified"] and result["durable_mark_retained"])
        self.assertFalse(self.ram.exists())
        self.assertEqual(self.do("recover")["restore_tier"], "disk")

    def test_checksum_match_but_different_recorded_ids_and_compatibility(self):
        with self.s.tx():
            self.s.db.execute(
                "UPDATE snapshots SET tokens=? WHERE id=?", (bytes(32), self.point["id"])
            )
        with self.assertRaises(Error) as e:
            self.do("ram-release", name="first")
        self.assertEqual(e.exception.details["disk"]["status"], "token_mismatch")
        self.assertTrue(self.ram.exists())
        with self.s.tx():
            self.s.db.execute(
                "UPDATE snapshots SET tokens=?,compat='other' WHERE id=?",
                (self.point["tokens"], self.point["id"]),
            )
        with self.assertRaises(Error) as e:
            self.do("ram-release", name="first")
        self.assertEqual(e.exception.details["reason"], "metadata_mismatch")
        self.assertTrue(self.ram.exists())

    def test_disk_alias_to_the_only_ram_copy_cannot_authorize_release(self):
        self.disk.unlink()
        self.disk.symlink_to(self.ram)
        self.refused("not_regular")

    def test_unverified_swap_policy_uses_only_verified_disk(self):
        with patch("resident.swap_free_tmpfs", return_value=False):
            status = self.do("ram-status", verify=True)
            self.assertTrue(status["marks"][0]["ram_present"])
            self.assertFalse(status["marks"][0]["ram_restore_eligible"] or status["swap_free"])
            self.assertEqual(self.do("recover")["restore_tier"], "disk")
            self.assertTrue(self.ram.is_file())


if __name__ == "__main__":
    unittest.main()
