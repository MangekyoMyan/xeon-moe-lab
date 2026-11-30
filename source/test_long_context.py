"""Long-context geometry, streaming liveness and retention regressions (no model weights)."""

import contextlib
import http.server
import json
import os
from pathlib import Path
import socketserver
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from unittest.mock import patch

from branchctl import rpc
from manager import Manager
from native import Error, Uncertain, encode, proc_id
from resident import HOST_RESERVE
from slot_geometry import SlotGeometry
from storage import Store
from test_branches import SmallSlot


class Geometry(unittest.TestCase):
    def test_prior_identity_and_full_context_are_distinct(self):
        original = SlotGeometry()
        self.assertEqual(original.identity(), {"context": 131072})
        samples = [
            original,
            SlotGeometry(262144, 1024),
            SlotGeometry(524288, 256),
            SlotGeometry(1048576, 256),
            SlotGeometry(1048576, 1024),
        ]
        ids = set()
        stores = set()
        for g in samples:
            cfg = {
                "command": ["binary", "-c", "131072", "-b", "1024", "-ub", "1024"],
                "context": 131072,
            }
            g.apply(cfg)
            self.assertEqual(
                [int(cfg["command"][i]) for i in (2, 4, 6)], [g.context, g.batch, g.ubatch]
            )
            self.assertEqual(cfg["context"], g.context)
            ids.add(encode(g.identity()))
            stores.add(g.store(Path("/study")))
        self.assertEqual(len(ids), len(samples))
        self.assertEqual(len(stores), len(samples))
        self.assertEqual(samples[-1].context - 1_000_000, 48576)
        for c, u in ((0, 1), (2**40, 256), (1048576, 1025), (1048576, 0), (1000000, 256)):
            with self.assertRaises(ValueError):
                SlotGeometry(c, u)

    def test_million_id_input_reserves_output_before_generation(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            n = SmallSlot(root)
            n.limit = 1048576
            n.render = lambda _: [3] * 1000000
            s = Store(root, n, 4096)
            try:
                m = Manager(s)

                def call(op, **kw):
                    return m.handle(dict(op=op, ticket=s.stamp(), **kw))

                call("recover")
                with self.assertRaises(Error) as excess:
                    call("turn", text="fixture", max_tokens=48577)
                self.assertEqual(excess.exception.code, "context")
                self.assertEqual(s.branch()["gen"], 0)
                self.assertTrue(call("turn", text="fixture", max_tokens=48576)["turn_committed"])
            finally:
                s.db.close()

    def test_incompatible_store_keeps_the_old_head(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            n = SmallSlot(root)
            n.geometry = SlotGeometry().describe()
            s = Store(root, n, 4096)
            old = s.stamp()
            s.db.close()
            previous = n.compat
            n.compat = "other-geometry"
            n.geometry = SlotGeometry(1048576, 256).describe()
            with self.assertRaises(Error) as e:
                Store(root, n, 4096)
            self.assertEqual(e.exception.details["requested_geometry"]["context"], 1048576)
            n.compat = previous
            s = Store(root, n, 4096)
            try:
                self.assertEqual(s.stamp(), old)
            finally:
                s.db.close()


class UnixHttp(socketserver.ThreadingMixIn, socketserver.UnixStreamServer):
    daemon_threads = True


class Backend(http.server.BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *_):
        pass

    def answer(self, obj):
        data = json.dumps(obj).encode()
        self.send_response(200)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        self.answer(
            {"status": "ok"}
            if self.path == "/health"
            else [{"n_ctx": 1048576, "speculative": False}]
        )

    def do_POST(self):
        req = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if self.path == "/apply-template":
            return self.answer({"prompt": req["messages"][-1]["content"]})
        if self.path == "/tokenize":
            return self.answer({"tokens": list(req["content"].encode())})
        if self.path != "/completion":
            return self.answer({})
        self.server.requests.append(req)
        if not req.get("stream"):
            return self.answer({"error": "stream required"})
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Connection", "close")
        self.end_headers()
        self.close_connection = True

        def send(data):
            self.wfile.write(data)
            self.wfile.flush()

        def event(v):
            send(b"data: " + json.dumps(v).encode() + b"\n\n")

        try:
            count = len(req["prompt"])
            event(
                {
                    "stop": False,
                    "prompt_progress": {"processed": 0, "cache": 0, "total": count},
                    "tokens": [-1],
                    "content": "",
                }
            )
            for _ in range(7):
                time.sleep(0.18)
                send(b":\n\n")
            event({"stop": False, "content": "A", "tokens": [65]})
            event(
                {
                    "stop": True,
                    "branch_sampled_ids": [65],
                    "tokens_cached": count,
                    "stop_type": "limit",
                    "timings": {
                        "cache_n": 0,
                        "prompt_n": count,
                        "predicted_n": 1,
                        "prompt_ms": 640,
                    },
                }
            )
        except (BrokenPipeError, ConnectionResetError):
            pass


class Streaming(unittest.TestCase):
    def test_native_ping_passes_both_sockets_and_cancel_fences_the_slot(self):
        with tempfile.TemporaryDirectory() as tmp, contextlib.ExitStack() as stack:
            root = Path(tmp)
            images = root / "images"
            images.mkdir(mode=0o700)
            sock = root / "backend.sock"
            try:
                server = stack.enter_context(UnixHttp(str(sock), Backend))
            except PermissionError:
                self.skipTest("local Unix sockets unavailable in this sandbox")
            server.requests = []
            worker = threading.Thread(
                target=server.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True
            )
            worker.start()
            stack.callback(worker.join, 5)
            stack.callback(server.shutdown)
            key = root / "key"
            key.write_text("synthetic-local-only")
            binding = root / "binding.json"
            binding.write_text(
                encode(
                    {
                        "unix_socket": str(sock),
                        "epoch": proc_id(os.getpid()),
                        "image_dir": str(images),
                        "identity": {"context": 1048576, "vocab": 256},
                        "private_key_file": str(key),
                    }
                )
            )
            proc = subprocess.Popen(
                [
                    sys.executable,
                    "-B",
                    str(Path(__file__).with_name("branchctl.py")),
                    "--store",
                    str(root),
                    "serve",
                    "--binding",
                    str(binding),
                    "--defer-recovery",
                ],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
            )

            def close():
                if proc.poll() is None:
                    proc.terminate()
                proc.wait(timeout=8)
                proc.stderr.close()

            stack.callback(close)
            until = time.monotonic() + 5
            while not (root / "manager.sock").is_socket():
                if proc.poll() is not None:
                    self.fail(proc.stderr.read().decode())
                if time.monotonic() > until:
                    self.fail("manager did not bind")
                time.sleep(0.01)

            def call(op, **body):
                return rpc(root, dict(op=op, ticket=rpc(root, {"op": "ticket"})["ticket"], **body))

            call("recover")
            text = []
            progress = []
            begin = time.monotonic()
            r = rpc(
                root,
                dict(
                    op="turn",
                    text="abc",
                    max_tokens=1,
                    ticket=rpc(root, {"op": "ticket"})["ticket"],
                ),
                text.append,
                progress=progress.append,
                idle_timeout=0.8,
            )
            self.assertGreater(time.monotonic() - begin, 1.0)
            self.assertEqual(text, ["A"])
            self.assertEqual(r["partial_stream_token_count"], 1)
            self.assertIn("native_heartbeat", [e["kind"] for e in progress])
            self.assertIn("prompt_progress", [e["kind"] for e in progress])
            progress = []
            ret = rpc(
                root,
                dict(op="recover", ticket=r["ticket"]),
                progress=progress.append,
                idle_timeout=0.8,
            )
            self.assertEqual(ret["replayed"], 3)
            self.assertTrue(any(e["phase"] == "replay" for e in progress))
            self.assertTrue(
                all(v["stream"] and v["sse_ping_interval"] == 30 for v in server.requests)
            )

            # Drop the client after an actual prefill event, before receiving any text.
            class Left(Exception):
                pass

            def leave(_):
                raise Left()

            with self.assertRaises(Left):
                rpc(
                    root,
                    dict(op="turn", text="abcd", max_tokens=1, ticket=ret["ticket"]),
                    progress=leave,
                )
            status = rpc(root, {"op": "status"})
            self.assertEqual(status["mode"], "uncertain")
            self.assertEqual(status["ticket"]["generation"], r["ticket"]["generation"])
            self.assertEqual(status["branches"][0]["processed"], 3)


class RAM(unittest.TestCase):
    def test_named_ram_copy_guards_sharing_fallback_and_explicit_release(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            n = SmallSlot(root)
            s = Store(root, n, 4096)
            self.addCleanup(s.db.close)
            m = Manager(s)

            def do(op, **kw):
                return m.handle(dict(op=op, ticket=s.stamp(), **kw))

            do("recover")
            do("turn", text="sample")
            point = do("mark", name="alpha")["snapshot"]
            # Isolate swap, headroom and storage location for this fault-injection test.
            s.ram.directory = root / "private-ram" / "catalog"
            s.ram.directory.parent.mkdir(mode=0o700)
            with patch("resident.swap_free_tmpfs", return_value=True), patch(
                "resident.memory_available", return_value=HOST_RESERVE
            ):
                with self.assertRaises(Error) as e:
                    do("ram-keep", name="alpha")
                self.assertEqual(e.exception.code, "ram_budget")
                self.assertFalse(s.ram.status()["marks"])
            with patch("resident.swap_free_tmpfs", return_value=True), patch(
                "resident.memory_available", return_value=HOST_RESERVE + 4096
            ):
                a = do("ram-keep", name="alpha")["ram"]
                b = do("mark", name="beta", resident=True)["ram"]
                self.assertEqual(a["copied_bytes"], point["image_bytes"])
                self.assertEqual(b["copied_bytes"], 0)
                sha = a["sha256"]
                self.assertEqual(s.ram.status()["unique_images"], 1)
                with self.assertRaises(Error) as e:
                    do("unpin", kind="mark", name="alpha")
                self.assertEqual(e.exception.code, "ram_retained")
                selected = s.snap(point["id"])
                self.assertEqual(s.image_source(selected), ("available", "host_ram"))
                enabled = Manager(s, "fixed", 4)
                with patch.object(
                    n, "restore", return_value={"n_read": point["image_bytes"]}
                ) as native:
                    actual = enabled.handle({"op": "recover", "ticket": s.stamp()})
                self.assertTrue(native.call_args.kwargs["resident"])
                self.assertEqual(
                    (actual["restore_tier"], actual["replayed"], actual["strategy"]),
                    ("host_ram", 0, "resident_head"),
                )
                p = s.ram.path(sha)
                p.chmod(0o600)
                p.write_bytes(bytes(p.stat().st_size))
                p.chmod(0o400)
                self.assertEqual(s.image_source(selected), ("available", "disk"))
                calls = []

                def native_restore(sha, tokens, size, *, resident=False):
                    calls.append("ram" if resident else "disk")
                    if resident:
                        raise Error("native_error", "fixture: open failed")
                    return {"n_read": size}

                with patch.object(n, "restore", side_effect=native_restore):
                    receipt = s.restore_image(selected, "host_ram")
                self.assertEqual((calls, receipt["restore_tier"]), (["ram", "disk"], "disk"))
                with patch.object(
                    n, "restore", side_effect=Uncertain("unknown", "lost ack")
                ) as lost:
                    with self.assertRaises(Uncertain):
                        s.restore_image(selected, "host_ram")
                    self.assertEqual(lost.call_count, 1)
                p.unlink()
                self.assertEqual(s.ram.warm_registered(s), [])
                self.assertEqual(s.image_source(selected), ("available", "host_ram"))
                do("ram-release", name="alpha")
                self.assertTrue(p.exists())
                do("ram-release", name="beta")
                self.assertFalse(p.exists())
                self.assertTrue((n.images / (sha + ".slot")).exists())
                self.assertEqual(s.db.execute("SELECT sum(pin) FROM marks").fetchone()[0], 2)


if __name__ == "__main__":
    unittest.main()
