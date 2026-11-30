#!/usr/bin/env python3
"""Local CLI and single-writer service for one exclusive text inference slot."""
import argparse
import contextlib
import fcntl
import json
import os
from pathlib import Path
import signal
import select
import threading
import socket
import socketserver
import struct
import sys
import time
from manager import Manager

DEFAULT_INTERVAL = 1024
MODES = ("off", "fixed", "auto")
from native import Error, Native, Uncertain, encode
from storage import Store
from resident import offline_status, workspace_status

MAX_FRAME = 16 * 1024**2


class Handler(socketserver.StreamRequestHandler):
    def handle(self):
        disconnected = False
        lock = threading.Lock()
        last_progress = 0.0

        def send(v):
            nonlocal disconnected
            # Native SSE and synchronous checkpoint publication may report from different threads.
            with lock:
                if not disconnected:
                    try:
                        self.wfile.write((encode(v) + "\n").encode())
                        self.wfile.flush()
                    except OSError:
                        disconnected = True

        try:
            self.connection.settimeout(30)
            data = self.rfile.readline(MAX_FRAME + 1)
            if not data or len(data) > MAX_FRAME or not data.endswith(b"\n"):
                raise Error("request", "incomplete or oversized request")
            req = json.loads(data)
            if not isinstance(req, dict) or not isinstance(req.get("op"), str):
                raise Error("request", "operation must be a JSON object")

            def cancelled():
                if disconnected or getattr(self.server, "stopping", False):
                    return True
                if not select.select([self.connection], [], [], 0)[0]:
                    return False
                try:
                    return self.connection.recv(1, socket.MSG_PEEK | socket.MSG_DONTWAIT) == b""
                except (BlockingIOError, TimeoutError):
                    return False
                except OSError:
                    return True

            def ensure_connected(native_work=True):
                if cancelled():
                    if not native_work:
                        raise Error("cancelled", "client left during a local RAM copy")
                    raise Uncertain(
                        "cancelled",
                        "client or launcher stopped during native work; committed head retained",
                    )

            def emit(t):
                send({"delta": t})
                ensure_connected()

            def report(event):
                nonlocal last_progress
                native_work = event["phase"] != "ram_copy"
                ensure_connected(native_work)
                now = time.monotonic()
                if req.get("progress_stream") and (
                    event["kind"] == "native_heartbeat" or now - last_progress >= 1
                ):
                    if event["kind"] != "native_heartbeat":
                        last_progress = now
                    send({"progress": event})
                    ensure_connected(native_work)

            emit.cancelled = cancelled
            native = self.server.manager.native
            previous = getattr(native, "on_progress", None)
            native.on_progress = report
            try:
                answer = self.server.manager.handle(req, emit)
            finally:
                native.on_progress = previous
            send({"ok": True, "result": answer})
        except Error as e:
            send({"ok": False, "code": e.code, "error": str(e), "details": e.details})
        except (KeyError, TypeError, ValueError, OSError) as e:
            send({"ok": False, "code": "request", "error": str(e)})


def add_checkpoint_arguments(parser):
    parser.add_argument("--checkpoint-mode", choices=MODES, default="off")

    def interval(text):
        value = int(text)
        if value < 1:
            raise argparse.ArgumentTypeError("checkpoint interval must be positive")
        return value

    parser.add_argument("--checkpoint-interval-tokens", type=interval, default=DEFAULT_INTERVAL)
    parser.add_argument("--resume-target-ms", type=float, default=5000)
    parser.add_argument(
        "--coverage-policy", choices=("all_history", "recent"), default="all_history"
    )
    parser.add_argument("--recent-window-tokens", type=interval, default=4096)
    parser.add_argument("--checkpoint-budget-mib", type=interval)


def serve(
    root,
    binding,
    budget,
    native_factory=Native,
    *,
    checkpoint_mode="off",
    checkpoint_interval=DEFAULT_INTERVAL,
    resume_target_ms=5000,
    coverage_policy="all_history",
    recent_window_tokens=4096,
    checkpoint_budget_mib=None,
    endpoint_dir=None,
    defer_recovery=False,
):
    os.umask(0o077)
    root.mkdir(mode=0o700, parents=True, exist_ok=True)
    if root.stat().st_mode & 0o077:
        raise Error("permissions", "the branch store must be private (mode 0700)")
    paths = json.loads(binding.read_bytes())
    backend = Path(paths["unix_socket"]).resolve()
    if (
        backend.parent.stat().st_mode & 0o077
        or Path(paths["image_dir"]).resolve() != root / "images"
    ):
        raise Error(
            "isolation", "use an exclusive private backend and this store's image directory"
        )
    endpoint_dir = root if endpoint_dir is None else Path(endpoint_dir).resolve()
    endpoint_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
    if endpoint_dir.stat().st_mode & 0o077:
        raise Error("permissions", "the endpoint directory must be private (mode 0700)")
    sock = endpoint_dir / "manager.sock"
    with contextlib.ExitStack() as stack:
        for path in dict.fromkeys(
            (
                backend.with_suffix(".writer.lock"),
                root / "manager.lock",
                endpoint_dir / "manager.lock",
            )
        ):
            lock = stack.enter_context(path.open("a+b"))
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as exc:
                raise Error("in_use", "a manager already owns this backend or store") from exc
        n = native_factory(binding)
        s = Store(root, n, budget)
        stack.callback(s.db.close)
        if s.control()["mode"] != "uncertain":
            s.clean_files()
        manager = Manager(
            s,
            checkpoint_mode,
            checkpoint_interval,
            resume_target_ms=resume_target_ms,
            coverage_policy=coverage_policy,
            recent_window_tokens=recent_window_tokens,
        )
        if checkpoint_budget_mib is not None:
            if not manager.enabled:
                raise Error(
                    "budget", "the staging-inclusive checkpoint budget requires fixed or auto"
                )
            if s.control()["mode"] == "uncertain":
                raise Error(
                    "uncertain", "restart the private backend before changing its image budget"
                )
            requested = checkpoint_budget_mib * 1024**2
            if requested != s.control()["budget"]:
                with s.tx():
                    s.trim(requested, coverage=(manager.cp, s.branch()))
                    s.db.execute("UPDATE control SET budget=?,rev=rev+1", (requested,))
                s.clean_files()
        if defer_recovery and s.control()["mode"] != "uncertain":
            s.state(
                "invalid",
                "launcher will recover the recorded head through the progress-capable RPC",
            )
        elif s.control()["mode"] != "uncertain":
            # Even a clean manager restart re-establishes its own durable head.
            try:
                manager.handle({"op": "recover", "ticket": s.stamp()})
            except Error:
                if s.control()["mode"] not in ("invalid", "uncertain"):
                    raise
        if sock.is_socket():
            sock.unlink()

        class LocalServer(socketserver.UnixStreamServer):
            request_queue_size = 64

        server = stack.enter_context(LocalServer(str(sock), Handler))
        stack.callback(sock.unlink, missing_ok=True)
        server.manager = manager
        sock.chmod(0o600)
        server.stopping = False

        def finish(*_):
            server.stopping = True

        for sig in (signal.SIGTERM, signal.SIGINT):
            signal.signal(sig, finish)
        server.timeout = 0.25
        while not server.stopping:
            server.handle_request()


def rpc(root, req, emit=lambda _: None, *, progress=None, idle_timeout=900, expected_pid=None):
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as sock:
        sock.settimeout(idle_timeout)
        sock.connect(str(root / "manager.sock"))
        if expected_pid is not None:
            pid, _, _ = struct.unpack(
                "3i", sock.getsockopt(socket.SOL_SOCKET, socket.SO_PEERCRED, 12)
            )
            if pid != expected_pid:
                raise Error("endpoint_in_use", "endpoint belongs to a different manager")
        sock.sendall((encode({**req, "progress_stream": True}) + "\n").encode())
        with sock.makefile("rb") as reader:
            for line in reader:
                data = json.loads(line)
                if "delta" in data:
                    emit(data["delta"])
                elif "progress" in data:
                    if progress:
                        progress(data["progress"])
                elif data.get("ok"):
                    return data["result"]
                else:
                    raise Error(
                        data.get("code", "request"), data["error"], **data.get("details", {})
                    )
    raise Error(
        "manager_disconnected", "no commit receipt; inspect the current ticket before retrying"
    )


def checkpoint_text(v):
    def number(x, key, unit, factor=1):
        return (
            f"{x[key]/factor:,.2f} {unit} (p={x['p']}, c={x['c']})" if x else "未計測または部分計測"
        )

    c = v["capacity"]
    now = v["current"]
    future = v["after_plan_forecast"]
    lines = [
        f"枝 {v['branch']}  対象 {v['requested_range'][0]:,}–{v['requested_range'][1]:,} tokens ({v['config']['coverage']})",
        "現在の最大復帰時間の推定  " + number(now["estimated_max_resume"], "ms", "秒", 1000),
        f"ディスク画像 {c['retained_bytes']/2**20:.2f} MiB / {c['budget_bytes']/2**20:.2f} MiB（保護 {c['protected_bytes']/2**20:.2f} MiB）",
        "現在の最低換算速度  "
        + number(now["estimated_min_equivalent"], "tokens_per_second", "tokens/s"),
        f"現在の実在位置 {v['currently_available']}  時間目標 {now['target_met']}",
        f"計画間隔 {v['chosen_interval']}  次の候補 {v['next_position']}  計画後の時間目標 {future['forecast']['target_met']}",
        "計画後の最大復帰時間の推定  "
        + number(future["forecast"]["estimated_max_resume"], "ms", "秒", 1000),
        "計画後の画像保持 / ピーク  "
        + (
            "未計測"
            if future["retained_bytes"] is None
            else f"{future['retained_bytes']/2**20:.2f} / {future['peak_bytes']/2**20:.2f} MiB"
        ),
        "計画後の最低換算速度  "
        + number(future["forecast"]["estimated_min_equivalent"], "tokens_per_second", "tokens/s"),
    ]
    if v.get("return_route"):
        r = v["return_route"]
        lines.append(f"指定位置 {r['p']} に戻る起点 {r['c']}、再入力 {r['replay_tokens']} tokens")
    if v["reasons"]:
        lines.append("判定根拠  " + ", ".join(v["reasons"]))
    return "\n".join(lines)


def show_ram(result, as_json):
    if as_json:
        print(encode(result))
        return
    print(f"ホストRAMに保持中 {result['resident_file_bytes']/2**20:.2f} MiB")
    for catalog in result.get("catalogs", [result]):
        for mark in catalog["marks"]:
            where = Path(catalog["catalog"]).name
            state = "RAMにあり" if mark["ram_present"] else "再読込み待ち"
            if mark["ram_present"] and not mark.get("ram_restore_eligible", True):
                state = (
                    "tmpfsにあり・RAM常駐保証なし"
                    if not catalog.get("swap_free")
                    else "RAM画像またはカタログの検証異常"
                )
            pages = (
                f"  常駐 {mark['resident_pages']:,}/{mark['total_pages']:,} ページ"
                f"  RAM SHA {'一致' if mark['sha256_verified'] else '不一致'}"
                f"・ID {'一致' if mark.get('ram_token_ids_verified') else '不一致'}"
                if "resident_pages" in mark
                else ""
            )
            if mark.get("disk_backup_verified") is not None:
                states = {
                    "verified": "SHA・ID一致",
                    "missing": "欠落",
                    "size_mismatch": "サイズ不一致",
                    "sha_mismatch": "SHA不一致",
                    "token_mismatch": "ID不一致",
                    "not_regular": "通常ファイルではありません",
                    "changed": "検証中に変更",
                    "unreadable": "読取り失敗",
                    "metadata_mismatch": "カタログ不一致",
                }
                disk_state = (
                    mark["disk_backup_status"]
                    if mark.get("metadata_compatible", True)
                    else "metadata_mismatch"
                )
                pages += f"  ディスク控え {states.get(disk_state,disk_state)}"
            position = f"{mark['position']:,}" if mark["position"] is not None else "?"
            size = f"{mark['bytes']/2**20:.2f}" if mark["bytes"] is not None else "?"
            print(f"{where}  {mark['name']}  {position} tokens  {size} MiB  {state}{pages}")


def cli():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--store", type=Path, required=True)
    p.add_argument("--progress", action="store_true", help="show native progress on stderr")
    p.add_argument("--json", action="store_true", help="emit one machine-readable result")
    p.add_argument("--at", help="expected session/branch/generation/revision ticket as JSON")
    cmd = p.add_subparsers(dest="op", required=True)
    daemon = cmd.add_parser("serve")
    daemon.add_argument("--binding", type=Path, required=True)
    daemon.add_argument("--endpoint-dir", type=Path)
    daemon.add_argument("--defer-recovery", action="store_true")
    daemon.add_argument("--budget-mib", type=int, default=1024)
    add_checkpoint_arguments(daemon)
    for key in ("list", "status", "recover"):
        cmd.add_parser(key)
    ram = cmd.add_parser("ram")
    ram_ops = ram.add_subparsers(dest="ram_action", required=True)
    for name in ("keep", "release"):
        ram_ops.add_parser(name).add_argument("name")
    ram_status = ram_ops.add_parser("status")
    ram_status.add_argument("--verify", action="store_true")
    ram_status.add_argument(
        "--offline-catalog", type=Path, help="read this catalog without opening the model"
    )
    cp = cmd.add_parser("checkpoint")
    cp.add_argument("view", choices=("preview", "status"))
    cp.add_argument("--branch", dest="name")
    cp.add_argument("--return-position", type=int)
    cp.add_argument(
        "--replay-from", type=int, help="assumed restored position for an edit forecast"
    )
    cp.add_argument("--common-prefix", type=int, help="end of known unchanged IDs on this branch")
    cp.add_argument("--empty-suffix", action="store_true")
    cp.add_argument("--history-tokens", dest="history", type=int)
    cp.add_argument("--mode", choices=MODES)
    cp.add_argument("--interval", type=int)
    cp.add_argument("--target-ms", type=float)
    cp.add_argument("--coverage", choices=("all_history", "recent"))
    cp.add_argument("--recent", type=int)
    t = cmd.add_parser("turn")
    g = t.add_mutually_exclusive_group(required=True)
    g.add_argument("--text")
    g.add_argument(
        "--messages", type=Path, help="full normalized-input source as a JSON message array"
    )
    t.add_argument("--max-tokens", type=int, default=64)
    for key in ("mark", "fork", "checkout"):
        c = cmd.add_parser(key)
        c.add_argument("name")
        if key in ("mark", "fork"):
            c.add_argument("--pin", action="store_true")
        if key == "mark":
            c.add_argument(
                "--keep-existing-images",
                action="store_true",
                help="refuse this save if it would evict an existing image",
            )
            c.add_argument(
                "--resident", action="store_true", help="retain and pin the full state in host RAM"
            )
        if key == "fork":
            c.add_argument("--from", dest="source", help="parent mark or immutable snapshot ID")
    c = cmd.add_parser("inspect")
    c.add_argument("kind", choices=["branch", "snapshot"])
    c.add_argument("name")
    for key in ("pin", "unpin", "release"):
        c = cmd.add_parser(key)
        c.add_argument("kind", choices=["branch", "mark"])
        c.add_argument("name")
    c = cmd.add_parser("budget")
    c.add_argument("bytes", type=int)
    a = p.parse_args()
    root = a.store.resolve()
    if a.op == "ram" and a.ram_action == "status" and a.offline_catalog:
        show_ram(offline_status(a.offline_catalog, a.verify), a.json)
        return
    if a.op == "ram":
        a.op = "ram-" + a.ram_action
    if a.op == "serve":
        serve(
            root,
            a.binding.resolve(),
            a.budget_mib * 1024**2,
            checkpoint_mode=a.checkpoint_mode,
            checkpoint_interval=a.checkpoint_interval_tokens,
            resume_target_ms=a.resume_target_ms,
            coverage_policy=a.coverage_policy,
            recent_window_tokens=a.recent_window_tokens,
            checkpoint_budget_mib=a.checkpoint_budget_mib,
            endpoint_dir=a.endpoint_dir,
            defer_recovery=a.defer_recovery,
        )
        return
    req = {
        k: v
        for k, v in vars(a).items()
        if k not in ("store", "json", "at", "source", "progress", "ram_action", "offline_catalog")
        and v is not None
    }
    if getattr(a, "source", None):
        req["from"] = a.source
    if getattr(a, "messages", None):
        req["messages"] = json.loads(a.messages.read_bytes())
    start = time.monotonic_ns()
    if a.op not in ("status", "list", "inspect", "checkpoint", "ram-status"):
        req["ticket"] = json.loads(a.at) if a.at else rpc(root, {"op": "ticket"})["ticket"]
    first = None

    def emit(s):
        nonlocal first
        if first is None:
            first = time.monotonic_ns()
        if not a.json:
            print(s, end="", flush=True)

    try:
        out = rpc(
            root,
            req,
            emit,
            progress=(
                (lambda event: print(encode(event), file=sys.stderr, flush=True))
                if a.progress
                else None
            ),
        )
    except (FileNotFoundError, ConnectionRefusedError):
        if a.op != "ram-status":
            raise
        out = workspace_status(root, a.verify)
    if a.op == "ram-status":
        show_ram(out, a.json)
        return
    if first is not None:
        out["client_first_ns"] = first
        out["client_first_ms"] = (first - start) / 1e6
    out["client_total_ms"] = (time.monotonic_ns() - start) / 1e6
    if a.op == "checkpoint" and not a.json:
        print(checkpoint_text(out))
    elif a.op == "turn" and not a.json:
        print()
        print(
            "processed",
            out["processed"],
            "sampled pending",
            out["pending_sampled_ids"],
            file=sys.stderr,
        )
        cp = out.get("checkpoint", {})
        skipped = [
            f"{e['position']} ({e.get('reason','unknown')})"
            for e in cp.get("events", [])
            if e["status"] == "skipped"
        ]
        if skipped:
            print("保存を見送った位置", ", ".join(skipped), file=sys.stderr)
        if cp.get("status") in ("failed", "unknown", "saved_cleanup_warning"):
            print(
                "Turn committed; checkpoint",
                cp["status"],
                cp.get("reason"),
                "slot",
                cp.get("slot_mode", "ready"),
                file=sys.stderr,
            )
    else:
        print(json.dumps(out, ensure_ascii=False, indent=None if a.json else 2))


if __name__ == "__main__":
    try:
        cli()
    except (Error, OSError, ValueError) as e:
        print(
            encode(
                {
                    "error": str(e),
                    "code": getattr(e, "code", "client"),
                    "details": getattr(e, "details", {}),
                }
            ),
            file=sys.stderr,
        )
        sys.exit(2)
