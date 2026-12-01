from x9ram_pilot import *
@contextlib.contextmanager
def engine(workspace, store, run, observed=False, stock=False, *, geometry=SlotGeometry()):
    open_start = time.monotonic_ns()
    private(store)
    private(store / "images")
    private(run)
    sock = run / "native.sock"
    if len(os.fsencode(sock)) >= 107:
        raise RuntimeError("private socket path too long")
    key = run / "http.key"
    key.write_text(secrets.token_urlsafe(40) + "\n")
    private(key, False)
    cfg = prefill.cfg_for(128)
    geometry.apply(cfg)
    cmd = cfg["command"]
    cmd[cmd.index("--host") + 1] = str(sock)
    cfg["host"] = str(sock)
    cmd[cmd.index("--api-key-file") + 1] = str(key)
    cfg["api_key_file"] = str(key)
    cmd += ["--slot-save-path", str(store / "images")]
    b = load(workspace / "build/BUILD.json")
    impl = (study.E / "build/bin" if stock else workspace / "build") / "libllama-server-impl.so"
    impl_hash = digest(impl)
    if impl_hash != b["base_server_impl_sha256" if stock else "library_sha256"]:
        raise RuntimeError("unexpected private or stock HTTP adapter")
    if not stock:
        cfg["environment"]["XEON_BRANCH_PREFIX_V2"] = "1"
        cfg["environment"]["LD_LIBRARY_PATH"] = (
            str(impl.parent) + ":" + cfg["environment"]["LD_LIBRARY_PATH"]
        )
    layout = workspace / "build/physical"
    use_layout = not stock and (layout / "BUILD.json").is_file()
    if use_layout:
        layout_hash = load(layout / "BUILD.json")["library_sha256"]
        if digest(layout / "libllama.so.0.8.0") != layout_hash:
            raise RuntimeError("unverified private full-state codec")
        cfg["environment"]["LD_LIBRARY_PATH"] = (
            str(layout) + ":" + cfg["environment"]["LD_LIBRARY_PATH"]
        )
        cfg["environment"]["XEON_BRANCH_LAYOUT_V1"] = "1"
    if observed:
        tr = run / "trace"
        private(tr)
        (tr / "phase").write_text("idle\n")
        obs = LAB / "warm-suffix-20261127/observer/observe.so"
        if digest(obs) != load(obs.parent / "BUILD.json")["binary_sha256"]:
            raise RuntimeError("unexpected observer")
        cfg["environment"].update(LD_PRELOAD=str(obs), XEON_SUFFIX_RECORD=str(tr))
    record(run / "server-config.json", cfg)
    (run / "server-config.json").chmod(0o600)
    with (run / "supervisor.log").open("x") as log:
        proc = subprocess.Popen(
            [sys.executable, "-B", str(HERE / "x9ram_pilot.py"), "worker", "--run", str(run)],
            stdout=log,
            stderr=subprocess.STDOUT,
            stdin=subprocess.DEVNULL,
            start_new_session=True,
        )
        try:
            end = time.monotonic() + 1800
            while proc.poll() is None and time.monotonic() < end:
                study.adopt.monitor()
                if (run / "health.json").is_file():
                    h = load(run / "health.json")
                    pid = h.get("pid")
                    if pid and h["status"] == "running" and sock.is_socket():
                        epoch = proc_id(pid)
                        ticks = prefill.child_identity(proc.pid, pid, cfg)
                        conn = Connection(sock, epoch)
                        try:
                            conn.request(
                                "GET",
                                "/health",
                                headers={"Authorization": "Bearer " + key.read_text().strip()},
                            )
                            res = conn.getresponse()
                            good = res.status == 200 and json.loads(res.read())["status"] == "ok"
                        except (OSError, http.client.HTTPException):
                            good = False
                        finally:
                            conn.close()
                        if good:
                            break
                time.sleep(2)
            else:
                raise RuntimeError(f"private startup failed; guard status {proc.poll()}")
            ref = workspace / "BEFORE.json"
            before = load(ref if ref.exists() else workspace / "OFFLINE_REFERENCE.json")
            profile = load(LAB / "current/runtime.json")
            arithmetic = dict(before["mapped_runtime_hashes"])
            if use_layout:
                original = next(k for k in arithmetic if Path(k).name == "libllama.so.0.8.0")
                if arithmetic.pop(original) != load(layout / "BUILD.json")["base_sha256"]:
                    raise RuntimeError("unverified model library baseline")
                arithmetic[str((layout / "libllama.so.0.8.0").resolve())] = layout_hash
            if use_layout and (layout/"SCHEDULER.json").is_file():
                sc=load(layout/"SCHEDULER.json")
                k=next(k for k in arithmetic if Path(k).name=="libggml-base.so.0.28.0")
                lib=layout/"libggml-base.so.0.28.0"
                if arithmetic.pop(k)!=sc["deployed"] or digest(lib)!=sc["sha256"]:
                    raise RuntimeError("private scheduler backing mismatch")
                arithmetic[str(lib.resolve())]=sc["sha256"]
            expected = {**arithmetic, str(impl.resolve()): impl_hash}
            backing = prefill.verify_backing(pid, expected)
            env = (Path("/proc") / str(pid) / "environ").read_bytes().split(b"\0")
            assert all((k + "=" + v).encode() in env for k, v in cfg["environment"].items())
            assert before["config_sha256"] == digest(study.E / "server-config.json") == study.NEW
            identity = {
                "model_revision": before["model_revision"],
                "model_manifest": before["model_download_manifest_sha256"],
                "profile": before["config_sha256"],
                "expert_plan": before["plan_sha256"],
                "server_exe": profile["server_executable"]["sha256"],
                "arithmetic_libraries": {Path(k).name: v for k, v in arithmetic.items()},
                "server_impl": impl_hash,
                "slot_format": "GGSQ4/server_tokens1/DSV4-full/text"
                + ("/XKV1" if use_layout else ""),
                **geometry.identity(),
                "vocab": 129280,
                "offload_thresholds": [128, 128],
                "threads": [24, 24],
                "template_options": {"thinking_mode": "chat"},
            }
            binding = {
                "epoch": epoch,
                "identity": identity,
                "unix_socket": str(sock),
                "private_key_file": str(key),
                "image_dir": str(store / "images"),
                "geometry": geometry.describe(),
            }
            record(run / "binding.json", binding)
            private(run / "binding.json", False)
            n = Native(run / "binding.json")
            props = n.call("GET", "/props")
            identity["template_sha256"] = hashlib.sha256(
                str(props.get("chat_template", "")).encode()
            ).hexdigest()
            record(run / "binding.json", binding)
            record(
                run / "READY.json",
                {
                    "pid": pid,
                    "open_start_ns": open_start,
                    "native_ready_ns": time.monotonic_ns(),
                    "start_ticks": ticks,
                    "identity": identity,
                    "mapped": backing,
                    "observed": observed,
                    "original_or_private_server": ("stock" if stock else "private"),
                    "only_unix_socket": True,
                },
            )
            yield run / "binding.json"
        finally:
            if proc.poll() is None:
                proc.terminate()
            rc = proc.wait(timeout=130)
            h = load(run / "health.json") if (run / "health.json").exists() else {}
            record(
                run / "STOP.json",
                {
                    "returncode": rc,
                    "status": h.get("status"),
                    "child_returncode": h.get("child_returncode"),
                },
            )
            if rc != 0 or h.get("status") != "stopped_by_request" or h.get("child_returncode") != 0:
                raise RuntimeError(f"private guard did not close normally: {rc}, {h.get('status')}")
