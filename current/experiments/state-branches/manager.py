"""Serialize native work and publish logical heads only after confirmed completion."""

import json
import time
from planner import Config
from checkpoints import Checkpoints
from native import Error, Native, Uncertain, common_tokens, encode, pack
from storage import name_ok, uid


def check_messages(messages):
    if not isinstance(messages, list) or not messages:
        raise Error("messages", "provide a nonempty list of text messages")
    for message in messages:
        if not isinstance(message, dict) or message.get("role") not in (
            "system",
            "user",
            "assistant",
            "tool",
        ):
            raise Error("messages", "unsupported message role")
        if not isinstance(message.get("content"), str) and not (
            message.get("role") == "assistant"
            and message.get("tool_calls")
            and message.get("content") is None
        ):
            raise Error("messages", "this adapter accepts text and recorded tool results only")
        if set(message) - {
            "role",
            "content",
            "name",
            "tool_call_id",
            "tool_calls",
            "reasoning_content",
        }:
            raise Error("messages", "unsupported fields in text conversation")
    return messages


class Manager:
    def __init__(
        self,
        store,
        checkpoint_mode="off",
        checkpoint_interval=1024,
        *,
        resume_target_ms=5000,
        coverage_policy="all_history",
        recent_window_tokens=4096,
    ):
        self.store, self.native = store, store.native
        self.changed = False
        self.config = Config(
            checkpoint_mode,
            checkpoint_interval,
            resume_target_ms,
            coverage_policy,
            recent_window_tokens,
        )
        if checkpoint_mode != "off" and isinstance(self.native, Native):
            if not self.native.identity.get("slot_format", "").endswith("/XKV1"):
                raise Error(
                    "incompatible_codec",
                    "exact prefix checkpoints require the verified physical KV state codec",
                )
        self.cp = Checkpoints(store, self.config)
        self.enabled = checkpoint_mode != "off"
        self.ram_startup_pending = True
        store.bounded_save = self.cp.mandatory if self.enabled else None

    def place(self, branch):
        """Install a compatible ancestor, then evaluate precisely the missing tokens."""
        store = self.store
        if self.enabled:
            self.changed = True
            return self.cp.place(branch)
        target_tokens = branch["tokens"]
        begin = time.monotonic_ns()
        restored = {"restore_tier": "empty"}
        phases = {"sha_ms": 0.0, "token_ids_ms": 0.0}
        chosen, skipped = store.choose(
            branch["head"] or branch["base"], target_tokens, times=phases
        )
        selected = time.monotonic_ns()
        self.changed = True
        if chosen and chosen["sha"]:
            restored = self.store.restore_image(chosen, chosen["restore_tier"])
            at = len(chosen["tokens"]) // 4
        else:
            self.native.erase()
            at = 0
        ready = time.monotonic_ns()
        route_ms = (ready - begin) / 1e6
        phases["selection_and_checks_other_ms"] = (
            (selected - begin) / 1e6
            - phases["sha_ms"]
            - phases["token_ids_ms"]
            - phases["catalog_candidates_ms"]
        )
        phases["restore_call_ms"] = (ready - selected) / 1e6
        count = 0
        if len(target_tokens) // 4 > at:
            count = self.native.replay(target_tokens, at > 0)
        detail = {
            "from_snapshot": chosen["id"] if chosen else None,
            "from_position": at,
            **restored,
            "route_ms": route_ms,
            "route_phases_ms": phases,
            "processed": len(target_tokens) // 4,
            "replayed": count,
            "skipped": skipped,
            "exact_head": bool(
                chosen and chosen["id"] == branch["head"] and chosen["tokens"] == target_tokens
            ),
        }
        return detail

    def prepare_turn(self, branch, ids):
        if ids.startswith(branch["tokens"]):
            return {"previous_boundary_matches": True, "restored_prefix": None, "skipped": []}
        restored = {"restore_tier": "empty"}
        chosen, skipped = self.store.choose(branch["base"], ids)
        self.changed = True
        if chosen and chosen["sha"]:
            restored = self.store.restore_image(chosen, chosen["restore_tier"])
            self.store.db.execute(
                "UPDATE blobs SET used=? WHERE sha=?", (time.time(), chosen["sha"])
            )
        else:
            self.native.erase()
        detail = {
            "previous_boundary_matches": False,
            "restored_prefix": chosen["id"] if chosen else None,
            **restored,
            "skipped": skipped,
        }
        return detail

    def turn(self, request, branch, emit):
        if "messages" in request:
            messages = check_messages(request["messages"])
        else:
            if not isinstance(request.get("text"), str):
                raise Error("messages", "a text turn or complete message list is required")
            messages = check_messages(
                json.loads(branch["messages"]) + [{"role": "user", "content": request["text"]}]
            )
        maximum = request.get("max_tokens", 64)
        if type(maximum) is not int or not 1 <= maximum < self.native.limit:
            raise Error("max_tokens", "invalid generation length")
        ids = self.native.render(messages)
        if (
            not ids
            or len(ids) + maximum > self.native.limit
            or any(type(i) != int or not 0 <= i < self.native.vocab for i in ids)
        ):
            raise Error(
                "context",
                "normalized input plus requested output exceeds the slot or has invalid token IDs",
            )
        data = pack(ids)
        old_length = len(branch["tokens"]) // 4
        common = common_tokens(branch["tokens"], data)
        self.changed = True
        if self.enabled:
            result, positioning = self.cp.generate(branch, ids, maximum, common, emit)
        else:
            positioning = self.prepare_turn(branch, data)
            result = self.native.generate(ids, maximum, emit)
        if getattr(emit, "cancelled", lambda: False)():
            raise Error("cancelled", "client cancelled before the turn committed")
        samples = result.pop("sampled")
        tokens = data + pack(samples[:-1])
        history = messages + [{"role": "assistant", "content": result["content"]}]
        response = {
            **result,
            **positioning,
            "common_prefix": common,
            "processed": len(tokens) // 4,
            "pending_sampled_ids": samples[-1:],
            "normalized_input_count": len(ids),
            "previous_pending_matches_next_input": bool(
                branch["pending"]
                and old_length < len(ids)
                and common == old_length
                and pack([ids[old_length]]) == branch["pending"]
            ),
        }
        with self.store.tx():
            self.store.db.execute(
                "UPDATE branches SET tokens=?,pending=?,messages=?,head=NULL,gen=gen+1,used=?,replay=? WHERE id=?",
                (
                    tokens,
                    pack(samples[-1:]),
                    encode(history),
                    time.time(),
                    (
                        result["timings"]["prompt_n"]
                        if not positioning["previous_boundary_matches"]
                        else 0
                    ),
                    branch["id"],
                ),
            )
            self.finish()
        return response

    def finish(self, placement=None):
        # A restored image becomes the last-used one when its placement commits. If this
        # transaction fails, the rollback placement records the image that actually won.
        if placement is not None and placement["from_snapshot"] is not None:
            self.store.db.execute(
                "UPDATE blobs SET used=? WHERE sha IN (SELECT sha FROM snapshots WHERE id=?2 UNION SELECT sha FROM anchors WHERE id=?2)",
                (time.time(), placement["from_snapshot"]),
            )
        self.store.db.execute("UPDATE control SET rev=rev+1")
        self.store.state("ready")

    def operation(self, op, request, branch, emit):
        store = self.store
        if op == "turn":
            return self.turn(request, branch, emit)
        if op == "checkout":
            target = store.branch(request["name"])
            if target["id"] == branch["id"]:
                with store.tx():
                    self.finish()
                return {"already_active": True, "replayed": 0}
            # Reserve the target's referenced file while committing A. Verify B after A is durable.
            target_point = target["head"] or target["base"]
            outgoing = store.save_active([store.snap(target_point)["sha"]] if target_point else [])
            detail = self.place(target)
            with store.tx():
                store.db.execute(
                    "UPDATE branches SET head=?,used=?,replay=? WHERE id=?",
                    (
                        target["head"] if detail["exact_head"] else None,
                        time.time(),
                        detail["replayed"],
                        target["id"],
                    ),
                )
                store.db.execute("UPDATE control SET active=?", (target["id"],))
                self.finish(placement=detail)
            return {"outgoing_snapshot": outgoing["id"], **detail}
        if op == "recover":
            issues = []
            if self.ram_startup_pending:
                issues = store.ram.warm_registered(store)
                self.ram_startup_pending = False
            detail = self.place(branch)
            if issues:
                detail["ram_rehydration_issues"] = issues
            with store.tx():
                store.db.execute(
                    "UPDATE branches SET head=?,used=?,replay=? WHERE id=?",
                    (
                        branch["head"] if detail["exact_head"] else None,
                        time.time(),
                        detail["replayed"],
                        branch["id"],
                    ),
                )
                self.finish(placement=detail)
            store.clean_files()
            return detail
        if op in ("mark", "ram-keep"):
            mark_start = time.monotonic_ns()
            label = name_ok(request["name"])
            old = store.db.execute("SELECT sid FROM marks WHERE name=?", (label,)).fetchone()
            retain = op == "ram-keep" or request.get("resident", False)
            if old:
                if op == "mark" and old["sid"] != branch["head"]:
                    raise Error("mark_exists", "a different point already owns this mark")
                point = store.snap(old["sid"])
                if store.valid(point) not in ("available", "empty"):
                    raise Error(
                        "missing_image",
                        "named image unavailable; use a new mark to save this state",
                    )
            elif op == "ram-keep":
                raise Error("mark_missing", "a named full checkpoint is required")
            else:
                keep = ()
                if request.get("keep_existing_images"):
                    keep = tuple(
                        row[0] for row in store.db.execute("SELECT sha FROM blobs WHERE resident=1")
                    )
                point = store.save_active(keep)
            try:
                disk_ready = time.monotonic_ns()
                ram = (
                    store.ram.ensure(
                        point, self.native.limit, getattr(self.native, "on_progress", None)
                    )
                    if retain
                    else None
                )
                ram_ready = time.monotonic_ns()
                with store.tx():
                    store.db.execute(
                        "INSERT OR IGNORE INTO marks VALUES(?,?,?)",
                        (label, point["id"], bool(retain or request.get("pin"))),
                    )
                    if retain or request.get("pin"):
                        store.db.execute("UPDATE marks SET pin=1 WHERE name=?", (label,))
                    if retain:
                        store.db.execute(
                            "INSERT OR REPLACE INTO ram_marks VALUES(?,?,?)",
                            (label, point["id"], point["sha"]),
                        )
                    self.finish()
            finally:
                if retain:
                    store.ram.cleanup()
            result = {"mark": label, "snapshot": store.point_info(point)}
            result["mark_phases_ms"] = {
                "disk_save_or_lookup": (disk_ready - mark_start) / 1e6,
                "ram_retain": (ram_ready - disk_ready) / 1e6,
                "publish_cleanup_and_info": (time.monotonic_ns() - ram_ready) / 1e6,
            }
            if retain:
                result["ram"] = ram
            return result
        if op == "ram-release":
            label = name_ok(request["name"])
            with store.tx():
                result = store.ram.release_reference(store, label)
                self.finish()
            store.ram.cleanup()
            return result
        if op == "fork":
            label = name_ok(request["name"])
            if store.db.execute(
                "SELECT 1 FROM branches WHERE name=? OR id=?", (label, label)
            ).fetchone():
                raise Error("branch_exists", "branch name is already in use")
            point = store.resolve(request["from"]) if request.get("from") else store.save_active()
            if request.get("pin") and store.valid(point) not in ("available", "empty"):
                raise Error("missing_image", "the requested pin has no usable image")
            branch_id = uid()
            with store.tx():
                store.db.execute(
                    "INSERT INTO branches VALUES(?,?,?,?,?,?,?,?,?,?,?,?)",
                    (
                        branch_id,
                        label,
                        point["id"],
                        point["id"],
                        point["id"],
                        point["tokens"],
                        point["pending"],
                        point["messages"],
                        0,
                        bool(request.get("pin")),
                        time.time(),
                        0,
                    ),
                )
                store.anchors.fork(branch, branch_id, point["tokens"])
                self.finish()
            return {"branch": store.describe(store.branch(branch_id))}
        if op in ("pin", "unpin", "release"):
            kind = request["kind"]
            if kind not in ("mark", "branch"):
                raise Error("kind", "choose branch or mark")
            if kind == "branch":
                item = store.branch(request["name"])
                key = item["id"]
                table, col = "branches", "id"
                if op == "release" and key == branch["id"]:
                    raise Error("active_branch", "switch away before releasing the active branch")
                if op == "pin" and key == branch["id"] and not item["head"]:
                    store.save_active()
                    item = store.branch(key)
                snapshot_id = item["head"]
            else:
                item = store.db.execute(
                    "SELECT * FROM marks WHERE name=?", (request["name"],)
                ).fetchone()
                if not item:
                    raise Error("mark_missing", "mark does not exist")
                table, col, key, snapshot_id = "marks", "name", item["name"], item["sid"]
            if op == "pin" and (
                not snapshot_id
                or store.valid(store.snap(snapshot_id)) not in ("available", "empty")
            ):
                raise Error("missing_image", "materialize the branch head before pinning")
            if (
                kind == "mark"
                and op == "unpin"
                and store.db.execute("SELECT 1 FROM ram_marks WHERE name=?", (key,)).fetchone()
            ):
                raise Error(
                    "ram_retained", "release this mark's RAM reservation before unpinning it"
                )
            if op == "release" and item["pin"]:
                raise Error("pinned", "unpin this reference before release")
            with store.tx():
                if op == "release":
                    store.db.execute(f"DELETE FROM {table} WHERE {col}=?", (key,))
                    if kind == "branch":
                        store.anchors.release(key)
                    store.collect()
                else:
                    store.db.execute(f"UPDATE {table} SET pin=? WHERE {col}=?", (op == "pin", key))
                self.finish()
            store.clean_files()
            return {"operation": op, "kind": kind, "name": request["name"]}
        if op == "budget":
            with store.tx():
                victims = store.trim(
                    request["bytes"], coverage=(self.cp, branch) if self.enabled else None
                )
                store.db.execute("UPDATE control SET budget=?", (request["bytes"],))
                self.finish()
            store.clean_files()
            return {"budget_bytes": request["bytes"], "evicted_images": victims}
        raise Error("operation", "unknown operation")

    def handle(self, request, emit=lambda _: None):
        op = request["op"]
        store = self.store
        if op == "ram-status":
            return store.ram.status(request.get("verify", False))
        if op == "ticket":
            return {"ticket": store.stamp()}
        if op in ("list", "status"):
            return {
                **store.listing(),
                "slot_geometry": getattr(self.native, "geometry", {"context": self.native.limit}),
                "checkpoint_policy": {
                    "mode": self.config.mode,
                    "interval_tokens": self.config.interval,
                    "last": self.cp.last,
                },
            }
        if op == "checkpoint":
            branch = store.branch(request.get("name"))
            cfg = Config(
                request.get("mode", self.config.mode),
                request.get("interval", self.config.interval),
                request.get("target_ms", self.config.target_ms),
                request.get("coverage", self.config.coverage),
                request.get("recent", self.config.recent),
            )
            start, common = request.get("replay_from"), request.get("common_prefix")
            if (start is None) != (common is None):
                raise Error(
                    "common_prefix",
                    "supply both replay-from and common-prefix for an edit forecast",
                )
            prefix = None
            if start is not None:
                if (
                    not all(type(v) is int for v in (start, common))
                    or not 0 <= start <= common <= len(branch["tokens"]) // 4
                ):
                    raise Error(
                        "common_prefix", "edit forecast must use a prefix of the recorded branch"
                    )
                prefix = branch["tokens"][: common * 4]
            return self.cp.preview(
                branch,
                request.get("history", common),
                start=start,
                common=common,
                prefix=prefix,
                config=cfg,
                return_position=request.get("return_position"),
                empty_suffix=request.get("empty_suffix", False),
            )
        if op == "inspect":
            if request.get("kind") == "snapshot":
                return store.point_info(store.resolve(request["name"]), True)
            branch = store.branch(request.get("name"))
            response = store.describe(branch)
            if branch["head"]:
                response["snapshot"] = store.point_info(store.snap(branch["head"]), True)
            else:
                response["snapshot"] = None
            return response
        if request.get("ticket") != store.stamp():
            raise Error(
                "stale", "session, active branch or generation changed", current=store.stamp()
            )
        control = store.control()
        if control["mode"] in ("uncertain", "mutating"):
            raise Error(
                "native_outcome_unknown",
                "restart the private inference backend and reopen its binding before recovery",
            )
        if control["mode"] != "ready" and op != "recover":
            raise Error("invalid_slot", "recover the active branch before using this slot")
        branch = store.branch()
        self.changed = False
        store.state("mutating", op)
        try:
            answer = self.operation(op, request, branch, emit)
        except Uncertain as exc:
            store.state("uncertain", str(exc))
            raise
        except Exception as exc:
            code = exc.code if isinstance(exc, Error) else "operation_failed"
            more = dict(exc.details) if isinstance(exc, Error) else {}
            if store.control()["mode"] == "ready":
                raise Error("committed", str(exc), ticket=store.stamp()) from exc
            if op == "recover":
                store.state("invalid", str(exc))
            elif self.changed:
                try:
                    source = store.branch(branch["id"])
                    back = self.place(source)
                    with store.tx():
                        store.db.execute(
                            "UPDATE branches SET head=?,replay=? WHERE id=?",
                            (
                                source["head"] if back["exact_head"] else None,
                                back["replayed"],
                                branch["id"],
                            ),
                        )
                        self.finish(placement=back)
                    more["rollback"] = back
                except Exception as secondary:
                    mode = "uncertain" if isinstance(secondary, Uncertain) else "invalid"
                    store.state(mode, str(secondary))
                    raise Error(
                        "rollback_failed",
                        "logical active head retained; physical slot needs recovery",
                        cause=code,
                        rollback_error=str(secondary),
                        mode=mode,
                        ticket=store.stamp(),
                    ) from secondary
            else:
                store.state("ready")
            raise Error(code, str(exc), **more) from exc
        if op == "turn":
            answer["turn_committed"] = True
            answer.setdefault("checkpoint", {"mode": "off", "status": "disabled"})
        return {**answer, "ticket": store.stamp()}
