"""Explicitly retained, swap-free Linux tmpfs copies of immutable full native images."""

import ctypes
import fcntl
import hashlib
import mmap
import os
from pathlib import Path
import re
import sqlite3
import stat
import uuid

from native import Error, check_image_file, digest, image_tokens, sync_dir


HOST_RESERVE = 64 * 1024**3
CHUNK = 1024**2


def memory_available():
    for line in Path("/proc/meminfo").read_text().splitlines():
        if line.startswith("MemAvailable:"):
            return int(line.split()[1]) * 1024
    raise Error("ram_unavailable", "MemAvailable is unavailable")


def swap_free_tmpfs(directory):
    # Check the mount containing the actual image, including possible nested mounts.
    try:
        found = None
        for line in Path("/proc/self/mountinfo").read_text().splitlines():
            mount, fs = line.split(" - ", 1)
            mountpoint = Path(mount.split()[4].replace("\\040", " ").replace("\\134", "\\"))
            if directory.is_relative_to(mountpoint) and (
                found is None or len(mountpoint.parts) > found[0]
            ):
                found = (len(mountpoint.parts), fs.split()[0], fs.split()[2].split(","))
        return bool(
            found
            and found[1] == "tmpfs"
            and ("noswap" in found[2] or not Path("/proc/swaps").read_text().splitlines()[1:])
        )
    except OSError:
        return False


def resident_pages(path):
    size = path.stat().st_size
    pages = (size + mmap.PAGESIZE - 1) // mmap.PAGESIZE
    vec = (ctypes.c_ubyte * pages)()
    libc = ctypes.CDLL(None, use_errno=True)
    with path.open("rb") as src, mmap.mmap(src.fileno(), 0, access=mmap.ACCESS_COPY) as mapping:
        address = ctypes.addressof(ctypes.c_char.from_buffer(mapping))
        if libc.mincore(ctypes.c_void_p(address), ctypes.c_size_t(size), vec) != 0:
            raise OSError(ctypes.get_errno(), "mincore")
    return {
        "resident_pages": sum(int(v & 1) for v in vec),
        "total_pages": pages,
        "page_bytes": mmap.PAGESIZE,
    }


class ResidentImages:
    def __init__(self, root, images, db):
        self.root = root.resolve()
        self.images = Path(images)
        self.db = db
        self.owner = root.stat().st_uid
        namespace = hashlib.sha256(os.fsencode(root.resolve())).hexdigest()
        self.directory = Path("/dev/shm") / f"xeon-moe-state-{self.owner}" / namespace

    def private_directory(self, create):
        for directory in (self.directory.parent, self.directory):
            if create:
                directory.mkdir(mode=0o700, exist_ok=True)
            try:
                info = directory.lstat()
            except FileNotFoundError:
                return False
            if not stat.S_ISDIR(info.st_mode) or info.st_mode & 0o077 or info.st_uid != self.owner:
                raise Error(
                    "ram_permissions",
                    "RAM image directory must be private and owned by the store user",
                )
        return True

    def path(self, sha):
        if not re.fullmatch("[0-9a-f]{64}", sha):
            raise Error("metadata", "invalid RAM image identity")
        return self.directory / (sha + ".slot")

    def alias(self, sha):
        self.path(sha)
        return self.images / (".ram-" + sha + ".slot")

    def present(self, sha, size):
        try:
            if not self.private_directory(False):
                return False
            info = self.path(sha).lstat()
            return (
                stat.S_ISREG(info.st_mode)
                and info.st_uid == self.owner
                and info.st_size == size
                and not (info.st_mode & 0o277)
            )
        except FileNotFoundError:
            return False

    def registered(self, sha):
        return bool(
            self.db.execute("SELECT 1 FROM ram_marks WHERE sha=? LIMIT 1", (sha,)).fetchone()
        )

    def linked(self, sha, size):
        try:
            return self.present(sha, size) and self.alias(sha).readlink() == self.path(sha)
        except (OSError, Error):
            return False

    def usable(self, sha, size):
        return self.registered(sha) and self.linked(sha, size) and swap_free_tmpfs(self.directory)

    def release_reference(self, store, name):
        """The caller holds the writer transaction until finish/commit. Cleanup happens afterwards."""
        row = self.db.execute(
            """SELECT r.sid,r.sha,m.sid AS marked_sid,m.pin FROM ram_marks r
                            LEFT JOIN marks m USING(name) WHERE r.name=?""",
            (name,),
        ).fetchone()
        if row is None:
            raise Error("not_retained", "this mark has no RAM reservation")
        point = store.snap(row["sid"])
        blob = self.db.execute(
            "SELECT bytes,resident FROM blobs WHERE sha=?", (row["sha"],)
        ).fetchone()
        if (
            not isinstance(row["sha"], str)
            or not re.fullmatch("[0-9a-f]{64}", row["sha"])
            or type(point["bytes"]) is not int
            or point["bytes"] <= 0
            or not isinstance(point["tokens"], bytes)
            or not isinstance(point["tokens"], bytes)
            or len(point["tokens"]) % 4
            or len(point["tokens"]) // 4 > store.native.limit
            or point["compat"] != store.native.compat
            or point["compat"] != store.control()["compat"]
            or point["id"] != row["marked_sid"]
            or not row["pin"]
            or point["sha"] != row["sha"]
            or not blob
            or not blob["resident"]
            or blob["bytes"] != point["bytes"]
        ):
            raise Error(
                "ram_release_blocked",
                "mark, snapshot, compatibility or blob metadata disagree",
                reason="metadata_mismatch",
                mark=name,
            )
        remaining = self.db.execute(
            "SELECT count(*) FROM ram_marks WHERE sha=? AND name<>?", (row["sha"], name)
        ).fetchone()[0]
        if remaining == 0:
            verified = check_image_file(
                self.images / (row["sha"] + ".slot"),
                row["sha"],
                point["bytes"],
                tokens=point["tokens"],
                limit=store.native.limit,
                durable=True,
            )
            if verified["status"] != "verified":
                raise Error(
                    "ram_release_blocked",
                    "the final RAM reference requires a verified durable image",
                    mark=name,
                    sha=row["sha"],
                    disk=verified,
                )
        self.db.execute("DELETE FROM ram_marks WHERE name=?", (name,))
        return {
            "released_ram_mark": name,
            "named_mark_retained": True,
            "durable_mark_retained": True if remaining == 0 else None,
            "disk_backup_verified": True if not remaining else None,
            "remaining_ram_references": remaining,
        }

    def ensure(self, point, limit, progress=None):
        sha, size = point["sha"], point["bytes"]
        if not sha or not size:
            raise Error("empty_image", "a nonempty full checkpoint is required")
        if not swap_free_tmpfs(self.directory):
            raise Error("ram_unavailable", "retention requires swap-free tmpfs at /dev/shm")
        self.private_directory(True)
        # Share the pre-write headroom check between this user's independent catalogs.
        with (self.directory.parent / ".reserve.lock").open("a+b") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            return self._retain(point, limit, progress)

    def _retain(self, point, limit, progress):
        sha, size = point["sha"], point["bytes"]
        path = self.path(sha)
        existing = (
            self.present(sha, size)
            and digest(path) == sha
            and image_tokens(path, limit) == point["tokens"]
        )
        if not existing:
            space = os.statvfs(self.directory)
            remaining = memory_available() - HOST_RESERVE
            if size > remaining or size > space.f_bavail * space.f_frsize:
                raise Error(
                    "ram_budget",
                    "staging would exceed tmpfs space or the 64 GiB host reserve",
                    requested_bytes=size,
                    available_above_reserve_bytes=remaining,
                )
            stage = self.directory / (".writing-" + uuid.uuid4().hex)
            try:
                checksum = hashlib.sha256()
                disk = self.images / (sha + ".slot")
                with disk.open("rb") as src, stage.open("xb") as dst:
                    if os.fstat(src.fileno()).st_size != size:
                        raise Error("damaged", "durable image size mismatch")
                    copied = 0
                    while copied < size:
                        if progress and copied % (64 * CHUNK) == 0:
                            progress(
                                {
                                    "phase": "ram_copy",
                                    "kind": "file_progress",
                                    "copied": copied,
                                    "total_bytes": size,
                                }
                            )
                        if (
                            copied % (64 * CHUNK) == 0
                            and memory_available() - HOST_RESERVE < size - copied
                        ):
                            raise Error("ram_budget", "host reserve changed during staging")
                        part = src.read(min(CHUNK, size - copied))
                        if not part:
                            raise Error("damaged", "durable image is incomplete")
                        dst.write(part)
                        checksum.update(part)
                        copied += len(part)
                    dst.flush()
                    os.fsync(dst.fileno())
                if checksum.hexdigest() != sha or image_tokens(stage, limit) != point["tokens"]:
                    raise Error("damaged", "durable image failed SHA or token verification")
                stage.chmod(0o400)
                os.replace(stage, path)
            finally:
                stage.unlink(missing_ok=True)
        alias = self.alias(sha)
        if not alias.is_symlink() or alias.readlink() != path:
            temp = self.images / (".ram-link-" + uuid.uuid4().hex)
            try:
                temp.symlink_to(path)
                os.replace(temp, alias)
                sync_dir(self.images)
            finally:
                temp.unlink(missing_ok=True)
        return {
            "sha256": sha,
            "bytes": size,
            "copied_bytes": 0 if existing else size,
            "tier": "host_ram",
            **resident_pages(path),
        }

    def cleanup(self):
        keep = {r[0] for r in self.db.execute("SELECT DISTINCT sha FROM ram_marks")}
        if self.private_directory(False):
            for path in self.directory.iterdir():
                if (
                    re.fullmatch(r"[0-9a-f]{64}\.slot", path.name)
                    and path.stem not in keep
                    or re.fullmatch(r"\.writing-[0-9a-f]{32}", path.name)
                ):
                    path.unlink(missing_ok=True)
        for path in self.images.glob(".ram-*"):
            if (
                re.fullmatch(r"\.ram-[0-9a-f]{64}\.slot", path.name)
                and path.name[5:-5] not in keep
                or re.fullmatch(r"\.ram-link-[0-9a-f]{32}", path.name)
            ):
                path.unlink(missing_ok=True)

    def warm_registered(self, store):
        """Process restart normally costs zero disk reads. Rehydrate only absent files/aliases."""
        try:
            self.cleanup()
        except (OSError, Error) as exc:
            return [{"reason": getattr(exc, "code", str(exc))}]
        problems = []
        for row in self.db.execute(
            "SELECT sha,MAX(sid) AS sid FROM ram_marks GROUP BY sha"
        ).fetchall():
            point = store.snap(row["sid"])
            if self.usable(row["sha"], point["bytes"]):
                continue  # actual restore validates the full hash; preview remains read-only
            try:
                self.ensure(point, store.native.limit, getattr(store.native, "on_progress", None))
            except (Error, OSError) as exc:
                if getattr(exc, "code", None) == "cancelled":
                    raise
                problems.append({"sha": row["sha"], "reason": getattr(exc, "code", str(exc))})
        return problems

    def status(self, verify=False):
        records = []
        present = {}
        safe_medium = swap_free_tmpfs(self.directory)
        verified = {}
        compat = self.db.execute("SELECT compat FROM control WHERE single=1").fetchone()[0]
        for row in self.db.execute(
            """SELECT r.name,r.sha,r.sid,s.sha AS snapshot_sha,s.compat,
                              s.bytes,length(s.tokens)/4 AS position,m.sid AS marked_sid,m.pin,b.bytes AS blob_bytes,b.resident
                              FROM ram_marks r LEFT JOIN snapshots s ON s.id=r.sid
                              LEFT JOIN marks m ON m.name=r.name LEFT JOIN blobs b ON b.sha=r.sha ORDER BY r.name"""
        ):
            sha, size = row["sha"], row["bytes"]
            item = {key: row[key] for key in ("name", "sha", "sid", "bytes", "position")}
            if (
                not isinstance(sha, str)
                or not re.fullmatch("[0-9a-f]{64}", sha)
                or type(size) is not int
                or size <= 0
                or row["position"] is None
            ):
                records.append(
                    dict(
                        item,
                        metadata_compatible=False,
                        ram_present=False,
                        ram_restore_eligible=False,
                        restore_alias=None,
                        disk_backup_present=False,
                        disk_backup_status="metadata_mismatch",
                        disk_backup_verified=False if verify else None,
                    )
                )
                continue
            consistent = (
                row["compat"] == compat
                and sha == row["snapshot_sha"]
                and row["marked_sid"] == row["sid"]
                and bool(row["pin"])
                and bool(row["resident"])
                and row["blob_bytes"] == size
            )
            ready = self.linked(sha, size)
            item.update(
                metadata_compatible=consistent,
                ram_present=ready,
                ram_restore_eligible=bool(ready and safe_medium and consistent),
                restore_alias=(
                    self.alias(sha).name if ready and safe_medium and consistent else None
                ),
            )
            key = (sha, row["sid"], consistent)
            if key not in verified:
                fields = {}
                ids = (
                    self.db.execute(
                        "SELECT tokens FROM snapshots WHERE id=?", (row["sid"],)
                    ).fetchone()
                    if verify
                    else None
                )
                tokens = ids[0] if ids else None
                args = dict(tokens=tokens, limit=row["position"]) if tokens is not None else {}
                disk = check_image_file(self.images / (sha + ".slot"), sha, size, **args)
                fields.update(
                    disk_backup_present=disk["size_matches"],
                    disk_backup_status=disk["status"],
                    disk_backup_verified=(
                        (disk["status"] == "verified" and consistent) if verify else None
                    ),
                )
                if verify:
                    fields.update(
                        disk_sha256_verified=disk["sha256_verified"],
                        disk_token_ids_verified=disk["token_ids_verified"],
                    )
                if verify and ready:
                    fields.update(
                        resident_pages(self.path(sha))
                    )  # sample residency before reading the RAM image
                    ram = check_image_file(self.path(sha), sha, size, **args)
                    fields.update(
                        sha256_verified=ram["sha256_verified"],
                        ram_sha256_verified=ram["sha256_verified"],
                        ram_token_ids_verified=ram["token_ids_verified"],
                        ram_image_verified=ram["status"] == "verified" and consistent,
                    )
                verified[key] = fields
            item.update(verified[key])
            if verify and not item.get("ram_image_verified"):
                item.update(ram_restore_eligible=False, restore_alias=None)
            if ready:
                present[sha] = size
            records.append(item)
        return {
            "catalog": str(self.root),
            "marks": records,
            "resident_file_bytes": sum(present.values()),
            "unique_images": len(present),
            "medium": "host tmpfs",
            "swap_free": safe_medium if records else None,
            "boot_id": Path("/proc/sys/kernel/random/boot_id").read_text().strip(),
        }


def offline_status(root, verify=False):
    dbfile = root.resolve() / "branches.sqlite3"
    if not dbfile.is_file():
        raise Error("store_missing", "no catalog at this location")
    db = sqlite3.connect(dbfile.as_uri() + "?mode=ro", uri=True)
    db.row_factory = sqlite3.Row
    try:
        if not db.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='ram_marks'"
        ).fetchone():
            return {"marks": [], "resident_file_bytes": 0, "unique_images": 0}
        return ResidentImages(root, root / "images", db).status(verify)
    finally:
        db.close()


def workspace_status(endpoint, verify=False):
    roots = [endpoint]
    if endpoint.name == "user-store":
        roots.extend(
            p
            for p in sorted(endpoint.parent.glob("store-c*-u*"))
            if re.fullmatch(r"store-c[0-9]+-u[0-9]+(?:-text)?", p.name)
        )
    catalogs = [
        offline_status(root, verify) for root in roots if (root / "branches.sqlite3").is_file()
    ]
    return {
        "mode": "offline",
        "catalogs": catalogs,
        "resident_file_bytes": sum(c["resident_file_bytes"] for c in catalogs),
    }
