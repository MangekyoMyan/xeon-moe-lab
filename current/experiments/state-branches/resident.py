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

from native import Error, digest, image_tokens, sync_dir


HOST_RESERVE = 64 * 1024**3
CHUNK = 1024**2


def memory_available():
    for line in Path("/proc/meminfo").read_text().splitlines():
        if line.startswith("MemAvailable:"):
            return int(line.split()[1]) * 1024
    raise Error("ram_unavailable", "MemAvailable is unavailable")


def swap_free_tmpfs(directory):
    # Check the mount containing the actual image, including possible nested mounts.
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

    def usable(self, sha, size):
        try:
            return (
                self.registered(sha)
                and self.present(sha, size)
                and self.alias(sha).readlink() == self.path(sha)
            )
        except (OSError, Error):
            return False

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
            if self.usable(row["sha"], point["bytes"]) and swap_free_tmpfs(self.directory):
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
        for row in self.db.execute(
            """SELECT r.name,r.sha,r.sid,s.bytes,length(s.tokens)/4 AS position
                                      FROM ram_marks r JOIN snapshots s ON s.id=r.sid ORDER BY r.name"""
        ):
            item = dict(row)
            sha = item["sha"]
            size = item["bytes"]
            ready = self.usable(sha, size)
            try:
                item["disk_backup_present"] = (self.images / (sha + ".slot")).stat().st_size == size
            except OSError:
                item["disk_backup_present"] = False
            item.update(ram_present=ready, restore_alias=self.alias(sha).name if ready else None)
            if ready:
                present[sha] = size
                if verify:
                    p = self.path(sha)
                    item.update(**resident_pages(p), sha256_verified=digest(p) == sha)
            records.append(item)
        return {
            "catalog": str(self.root),
            "marks": records,
            "resident_file_bytes": sum(present.values()),
            "unique_images": len(present),
            "medium": "host tmpfs",
            "swap_free": swap_free_tmpfs(self.directory) if records else None,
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
