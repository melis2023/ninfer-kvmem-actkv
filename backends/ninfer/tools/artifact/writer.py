"""Bounded v3 and v4 object writes with one fixed directory and logical payload space."""

from __future__ import annotations

import hashlib
import os
import re
import shutil
import sys
import tempfile
from bisect import bisect_left, bisect_right
from copy import deepcopy
from heapq import heappop, heappush
from pathlib import Path
from typing import Iterable, Sequence
from uuid import uuid4

try:
    import fcntl
except ImportError:  # Windows: an open file cannot be deleted, which serves as its lock
    fcntl = None

from . import v4
from .file_io import IO_CHUNK_BYTES, Writeback, pread, pwrite
from .framing import HEADER, MAGIC, PART_MAGIC, PAYLOAD_ALIGNMENT
from .layouts import align_up
from .schema import (
    ArtifactError,
    ArtifactObject,
    Directory,
    ObjectSpec,
    encode_directory,
    integer,
    parse_directory,
    plan_objects,
)

DEFAULT_VERSION = 4
ZERO_CHUNK_BYTES = 1024 * 1024
# Windows file systems (NTFS, exFAT) fill the range between a file's written data and a later write
# with zeros before that write. There each object's regions reach its file in ascending order.
ASCENDING_WRITES = os.name == "nt"


def free_bytes(directory: str | Path) -> int | None:
    """Bytes this process can still write on the file system that holds `directory`, or None when
    the file system reports no capacity."""

    if hasattr(os, "statvfs"):
        stat = os.statvfs(directory)
        if not stat.f_blocks:
            return None
        # Root may also fill the blocks that a file system reserves for it.
        blocks = stat.f_bfree if os.geteuid() == 0 else stat.f_bavail
        return blocks * stat.f_frsize
    usage = shutil.disk_usage(directory)
    return usage.free if usage.total else None


def _hold(fd: int) -> bool:
    """Lock the open file `fd` until it is closed; False when another open file holds it."""

    if fcntl is None:
        return True
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        return False
    return True


def _remove_unless_held(path: Path) -> bool:
    """Delete the temporary file `path` unless a live writer holds it."""

    if fcntl is None:
        try:
            path.unlink()
        except PermissionError:
            return False
        return True
    fd = os.open(path, os.O_RDONLY)
    try:
        try:
            taken = _hold(fd)
        except OSError as error:
            raise ArtifactError(
                f"{path}: this file system has no file locks to tell whether a conversion "
                "still writes the file; delete it if none does"
            ) from error
        if taken:
            path.unlink()
        return taken
    finally:
        os.close(fd)


def layout_directory(
    entry_name: str,
    description: dict,
    payload_bytes: int,
    *,
    max_file_bytes: int | None = None,
    encode=encode_directory,
) -> tuple[Directory, bytes, int]:
    """Resolve directory reserve and file segments before any payload is generated.

    An artifact is one file unless `max_file_bytes` caps the size of each file; the entry and its
    `.part-NNNN` files then each hold at most that many bytes, framing included."""
    integer(payload_bytes, "payload bytes", positive=True)
    if max_file_bytes is not None:
        integer(max_file_bytes, "maximum file bytes", positive=True)
    value = deepcopy(description)
    value["files"] = [{"path": None, "payload_bytes": payload_bytes}]
    if encode is not encode_directory:
        # Validate references before turning names into numeric indices.
        parse_directory(value, entry_name=entry_name)
    reserve = (
        align_up(HEADER.size + len(encode(value)), PAYLOAD_ALIGNMENT) - HEADER.size
    )
    while True:
        entry_start = integer(HEADER.size + reserve, "entry payload offset")
        if max_file_bytes is not None and entry_start >= max_file_bytes:
            raise ArtifactError(
                "maximum file bytes cannot contain the entry metadata and payload"
            )
        if max_file_bytes is None or entry_start + payload_bytes <= max_file_bytes:
            files = [{"path": None, "payload_bytes": payload_bytes}]
        else:
            entry_capacity = (
                (max_file_bytes - entry_start) // PAYLOAD_ALIGNMENT * PAYLOAD_ALIGNMENT
            )
            part_capacity = (
                (max_file_bytes - PAYLOAD_ALIGNMENT)
                // PAYLOAD_ALIGNMENT
                * PAYLOAD_ALIGNMENT
            )
            if min(entry_capacity, part_capacity) <= 0:
                raise ArtifactError(
                    "maximum file bytes cannot contain a positive aligned segment"
                )
            files = [{"path": None, "payload_bytes": entry_capacity}]
            remaining = payload_bytes - entry_capacity
            while remaining:
                count = min(remaining, part_capacity)
                files.append(
                    {
                        "path": f"{entry_name}.part-{len(files):04d}",
                        "payload_bytes": count,
                    }
                )
                remaining -= count
        value["files"] = files
        encoded = encode(value)
        if len(encoded) <= reserve:
            directory = parse_directory(value, entry_name=entry_name)
            if encode is encode_directory:
                encoded += b" " * (reserve - len(encoded))
            return directory, encoded, entry_start
        reserve = align_up(HEADER.size + len(encoded), PAYLOAD_ALIGNMENT) - HEADER.size


class _Coverage:
    def __init__(self) -> None:
        self.ranges: list[tuple[int, int]] = []

    def add(self, begin: int, end: int, label: str) -> None:
        index = bisect_left(self.ranges, (begin, end))
        if index and self.ranges[index - 1][1] > begin:
            raise ArtifactError(
                f"{label}: duplicate output coverage at [{begin},{end})"
            )
        if index < len(self.ranges) and self.ranges[index][0] < end:
            raise ArtifactError(
                f"{label}: duplicate output coverage at [{begin},{end})"
            )
        if index and self.ranges[index - 1][1] == begin:
            begin = self.ranges.pop(index - 1)[0]
            index -= 1
        if index < len(self.ranges) and self.ranges[index][0] == end:
            end = self.ranges.pop(index)[1]
        self.ranges.insert(index, (begin, end))


class ArtifactWriter:
    """Own temporary files and publish the entry after every declared byte is written."""

    def __init__(
        self,
        path: str | Path,
        specs: Sequence[ObjectSpec],
        *,
        components: dict,
        bindings: dict,
        uses: Sequence[dict] = (),
        metadata: dict | None = None,
        provenance: dict | None = None,
        max_file_bytes: int | None = None,
        version: int = DEFAULT_VERSION,
        storage: v4.Storage | None = None,
        profile: list[list[int]] | None = None,
    ) -> None:
        self.path = Path(path)
        self.objects = plan_objects(specs)
        self.storage = storage or v4.Storage()
        if version not in (3, 4) or (
            version == 3 and (profile or self.storage.extents)
        ):
            raise ArtifactError("extended storage and profiles require version 4")
        self.version = version
        self.profile = profile
        self._hashes = (
            {obj.id: hashlib.sha256() for obj in self.objects} if version == 4 else {}
        )
        self._hashed = {key: 0 for key in self._hashes}
        if (
            self.storage.extents
            and self.storage.logical_bytes
            != self.objects[-1].offset + self.objects[-1].bytes
        ):
            raise ArtifactError("storage does not cover the logical objects")
        self.by_id = {obj.id: obj for obj in self.objects}
        description = {
            "components": components,
            "objects": [obj.to_json() for obj in self.objects],
            "bindings": bindings,
            "uses": list(uses),
            "metadata": {} if metadata is None else metadata,
            "provenance": {} if provenance is None else provenance,
        }
        self.directory, encoded, self.payload_offset = layout_directory(
            self.path.name,
            description,
            self.storage.physical_bytes
            or self.objects[-1].offset + self.objects[-1].bytes,
            max_file_bytes=max_file_bytes,
            encode=(lambda data: v4.encode(data, self.storage, profile))
            if version == 4
            else encode_directory,
        )
        self._directory_size = len(encoded)
        self.artifact_id = uuid4().bytes
        self._coverage = {obj.id: _Coverage() for obj in self.objects}
        # Per object: the length of its written prefix and the regions waiting past it.
        self._prefix: dict[str, tuple[int, list[tuple[int, bytes]]]] = {}
        self._prefixes = [0]
        for file in self.directory.files:
            self._prefixes.append(self._prefixes[-1] + file.payload_bytes)
        self._destinations = [self.path] + [
            self.path.parent / file.path for file in self.directory.files[1:]
        ]
        for target in self._destinations:
            if target.exists():
                raise FileExistsError(target)
        self._fds: list[int] = []
        self._writeback = Writeback()
        self._temporary: list[Path] = []
        self._published: list[Path] = []
        self._finished = False
        self._failed = False
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._remove_stale_temporaries()
        needed = sum(
            self._file_start(index) + file.payload_bytes
            for index, file in enumerate(self.directory.files)
        )
        free = free_bytes(self.path.parent)
        if free is not None and free < needed:
            raise ArtifactError(
                f"{self.path}: the artifact needs {needed:,} bytes and its file system has "
                f"{free:,} bytes free"
            )
        try:
            for index, (target, file) in enumerate(
                zip(self._destinations, self.directory.files)
            ):
                fd, temporary = tempfile.mkstemp(
                    prefix=f".{target.name}.", suffix=".tmp", dir=target.parent
                )
                self._fds.append(fd)
                self._temporary.append(Path(temporary))
                # Held until the file is published, so that another writer of this artifact does
                # not take it for a leftover.
                try:
                    _hold(fd)
                except OSError:
                    pass  # no file locks on this file system
                # Writes extend each file; finish() sets the final length. Extending it here
                # would zero-fill the whole file on Windows before a single object is written.
                header = HEADER.pack(
                    (v4.MAGIC if index == 0 else v4.PART_MAGIC)
                    if version == 4
                    else (MAGIC if index == 0 else PART_MAGIC),
                    len(encoded) if index == 0 else index,
                    self.artifact_id,
                )
                self._write_file(fd, 0, header)
                if index == 0:
                    self._write_file(fd, HEADER.size, encoded)
        except BaseException:
            self.abort()
            raise

    def _file_start(self, index: int) -> int:
        return self.payload_offset if index == 0 else PAYLOAD_ALIGNMENT

    def _remove_stale_temporaries(self) -> None:
        """Delete the temporary files that an interrupted writer of this artifact left behind;
        refuse to start while a live writer holds one."""

        name = re.compile(
            rf"\.{re.escape(self.path.name)}(?:\.part-\d{{4,}})?\.[a-z0-9_]{{8}}\.tmp"
        )
        with os.scandir(self.path.parent) as entries:
            stale = sorted(
                Path(entry.path)
                for entry in entries
                if name.fullmatch(entry.name) and entry.is_file(follow_symlinks=False)
            )
        for path in stale:
            try:
                size = path.stat().st_size
                removed = _remove_unless_held(path)
            except FileNotFoundError:
                continue  # another writer of this artifact removed it first
            if not removed:
                raise ArtifactError(
                    f"{path}: another conversion is writing {self.path.name}"
                )
            print(
                f"removed {path} ({size:,} bytes), left by an interrupted conversion",
                file=sys.stderr,
                flush=True,
            )

    def _write_file(self, fd: int, offset: int, data: bytes | memoryview) -> None:
        view = memoryview(data).cast("B")
        while view:
            count = pwrite(fd, view[:IO_CHUNK_BYTES], offset)
            if count <= 0:
                raise OSError(f"short write at file offset {offset}")
            view = view[count:]
            offset += count
            self._writeback.written(fd, count)

    def _write_range(self, offset: int, data: memoryview) -> None:
        for physical, size, pages in self.storage.ranges(offset, len(data)):
            if pages is None:
                self._write_physical(physical, data[:size])
            else:
                packed = bytearray(size // pages.block * pages.stride)
                for i in range(0, size, pages.block):
                    at = i // pages.block * pages.stride
                    packed[at : at + pages.block] = data[i : i + pages.block]
                self._write_physical(physical, memoryview(packed))
            data = data[size:]

    def _write_physical(self, offset: int, data: memoryview) -> None:
        cursor = 0
        while cursor < len(data):
            index = bisect_right(self._prefixes, offset) - 1
            count = min(len(data) - cursor, self._prefixes[index + 1] - offset)
            start = self.payload_offset if index == 0 else PAYLOAD_ALIGNMENT
            self._write_file(
                self._fds[index],
                start + offset - self._prefixes[index],
                data[cursor : cursor + count],
            )
            cursor += count
            offset += count

    def write_region(
        self, object_id: str, offset: int, data: bytes | bytearray | memoryview
    ) -> None:
        if not self._fds or self._finished or self._failed:
            raise ArtifactError("writer is closed or has failed")
        try:
            obj = self.by_id[object_id]
        except KeyError as error:
            raise ArtifactError(f"unknown output object {object_id!r}") from error
        integer(offset, f"{object_id} relative offset")
        view = memoryview(data).cast("B")
        end = integer(offset + len(view), f"{object_id} output end")
        if end > obj.bytes:
            raise ArtifactError(
                f"{object_id}: output [{offset},{end}) exceeds {obj.bytes} bytes"
            )
        if not view:
            return
        try:
            self._coverage[object_id].add(offset, end, object_id)
            if object_id in self._hashes:
                if offset == self._hashed[object_id]:
                    self._hashes[object_id].update(view)
                    self._hashed[object_id] = end
                else:
                    del self._hashes[object_id]
            if ASCENDING_WRITES:
                self._write_ascending(obj, offset, view)
            else:
                self._write_range(obj.offset + offset, view)
        except BaseException:
            self._failed = True
            raise

    def _write_ascending(
        self, obj: ArtifactObject, offset: int, view: memoryview
    ) -> None:
        """Write an object's regions in ascending order: a region past the object's written
        prefix waits in memory until the prefix reaches it.

        A row-split, FP8-row or NVFP4 object gets its later planes (high bits, scales) with its
        first rows, so they wait until its first plane is complete: up to 36% of a Q6 object.
        Written at once, they made Windows write such an object twice, first as zeros."""

        written, waiting = self._prefix.get(obj.id, (0, []))
        if offset > written:
            heappush(waiting, (offset, bytes(view)))
            self._prefix[obj.id] = (written, waiting)
            return
        self._write_range(obj.offset + offset, view)
        written = offset + len(view)
        while waiting and waiting[0][0] == written:
            start, data = heappop(waiting)
            self._write_range(obj.offset + start, memoryview(data))
            written = start + len(data)
        self._prefix[obj.id] = (written, waiting)

    def write_zeros(self, object_id: str, offset: int, length: int) -> None:
        integer(length, f"{object_id} zero length")
        self.write_region(object_id, offset, b"")
        zero = bytes(min(length, ZERO_CHUNK_BYTES))
        while length:
            count = min(length, len(zero))
            self.write_region(object_id, offset, memoryview(zero)[:count])
            offset += count
            length -= count

    def write_object(self, object_id: str, chunks: bytes | Iterable[bytes]) -> None:
        if isinstance(chunks, (bytes, bytearray, memoryview)):
            chunks = (chunks,)
        offset = 0
        for chunk in chunks:
            self.write_region(object_id, offset, chunk)
            offset += len(chunk)

    def _digest(self, obj):
        if obj.id in self._hashes:
            return self._hashes[obj.id].digest()
        # Plane writers may submit out of order. Reread only those objects.
        digest = hashlib.sha256()
        for start, size, pages in self.storage.ranges(obj.offset, obj.bytes):
            if pages:
                size = size // pages.block * pages.stride
            pieces = []
            while size:
                i = bisect_right(self._prefixes, start) - 1
                n = min(size, self._prefixes[i + 1] - start, 8 << 20)
                data = pread(
                    self._fds[i], n, self._file_start(i) + start - self._prefixes[i]
                )
                if len(data) != n:
                    raise ArtifactError(f"{obj.id}: short read during checksum")
                if pages:
                    pieces.append(data)
                else:
                    digest.update(data)
                size -= n
                start += n
            if pages:
                packed = b"".join(pieces)
                for i in range(0, len(packed), pages.stride):
                    digest.update(packed[i : i + pages.block])
        return digest.digest()

    def finish(self) -> Directory:
        if self._finished:
            return self.directory
        if self._failed or not self._fds:
            raise ArtifactError("writer is closed or has failed")
        try:
            for obj in self.objects:
                if self._coverage[obj.id].ranges != [(0, obj.bytes)]:
                    raise ArtifactError(f"{obj.id}: output coverage is incomplete")
                if self._prefix.get(obj.id, (obj.bytes, []))[1]:
                    raise ArtifactError(f"{obj.id}: output regions were never written")
            for index, fd in enumerate(self._fds):
                expected = (
                    self._file_start(index) + self.directory.files[index].payload_bytes
                )
                # A part file may end inside the alignment padding before the next object,
                # which no write reaches.
                if os.fstat(fd).st_size < expected:
                    os.ftruncate(fd, expected)
                if os.fstat(fd).st_size != expected:
                    raise ArtifactError(
                        f"file {index}: output length does not match directory"
                    )
            if self.version == 4:
                digests = b"".join(self._digest(obj) for obj in self.objects)
                encoded = v4.encode(
                    self.directory.to_json(), self.storage, self.profile, digests
                )
                if len(encoded) != self._directory_size:
                    raise ArtifactError("directory length changed during write")
                self._write_file(self._fds[0], HEADER.size, encoded)
            self._writeback.flush()
            # Publish while the temporary files are still held (_hold), then release them.
            for index in [*range(1, len(self._temporary)), 0]:
                target = self._destinations[index]
                os.link(self._temporary[index], target)
                self._published.append(target)
            while self._fds:
                os.close(self._fds.pop())
            for temporary in self._temporary:
                temporary.unlink(missing_ok=True)
            self._temporary.clear()
            self._finished = True
            return self.directory
        except BaseException:
            self.abort()
            raise

    def abort(self) -> None:
        while self._fds:
            os.close(self._fds.pop())
        if not self._finished:
            for path in (*self._temporary, *self._published):
                path.unlink(missing_ok=True)
        self._temporary.clear()
        self._published.clear()
        self._failed = True

    def __enter__(self) -> ArtifactWriter:
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        if exc_type is None:
            self.finish()
        else:
            self.abort()
