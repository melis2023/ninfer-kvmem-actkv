"""Record build resource use and compiler-cache counters without credentials."""
import ctypes
import json
import os
from pathlib import Path
import re
import shutil
import subprocess


NINJA_STEP = re.compile(rb"^(\[\d+/\d+\]) (.+)")
OBJECT = re.compile(rb"Building \w+ object (.+)")


def planned_objects(command, env):
    """Ask Ninja which objects this CMake invocation needs, including cache hits."""
    if not (Path(command[2]) / "build.ninja").is_file():
        return set()
    dry_run = command + (["-n"] if "--" in command else ["--", "-n"])
    try:
        plan = subprocess.run(dry_run, env=env, capture_output=True, check=True, timeout=5)
    except (OSError, subprocess.SubprocessError):
        # A missing plan must not prevent the build or hide its diagnostics.
        return set()
    return {match[1].replace(b"\\", b"/") for line in plan.stdout.splitlines()
            if (step := NINJA_STEP.match(line)) and (match := OBJECT.fullmatch(step[2]))}


class BuildProgress:
    """Track Ninja steps and successful object outputs across all batches of a build."""

    def __init__(self, log, command, env):
        self.log = log
        self.step = ""
        cmake = len(command) >= 3 and command[:2] == ["cmake", "--build"]
        build = Path(command[2]) if cmake else log.parent
        self.shard = any(Path(arg).name == "build-object-shard.py" for arg in command)
        self.objects = planned_objects(command, env) if cmake else set()
        self.completed = set()
        self.ninja_log = build / ".ninja_log"
        start = self.ninja_log.stat().st_size if self.ninja_log.is_file() else 0
        self.offsets = {log: 0, self.ninja_log: start}

    def new_lines(self, path):
        with path.open("rb") as stream:
            stream.seek(self.offsets[path])
            for line in stream:
                if not line.endswith(b"\n"):
                    break
                self.offsets[path] += len(line)
                yield line.rstrip()

    def object_summary(self):
        # A shard can use several Ninja invocations, each with its own step counter.
        manifest = self.log.with_name("object-shard.json")
        if self.shard and not self.objects and manifest.is_file():
            self.objects = {name.encode() for name in json.loads(manifest.read_text())}
        if not self.objects:
            return ""
        if self.ninja_log.is_file():
            for line in self.new_lines(self.ninja_log):
                fields = line.split(b"\t")
                if len(fields) >= 5:
                    self.completed.add(fields[3].replace(b"\\", b"/"))
        return f"{len(self.completed & self.objects)}/{len(self.objects)} objects"

    def summary(self):
        try:
            # Keep the last complete step even after a long include trace or a quiet minute.
            for line in self.new_lines(self.log):
                if step := NINJA_STEP.match(line):
                    self.step = "last step " + step[1].decode()
                    action = step[2].split(maxsplit=1)[0]
                    if action in (b"Building", b"Linking", b"Generating", b"Scanning", b"Running"):
                        self.step += " " + step[2][:140].replace(b"\r", b" ").decode(errors="replace")
            objects = self.object_summary()
        except (OSError, json.JSONDecodeError):
            # The build may still be writing its manifest or logs. Retry next minute.
            objects = ""
        return ", ".join(part for part in (objects, self.step) if part)


def available_memory():
    if os.name == "nt":
        class MemoryStatus(ctypes.Structure):
            _fields_ = [("length", ctypes.c_ulong), ("load", ctypes.c_ulong)] + [
                (name, ctypes.c_ulonglong) for name in
                ("total", "available", "page_total", "page_available", "virtual_total",
                 "virtual_available", "extended_available")]
        status = MemoryStatus()
        status.length = ctypes.sizeof(status)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
            return status.available
    elif Path("/proc/meminfo").is_file():
        match = re.search(r"^MemAvailable:\s+(\d+) kB", Path("/proc/meminfo").read_text(), re.M)
        if match:
            return int(match[1]) * 1024
    return None


def cache_stats():
    result = subprocess.run(["ccache", "--print-stats"], capture_output=True,
                            text=True, check=True, timeout=5)
    return {key: int(value) for key, value in
            (line.split() for line in result.stdout.splitlines())}


def sample(destination):
    report = {"cpu_count": os.cpu_count(), "available_memory_bytes": available_memory(),
              "free_disk_bytes": shutil.disk_usage(Path.cwd()).free}
    try:
        report.update(cache_stats())
    except (OSError, subprocess.SubprocessError, ValueError, KeyError) as error:
        report["cache_statistics_unavailable"] = type(error).__name__
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("a", encoding="utf-8") as output:
        output.write(json.dumps(report) + "\n")
    return report


def cache_summary(stats):
    if "cache_statistics_unavailable" in stats:
        return "ccache statistics unavailable (" + stats["cache_statistics_unavailable"] + ")"
    hits = stats.get("direct_cache_hit", 0) + stats.get("preprocessed_cache_hit", 0)
    summary = f"ccache {hits} hits, {stats.get('cache_miss', 0)} misses"
    for name in ("compile_failed", "internal_error"):
        if stats.get(name):
            summary += f", {name}={stats[name]}"
    return summary
