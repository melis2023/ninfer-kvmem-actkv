"""Check observable object-cache and resource counters."""
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
SPEC = importlib.util.spec_from_file_location("build_telemetry", ROOT / ".github/scripts/build_telemetry.py")
TELEMETRY = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(TELEMETRY)


class BuildTelemetryTest(unittest.TestCase):
    def test_build_counts_successful_objects_and_keeps_the_latest_complete_step(self):
        plan = (b"[1/4] Generating assets\n[2/4] Building CUDA object kernel.cu.o\n"
                b"[3/4] Building CXX object main.cpp.o\n[4/4] Linking CXX executable app\n")
        with tempfile.TemporaryDirectory() as temp, patch.object(
                TELEMETRY.subprocess, "run", return_value=subprocess.CompletedProcess([], 0, stdout=plan)):
            build = Path(temp)
            (build / "build.ninja").touch()
            log = build / "build.log"
            outputs = build / ".ninja_log"
            outputs.write_bytes(b"0\t1\t1\tmain.cpp.o\th\n")
            progress = TELEMETRY.BuildProgress(log, ["cmake", "--build", temp], {})
            log.write_bytes(b"[2/4] Building CUDA object kernel.cu.o\n" +
                            b"warning: ignored\n" * 1000 + b"[3/4] Building CXX obj")
            with outputs.open("ab") as stream:
                stream.write(b"0\t1\t1\tassets\th\n0\t2\t2\tkernel.cu.o\th\n")
            self.assertEqual(progress.summary(), "1/2 objects, last step [2/4] Building CUDA object kernel.cu.o")
            with log.open("ab") as stream:
                stream.write(b"ect main.cpp.o\nFAILED: main.cpp.o\n")
            self.assertEqual(progress.summary(), "1/2 objects, last step [3/4] Building CXX object main.cpp.o")

    def test_shard_counts_span_ninja_batches_and_exclude_generator_tools(self):
        with tempfile.TemporaryDirectory() as temp:
            build = Path(temp)
            log = build / "build.log"
            progress = TELEMETRY.BuildProgress(log, ["python", ".github/scripts/build-object-shard.py"], {})
            (build / "object-shard.json").write_text(json.dumps(["src/a.obj", "src/b.obj"]))
            outputs = build / ".ninja_log"
            outputs.write_bytes(b"0\t1\t1\ttool.obj\th\r\n0\t2\t2\tsrc\\a.obj\th\r\n")
            log.write_bytes(b"[2/2] Building CUDA object src\\a.obj\r\n")
            self.assertIn("1/2 objects", progress.summary())
            with outputs.open("ab") as stream:
                stream.write(b"0\t1\t1\tsrc\\b.obj\th\r\n")
            with log.open("ab") as stream:
                stream.write(b"[1/1] Building CUDA object src\\b.obj\r\nNote: including file: cuda.h\r\n")
            self.assertEqual(progress.summary(), "2/2 objects, last step [1/1] Building CUDA object src\\b.obj")

    def test_ninja_steps_remain_visible_when_the_plan_times_out(self):
        with tempfile.TemporaryDirectory() as temp, patch.object(
                TELEMETRY.subprocess, "run", side_effect=subprocess.TimeoutExpired("cmake", 5)):
            build = Path(temp)
            (build / "build.ninja").touch()
            log = build / "build.log"
            progress = TELEMETRY.BuildProgress(log, ["cmake", "--build", temp], {})
            log.write_bytes(b"[4/4] Linking CXX executable app\n")
            self.assertEqual(progress.summary(), "last step [4/4] Linking CXX executable app")

    def test_cache_failures_remain_visible_in_progress(self):
        stats = dict(direct_cache_hit=42, cache_miss=3, local_storage_write=19,
                     internal_error=2, compile_failed=0, cache_size_kibibyte=1024)
        with tempfile.TemporaryDirectory() as temp, \
                patch.object(TELEMETRY.subprocess, "run", return_value=subprocess.CompletedProcess(
                    [], 0, stdout="".join(f"{key}\t{value}\n" for key, value in stats.items()))), \
                patch("builtins.print"):
            path = Path(temp) / "progress.jsonl"
            summary = TELEMETRY.cache_summary(TELEMETRY.sample(path))
            self.assertIn("42 hits, 3 misses", summary)
            self.assertIn("internal_error=2", summary)
            self.assertNotIn("cache_size_kibibyte", summary)
            report = json.loads(path.read_text())
            self.assertEqual(report["internal_error"], 2)
            self.assertEqual(report["direct_cache_hit"], 42)
            self.assertEqual(report["cache_size_kibibyte"], 1024)
            self.assertGreater(report["free_disk_bytes"], 0)

    def test_stats_timeout_is_reported_without_stopping_compilation(self):
        with tempfile.TemporaryDirectory() as temp, \
                patch.object(TELEMETRY.subprocess, "run", side_effect=subprocess.TimeoutExpired("ccache", 5)), \
                patch("builtins.print"):
            path = Path(temp) / "progress.jsonl"
            self.assertIn("TimeoutExpired", TELEMETRY.cache_summary(TELEMETRY.sample(path)))
            self.assertEqual(json.loads(path.read_text())["cache_statistics_unavailable"], "TimeoutExpired")
