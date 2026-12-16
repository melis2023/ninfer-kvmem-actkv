"""Check how a finished build bounds an object cache restored from an HF snapshot."""
import importlib.util
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
import unittest

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / ".github/scripts/finish-compiler-cache.py"
# The scripts import their sibling hf_client, as when run from .github/scripts.
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / ".github/scripts"))
SPEC = importlib.util.spec_from_file_location("hf_build_cache", ROOT / ".github/scripts/hf-build-cache.py")
SNAPSHOT = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(SNAPSHOT)


class PublicCacheTest(unittest.TestCase):
    def test_only_ccache_digest_paths_reach_the_public_cache(self):
        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            source = root / ".cache/objects"
            expected = []
            key = "0e34" + "c" * 36
            for depth in (2, 3, 4):
                name = Path(*key[:depth], key[depth:])
                (source / name).parent.mkdir(parents=True, exist_ok=True)
                (source / name).write_bytes(b"entry")
                expected.append(name)
            for name in ("ccache.conf", "0/e/stats", "0/e/CACHEDIR.TAG", "tmp/" + key, "0/e/not-a-key"):
                (source / name).parent.mkdir(parents=True, exist_ok=True)
                (source / name).write_bytes(b"private")
            subprocess.run([sys.executable, str(SCRIPT.with_name("stage-compiler-cache.py"))],
                           cwd=root, check=True, capture_output=True)
            saved = root / ".cache/public-objects"
            self.assertCountEqual([p.relative_to(saved) for p in saved.rglob("*") if p.is_file()], expected)
            self.assertTrue(all((saved / name).read_bytes() == b"entry" for name in expected))

    def test_missing_cache_is_reported_before_upload(self):
        with tempfile.TemporaryDirectory() as work:
            result = subprocess.run([sys.executable, str(SCRIPT.with_name("stage-compiler-cache.py"))],
                                    cwd=work, capture_output=True, text=True)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("No compiler entries", result.stderr)


@unittest.skipUnless(shutil.which("ccache") and shutil.which("cc"), "needs ccache and a C compiler")
class CompilerCacheFinishTest(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.cache = self.root / "objects"
        self.environment = os.environ | {
            "CCACHE_DIR": str(self.cache), "CCACHE_MAXSIZE": "100Gi", "CCACHE_COMPRESSLEVEL": "5",
            "CCACHE_CONFIGPATH": str(self.root / "ccache.conf")}
        for index in range(7):
            (self.root / f"unit{index}.c").write_text(f"int unit{index}(void) {{ return {index}; }}\n")

    def ccache(self, *arguments):
        return subprocess.run(["ccache", *arguments], env=self.environment, check=True,
                              capture_output=True, text=True, timeout=60).stdout

    def compile(self, index):
        """Compile one unit and report whether ccache answered it from the cache."""
        self.ccache("--zero-stats")
        self.ccache("cc", "-c", str(self.root / f"unit{index}.c"), "-o", str(self.root / f"unit{index}.o"))
        counters = dict(line.split("\t") for line in self.ccache("--print-stats").splitlines())
        return int(counters["direct_cache_hit"]) + int(counters["preprocessed_cache_hit"]) == 1

    def restore_snapshot(self):
        """Replace the cache with what a job restores: the archive omits ccache's counters."""
        archive = self.root / "cache.tar"
        self.assertGreater(SNAPSHOT.pack(self.cache, archive), 0)
        shutil.rmtree(self.cache)
        SNAPSHOT.unpack(archive, self.cache)
        archive.unlink()

    def finish(self, *options):
        result = subprocess.run(
            [sys.executable, str(SCRIPT), "--stats", str(self.root / "stats.json"), *options],
            env=self.environment, capture_output=True, text=True, timeout=120)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def build_after_restore(self):
        """Restore six units' entries, then use three of them and add a seventh."""
        for index in range(6):
            self.assertFalse(self.compile(index))
        self.restore_snapshot()
        # Archived modification times are whole seconds; leave a clear gap before the build.
        time.sleep(2.5)
        started = time.time()
        for index in range(3):
            self.assertTrue(self.compile(index))
        self.assertFalse(self.compile(6))
        return started

    def test_finished_build_keeps_only_the_entries_it_used(self):
        started = self.build_after_restore()
        self.finish("--evict-unused-since", str(started))
        for index in (0, 1, 2, 6):
            self.assertTrue(self.compile(index), f"unit{index} was used by the build")
        for index in (3, 4, 5):
            self.assertFalse(self.compile(index), f"unit{index} was not used by the build")

    def test_unfinished_build_keeps_the_restored_entries(self):
        self.build_after_restore()
        self.finish()
        for index in range(7):
            self.assertTrue(self.compile(index), f"unit{index} stays cached")

if __name__ == "__main__":
    unittest.main()
