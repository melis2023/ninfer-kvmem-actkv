"""Exercise artifact and cache output with the Node preload used by Actions."""
from pathlib import Path
import shutil
import subprocess
import unittest

PRELOAD = Path(__file__).resolve().parents[2] / ".github/scripts/quiet-upload-progress.cjs"


@unittest.skipUnless(shutil.which("node"), "needs Node.js")
class UploadProgressTest(unittest.TestCase):
    def run_node(self, script):
        return subprocess.run(["node", "--require", str(PRELOAD), "-e", script],
                              capture_output=True, text=True, timeout=10, check=True).stdout.splitlines()

    def test_many_chunks_yield_one_receipt_with_size_checksum_and_link(self):
        lines = self.run_node(r"""
            let done = 0;
            for (let i = 1; i <= 744; ++i) {
              process.stdout.write(Buffer.from('Uploaded bytes ' + (i * 8388608) + '\r\n'), () => ++done);
            }
            console.log('Finished uploading artifact content to blob storage!');
            console.log('SHA256 digest of uploaded artifact is ' + 'a'.repeat(64));
            console.log('Finalizing artifact upload');
            console.log('Artifact native-linux successfully finalized. Artifact ID 123');
            console.log('Artifact native-linux has been successfully uploaded! Final size is 6241124352 bytes. Artifact ID is 123');
            console.log('Artifact download URL: https://example.invalid/artifacts/123');
            setImmediate(() => require('node:assert').equal(done, 744));
        """)
        receipt, = lines
        for expected in ("native-linux", "6241124352", "a" * 64, "https://example.invalid/artifacts/123"):
            self.assertIn(expected, receipt)

    def test_failed_upload_and_workflow_commands_stay_visible(self):
        lines = self.run_node(r"""
            console.log('Sent 125 of 500 (25.0%), 12.0 MBs/sec');
            console.log('SHA256 digest of uploaded artifact is ' + 'b'.repeat(64));
            console.log('::error::Finalization failed');
            console.log('::warning::Retry upload');
            console.log('Uploaded bytes differ from expected size');
        """)
        self.assertIn("b" * 64, lines[0])
        self.assertEqual(lines[1:], ["::error::Finalization failed", "::warning::Retry upload",
                                     "Uploaded bytes differ from expected size"])
