"""Run the container launcher against visible GPU capabilities and staged executables."""
import os
from pathlib import Path
import subprocess
import tempfile
import unittest


ENTRYPOINT = Path(__file__).resolve().parents[2] / 'docker/entrypoint.sh'


class DockerArchitectureTest(unittest.TestCase):
    def select(self, devices, builds):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            smi = root / 'nvidia-smi'
            smi.write_text('#!/bin/sh\necho "$DEVICES"\n')
            smi.chmod(0o755)
            for build in builds:
                server = root / build / 'ninfer-serve'
                server.parent.mkdir()
                server.write_text(f'#!/bin/sh\necho "{build}"\n')
                server.chmod(0o755)
            script = ENTRYPOINT.read_text().replace('/opt/ninfer', tmp)
            env = dict(os.environ, PATH=tmp + os.pathsep + os.environ['PATH'],
                       DEVICES='\n'.join(devices), NINFER_IMAGE_ARCH='')
            return subprocess.check_output(['bash', '-c', script, 'entrypoint', 'serve'],
                                           env=env, text=True).strip()

    def test_selects_each_native_image(self):
        images = {'6.0': 'sm60', '6.1': 'sm61', '7.0': 'sm70', '7.5': 'sm75',
                  '8.0': 'sm80', '8.6': 'sm86', '8.9': 'sm89', '12.0': 'sm120a'}
        for cc, image in images.items():
            with self.subTest(cc=cc):
                self.assertEqual(self.select([cc], images.values()), image)

    def test_ada_prefers_native_or_multi_before_ampere(self):
        self.assertEqual(self.select(['8.9'], ['sm86', 'multi']), 'multi')
        self.assertEqual(self.select(['8.9'], ['sm86']), 'sm86')
        self.assertEqual(self.select(['8.6', '8.9'], ['sm86', 'sm89', 'multi']), 'multi')
