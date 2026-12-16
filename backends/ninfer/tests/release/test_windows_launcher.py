"""Run the Windows launcher in an archive layout, without a model or GPU."""
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]


@unittest.skipUnless(os.name == 'nt', 'requires cmd.exe')
class WindowsLauncherTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.archive = self.root / 'archive'
        self.archive.mkdir()
        for filename in ('run.bat', 'model-catalog.txt'):
            shutil.copyfile(ROOT / 'scripts' / filename, self.archive / filename)
        (self.root / 'server.cmd').write_text('@echo off\n>args.txt echo %*\nexit /b 0\n')

    def launch(self, *args, **overrides):
        env = {k: v for k, v in os.environ.items() if not k.startswith('NINFER_') and k != 'RUNG'}
        env.update(NINFER_FALLBACK='off', NINFER_SERVER='server.cmd', **overrides)
        result = subprocess.run(['cmd.exe', '/d', '/c', r'archive\run.bat', *args],
                                cwd=self.root, env=env, stdout=subprocess.PIPE,
                                stderr=subprocess.STDOUT, timeout=30)
        self.assertEqual(result.returncode, 0, result.stdout)
        return (self.root / 'args.txt').read_text().strip()

    def test_tuned_model_keeps_the_script_directory_and_server_options(self):
        models = self.archive / 'models'
        models.mkdir()
        (models / 'qwen3_8_27b.ninfer').touch()
        args = self.launch('qwen38-27b', 'tuned', '--', '--max-context', '32768')
        self.assertIn(r'\archive\models\qwen3_8_27b.ninfer"', args)
        self.assertIn('--spec dflash2', args)
        self.assertIn('--auto-prefix-grid', args)
        self.assertTrue(args.endswith('--max-context 32768'), args)

    def test_catalog_uses_its_configuration_and_the_models_directory(self):
        models = self.root / 'model files'
        models.mkdir()
        (models / 'Qwen4-35B-A3B-NVFP4-Abliterated-HC8-ninfer-v3.ninfer').touch()
        table = 'Qwen4-35B-A3B-ngram-table-BF16-ninfer-v3.ninfer'
        (models / table).touch()
        (self.archive / 'configs').mkdir()
        (self.archive / 'configs' / 'qwen4-35b-a3b.ini').touch()
        args = self.launch('qwen4-35b-a3b-nvfp4-abliterated-hc8', '--', '--port', '9090',
                           NINFER_MODEL_DIR=models.name)
        self.assertIn(r'\archive\configs\qwen4-35b-a3b.ini"', args)
        self.assertIn(f'--ngram-table "{models.name}\\{table}"', args)
        self.assertNotIn('--auto-prefix-grid', args)
        self.assertTrue(args.endswith('--port 9090'), args)
