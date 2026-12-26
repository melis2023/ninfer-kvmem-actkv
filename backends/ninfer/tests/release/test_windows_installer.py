"""Run the Windows model setup, the chat launcher and the installer's folder swap, without a model,
a GPU or the network."""
from http.server import BaseHTTPRequestHandler, HTTPServer
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import threading
import unittest

ROOT = Path(__file__).resolve().parents[2]


def table(name):
    lines = (ROOT / 'scripts' / name).read_text().splitlines()
    return [line.split('|') for line in lines if line and not line.startswith('#')]


class ChatModelsTest(unittest.TestCase):
    def test_every_offer_names_a_model_and_a_configuration(self):
        kinds = {row[0]: row[1] for row in table('model-catalog.txt')}
        offers = table('chat-models.txt')
        self.assertTrue(offers)
        for row in offers:
            with self.subTest(row=row):
                gib, key, profile, ram = row
                self.assertGreater(int(gib), 0)
                self.assertEqual(kinds.get(key), 'model')
                if profile != '-':
                    self.assertTrue((ROOT / 'configs' / f'{profile}.ini').is_file())
                self.assertGreaterEqual(int(ram), 0)
        # The setup keeps the first offer of a model that fits, so larger cards come first.
        sizes = [int(row[0]) for row in offers]
        self.assertEqual(sizes, sorted(sizes, reverse=True))


@unittest.skipUnless(os.name == 'nt', 'requires Windows')
class WindowsInstallerTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        # A space and a parenthesis, as in "Program Files (x86)".
        self.root = Path(temp.name) / 'NInfer (test)'
        self.archive = self.root / 'bin'
        self.archive.mkdir(parents=True)
        self.env = {k: v for k, v in os.environ.items() if not k.startswith('NINFER_')}

    def test_downloader_follows_dependencies_once(self):
        shutil.copy(ROOT / 'scripts' / 'download-model.bat', self.archive)
        # One adapter needs both a model and its table. Each file already exists.
        models = self.archive / 'models'
        models.mkdir()
        entries = [('adapter', 'base,table'), ('base', 'table'), ('table', '-')]
        with (self.archive / 'model-catalog.txt').open('w') as catalog:
            for key, needs in entries:
                (models / f'{key}.ninfer').write_bytes(b'x')
                catalog.write(f'{key}|model|local/test|main|{key}.ninfer|1|-|{needs}|-|{key}\n')
        result = subprocess.run(['cmd.exe', '/d', '/c', 'download-model.bat', 'adapter'],
                                cwd=self.archive, env={**self.env, 'NINFER_SKIP_SHA256': '1'},
                                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=15)
        self.assertEqual(result.returncode, 0, result.stdout)
        self.assertEqual([Path(line).name for line in result.stdout.splitlines()
                          if line.startswith('Model already present: ')],
                         ['adapter.ninfer', 'base.ninfer', 'table.ninfer'])

    def run_powershell(self, command, shell='powershell'):
        return subprocess.run([shell, '-NoProfile', '-ExecutionPolicy', 'Bypass', '-Command', command],
                              cwd=self.root, env=self.env, stdin=subprocess.DEVNULL,
                              stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=120)

    def setup_chat(self, options, shell='powershell'):
        for name in ('setup-chat.ps1', 'model-catalog.txt', 'chat-models.txt'):
            shutil.copyfile(ROOT / 'scripts' / name, self.archive / name)
        (self.archive / 'download-model.bat').write_text('@echo off\n>"%~dp0downloaded.txt" echo %*\nexit /b 0\n')
        (self.archive / 'chat.bat').write_text('@echo off\n')
        programs = self.root / 'programs'
        programs.mkdir(exist_ok=True)
        result = self.run_powershell(
            f"& '{self.archive}\\setup-chat.ps1' {options} -NoStart -ShortcutFolder '{programs}'; "
            f"$l = (New-Object -ComObject WScript.Shell).CreateShortcut('{programs}\\NInfer chat.lnk'); "
            "'LINK=' + $l.TargetPath + '|' + $l.Arguments + '|' + $l.WorkingDirectory", shell)
        downloaded = self.archive / 'downloaded.txt'
        key = downloaded.read_text().strip() if downloaded.exists() else None
        link = next((line[5:].strip() for line in result.stdout.splitlines() if line.startswith('LINK=')), None)
        return result, key, link

    def test_setup_offers_what_was_measured_on_the_card(self):
        for gib, key, profile in (('23.99', 'qwen38-27b', ''), ('15.9', 'gemma4-26b-a4b', 'gemma4-26b-a4b-16gb'),
                                  ("'15,9'", 'gemma4-26b-a4b', 'gemma4-26b-a4b-16gb'),
                                  ('12', 'bonsai2-27b', 'bonsai2-27b-12gb'),
                                  ('7.99', 'bonsai2-27b', 'bonsai2-27b-8gb')):
            for shell in ('powershell', 'pwsh'):
                with self.subTest(gib=gib, shell=shell):
                    result, downloaded, link = self.setup_chat(f'-GpuMemoryGiB {gib} -Yes', shell)
                    self.assertEqual(result.returncode, 0, result.stdout)
                    self.assertEqual(downloaded, key, result.stdout)
                    target, arguments, folder = link.split('|')
                    self.assertTrue(os.path.samefile(target, self.archive / 'chat.bat'))
                    self.assertEqual(arguments, f'{key} {profile}'.strip())
                    self.assertTrue(os.path.samefile(folder, self.archive))

    def test_setup_takes_a_model_and_refuses_an_unknown_one(self):
        result, downloaded, link = self.setup_chat('-GpuMemoryGiB 8 -Model inkling2-mini-ud-iq4_xs')
        self.assertEqual(downloaded, 'inkling2-mini-ud-iq4_xs', result.stdout)
        self.assertIn('|inkling2-mini-ud-iq4_xs inkling2-mini-host|', link)
        (self.archive / 'downloaded.txt').unlink()
        result, downloaded, _ = self.setup_chat('-GpuMemoryGiB 8 -Model qwen4-35b-a3b-ngram-bf16')
        self.assertIsNone(downloaded)
        self.assertIn('is not a model key', result.stdout)
        result, downloaded, _ = self.setup_chat('-GpuMemoryGiB 4 -Yes')
        self.assertIsNone(downloaded)
        self.assertIn('the smallest is 8 GiB', result.stdout)

    def test_update_keeps_models_and_grafts(self):
        (self.archive / 'models').mkdir()
        (self.archive / 'models' / 'a.ninfer').write_text('weights')
        (self.archive / 'grafts' / 'a').mkdir(parents=True)
        (self.archive / 'ninfer.exe').write_text('old')
        new = self.root / 'extract'
        new.mkdir()
        (new / 'ninfer.exe').write_text('new')
        script = ROOT / 'scripts' / 'standalone-windows' / 'install.ps1'
        result = self.run_powershell(
            "$ErrorActionPreference = 'Stop'; "
            f"$ast = [Management.Automation.Language.Parser]::ParseFile('{script}', [ref]$null, [ref]$null); "
            "$ast.FindAll({ $args[0] -is [Management.Automation.Language.FunctionDefinitionAst] }, $false) | "
            "ForEach-Object { Invoke-Expression $_.Extent.Text }; "
            f"$old = Install-Bin '{new}' '{self.archive}'; "
            f"if (Move-UserFolders $old '{self.archive}') {{ Remove-Tree $old }}; 'DONE'")
        self.assertIn('DONE', result.stdout)
        self.assertEqual((self.archive / 'ninfer.exe').read_text(), 'new')
        self.assertEqual((self.archive / 'models' / 'a.ninfer').read_text(), 'weights')
        self.assertTrue((self.archive / 'grafts' / 'a').is_dir())
        self.assertEqual([p.name for p in self.root.glob('bin.old-*')], [])

    def test_chat_opens_the_page_when_the_server_answers(self):
        class Health(BaseHTTPRequestHandler):
            def do_GET(self):
                self.send_response(200)
                self.send_header('Content-Length', '2')
                self.end_headers()
                self.wfile.write(b'ok')

            def log_message(self, *_):
                pass

        server = HTTPServer(('127.0.0.1', 0), Health)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        shutil.copyfile(ROOT / 'scripts' / 'chat.bat', self.archive / 'chat.bat')
        opened = self.root / 'opened.txt'
        # run.bat stands for a server that runs until the page was opened.
        (self.archive / 'run.bat').write_text(
            '@echo off\n>"%~dp0args.txt" echo %*\nfor /l %%i in (1,1,60) do (\n'
            f'  if exist "{opened}" exit /b 0\n  ping -n 2 127.0.0.1 >nul\n)\nexit /b 1\n')
        browser = self.root / 'browser.cmd'
        browser.write_text(f'@echo off\n>"{opened}" echo %*\n')
        env = dict(self.env, NINFER_PORT=str(server.server_port), NINFER_BROWSER=str(browser))
        result = subprocess.run(['cmd.exe', '/d', '/c', r'bin\chat.bat', 'gemma4-26b-a4b', '--', '--max-context', '4096'],
                                cwd=self.root, env=env, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                                stderr=subprocess.STDOUT, text=True, timeout=120)
        self.assertEqual(result.returncode, 0, result.stdout)
        self.assertEqual(opened.read_text().strip(), f'http://127.0.0.1:{server.server_port}/')
        self.assertEqual((self.archive / 'args.txt').read_text().strip(), 'gemma4-26b-a4b -- --max-context 4096')


if __name__ == '__main__':
    unittest.main()
