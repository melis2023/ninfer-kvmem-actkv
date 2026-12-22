"""Exercise publication boundaries with real archives/manifests and a fake GitHub CLI."""
import hashlib
import json
import os
import shutil
from pathlib import Path
import subprocess
import tempfile
import unittest

from publication_history import publication_history

SCRIPT = Path(__file__).resolve().parents[2] / '.github/scripts/publish-native-release.sh'
NOTES = SCRIPT.with_name('render-native-release-notes.py')
VARIANTS = tuple(f'{os}-x64-{cuda}' for os in ('windows', 'linux')
                 for cuda in ('cuda12.9-sm60-61-70-75-80-86-89', 'cuda13.4-sm75-80-86-89-120a', 'cuda12.9-13.4'))

GH = r'''#!/usr/bin/env python3.11
import hashlib, json, os, pathlib, sys
args = sys.argv[1:]
with open(os.environ['GH_CALLS'], 'a') as log:
    log.write(json.dumps(args) + '\n')
mode = os.environ.get('MODE', '')
published = mode.startswith('published')
source = pathlib.Path(os.environ['GH_RELEASE']) if published else pathlib.Path('.')
def files():
    return sorted(p for p in source.iterdir() if '.7z.' in p.name or '.tar.zst.' in p.name or p.name.startswith('SHA256SUMS-'))
created_path = pathlib.Path(os.environ['GH_NOTES'] + '.created')
tag = created_path.read_text() if created_path.exists() else os.environ.get('EXISTING_TAG', os.environ['NINFER_VERSION'])
if '--notes-file' in args:
    pathlib.Path(os.environ['GH_NOTES']).write_text(pathlib.Path(args[args.index('--notes-file')+1]).read_text())
if args[0] == 'api':
    route = next(a for a in args[1:] if a.startswith('repos/'))
    if mode == 'api-failure':
        sys.exit(1)
    if route.endswith('/commits/master'):
        calls = pathlib.Path(os.environ['GH_CALLS']).read_text()
        stale = mode == 'superseded' or (mode == 'superseded-upload' and '"upload"' in calls)
        print(os.environ['NEW_SOURCE'] if stale else os.environ['DOCS_HEAD'] if mode == 'docs' else os.environ['GITHUB_SHA'])
    elif route.endswith('/git/matching-refs/tags/'):
        print(json.dumps([[dict(ref='refs/tags/' + os.environ['NINFER_VERSION'])]] if mode == 'taken' else [[]]))
    elif route.endswith('/releases') and '--method' in args:
        data = json.loads(pathlib.Path(args[args.index('--input')+1]).read_text())
        created_path.write_text(data['tag_name'])
        pathlib.Path(os.environ['GH_NOTES']).write_text(data['body'])
        print(1)
    elif '/releases?per_page=100' in route:
        rows = ([dict(id=1, tag_name=tag, draft=not published, target_commitish=os.environ['GITHUB_SHA'])]
                if mode in ('draft', 'draft-race') or published or created_path.exists() else [])
        rows.append(dict(id=9, tag_name='2026-10-22.1', target_commitish='f'*40, draft=False,
                         prerelease=False, published_at='2026-10-22T01:00:00Z'))
        print(json.dumps([rows] if '--slurp' in args else rows))
    elif '/releases/assets/' in route:
        manifest = files()[int(route.split('/')[-1]) - 1]
        assert manifest.name.startswith('SHA256SUMS-') and 'Accept: application/octet-stream' in args
        sys.stdout.buffer.write(manifest.read_bytes())
    elif '/releases/tags/' in route:
        # A draft for a tag that does not exist yet is available only by release ID.
        sys.exit(1)
    elif route.endswith('/releases/1') or route.endswith('/releases/latest'):
        if '--jq' in args:
            print(tag if args[-1] == '.tag_name' else os.environ['GITHUB_SHA'])
            sys.exit(0)
        assets = []
        for i, p in enumerate(files(), 1):
            digest = hashlib.sha256(p.read_bytes()).hexdigest()
            if (mode == 'bad-remote' or (mode == 'published-bad-volume' and p.name.endswith('.001'))
                    or (mode == 'published-bad-manifest' and p.name.endswith('.txt'))):
                digest = '0' * 64
            assets.append(dict(id=i, name=p.name, size=p.stat().st_size, digest='sha256:' + digest))
        if mode == 'changed-latest' and route.endswith('/releases/latest'):
            assets.pop()
        print(json.dumps(dict(id=1, tag_name=tag, target_commitish=os.environ['GITHUB_SHA'],
                              draft=mode == 'draft' and route.endswith('/releases/1'),
                              prerelease=False, published_at='2026-10-23T12:00:00Z', assets=assets)))
    else:
        raise SystemExit('Unexpected API call: ' + route)
elif args[:2] not in (['release', 'create'], ['release', 'upload'], ['release', 'edit']):
    raise SystemExit('Unexpected gh call: ' + repr(args))
'''


class NativePublicationTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.sha, docs, newer = publication_history(self.root)
        self.dist = self.root / 'dist'
        self.dist.mkdir()
        bindir = self.root / 'bin'
        bindir.mkdir()
        (bindir / 'gh').write_text(GH)
        (bindir / 'gh').chmod(0o755)
        self.published = self.root / 'published'
        self.calls = self.root / 'calls.jsonl'
        self.notes = self.root / 'notes.md'
        self.env = dict(os.environ, PATH=f'{bindir}:{os.environ["PATH"]}',
                        GITHUB_SHA=self.sha, DOCS_HEAD=docs, NEW_SOURCE=newer, GITHUB_REPOSITORY='test/ninfer',
                        GITHUB_REF='refs/heads/master', GH_CALLS=str(self.calls), GH_NOTES=str(self.notes), GH_RELEASE=str(self.published),
                        NINFER_VERSION='2026-10-23.1')
        for variant in VARIANTS:
            stem = f'ninfer-{variant}-{self.sha[:12]}'
            extension = '7z' if variant.startswith('windows-') else 'tar.zst'
            volume = self.dist / f'{stem}.{extension}.001'
            volume.write_bytes(b'archive fixture ' + variant.encode())
            digest = hashlib.sha256(volume.read_bytes()).hexdigest()
            (self.dist / f'SHA256SUMS-{stem}.txt').write_text(f'{digest}  {volume.name}\n')

    def run_publish(self, mode='', success=True):
        result = subprocess.run(['bash', str(SCRIPT)], cwd=self.root,
                                env=dict(self.env, MODE=mode), text=True, capture_output=True)
        self.assertEqual(result.returncode == 0, success, result.stdout + result.stderr)
        return [json.loads(s) for s in self.calls.read_text().splitlines()] if self.calls.exists() else []

    def test_complete_matrix_publishes_after_remote_verification(self):
        calls = self.run_publish()
        edit = next(i for i, c in enumerate(calls) if c[:2] == ['release', 'edit'])
        verification = next(i for i, c in enumerate(calls) if any(a.endswith('/releases/1') for a in c))
        self.assertLess(verification, edit)
        self.assertIn('--latest', calls[edit])
        self.assertTrue(any('--method' in c and 'POST' in c and any(a.endswith('/releases') for a in c) for c in calls))
        self.assertFalse(any('DELETE' in c or 'delete' in c for c in calls))

    def test_published_inventory_must_match_the_verified_draft(self):
        calls = self.run_publish('changed-latest', success=False)
        self.assertTrue(any(c[:2] == ['release', 'edit'] for c in calls))

    def test_corrupt_archive_never_contacts_github(self):
        next(self.dist.glob('*.7z.001')).write_bytes(b'corrupt')
        self.assertEqual(self.run_publish(success=False), [])

    def test_missing_variant_never_contacts_github(self):
        next(self.dist.glob('SHA256SUMS-*')).unlink()
        self.assertEqual(self.run_publish(success=False), [])

    def test_unlisted_volume_never_contacts_github(self):
        (self.dist / 'ninfer-windows-extra.7z.002').write_bytes(b'extra')
        self.assertEqual(self.run_publish(success=False), [])

    def test_superseded_source_cannot_publish(self):
        calls = self.run_publish('superseded')
        self.assertFalse(any(c[0] == 'release' for c in calls))

    def test_later_guide_allows_publication_of_built_revision(self):
        calls = self.run_publish('docs')
        self.assertTrue(any(c[:2] == ['release', 'edit'] and '--latest' in c for c in calls))

    def test_api_failure_does_not_create_release(self):
        calls = self.run_publish('api-failure', success=False)
        self.assertFalse(any(c[0] == 'release' for c in calls))

    def test_superseded_during_upload_keeps_draft(self):
        calls = self.run_publish('superseded-upload')
        self.assertTrue(any(c[:2] == ['release', 'upload'] for c in calls))
        self.assertFalse(any(c[:2] == ['release', 'edit'] for c in calls))

    def test_bad_remote_digest_leaves_draft(self):
        calls = self.run_publish('bad-remote', success=False)
        self.assertTrue(any(c[:2] == ['release', 'upload'] for c in calls))
        self.assertFalse(any(c[:2] == ['release', 'edit'] for c in calls))

    def test_draft_retry_reuses_release(self):
        calls = self.run_publish('draft')
        self.assertFalse(any(c[:2] == ['release', 'create'] for c in calls))
        self.assertFalse(any('--method' in c and 'POST' in c for c in calls))
        self.assertTrue(any(c[:2] == ['release', 'edit'] for c in calls))

    def test_tag_taken_since_the_build_cannot_publish(self):
        calls = self.run_publish('taken', success=False)
        self.assertFalse(any(c[0] == 'release' or '--method' in c for c in calls))

    def test_retry_under_another_tag_than_the_binaries_report_cannot_publish(self):
        self.env['EXISTING_TAG'] = '2026-10-22.4'
        calls = self.run_publish('draft', success=False)
        self.assertFalse(any(c[0] == 'release' or '--method' in c for c in calls))

    def test_publication_requires_the_tag_the_binaries_report(self):
        del self.env['NINFER_VERSION']
        self.assertEqual(self.run_publish(success=False), [])

    def test_notes_list_every_package_and_its_actual_volumes(self):
        stem = f'ninfer-linux-x64-cuda12.9-13.4-{self.sha[:12]}'
        part = self.dist / f'{stem}.tar.zst.002'
        part.write_bytes(b'second volume')
        manifest = self.dist / f'SHA256SUMS-{stem}.txt'
        with manifest.open('a') as stream:
            stream.write(f'{hashlib.sha256(part.read_bytes()).hexdigest()}  {part.name}\n')
        self.run_publish()
        notes = self.notes.read_text()
        self.assertIn('Windows x64', notes)
        for platform in ('linux', 'windows'):
            self.assertIn(f'https://iamwavecut.github.io/ninfer-all/docs/release-archive-{platform}.html', notes)
        self.assertIn('Debian 13 x64', notes)
        tag = Path(str(self.notes) + '.created').read_text()
        self.assertEqual(tag, '2026-10-23.1')
        for variant in VARIANTS:
            name = f'ninfer-{variant}-{self.sha[:12]}'
            extension = '7z' if variant.startswith('windows-') else 'tar.zst'
            self.assertIn(f'[{name}.{extension}.001](https://github.com/test/ninfer/releases/download/{tag}/{name}.{extension}.001)', notes)
            self.assertIn(f'[SHA256SUMS-{name}.txt]', notes)
        self.assertIn(f'[{part.name}]', notes)
        total = len(b'archive fixture linux-x64-cuda12.9-13.4') + len(b'second volume')
        self.assertIn(f'2 parts | 0.00 GiB ({total:,} bytes)', notes)
        self.assertIn(f'cat {stem}.tar.zst.001 {stem}.tar.zst.002 | tar --zstd -x', notes)
        self.assertIn('7z x ninfer-windows-', notes)
        self.assertIn('glibc 2.41', notes)
        self.assertIn('--cuda-backend 12', notes)
        self.assertIn('Pascal', notes)
        self.assertIn('Volta', notes)
        self.assertIn('Blackwell', notes)

    def test_draft_retry_refreshes_download_guide_before_publication(self):
        calls = self.run_publish('draft')
        edit = next(c for c in calls if c[:2] == ['release', 'edit'])
        self.assertIn('--notes-file', edit)
        self.assertIn('## Downloads', self.notes.read_text())

    def test_notes_preview_uses_remote_sizes_without_archive_downloads(self):
        assets = []
        for path in self.dist.iterdir():
            assets.append(dict(name=path.name, size=1992294400 if path.name.endswith('.001') else path.stat().st_size))
        for path in self.dist.glob('*.001'):
            path.unlink()
        metadata = self.root / 'release.json'
        metadata.write_text(json.dumps({'assets': assets}))
        result = subprocess.run(['python3.11', str(NOTES), '--dist', str(self.dist),
                                 '--repository', 'test/ninfer', '--revision', self.sha, '--tag', '2026-10-23.1',
                                 '--assets-json', str(metadata), '--output', str(self.notes)],
                                capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn('## Downloads', self.notes.read_text())
        self.assertIn('1.86 GiB (1,992,294,400 bytes)', self.notes.read_text())

    def test_notes_reject_missing_remote_volume(self):
        metadata = self.root / 'release.json'
        metadata.write_text(json.dumps({'assets': []}))
        result = subprocess.run(['python3.11', str(NOTES), '--dist', str(self.dist),
                                 '--repository', 'test/ninfer', '--revision', self.sha, '--tag', '2026-10-23.1',
                                 '--assets-json', str(metadata), '--output', str(self.notes)],
                                capture_output=True, text=True)
        self.assertNotEqual(result.returncode, 0)
        self.assertFalse(self.notes.exists())

    def test_notes_reject_zero_size_remote_volume(self):
        metadata = self.root / 'release.json'
        metadata.write_text(json.dumps({'assets': [dict(name=p.name, size=0) for p in self.dist.iterdir()]}))
        result = subprocess.run(['python3.11', str(NOTES), '--dist', str(self.dist),
                                 '--repository', 'test/ninfer', '--revision', self.sha, '--tag', '2026-10-23.1',
                                 '--assets-json', str(metadata), '--output', str(self.notes)],
                                capture_output=True, text=True)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('Invalid asset size:', result.stderr)
        self.assertFalse(self.notes.exists())

    def test_rebuild_of_published_revision_preserves_original_volumes(self):
        shutil.copytree(self.dist, self.published)
        # Another valid build of the same revision can have different bytes and part counts.
        part = next(self.dist.glob('*.tar.zst.001'))
        extra = part.with_suffix('.002')
        extra.write_bytes(b'new volume')
        manifest = self.dist / ('SHA256SUMS-' + part.name.removesuffix('.tar.zst.001') + '.txt')
        with manifest.open('a') as stream:
            stream.write(f'{hashlib.sha256(extra.read_bytes()).hexdigest()}  {extra.name}\n')
        calls = self.run_publish('published')
        self.assertFalse(any(c[0] == 'release' or '--method' in c for c in calls))

    def test_published_volume_must_match_its_own_manifest(self):
        shutil.copytree(self.dist, self.published)
        calls = self.run_publish('published-bad-volume', success=False)
        self.assertFalse(any(c[0] == 'release' or '--method' in c for c in calls))

    def test_published_manifest_digest_is_checked(self):
        shutil.copytree(self.dist, self.published)
        calls = self.run_publish('published-bad-manifest', success=False)
        self.assertFalse(any(c[0] == 'release' or '--method' in c for c in calls))

    def test_draft_published_after_listing_cannot_be_overwritten(self):
        calls = self.run_publish('draft-race', success=False)
        self.assertFalse(any(c[0] == 'release' or '--method' in c for c in calls))

    def test_published_manifest_cannot_omit_a_volume(self):
        shutil.copytree(self.dist, self.published)
        next(self.published.glob('*.7z.001')).with_suffix('.002').write_bytes(b'unlisted')
        calls = self.run_publish('published', success=False)
        self.assertFalse(any(c[0] == 'release' for c in calls))
        self.assertFalse(any('--method' in c for c in calls))

    def test_other_branch_cannot_publish(self):
        self.env['GITHUB_REF'] = 'refs/heads/feature'
        self.assertEqual(self.run_publish(success=False), [])


if __name__ == '__main__':
    unittest.main()
