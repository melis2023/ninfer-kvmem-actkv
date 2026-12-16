"""Check calendar tags and retry identity without GitHub mutations."""
import importlib.util
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[2] / '.github/scripts'


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, ROOT / path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


TAG = load('release_tag', 'native-release-tag.py')
SHA = 'a' * 40


class ReleaseTagTest(unittest.TestCase):
    def test_first_build_and_numbers_reserved_by_tags_and_drafts(self):
        self.assertEqual(TAG.select([], [], SHA, '2026-10-23'), ('2026-10-23.1', 0, True))
        refs = [{'ref': 'refs/tags/2026-10-23.7'}, {'ref': 'refs/tags/2026-10-22.20'}]
        drafts = [dict(tag_name='2026-10-23.8', target_commitish='b'*40, id=1, draft=True)]
        self.assertEqual(TAG.select(drafts, refs, SHA, '2026-10-23')[0], '2026-10-23.9')

    def test_retry_reuses_original_day_and_legacy_release(self):
        for tag in ['2026-10-22.3', 'native-aaaaaaaaaaaa']:
            releases = [dict(tag_name=tag, target_commitish=SHA, id=9, draft=True)]
            self.assertEqual(TAG.select(releases, [], SHA, '2026-10-23'), (tag, 9, True))

    def test_published_release_wins_over_a_draft_for_same_source(self):
        releases = [dict(tag_name='2026-10-23.2', target_commitish=SHA, id=2, draft=True),
                    dict(tag_name='2026-10-23.1', target_commitish=SHA, id=1, draft=False)]
        self.assertEqual(TAG.select(releases, [], SHA, '2026-10-23'), ('2026-10-23.1', 1, False))

    def test_publication_keeps_the_tag_the_build_reports(self):
        refs = [{'ref': 'refs/tags/2026-10-23.1'}]
        self.assertEqual(TAG.check([], refs, SHA, '2026-10-23.2'), ('2026-10-23.2', 0, True))
        releases = [dict(tag_name='2026-10-23.2', target_commitish=SHA, id=5, draft=True)]
        self.assertEqual(TAG.check(releases, refs, SHA, '2026-10-23.2'), ('2026-10-23.2', 5, True))
        with self.assertRaisesRegex(SystemExit, 'released as 2026-10-23.2'):
            TAG.check(releases, refs, SHA, '2026-10-24.1')
        with self.assertRaisesRegex(SystemExit, 'taken by another release'):
            TAG.check([], refs, SHA, '2026-10-23.1')
        with self.assertRaisesRegex(SystemExit, 'Not a release tag'):
            TAG.check([], refs, SHA, '')
