"""Check the HF client's per-call retries and quiet transfers without network access."""
import io
import os
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / '.github/scripts'))
import hf_client  # noqa: E402


class HttpError(Exception):
    def __init__(self, status):
        super().__init__(f'HTTP {status} at https://signed.invalid/url')
        self.response = SimpleNamespace(status_code=status)


class RemoteProtocolError(Exception):
    """Stands in for httpx.RemoteProtocolError, the failure of Native release 43396928446."""


class Flaky:
    def __init__(self, failures):
        self.failures = list(failures)
        self.calls = 0

    def download_bucket_files(self, *_args, **_kwargs):
        self.calls += 1
        if self.failures:
            raise self.failures.pop(0)
        return 'done'

    def list_bucket_tree(self, *_args, **_kwargs):
        self.calls += 1

        def entries():
            yield 'first'
            if self.failures:
                raise self.failures.pop(0)
            yield 'second'
        return entries()


class RetryTests(unittest.TestCase):
    def api(self, failures):
        self.sleeps = []
        self.flaky = Flaky(failures)
        return hf_client.RetryingApi(self.flaky, sleep=self.sleeps.append)

    def test_transient_failures_retry_with_backoff_until_the_call_succeeds(self):
        api = self.api([RemoteProtocolError(), HttpError(503), HttpError(429), ConnectionError()])
        with patch('builtins.print') as printed:
            self.assertEqual(api.download_bucket_files('bucket', files=[]), 'done')
        self.assertEqual(self.flaky.calls, 5)
        self.assertEqual(self.sleeps, [5, 10, 20, 40])
        self.assertNotIn('signed.invalid', ''.join(str(call) for call in printed.call_args_list))

    def test_each_call_has_its_own_budget(self):
        # Four failures, then success: the next call again tolerates five failures.
        api = self.api([RemoteProtocolError()] * 4)
        with patch('builtins.print'):
            api.download_bucket_files('bucket', files=[])
            self.flaky.failures = [RemoteProtocolError()] * 5
            self.assertEqual(api.download_bucket_files('bucket', files=[]), 'done')
        self.assertEqual(self.flaky.calls, 11)

    def test_the_sixth_consecutive_failure_is_raised(self):
        api = self.api([RemoteProtocolError()] * 6)
        with patch('builtins.print'), self.assertRaises(RemoteProtocolError):
            api.download_bucket_files('bucket', files=[])
        self.assertEqual(self.flaky.calls, 6)
        self.assertEqual(self.sleeps, [5, 10, 20, 40, 60])

    def test_permanent_failures_are_raised_at_once(self):
        for error in (HttpError(404), HttpError(401), HttpError(403), FileNotFoundError('missing'),
                      type('RemoteEntryNotFoundError', (Exception,), {})(), ValueError('bad')):
            with self.subTest(error=type(error).__name__):
                api = self.api([error])
                with self.assertRaises(type(error)):
                    api.download_bucket_files('bucket', files=[])
                self.assertEqual(self.flaky.calls, 1)
                self.assertEqual(self.sleeps, [])

    def test_a_failure_while_reading_a_listing_retries_the_listing(self):
        api = self.api([RemoteProtocolError()])
        with patch('builtins.print'):
            self.assertEqual(api.list_bucket_tree('bucket', prefix='x/'), ['first', 'second'])
        self.assertEqual(self.flaky.calls, 2)


class TransferOutputTest(unittest.TestCase):
    def test_batch_client_suppresses_bars_before_the_hub_loads(self):
        class Hub:
            @property
            def HfApi(self):
                self.disabled = os.environ.get('HF_HUB_DISABLE_PROGRESS_BARS')
                return lambda: Flaky([])

        hub = Hub()
        with patch.dict(os.environ, HF_HUB_DISABLE_PROGRESS_BARS='0'), \
                patch.dict(sys.modules, huggingface_hub=hub), patch('sys.stderr', io.StringIO()):
            hf_client.open_api()
            self.assertEqual(hub.disabled, '1')


if __name__ == '__main__':
    unittest.main()
