"""HF bucket access for CI jobs: each call retried on transient failures, quiet transfers in CI.

Every bucket call gets its own budget of one try and RETRIES retries, so a long transfer that
succeeds on its fourth attempt leaves the next call five retries again. A transient failure is a
transport error (dropped connection, protocol error, timeout) or an HTTP 408, 425, 429 or 5xx
answer; a missing file, a refused credential or another 4xx answer fails at once.
"""
import os
import sys
import time

RETRIES = 5
DELAYS = (5, 10, 20, 40, 60)
RETRY_STATUSES = (408, 425, 429)
# Local and programming errors; a transport error is none of these.
PERMANENT = (FileNotFoundError, NotADirectoryError, IsADirectoryError, PermissionError, ValueError,
             TypeError, KeyError, AttributeError)


def http_status(error):
    status = getattr(getattr(error, 'response', None), 'status_code', None)
    return int(status) if isinstance(status, int) else None


def error_label(error):
    # Transport exception text and headers can contain signed URLs.
    status = http_status(error)
    name = type(error).__name__
    return f'{name}, HTTP {status}' if status is not None else name


def unavailable(error):
    """Only explicit service and transport errors may start a native build cold."""
    if http_status(error) is not None:
        return transient(error)
    if isinstance(error, (ConnectionError, TimeoutError)):
        return True
    # The Hub loads httpx. The cache tools also run without the Hub in host tests.
    try:
        from httpx import TransportError
    except ImportError:
        return False
    return isinstance(error, TransportError)


def transient(error):
    status = http_status(error)
    if status is not None:
        return status in RETRY_STATUSES or status >= 500
    if 'NotFound' in type(error).__name__:
        return False
    return not isinstance(error, PERMANENT)


class RetryingApi:
    """Wrap an HfApi: each method call retries transient failures with its own budget."""

    def __init__(self, api, retries=RETRIES, delays=DELAYS, sleep=None):
        self._api, self._retries, self._delays, self._sleep = api, retries, delays, sleep

    def __getattr__(self, name):
        target = getattr(self._api, name)
        if not callable(target):
            return target

        def call(*args, **kwargs):
            for attempt in range(self._retries + 1):
                try:
                    result = target(*args, **kwargs)
                    # Listings are lazy: a failure while reading them belongs to this call.
                    return list(result) if hasattr(result, '__next__') else result
                except Exception as error:
                    if attempt == self._retries or not transient(error):
                        raise
                    delay = self._delays[min(attempt, len(self._delays) - 1)]
                    print(f'::warning::HF {name} failed ({error_label(error)}); retry {attempt + 1} of '
                          f'{self._retries} in {delay} s', flush=True)
                    (self._sleep or time.sleep)(delay)
        return call


def open_api():
    """An HfApi whose calls retry transient failures."""
    # The Hub reads this flag at import time. Xet and regular transfers both use its tqdm.
    if sys.stderr is None or not sys.stderr.isatty():
        os.environ['HF_HUB_DISABLE_PROGRESS_BARS'] = '1'
    from huggingface_hub import HfApi
    return RetryingApi(HfApi())
