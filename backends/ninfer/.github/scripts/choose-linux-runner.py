#!/usr/bin/env python3
"""Choose the Linux runner of CI and Native release: the temporary runner while one is online.

The repository variable NINFER_LINUX_RUNNER is `auto` (the default), `ninfer-native-debian13` or
`github-hosted`. With the secret NINFER_RUNNER_TOKEN (read access to the repository's
administration) the workflow sees the registered runners: `auto` and `ninfer-native-debian13` take
the temporary runner while one with its label is online and GitHub-hosted runners otherwise.
Without the secret `auto` stays hosted and `ninfer-native-debian13` trusts the variable.
"""
import argparse
import json
import os
import sys
import urllib.error
import urllib.request

LABEL = 'ninfer-native-debian13'
HOSTED = 'github-hosted'


def choose(choice, configured, fork, runners):
    """Return LABEL or HOSTED and the reason.

    choice is a dispatch's input (`configured` follows the variable), configured the variable's
    value, runners None when the runner list cannot be read, else (status, labels) pairs."""
    if fork:
        return HOSTED, 'a pull request from a fork'
    if choice in (HOSTED, LABEL):
        return choice, 'chosen by the dispatch'
    if choice != 'configured':
        raise ValueError(f'Unknown Linux runner: {choice}')
    configured = configured or 'auto'
    if configured == HOSTED:
        return HOSTED, 'NINFER_LINUX_RUNNER is github-hosted'
    if configured not in ('auto', LABEL):
        raise ValueError(f'Unknown NINFER_LINUX_RUNNER: {configured}')
    if runners is None:
        if configured == LABEL:
            return LABEL, 'NINFER_LINUX_RUNNER names it; the runner list is not readable'
        return HOSTED, 'the runner list is not readable'
    online = sum(status == 'online' and LABEL in labels for status, labels in runners)
    if online:
        return LABEL, f'{online} runner(s) with label {LABEL} online'
    return HOSTED, f'no runner with label {LABEL} online'


def registered_runners(api, repository, token):
    """The (status, labels) of the repository's runners, or None when they cannot be read."""
    if not token:
        return None
    request = urllib.request.Request(
        f'{api}/repos/{repository}/actions/runners?per_page=100',
        headers={'Accept': 'application/vnd.github+json', 'Authorization': f'Bearer {token}',
                 'X-GitHub-Api-Version': '2022-11-28'})
    try:
        with urllib.request.urlopen(request, timeout=30) as response:
            body = json.load(response)
    except (urllib.error.URLError, TimeoutError, ValueError) as error:
        print(f'::warning::The runner list is not readable: {error}', file=sys.stderr)
        return None
    return [(runner['status'], {label['name'] for label in runner['labels']})
            for runner in body.get('runners', [])]


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--hosted-label', default=HOSTED,
                        help='the label written for GitHub-hosted runners')
    args = parser.parse_args()
    runners = registered_runners(os.environ.get('GITHUB_API_URL', 'https://api.github.com'),
                                 os.environ['GITHUB_REPOSITORY'],
                                 os.environ.get('RUNNER_TOKEN', ''))
    try:
        label, reason = choose(os.environ.get('CHOICE') or 'configured',
                               os.environ.get('CONFIGURED', ''),
                               os.environ.get('FORK') == 'true', runners)
    except ValueError as error:
        print(error, file=sys.stderr)
        return 1
    label = args.hosted_label if label == HOSTED else label
    print(f'Linux runner: {label} ({reason})')
    with open(os.environ['GITHUB_OUTPUT'], 'a', encoding='utf-8') as output:
        output.write(f'label={label}\n')
    return 0


if __name__ == '__main__':
    sys.exit(main())
