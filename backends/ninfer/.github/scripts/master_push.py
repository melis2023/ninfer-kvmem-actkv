"""Route one master push and check the revision used by release publishers."""
import argparse
import json
import os
import subprocess

from change_scopes import classify


def git(*args):
    return subprocess.check_output(['git', *args]).decode(errors='surrogateescape')


def paths_between(before, after):
    return set(filter(None, git('diff', '--name-only', '--no-renames', '-z', before, after).split('\0')))


def merged_pr_tips(commit):
    # The association also identifies rebased commits, which have new SHAs on master.
    repo = os.environ['GITHUB_REPOSITORY']
    result = subprocess.check_output([
        'gh', 'api', '--paginate', '--slurp', f'repos/{repo}/commits/{commit}/pulls?per_page=100'])
    return {pr['merge_commit_sha'] for page in json.loads(result) for pr in page
            if pr['merged_at'] and pr['base']['ref'] == 'master' and pr['base']['repo']['full_name'] == repo}


def ci_scopes(paths):
    return {key: value for key, value in classify(paths).items() if key not in ('native', 'objects')}


def direct_paths(before, after, paths):
    if not any(ci_scopes(paths).values()):
        return set()
    commits = git('rev-list', '--first-parent', '--reverse', f'{before}..{after}').splitlines()
    # A rewritten branch, including a rewind, needs checks of the net change.
    if not commits or git('show', '-s', '--format=%P', commits[0]).split()[:1] != [before]:
        return paths
    tips = set(commits)
    direct = set()
    parent = before
    for commit in commits:
        changed = paths_between(parent, commit) & paths if len(commits) > 1 else paths
        if any(ci_scopes(changed).values()) and not tips.intersection(merged_pr_tips(commit)):
            direct.update(changed)
        parent = commit
    return direct


def current_source(source):
    head = subprocess.check_output(
        ['gh', 'api', f"repos/{os.environ['GITHUB_REPOSITORY']}/commits/master", '--jq', '.sha'],
        text=True).strip()
    if source == head:
        return True
    # A publication checkout can be shallow. Fetch the new tip with its ancestry.
    git('fetch', '--quiet', '--no-tags', '--filter=blob:none', 'origin', head)
    ancestry = subprocess.run(['git', 'merge-base', '--is-ancestor', source, head]).returncode
    if ancestry == 1:
        return False
    if ancestry:
        raise RuntimeError('Cannot check master ancestry')
    return not classify(paths_between(source, head))['native']


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='operation', required=True)
    route = sub.add_parser('route')
    route.add_argument('before')
    route.add_argument('after')
    check = sub.add_parser('current')
    check.add_argument('revision')
    args = parser.parse_args()
    if args.operation == 'current':
        print('true' if current_source(args.revision) else 'false')
        return
    before = args.before
    if before == '0' * 40:
        before = subprocess.check_output(
            ['git', 'mktree'], input=b'').decode().strip()
        paths = paths_between(before, args.after)
        direct = paths
    else:
        if subprocess.run(['git', 'cat-file', '-e', before + '^{commit}'], stderr=subprocess.DEVNULL).returncode:
            git('fetch', '--quiet', '--no-tags', 'origin', before)
        paths = paths_between(before, args.after)
        direct = direct_paths(before, args.after, paths)
    scopes = ci_scopes(direct)
    release = classify(paths)['native'] and current_source(args.after)
    print('release=' + str(release).lower())
    print('ci=' + str(any(scopes.values())).lower())
    # Direct Docker checks already publish the toolchain. A merged PR only tested it.
    print('toolchain=' + str('Dockerfile' in paths and not scopes['docker']).lower())
    print('scopes=' + json.dumps(scopes, separators=(',', ':')))


if __name__ == '__main__':
    main()
