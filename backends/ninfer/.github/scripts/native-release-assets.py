"""Check an archive set against the manifests from the same build."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import subprocess


def inventory(manifests, read_manifest, volume_info):
    expected = {}
    for filename in manifests:
        data = read_manifest(filename)
        expected[filename] = [len(data), 'sha256:' + hashlib.sha256(data).hexdigest()]
        lines = data.decode().splitlines()
        if not lines:
            raise SystemExit(f'Empty manifest: {filename}')
        stem = filename.removeprefix('SHA256SUMS-').removesuffix('.txt')
        extension = '7z' if stem.startswith('ninfer-windows-') else 'tar.zst'
        for index, line in enumerate(lines, 1):
            name = f'{stem}.{extension}.{index:03d}'
            digest, _, part = line.partition('  ')
            if part != name or not re.fullmatch('[0-9a-f]{64}', digest):
                raise SystemExit(f'Invalid volume entry: {line}')
            size, checksum = volume_info(name)
            if not 0 < size < 2 * 1024**3:
                raise SystemExit(f'Invalid asset size: {name}')
            if checksum != 'sha256:' + digest:
                raise SystemExit(f'Checksum mismatch: {name}')
            expected[name] = [size, checksum]
    return expected


def local_volume(name):
    with Path(name).open('rb') as stream:
        return Path(name).stat().st_size, 'sha256:' + hashlib.file_digest(stream, 'sha256').hexdigest()


def verify_published(release, repo, revision, tag, release_id, manifests):
    if (release['id'] != int(release_id) or release['tag_name'] != tag or
            release['target_commitish'] != revision or release['draft'] or release['prerelease']):
        raise SystemExit('Published release identity or state changed')
    assets = {asset['name']: asset for asset in release['assets']}

    def read_manifest(name):
        asset = assets[name]
        data = subprocess.check_output([
            'gh', 'api', '-H', 'Accept: application/octet-stream',
            f"repos/{repo}/releases/assets/{asset['id']}"])
        if len(data) != asset['size'] or 'sha256:' + hashlib.sha256(data).hexdigest() != asset.get('digest'):
            raise SystemExit(f'Published manifest verification failed: {name}')
        return data

    def remote_volume(name):
        return assets[name]['size'], assets[name].get('digest')

    expected = inventory(manifests, read_manifest, remote_volume)
    if len(release['assets']) != len(expected) or assets.keys() != expected.keys():
        raise SystemExit('Published assets differ from their checksum manifests')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--published', nargs=4, metavar=('REPO', 'REVISION', 'TAG', 'ID'))
    parser.add_argument('manifests', nargs='+')
    args = parser.parse_args()
    if args.published:
        verify_published(json.loads(Path('assets.json').read_text()), *args.published, args.manifests)
    else:
        expected = inventory(args.manifests, lambda name: Path(name).read_bytes(), local_volume)
        volumes = {p.name for pattern in ('*.7z.*', '*.tar.zst.*') for p in Path('.').glob(pattern)}
        if volumes != expected.keys() - set(args.manifests):
            raise SystemExit('Archive volumes differ from the checksum manifests')
        Path('expected-assets.json').write_text(json.dumps(expected))


if __name__ == '__main__':
    main()
