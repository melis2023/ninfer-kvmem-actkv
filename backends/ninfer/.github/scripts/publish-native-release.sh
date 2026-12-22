#!/usr/bin/env bash
# Publish an immutable source snapshot only after all Windows and Linux packages pass their checks.
set -euo pipefail
: "${GITHUB_REPOSITORY:?}" "${GITHUB_SHA:?}" "${GITHUB_REF:?}" "${NINFER_VERSION:?the release tag the binaries report}"
[[ "$GITHUB_REF" == refs/heads/master ]] || { echo 'Publication requires master' >&2; exit 1; }
[[ "$GITHUB_SHA" =~ ^[0-9a-f]{40}$ ]] || { echo 'Invalid source revision' >&2; exit 1; }
repo="$GITHUB_REPOSITORY"
script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd dist
shopt -s nullglob
checksums=(SHA256SUMS-ninfer-*.txt)
[[ ${#checksums[@]} == 6 ]] || { echo 'Expected all six single-CUDA and universal checksum manifests' >&2; exit 1; }
# Validate the exact expected variants and this source revision, not merely four arbitrary files.
for variant in {windows,linux}-x64-cuda12.9-sm60-61-70-75-80-86-89 {windows,linux}-x64-cuda13.4-sm75-80-86-89-120a {windows,linux}-x64-cuda12.9-13.4; do
  manifests=(SHA256SUMS-ninfer-"$variant-${GITHUB_SHA:0:12}.txt")
  [[ ${#manifests[@]} == 1 && -f "${manifests[0]}" ]] || { echo "Missing package: $variant" >&2; exit 1; }
done
assets=(ninfer-windows-*.7z.* ninfer-linux-*.tar.zst.*)
[[ ${#assets[@]} -ge 4 ]] || { echo 'Missing archive volumes' >&2; exit 1; }
# Refuse extra, unverified volumes and manifests with paths outside this directory.
python3.11 "$script_dir/native-release-assets.py" "${checksums[@]}"
current="$(python3.11 "$script_dir/master_push.py" current "$GITHUB_SHA")"
if [[ "$current" != true ]]; then
  echo 'A newer revision replaced this build on master. Skipping publication.'
  exit 0
fi
# The binaries report the tag allocated before the build. A retry resolves this revision's release;
# a number another release or Git tag has taken since stops publication.
gh api --paginate --slurp "repos/$repo/releases?per_page=100" > releases.json
gh api --paginate --slurp "repos/$repo/git/matching-refs/tags/" > release-refs.json
read -r tag release_id draft < <(python3.11 "$script_dir/native-release-tag.py" \
  --releases releases.json --refs release-refs.json --revision "$GITHUB_SHA" --tag "$NINFER_VERSION")
if [[ "$release_id" != 0 ]]; then
  gh api "repos/$repo/releases/$release_id" > assets.json
  if [[ "$draft" == false ]]; then
    # A rebuild can have different archive bytes. Check the original snapshot in place.
    python3.11 "$script_dir/native-release-assets.py" --published "$repo" "$GITHUB_SHA" "$tag" "$release_id" "${checksums[@]}"
    echo "Verified existing release $tag. Leaving it unchanged."
    exit 0
  fi
  python3.11 - "$tag" "$GITHUB_SHA" "$release_id" <<'PYDRAFT'
import json, sys
from pathlib import Path
tag, revision, release_id = sys.argv[1:]
release = json.loads(Path('assets.json').read_text())
if (release['id'] != int(release_id) or release['tag_name'] != tag or
        release['target_commitish'] != revision or not release['draft']):
    raise SystemExit('Draft identity or state changed before upload')
PYDRAFT
fi
notes="$(mktemp)"
trap 'rm -f "$notes"' EXIT
python3.11 "$script_dir/render-native-release-notes.py" --dist . \
  --repository "$repo" --revision "$GITHUB_SHA" --tag "$tag" --output "$notes"
if [[ "$release_id" == 0 ]]; then
  python3.11 - "$tag" "$GITHUB_SHA" "$notes" <<'PYCREATE'
import json, pathlib, sys
pathlib.Path('create-release.json').write_text(json.dumps(dict(
    tag_name=sys.argv[1], target_commitish=sys.argv[2], draft=True,
    name='NInfer ' + sys.argv[1], body=pathlib.Path(sys.argv[3]).read_text())))
PYCREATE
  # The creation response supplies the ID; no read-after-write list lookup is needed.
  release_id="$(gh api --method POST "repos/$repo/releases" --input create-release.json --jq .id)"
fi
[[ "$release_id" =~ ^[0-9]+$ ]] || { echo 'Could not resolve the draft release ID' >&2; exit 1; }
# A retry can repair only this commit's draft. Published releases are immutable here.
gh release upload "$tag" -R "$repo" "${assets[@]}" "${checksums[@]}" --clobber
# Check the remote asset digests before making the draft visible or moving latest.
# A draft's tag may not exist until publication, so the tag endpoint can return 404.
gh api "repos/$repo/releases/$release_id" > assets.json
python3.11 - <<'PY'
import json
from pathlib import Path
expected = json.loads(Path('expected-assets.json').read_text())
assets = json.loads(Path('assets.json').read_text())['assets']
if len(assets) != len(expected) or {a['name'] for a in assets} != set(expected):
    raise SystemExit('Remote assets differ from the prepared release')
for asset in assets:
    name = asset['name']
    if [asset['size'], asset.get('digest')] != expected[name]:
        raise SystemExit(f'Remote asset verification failed: {name}')
PY
current="$(python3.11 "$script_dir/master_push.py" current "$GITHUB_SHA")"
if [[ "$current" != true ]]; then
  echo "Source was superseded during upload; $tag remains a draft."
  exit 0
fi
gh release edit "$tag" -R "$repo" --draft=false --latest --notes-file "$notes"
# Verify that the published release still has the exact assets checked on the draft.
gh api "repos/$repo/releases/latest" > latest.json
python3.11 - "$tag" "$GITHUB_SHA" "$release_id" <<'PYVERIFY'
import json
from pathlib import Path
import sys

tag, revision, release_id = sys.argv[1:]
latest = json.loads(Path('latest.json').read_text())
verified = json.loads(Path('assets.json').read_text())
def inventory(release):
    return sorted((a['name'], a['size'], a['digest']) for a in release['assets'])
if (latest['id'] != int(release_id) or latest['tag_name'] != tag or latest['target_commitish'] != revision
        or latest['draft'] or latest['prerelease'] or inventory(verified) != inventory(latest)):
    raise SystemExit('Latest release or its verified assets changed')
PYVERIFY
echo "Published https://github.com/$repo/releases/tag/$tag"
