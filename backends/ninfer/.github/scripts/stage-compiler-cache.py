"""Stage only the content-addressed entries of the pinned Linux ccache for Actions."""
from pathlib import Path
import re


def stage(source, destination):
    # ccache 4.14.2 splits a 40-digit hex key over two to four directory levels.
    # Both manifests and results use this layout. No stats, config or temporary files.
    destination.mkdir(parents=True)
    count = 0
    for path in source.rglob('*'):
        name = path.relative_to(source)
        if not (3 <= len(name.parts) <= 5 and all(len(part) == 1 for part in name.parts[:-1])):
            continue
        if not re.fullmatch('[0-9a-f]{40}', ''.join(name.parts)) or path.is_symlink() or not path.is_file():
            continue
        target = destination / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.hardlink_to(path)
        count += 1
    if not count:
        raise ValueError('No compiler entries to share. Check the pinned ccache layout.')
    print(f'Staged {count} compiler entries for fork builds.')


if __name__ == '__main__':
    stage(Path('.cache/objects'), Path('.cache/public-objects'))
