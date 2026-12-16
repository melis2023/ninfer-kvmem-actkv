"""Write and read split Linux tar.zst archives with bounded memory."""
from contextlib import contextmanager
from pathlib import Path
import subprocess
import tarfile


@contextmanager
def read_archive(volumes):
    # A volume can end anywhere in the compressed stream, including in the frame header.
    with subprocess.Popen(['cat', *volumes], stdout=subprocess.PIPE) as source:
        with subprocess.Popen(['zstd', '-qdc'], stdin=source.stdout, stdout=subprocess.PIPE) as decoder:
            source.stdout.close()
            with tarfile.open(fileobj=decoder.stdout, mode='r|', bufsize=1024**2) as archive:
                yield archive
            # tarfile stops at the tar end marker. Check the zstd frame checksum too.
            while decoder.stdout.read(1024**2):
                pass
            if decoder.wait() or source.wait():
                raise RuntimeError('Cannot read the complete zstd archive')


def extract_archive(volumes, destination):
    with read_archive(volumes) as archive:
        archive.extractall(destination, filter='data')


def write_archive(root, volume_bytes=1900 * 1024**2):
    if volume_bytes <= 0:
        raise ValueError('Volume size must be positive')
    prefix = root.parent / f'{root.name}.tar.zst'
    for old in root.parent.glob(f'{prefix.name}.[0-9]*'):
        old.unlink()
    volumes = []
    with subprocess.Popen(['tar', '-C', str(root.parent), '-cf', '-', root.name],
                          stdout=subprocess.PIPE) as source:
        with subprocess.Popen(['zstd', '-q', '-9', '-T4', '-c'], stdin=source.stdout,
                              stdout=subprocess.PIPE) as encoder:
            source.stdout.close()
            while chunk := encoder.stdout.read(min(volume_bytes, 1024**2)):
                volume = Path(f'{prefix}.{len(volumes) + 1:03d}')
                with volume.open('wb') as stream:
                    stream.write(chunk)
                    remaining = volume_bytes - len(chunk)
                    while remaining:
                        chunk = encoder.stdout.read(min(remaining, 1024**2))
                        if not chunk:
                            break
                        stream.write(chunk)
                        remaining -= len(chunk)
                volumes.append(volume)
            if encoder.wait() or source.wait() or not volumes:
                raise RuntimeError('Cannot create the zstd archive')
    with read_archive(volumes) as archive:
        for member in archive:
            if member.isfile():
                with archive.extractfile(member) as file:
                    while file.read(1024**2):
                        pass
    return volumes
