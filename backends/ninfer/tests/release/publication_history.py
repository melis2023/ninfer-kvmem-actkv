"""Git revisions for the native and container publication fixtures."""
from pathlib import Path
import subprocess


def publication_history(root: Path):
    def git(*args):
        return subprocess.check_output(['git', *args], cwd=root, text=True).strip()

    git('init', '-q')
    git('config', 'user.name', 'Release test')
    git('config', 'user.email', 'test@example.invalid')
    git('remote', 'add', 'origin', str(root))
    tips = []
    for path in ('LICENSE', 'guide.md', 'configs/launch.json'):
        file = root / path
        file.parent.mkdir(exist_ok=True)
        file.write_text('fixture')
        git('add', path)
        git('commit', '-qm', path)
        tips.append(git('rev-parse', 'HEAD'))
    return tips
