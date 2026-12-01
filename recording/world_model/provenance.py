"""Hash the complete maintained source tree for training and evaluation."""
from pathlib import Path
import hashlib

ROOT = Path(__file__).resolve().parents[1]


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(8 * 1024**2), b''):
            digest.update(chunk)
    return digest.hexdigest()


def sources(config):
    paths = {*ROOT.glob('*.py'), Path(config).resolve()}
    for directory in ('world_model', 'multiview', 'grasp', 'scripts'):
        paths.update((ROOT / directory).glob('*.py'))
    paths.update((ROOT / 'scripts').glob('*.sh'))
    return sorted(paths)
