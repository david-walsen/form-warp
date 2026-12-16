"""Build and validate the installable ZIP with Blender and Python 3.11+."""
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

from package_check import ROOT, audit, installer, verify_archive


def main():
    errors = audit()
    if errors:
        raise SystemExit('\n'.join(errors))
    dist = ROOT / 'dist'
    dist.mkdir(exist_ok=True)
    blender = [os.environ.get('BLENDER', 'blender'), '--factory-startup', '--command', 'extension']
    with TemporaryDirectory(dir=dist) as work:
        candidate = Path(work) / installer(ROOT)
        subprocess.run([*blender, 'build', '--source-dir', ROOT / 'form_warp',
                        '--output-filepath', candidate], check=True)
        subprocess.run([*blender, 'validate', candidate], check=True)
        verify_archive(ROOT, candidate)
        print(candidate.replace(dist / candidate.name))


if __name__ == '__main__':
    main()
