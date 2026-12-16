"""Validate the repository and the installer against the extension manifest."""
from pathlib import Path
import re
import subprocess
import tomllib
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
RETIRED = re.compile(rb'space[\W_]*warp|form[\W_]*tools', re.I)
INSTALLER = re.compile(rb'form-warp-\d[\w.-]*\.zip')


def files(root: Path):
    if (root / '.git').exists():
        names = subprocess.check_output(['git', 'ls-files', '-z', '--cached'], cwd=root)
        for name in names.split(b'\0'):
            if name:
                yield root / name.decode()
    else:
        # The pre-push hook checks a git archive without repository metadata.
        for path in root.rglob('*'):
            if path.is_file() and not {'__pycache__', '.venv', '.ruff_cache', 'dist'}.intersection(
                    path.relative_to(root).parts):
                yield path


def installer(root: Path) -> str:
    manifest = tomllib.loads((root / 'form_warp/blender_manifest.toml').read_text(encoding='utf-8'))
    if manifest['id'] != 'form_warp' or manifest['name'] != 'Form Warp':
        raise ValueError('Expected the Form Warp extension with package ID form_warp')
    version = manifest['version']
    if not re.fullmatch(r'\d[\w.-]*', version):
        raise ValueError('Invalid manifest version')
    return f'form-warp-{version}.zip'


def audit(root: Path = ROOT) -> list[str]:
    try:
        expected = installer(root).encode()
    except (OSError, KeyError, ValueError) as exc:
        return [f'Invalid package identity or manifest: {exc}']
    errors = []
    for path in files(root):
        name = path.relative_to(root).as_posix()
        if path.is_symlink() or not path.is_file():
            errors.append(f'{name}: expected a regular file')
            continue
        data = path.read_bytes()
        if RETIRED.search(name.encode()) or RETIRED.search(data):
            errors.append(f'{name}: retired project name in path or content')
        if path.suffix == '.md' and path.name != 'CHANGELOG.md':
            for link in INSTALLER.findall(data):
                if link != expected:
                    errors.append(f'{name}: expected installer {expected.decode()}')
    return errors


def verify_archive(root: Path, archive: Path) -> None:
    if archive.name != installer(root):
        raise ValueError('Installer filename does not match the manifest')
    source = root / 'form_warp'
    expected = {p.relative_to(source).as_posix(): p for p in files(root) if p.is_relative_to(source)}
    with ZipFile(archive) as package:
        if sorted(package.namelist()) != sorted(expected):
            raise ValueError('Installer entries differ from the extension source')
        for name, path in expected.items():
            if package.read(name) != path.read_bytes():
                raise ValueError(f'{name} differs from the extension source')
