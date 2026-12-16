"""Release checks work on exported source trees as well as Git checkouts."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from zipfile import ZipFile

from package_check import audit, verify_archive


class PackageTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.source = self.root / 'form_warp'
        self.source.mkdir()
        (self.source / 'blender_manifest.toml').write_text(
            'id="form_warp"\nname="Form Warp"\nversion="1.2.3"\n')
        (self.source / '__init__.py').write_text('# Form Warp\n')

    def test_rejects_retired_names_in_paths_text_and_code(self):
        self.assertEqual(audit(self.root), [])
        for sep in ('', '_', ' ', '-', '\n'):
            with self.subTest(separator=sep):
                prefix = 'Space'
                name = sep.join((prefix, 'Warp'))
                doc = self.root / 'guide.md'
                doc.write_text(name)
                self.assertTrue(audit(self.root))
                doc.unlink()
                path = self.root / (name.lower() + '.py')
                path.touch()
                self.assertTrue(audit(self.root))
                path.unlink()

    def test_rejects_wrong_identity_and_stale_documentation(self):
        (self.root / 'guide.md').write_text('Download form-warp-1.2.2.zip')
        self.assertTrue(audit(self.root))
        (self.root / 'guide.md').write_text('Download form-warp-1.2.3.zip')
        self.assertEqual(audit(self.root), [])
        (self.source / 'blender_manifest.toml').write_text(
            'id="another"\nname="Form Warp"\nversion="1.2.3"\n')
        self.assertTrue(audit(self.root))

    def test_rejects_extra_missing_or_modified_zip_files(self):
        archive = self.root / 'form-warp-1.2.3.zip'
        for fault in ('extra', 'missing', 'modified', None):
            with self.subTest(fault=fault):
                with ZipFile(archive, 'w') as z:
                    z.write(self.source / 'blender_manifest.toml', 'blender_manifest.toml')
                    if fault == 'extra':
                        z.writestr('extra.txt', 'untracked')
                    if fault == 'modified':
                        z.writestr('__init__.py', 'changed')
                    elif fault != 'missing':
                        z.write(self.source / '__init__.py', '__init__.py')
                if fault:
                    with self.assertRaises(ValueError):
                        verify_archive(self.root, archive)
                else:
                    verify_archive(self.root, archive)
