"""Only temporary archives and manifests are written by these tests."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import long_inputs as li


class InputGuardTest(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.options = dict(root=self.root, records=self.root/'receipts')
        self.jobs = [(12908,'stable'), (12908,'change')]
        for job in self.jobs:
            for path in li.inputs(*job, self.root):
                path.parent.mkdir(exist_ok=True, parents=True)
                path.write_bytes(b'same')

    def test_each_file_and_renamed_equal_bytes(self):
        with self.assertRaises(FileNotFoundError):
            li.guard(self.jobs, **self.options)
        expected = li.guard(self.jobs, capture=True, **self.options)
        self.assertNotEqual(*expected.values())
        self.assertEqual(expected, li.guard(self.jobs, **self.options))
        paths = list(li.inputs(*self.jobs[0], self.root))
        self.assertEqual(len([p for p in paths if p.name == 'stable-12908.npz']), 8)
        for path in paths:
            with self.subTest(file=path):
                path.write_bytes(b'different')
                with self.assertRaises(ValueError):
                    li.guard(self.jobs, capture=True, **self.options)
                path.write_bytes(b'same')
        self.assertEqual(expected, li.guard(self.jobs, **self.options))

    def test_unrelated_edits_and_missing_archive(self):
        li.guard(self.jobs, capture=True, **self.options)
        for filename in ('test_visits.py','e_analysis.py','display.html'):
            (self.root/'recognize'/filename).write_text('edit')
        li.guard(self.jobs, **self.options)
        next(li.inputs(*self.jobs[0], self.root)).unlink()
        with self.assertRaises(FileNotFoundError):
            li.guard(self.jobs, **self.options)
        li.guard(self.jobs[1:], **self.options)
