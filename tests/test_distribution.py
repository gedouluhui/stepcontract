from pathlib import Path
import unittest


ROOT = Path(__file__).resolve().parents[1]


class DistributionContractTests(unittest.TestCase):
    def test_source_archive_declares_public_docs_tests_and_checkers(self):
        manifest = (ROOT / 'MANIFEST.in').read_text(encoding='utf-8')
        for name in ('README.md', 'README.zh-CN.md', 'LICENSE', 'CONTRIBUTING.md',
                     'CHANGELOG.md', 'SECURITY.md', 'CODE_OF_CONDUCT.md',
                     'docs/IMPLEMENTATION.md', 'docs/verification.json',
                     'scripts/check_docs.py', 'scripts/check_distribution.py'):
            with self.subTest(name=name):
                self.assertIn(name, manifest)
        self.assertIn('recursive-include tests *.py', manifest)
        self.assertIn('recursive-include examples *.py', manifest)

    def test_distribution_checker_is_real_and_ci_runs_it_after_both_builds(self):
        checker = ROOT / 'scripts/check_distribution.py'
        self.assertTrue(checker.is_file())
        text = checker.read_text(encoding='utf-8')
        self.assertIn('tarfile', text)
        self.assertIn('zipfile', text)
        self.assertIn('venv', text)
        workflow = (ROOT / '.github/workflows/ci.yml').read_text(encoding='utf-8')
        self.assertIn('python -m build\n', workflow)
        self.assertIn('python scripts/check_distribution.py', workflow)


if __name__ == '__main__':
    unittest.main()
