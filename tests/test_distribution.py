import unittest
from pathlib import Path

try:
    import tomllib
except ImportError:
    import tomli as tomllib


ROOT = Path(__file__).resolve().parents[1]


class DistributionContractTests(unittest.TestCase):
    def test_release_metadata_runtime_and_install_docs_match_current_version(self):
        project = tomllib.loads((ROOT / 'pyproject.toml').read_text(encoding='utf-8'))['project']
        version = project['version']
        import stepcontract
        self.assertEqual(stepcontract.__version__, version)
        self.assertEqual(project['urls']['Homepage'],
                         f'https://github.com/gedouluhui/stepcontract/releases/tag/v{version}')
        command = ('python -m pip install "https://github.com/gedouluhui/stepcontract/'
                   f'releases/download/v{version}/stepcontract-{version}-py3-none-any.whl"')
        for name in ('README.md', 'README.zh-CN.md'):
            with self.subTest(name=name):
                text = (ROOT / name).read_text(encoding='utf-8')
                self.assertIn(command, text)
                self.assertIn('python -m pip install .', text)
        changelog = (ROOT / 'CHANGELOG.md').read_text(encoding='utf-8')
        self.assertIn('## Unreleased', changelog)
        self.assertIn(f'## {version} — 2026-11-30', changelog)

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
