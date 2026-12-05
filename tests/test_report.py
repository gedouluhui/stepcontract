import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import stepcontract.report as report_module

NEW_REPORT = {
    'status': 'PASS',
    'scope': 'new-release',
    'events': [],
    'parameters': [],
    'findings': [],
    'summary': {},
}
NEW_JSON = '''{
  "status": "PASS",
  "scope": "new-release",
  "events": [],
  "parameters": [],
  "findings": [],
  "summary": {}
}'''
OLD_JSON = b'old-json\n'
OLD_HTML = b'old-html\n'


class ReportPublicationTests(unittest.TestCase):
    def assert_pair_state(self, json_path, html_path, expected):
        if expected == 'neither':
            self.assertFalse(json_path.exists())
            self.assertFalse(html_path.exists())
        elif expected == 'old':
            self.assertEqual(json_path.read_bytes(), OLD_JSON)
            self.assertEqual(html_path.read_bytes(), OLD_HTML)
        elif expected == 'new':
            self.assertEqual(json_path.read_bytes(), NEW_JSON.encode('utf-8'))
            html = html_path.read_bytes()
            self.assertIn(b'new-release', html)
            self.assertNotIn(b'old-release', html)
        else:
            self.fail(f'unknown pair state: {expected}')

    def test_second_publication_failure_restores_old_pair(self):
        with tempfile.TemporaryDirectory() as tmp:
            json_path = Path(tmp) / 'report.json'
            html_path = Path(tmp) / 'report.html'
            json_path.write_bytes(OLD_JSON)
            html_path.write_bytes(OLD_HTML)
            real_replace = os.replace
            replacements = 0

            def fail_second_publication(source, destination):
                nonlocal replacements
                replacements += 1
                if replacements == 2:
                    raise OSError('injected HTML publication failure')
                return real_replace(source, destination)

            with mock.patch.object(report_module.os, 'replace', side_effect=fail_second_publication):
                with self.assertRaisesRegex(OSError, 'injected HTML publication failure'):
                    report_module.write_reports(NEW_REPORT, json_path, html_path)

            self.assert_pair_state(json_path, html_path, 'old')
            self.assertEqual(sorted(p.name for p in Path(tmp).iterdir()),
                             ['report.html', 'report.json'])

    def test_second_publication_failure_removes_new_pair(self):
        with tempfile.TemporaryDirectory() as tmp:
            json_path = Path(tmp) / 'report.json'
            html_path = Path(tmp) / 'report.html'
            real_replace = os.replace
            replacements = 0

            def fail_second_publication(source, destination):
                nonlocal replacements
                replacements += 1
                if replacements == 2:
                    raise OSError('injected HTML publication failure')
                return real_replace(source, destination)

            with mock.patch.object(report_module.os, 'replace', side_effect=fail_second_publication):
                with self.assertRaisesRegex(OSError, 'injected HTML publication failure'):
                    report_module.write_reports(NEW_REPORT, json_path, html_path)

            self.assert_pair_state(json_path, html_path, 'neither')
            self.assertEqual(list(Path(tmp).iterdir()), [])

    def test_second_staging_failure_never_publishes_a_partial_pair(self):
        for existing in (False, True):
            with self.subTest(existing=existing), tempfile.TemporaryDirectory() as tmp:
                json_path = Path(tmp) / 'report.json'
                html_path = Path(tmp) / 'report.html'
                if existing:
                    json_path.write_bytes(OLD_JSON)
                    html_path.write_bytes(OLD_HTML)
                real_mkstemp = report_module.tempfile.mkstemp
                attempts = 0

                def fail_second_stage(*args, _real=real_mkstemp, **kwargs):
                    nonlocal attempts
                    attempts += 1
                    if attempts == 2:
                        raise OSError('injected second staging failure')
                    return _real(*args, **kwargs)

                with mock.patch.object(report_module.tempfile, 'mkstemp', side_effect=fail_second_stage):
                    with self.assertRaisesRegex(OSError, 'injected second staging failure'):
                        report_module.write_reports(NEW_REPORT, json_path, html_path)

                self.assert_pair_state(json_path, html_path, 'old' if existing else 'neither')
                self.assertEqual(len(list(Path(tmp).iterdir())), 2 if existing else 0)

    def test_rollback_failure_retains_named_recovery_backups(self):
        with tempfile.TemporaryDirectory() as tmp:
            json_path = Path(tmp) / 'report.json'
            html_path = Path(tmp) / 'report.html'
            json_path.write_bytes(OLD_JSON)
            html_path.write_bytes(OLD_HTML)
            real_replace = os.replace
            publication_failed = False

            def fail_publication_and_json_rollback(source, destination):
                nonlocal publication_failed
                target = Path(destination)
                if target == html_path and not publication_failed:
                    publication_failed = True
                    raise OSError('injected HTML publication failure')
                if target == json_path and publication_failed:
                    raise OSError('injected JSON rollback failure')
                return real_replace(source, destination)

            with mock.patch.object(report_module.os, 'replace',
                                   side_effect=fail_publication_and_json_rollback):
                with self.assertRaises(OSError) as raised:
                    report_module.write_reports(NEW_REPORT, json_path, html_path)

            backups = list(Path(tmp).glob('report.*.stepcontract-backup-*'))
            self.assertEqual(len(backups), 2)
            self.assertEqual({p.read_bytes() for p in backups}, {OLD_JSON, OLD_HTML})
            for backup in backups:
                self.assertIn(str(backup), str(raised.exception))

    def test_new_destination_rollback_failure_retains_recovery_copy(self):
        with tempfile.TemporaryDirectory() as tmp:
            json_path = Path(tmp) / 'report.json'
            html_path = Path(tmp) / 'report.html'
            real_replace = os.replace
            real_unlink = Path.unlink
            publication_failed = False

            def fail_html_publication(source, destination):
                nonlocal publication_failed
                if Path(destination) == html_path:
                    publication_failed = True
                    raise OSError('injected HTML publication failure')
                return real_replace(source, destination)

            def fail_new_json_rollback(path, *args, **kwargs):
                if publication_failed and path == json_path:
                    raise OSError('injected new JSON rollback failure')
                return real_unlink(path, *args, **kwargs)

            with mock.patch.object(report_module.os, 'replace', side_effect=fail_html_publication), \
                    mock.patch.object(Path, 'unlink', fail_new_json_rollback):
                with self.assertRaises(OSError) as raised:
                    report_module.write_reports(NEW_REPORT, json_path, html_path)

            backups = list(Path(tmp).glob('report.*.stepcontract-backup-*'))
            self.assertEqual(len(backups), 1)
            self.assertEqual(backups[0].read_bytes(), NEW_JSON.encode('utf-8'))
            self.assertIn(str(backups[0]), str(raised.exception))
            self.assertEqual(json_path.read_bytes(), NEW_JSON.encode('utf-8'))
            self.assertFalse(html_path.exists())

    def test_success_replaces_existing_pair_without_temporary_artifacts(self):
        with tempfile.TemporaryDirectory() as tmp:
            json_path = Path(tmp) / 'report.json'
            html_path = Path(tmp) / 'report.html'
            json_path.write_bytes(OLD_JSON)
            html_path.write_bytes(OLD_HTML)

            text = report_module.write_reports(NEW_REPORT, json_path, html_path)

            self.assertEqual(text, NEW_JSON)
            self.assert_pair_state(json_path, html_path, 'new')
            self.assertEqual(sorted(p.name for p in Path(tmp).iterdir()),
                             ['report.html', 'report.json'])


if __name__ == '__main__':
    unittest.main()
