"""Tracked examples must run from a source checkout with real evidence."""
import json
import os
from pathlib import Path
import subprocess
import sys
import unittest


ROOT = Path(__file__).resolve().parents[1]


class ExampleTests(unittest.TestCase):
    def run_example(self, name, expected_events):
        environment = os.environ.copy()
        source = str(ROOT / 'src')
        environment['PYTHONPATH'] = source + os.pathsep + environment.get('PYTHONPATH', '')
        result = subprocess.run(
            [sys.executable, str(ROOT / 'examples' / name)],
            cwd=ROOT,
            env=environment,
            capture_output=True,
            text=True,
            encoding='utf-8',
            timeout=60,
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        report = json.loads(result.stdout)
        self.assertEqual(report['status'], 'PASS')
        self.assertEqual([event['kind'] for event in report['events']], expected_events)
        self.assertEqual(report['summary']['completed_steps'], 1)
        return report

    def test_freezing_example_runs(self):
        report = self.run_example('freezing.py', ['zero_grad', 'backward', 'step'])
        frozen = next(parameter for parameter in report['parameters'] if '0.weight' in parameter['names'])
        self.assertFalse(frozen['requires_grad'])
        self.assertFalse(frozen['changed_last_step'])

    def test_accumulation_example_runs(self):
        self.run_example('accumulation.py', ['zero_grad', 'backward', 'backward', 'step'])


if __name__ == '__main__':
    unittest.main()
