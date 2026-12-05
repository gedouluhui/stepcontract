"""Verify StepContract wheel/sdist contents and run the installed demo."""
import hashlib
import json
import os
import posixpath
import re
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path, PurePosixPath

try:
    import tomllib
except ImportError:
    import tomli as tomllib
import zipfile
from urllib.parse import unquote, urlsplit

ROOT = Path(__file__).resolve().parents[1]
REQUIRED = {
    'README.md', 'README.zh-CN.md', 'LICENSE', 'CONTRIBUTING.md', 'CHANGELOG.md',
    'SECURITY.md', 'CODE_OF_CONDUCT.md', 'docs/IMPLEMENTATION.md',
    'docs/verification.json', 'scripts/check_docs.py', 'scripts/check_distribution.py',
    'tests/test_audit.py', 'tests/test_cli.py', 'tests/test_event_evidence.py',
    'tests/test_run_step.py', 'tests/test_examples.py', 'tests/test_distribution.py',
    'examples/freezing.py', 'examples/accumulation.py',
}


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def run(command, cwd):
    result = subprocess.run(command, cwd=cwd, capture_output=True, text=True,
                            encoding='utf-8', errors='replace', timeout=180)
    require(result.returncode == 0, result.stdout + result.stderr)
    return result.stdout


def check_sdist(path, version):
    with tarfile.open(path, 'r:gz') as archive:
        members = [member for member in archive.getmembers() if member.isfile()]
        require(all(member.isfile() or member.isdir() for member in archive.getmembers()),
                'sdist links and special files are not allowed')
        roots = {PurePosixPath(member.name).parts[0] for member in members}
        require(len(roots) == 1, 'sdist must have one source root')
        root = roots.pop()
        names = [member.name[len(root) + 1:] for member in members]
        require(len(names) == len(set(names)), 'duplicate sdist members')
        require(not any('..' in PurePosixPath(name).parts for name in names), 'sdist traversal')
        require(not any(part in {'.venv', 'build', 'dist', '__pycache__', '.superpowers'}
                        for name in names for part in PurePosixPath(name).parts),
                'private or generated path in sdist')
        files = dict(zip(names, members, strict=False))
        require(REQUIRED <= files.keys(), 'sdist missing: ' + ', '.join(sorted(REQUIRED - files.keys())))
        for name, member in files.items():
            if not name.endswith('.md'):
                continue
            stream = archive.extractfile(member)
            require(stream is not None, 'unreadable sdist document')
            text = stream.read().decode('utf-8')
            for target in re.findall(r'\[[^\]]*\]\(([^)\s]+)\)', text):
                url = urlsplit(target)
                if url.scheme or url.netloc or not url.path:
                    continue
                resolved = posixpath.normpath(posixpath.join(posixpath.dirname(name), unquote(url.path)))
                require(resolved in files, f'broken sdist link in {name}: {target}')


def check_wheel(path):
    with zipfile.ZipFile(path) as archive:
        members = archive.namelist()
        require(len(members) == len(set(members)), 'duplicate wheel members')
        require('stepcontract/py.typed' in members, 'wheel is missing py.typed')
        allowlist = {'stepcontract/py.typed'}
        require(all(name in allowlist or
                    (name.startswith('stepcontract/') and name.endswith('.py')) or
                    (name.startswith('stepcontract-') and '.dist-info/' in name)
                    for name in members), 'non-allowlisted wheel payload')
        require(not any('..' in name.split('/') or '__pycache__' in name or
                        name.endswith(('.pyc', '.env')) for name in members), 'forbidden wheel path')
        for source in (ROOT / 'src/stepcontract').glob('*.py'):
            require(archive.read('stepcontract/' + source.name) == source.read_bytes(),
                    'packaged source differs from checkout: ' + source.name)


def main():
    version = tomllib.loads((ROOT / 'pyproject.toml').read_text(encoding='utf-8'))['project']['version']
    wheel = ROOT / 'dist' / f'stepcontract-{version}-py3-none-any.whl'
    sdist = ROOT / 'dist' / f'stepcontract-{version}.tar.gz'
    require(wheel.is_file(), 'build the current wheel in dist')
    require(sdist.is_file(), 'build the current sdist in dist')
    require(wheel.name == f'stepcontract-{version}-py3-none-any.whl', 'wheel version mismatch')
    require(sdist.name == f'stepcontract-{version}.tar.gz', 'sdist version mismatch')
    check_wheel(wheel)
    check_sdist(sdist, version)
    with tempfile.TemporaryDirectory(prefix='stepcontract-dist-') as directory:
        temp = Path(directory)
        venv = temp / 'venv'
        run([sys.executable, '-m', 'venv', '--system-site-packages', str(venv)], temp)
        python = venv / ('Scripts/python.exe' if os.name == 'nt' else 'bin/python')
        run([str(python), '-m', 'pip', 'install', '--no-index', '--no-deps', '--force-reinstall',
             '--disable-pip-version-check', str(wheel)], temp)
        origin = run([str(python), '-I', '-c', 'import stepcontract; print(stepcontract.__file__)'], temp).strip()
        require(Path(origin).resolve().is_relative_to(venv.resolve()), 'import did not originate in installed wheel')
        report = temp / 'healthy.json'
        run([str(python), '-I', '-m', 'stepcontract', 'demo', '--case', 'healthy',
             '--json', str(report)], temp)
        require(json.loads(report.read_text(encoding='utf-8'))['status'] == 'PASS',
                'installed healthy demo did not pass')
    print(json.dumps({
        'version': version,
        'wheel': wheel.name,
        'wheel_sha256': hashlib.sha256(wheel.read_bytes()).hexdigest(),
        'sdist': sdist.name,
        'sdist_sha256': hashlib.sha256(sdist.read_bytes()).hexdigest(),
        'payload_allowlist': 'PASS',
        'source_bytes': 'MATCH',
        'sdist_public_contract': 'PASS',
        'isolated_installed_demo': 'PASS',
    }, sort_keys=True))


if __name__ == '__main__':
    main()
