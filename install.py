"""Create an isolated environment and install the exact tested dependencies."""
import json
import os
from pathlib import Path
import struct
import subprocess
import sys
import venv

ROOT = Path(__file__).resolve().parent


def check_python():
    if sys.platform != 'win32' or sys.version_info[:2] != (3, 14) or struct.calcsize('P') != 8:
        raise SystemExit('Install CPython 3.14 for Windows x64, then run install.cmd again.')
    if len(str(ROOT))>120:
        raise SystemExit('This Windows extraction path is too long for native Python dependencies. Extract the ZIP to a short path such as C:\\Real-Time-Adaptive-Deep-WiFi-Receiver, then run install.cmd there.')


def create_environment():
    environment = ROOT/'.venv'
    if not (environment/'pyvenv.cfg').exists():
        venv.EnvBuilder(with_pip=True, system_site_packages=False).create(environment)
    configuration=(environment/'pyvenv.cfg').read_text()
    if 'include-system-site-packages = false' not in configuration:
        raise SystemExit('The existing .venv shares system packages. Use a fresh ZIP extraction.')
    return environment/'Scripts/python.exe'


def install_packages(python):
    env=dict(os.environ, PYTHONNOUSERSITE='1', PYTHONPATH='')
    command=[str(python), '-m', 'pip']
    subprocess.run(command+['install','--disable-pip-version-check','--only-binary=:all:',
                           '-r',str(ROOT/'requirements-tested.txt')],cwd=ROOT,env=env,check=True)
    subprocess.run(command+['check'],cwd=ROOT,env=env,check=True)


def main():
    check_python()
    print('1/2 Creating an isolated Python environment...',flush=True)
    python=create_environment()
    print('2/2 Installing the tested dependencies...',flush=True)
    install_packages(python)
    output=ROOT/'generated'
    output.mkdir(exist_ok=True)
    (output/'installation.json').write_text(json.dumps(dict(python=str(python),
        system_packages_shared=False,dependencies_installed=True),indent=2))
    print('Installation complete. Next: verify.cmd. Optional: rebuild_figures.cmd to redraw saved plots.')


if __name__=='__main__':main()
