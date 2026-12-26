import os
import subprocess
import sys

import pytest

SCRIPTS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts")
sys.path.insert(0, SCRIPTS)


@pytest.fixture
def run_script():
    def run(name, *args, cwd=None):
        return subprocess.run([sys.executable, os.path.join(SCRIPTS, name), *map(str, args)],
                              capture_output=True, text=True, cwd=cwd)
    return run
