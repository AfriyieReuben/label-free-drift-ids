"""Run every step in order. Set DATA_DIR and OUT_DIR if you are not on Kaggle."""
import subprocess
import sys
from pathlib import Path

for script in sorted((Path(__file__).parent / 'src').glob('0*.py')):
    print('\n=== ' + script.name, flush=True)
    subprocess.run([sys.executable, str(script)], check=True)
