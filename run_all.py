"""Run the whole project in order. Takes about two minutes on a laptop CPU."""
import subprocess
import sys
from pathlib import Path

root = Path(__file__).resolve().parent
for script in sorted((root / "scripts").glob("0*.py")):
    print(f"\n=== {script.name} ===", flush=True)
    subprocess.run([sys.executable, str(script)], check=True, cwd=root)
