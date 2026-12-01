"""Run each analysis step using the active Python interpreter."""

from pathlib import Path
import subprocess
import sys

SOURCE_DIR = Path(__file__).resolve().parent / "src"


def run_step(script, arguments):
    """Inherit the runner's environment and stop if a step fails."""
    path = SOURCE_DIR / script
    print(f"Running {path.name}", flush=True)
    subprocess.run([sys.executable, str(path), *map(str, arguments)], check=True)
