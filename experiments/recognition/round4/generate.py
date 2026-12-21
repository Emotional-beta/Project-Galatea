"""Run each reserved cohort in its own Python process."""
from pathlib import Path
import sys
sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"round2"))
import cohorts

if __name__ == "__main__":
    if not __debug__ or len(sys.argv) != 2 or int(sys.argv[1]) not in (38183, 38201):
        raise ValueError("Use python -B generate.py 38183 or 38201")
    cohorts.run(int(sys.argv[1]))

