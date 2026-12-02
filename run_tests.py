"""One command, one exit status; fixtures live only in pytest temporary paths."""
import subprocess
import sys

if __name__ == "__main__":
    raise SystemExit(subprocess.call([sys.executable, "-m", "pytest", "tests", "-v", *sys.argv[1:]]))
