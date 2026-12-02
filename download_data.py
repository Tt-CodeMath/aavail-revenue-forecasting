"""Download the 26 source files from an immutable official repository commit."""
import hashlib
import json
from pathlib import Path
from urllib.request import urlopen

COMMIT = "fd6182c4458bccb56024047a1a85f506a90caf98"
BASE = f"https://raw.githubusercontent.com/aavail/ai-workflow-capstone/{COMMIT}"


def main():
    manifest = []
    for split, months in [("cs-train", [(2017, 11), (2017, 12)] +
            [(2018, m) for m in range(1, 13)] + [(2019, m) for m in range(1, 8)]),
            ("cs-production", [(2019, m) for m in range(8, 13)])]:
        folder = Path("data") / split
        folder.mkdir(parents=True, exist_ok=True)
        for year, month in months:
            name = f"invoices-{year}-{month:02d}.json"
            with urlopen(f"{BASE}/{split}/{name}", timeout=120) as response:
                raw = response.read()
            json.loads(raw)  # Reject an unexpected response before writing.
            (folder / name).write_bytes(raw)
            manifest.append({"split": split, "file": name, "sha256": hashlib.sha256(raw).hexdigest()})
            print(f"Downloaded {split}/{name}", flush=True)
    Path("data/download-manifest.json").write_text(json.dumps({"commit": COMMIT, "files": manifest}, indent=2))


if __name__ == "__main__":
    main()
