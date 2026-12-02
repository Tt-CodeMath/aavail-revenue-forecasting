"""Build, test and smoke-test a disposable Docker container; save actual output."""
import json
from pathlib import Path
import subprocess
import time

import requests


def command(arguments, evidence):
    result = subprocess.run(arguments, capture_output=True, text=True, encoding="utf-8", errors="replace")
    Path(evidence).write_text(result.stdout + result.stderr, encoding="utf-8")
    result.check_returncode()
    return result.stdout.strip()


def main():
    command(["docker", "build", "-t", "aavail-api:capstone", "."], "reports/docker-build.txt")
    command(["docker", "run", "--rm", "aavail-api:capstone", "python", "run_tests.py"], "reports/docker-tests.txt")
    container = command(["docker", "run", "-d", "--rm", "-p", "127.0.0.1::5000", "aavail-api:capstone"], "reports/container-id.txt")
    try:
        info = json.loads(subprocess.check_output(["docker", "inspect", container], text=True))[0]
        port = info["NetworkSettings"]["Ports"]["5000/tcp"][0]["HostPort"]
        url = f"http://127.0.0.1:{port}"
        for attempt in range(30):
            try:
                health = requests.get(url + "/health", timeout=2)
                health.raise_for_status()
                break
            except requests.RequestException:
                if attempt == 29:
                    raise
                time.sleep(1)
        evidence = {"image_id": info["Image"], "health": health.json(), "predictions": []}
        for country in ["all", "United Kingdom", "Germany"]:
            response = requests.post(url + "/predict", json={"country": country, "date": "2019-08-01"}, timeout=30)
            response.raise_for_status()
            evidence["predictions"].append(response.json())
        response = requests.post(url + "/train", json={}, timeout=120)
        response.raise_for_status()
        evidence["training_cutoff"] = response.json()["cutoff"]
        response = requests.get(url + "/logfile?type=predictions", timeout=10)
        response.raise_for_status()
        evidence["prediction_log_lines"] = len(response.text.splitlines())
        Path("reports/docker-smoke.json").write_text(json.dumps(evidence, indent=2))
        print(json.dumps(evidence, indent=2))
    finally:
        subprocess.run(["docker", "stop", container], check=True, capture_output=True)


if __name__ == "__main__":
    main()
