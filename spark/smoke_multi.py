"""Run from the repo root after building the release curriculum binary."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import tempfile


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--devices", default="0,1")
    args = parser.parse_args()
    ids = args.devices.split(",")
    if len(ids) != 2 or ids[0] == ids[1]:
        parser.error("supply two distinct visible CUDA ordinals")

    exe = Path(__file__).parent / "target" / "release" / "curriculum"
    if os.name == "nt":
        exe = exe.with_suffix(".exe")
    with tempfile.TemporaryDirectory(prefix="spark-smoke-") as directory:
        command = [exe, "--synthetic", "--output", directory]

        def run(devices, *options):
            subprocess.run([*command, "--devices", devices, *options], check=True)
            manifests = Path(directory).glob("step-*/manifest.json")
            return json.loads(max(manifests).read_text(encoding="utf-8"))

        first = run(args.devices, "--max-steps", "2")
        assert first["next"]["step"] == 2 and first["depth_updates"] == 6
        last = run(args.devices, "--resume")
        assert last["next"]["step"] == 4 and last["depth_updates"] == 11
        assert run(ids[0], "--eval-only") == last
        print("Dual 2K and 4K, resume, single 8K, dual 2K and evaluation passed.")


if __name__ == "__main__":
    main()
