"""Free disk space as overnight runs finish.

* A run that printed "Finished" loses last.pth (optimizer state only needed to resume).
* Once no watched run is alive, only the KEEP best model.pth files by validation score
  stay; the other finished runs lose model.pth. Crashed runs keep their files so they
  can be resumed or inspected.
"""
import argparse
import json
import os
import time
from pathlib import Path


def alive(run):
    try:
        pid = int((run / "active.pid").read_text())
    except (OSError, ValueError):
        return False
    return Path(f"/proc/{pid}").exists()


def finished(run):
    log = run / "train.log"
    return log.is_file() and "Finished segformer-ma" in log.read_text(errors="ignore")


def best_score(run):
    try:
        return max(row["score"] for row in json.loads((run / "history.json").read_text()))
    except (OSError, ValueError):
        return float("-inf")


def remove(path, log):
    if path.exists():
        size = path.stat().st_size / 2**20
        path.unlink()
        log(f"removed {path} ({size:.0f} MiB)")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="+", type=Path)
    parser.add_argument("--keep", type=int, default=3)
    parser.add_argument("--interval", type=int, default=300)
    args = parser.parse_args()

    def log(message):
        print(time.strftime("%H:%M:%S"), message, flush=True)

    log("watching " + ", ".join(run.name for run in args.runs))
    while True:
        for run in args.runs:
            if finished(run) and not alive(run):
                remove(run / "last.pth", log)
        if not any(alive(run) for run in args.runs):
            break
        time.sleep(args.interval)

    done = sorted((run for run in args.runs if finished(run)), key=best_score, reverse=True)
    for rank, run in enumerate(done):
        log(f"{rank + 1}. {best_score(run):.5f} {run.name}")
        if rank >= args.keep:
            remove(run / "model.pth", log)
    for run in args.runs:
        if not finished(run):
            log(f"{run.name} did not finish; kept its checkpoints")
    log("done")


if __name__ == "__main__":
    os.nice(5)
    main()
