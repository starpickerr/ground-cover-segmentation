"""One-shot scoring queue for prespecified course experiments (CPU only)."""
import argparse
import fcntl
import json
import subprocess
import sys
import time
from datetime import datetime

from . import COURSE_EXPERIMENT, ROOT
from .kaggle_submission import sha256

RUNS = {"unet-multiscale": "m", "unet-multiscale-geometry": "mg", "unet-geometry": "g"}


def log(message):
    print(f"{datetime.now().astimezone().isoformat(timespec='seconds')} {message}", flush=True)


def ready(run, components):
    info = run / "real_test/inference.json"
    if not info.exists():  # Inference publishes the directory atomically.
        return False
    metrics = json.loads((run / "metrics.json").read_text())
    config = json.loads((run / "config.json").read_text())
    inference = json.loads(info.read_text())
    epochs = metrics["epochs"]
    if (config["experiment"] != COURSE_EXPERIMENT or config.get("components") != components
            or config != metrics["setup"] or config != inference["model_setup"]
            or [e["epoch"] for e in epochs] != list(range(1, 26)) or config["epochs"] != 25
            or inference["split"] != "real_test" or inference["rle_order"] != "C"):
        raise ValueError(f"{run.name}: unexpected configuration, incomplete training or mismatched inference")
    best = max(epochs, key=lambda e: e["synthetic_validation"]["mean_dice"])
    if inference["checkpoint_epoch"] != best["epoch"]:
        raise ValueError(f"{run.name}: predictions are not from the prespecified best checkpoint")
    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--style-control", action="store_true", help="Score the separate A+S study only")
    args = parser.parse_args()
    scratch = ROOT / "runs/scratch"
    study = scratch / ("style-study-v1" if args.style_control else "main-ablation-v1")
    # Share the already-scored baseline's digest ledger; keep all scores in one CSV.
    ledger = scratch / "boundary-study-v1/submission_checks"
    with (study / ".score-queue.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        pending = {"unet-style": "s"} if args.style_control else dict(RUNS)
        retry_at = {}
        log("Waiting for completed real_test exports: " + ", ".join(pending))
        while pending:
            for name, components in list(pending.items()):
                run = study / name
                if time.monotonic() < retry_at.get(name, 0) or not ready(run, components):
                    continue
                csv = run / "real_test/submission.csv"
                path = ledger / (sha256(csv) + ".json")
                record = json.loads(path.read_text()) if path.exists() else {}
                action = "status" if record.get("requested_at") or record.get("submission_id") else "submit"
                log(f"{name}: {action}")
                cmd = [sys.executable, "-m", "groundcover.kaggle_submission", action, "--csv", str(csv),
                       "--config", str(run / "config.json"), "--ledger", str(ledger),
                       "--rle-order", "C", "--wait-seconds", "30"]
                with (run / "kaggle-score.log").open("a") as output:
                    rc = subprocess.run(cmd, stdout=output, stderr=subprocess.STDOUT).returncode
                record = json.loads(path.read_text()) if path.exists() else {}
                status = str(record.get("status", "")).rsplit(".", 1)[-1].lower()
                if rc == 0 and status == "complete" and record.get("public_score") not in (None, ""):
                    log(f"{name}: ID={record['submission_id']} public={record['public_score']} "
                        f"private={record.get('private_score')}")
                    del pending[name]
                elif status in {"error", "failed", "cancelled", "canceled"}:
                    log(f"{name}: Kaggle terminal status {status}; not resubmitting")
                    del pending[name]
                else:
                    log(f"{name}: status={status or 'unavailable'}; retrying in five minutes")
                    retry_at[name] = time.monotonic() + 300
            if pending:
                time.sleep(30)
        log("Queue finished. Results: " + str(ledger / "experiment_scores.csv"))


if __name__ == "__main__":
    main()
