"""Write the clean-validation 2×2 comparison; never select using the test scores."""
import argparse
import csv
import json
from pathlib import Path


def report(scratch, output):
    study = scratch / "main-ablation-v1"
    runs = {
        "A": scratch / "boundary-study-v1/unet-baseline",
        "M": study / "unet-multiscale",
        "G": study / "unet-geometry",
        "MG": study / "unet-multiscale-geometry",
    }
    scores = {}
    rows = []
    for label, run in runs.items():
        path = run / "metrics.json"
        if not path.exists():
            rows.append([label, "pending", "", "", ""])
            continue
        data = json.loads(path.read_text())
        epochs = data["epochs"]
        if len(epochs) != data["setup"]["epochs"]:
            rows.append([label, f"{len(epochs)}/{data['setup']['epochs']}", "", "", ""])
            continue
        best = max(epochs, key=lambda row: row["synthetic_validation"]["mean_dice"])
        val = best["synthetic_validation"]
        scores[label] = (val["mean_dice"], val["mean_boundary_iou"])
        rows.append([label, "complete", best["epoch"], *scores[label]])
    if len(scores) == 4:
        for name, pos, neg in (("M on A", "M", "A"), ("M with G", "MG", "G"),
                               ("G on A", "G", "A"), ("G with M", "MG", "M")):
            rows.append([name, "delta", "", *(a-b for a, b in zip(scores[pos], scores[neg]))])
        interaction = [mg-m-g+a for mg, m, g, a in zip(*(scores[k] for k in ("MG", "M", "G", "A")))]
        rows.append(["interaction", "delta", "", *interaction])
    tmp = output.with_suffix(".tmp")
    with tmp.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["configuration_or_contrast", "status", "best_epoch", "synthetic_mean_dice",
                         "synthetic_mean_boundary_iou_2px"])
        writer.writerows(rows)
    tmp.replace(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scratch", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    report(args.scratch, args.output)
