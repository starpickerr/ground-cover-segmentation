"""Validate and score predictions on Kaggle for post-deadline course evaluation."""
import argparse
import csv
import fcntl
import hashlib
import json
import shutil
import struct
import sys
import time
from contextlib import ExitStack, contextmanager
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.parse import urlsplit

import requests

from . import COURSE_EXPERIMENT, INITIALIZATION, MODELS, ROOT

URL = "https://www.kaggle.com/mcp"
COMPETITION = "ground-cover-segmentation-challenge-by-duality-ai-lunate-ai"
COURSE_REVISION = "809a459b5cdff5b73586d15b93bd26682a7d71eb"
COLUMNS = ["id", "class", "predicted"]
SCORE_FIELDS = ("submission_id", "status", "submitted_at", "public_score", "private_score")


def sha256(path):
    with path.open("rb") as stream:
        digest = hashlib.sha256()
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
        return digest.hexdigest()


def save(path, record):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def record_experiment(args, config, training_source, digest):
    config_path = args.config.resolve()
    csv_path = args.csv.resolve()
    experiment = {
        "run_id": args.run_id or config_path.parent.name,
        "experiment": config["experiment"],
        "config_path": str(config_path),
        "model_config": config,
        "training_source": training_source,
        "prediction_sha256": digest,
    }
    if args.rle_order != "F":
        experiment["rle_order"] = args.rle_order
    key = hashlib.sha256(json.dumps(experiment, sort_keys=True).encode("utf-8")).hexdigest()
    directory = args.ledger / "experiments"
    directory.mkdir(exist_ok=True)
    path = directory / f"{key}.json"
    previous = json.loads(path.read_text()) if path.exists() else {}
    experiment.update(recorded_at=previous.get("recorded_at") or datetime.now(timezone.utc).isoformat(),
                      prediction_path=previous.get("prediction_path", str(csv_path)))
    inference_path = csv_path.with_name("inference.json")
    inference = json.loads(inference_path.read_text()) if inference_path.is_file() else {}
    if "tta" in inference:
        experiment["inference_tta"] = inference["tta"]
    metrics_path = config_path.with_name("metrics.json")
    epoch = inference.get("checkpoint_epoch")
    if "local_validation" not in previous and epoch is not None and metrics_path.is_file():
        metrics = json.loads(metrics_path.read_text())
        if metrics.get("setup") == config:
            for entry in metrics["epochs"]:
                if entry["epoch"] == epoch:
                    experiment.update(checkpoint_epoch=epoch, local_validation=entry["synthetic_validation"])
                    break
    experiment = {**previous, **experiment}
    save(path, experiment)
    return path, experiment


def export_scores(ledger):
    ledger.mkdir(parents=True, exist_ok=True)
    path = ledger / "experiment_scores.csv"
    columns = ("run_id", "experiment", "training_source", "checkpoint_epoch", "rle_order", "model",
               "initialization", "views_per_image", "consistency_weight", "inference_tta",
               "synthetic_mean_dice", "synthetic_dice_other", "synthetic_dice_buildings",
               "synthetic_dice_water", "synthetic_dice_trees", *SCORE_FIELDS,
               "recorded_at", "prediction_sha256", "experiment_record")
    with (ledger / ".report.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        rows = []
        for file in (ledger / "experiments").glob("*.json"):
            experiment = json.loads(file.read_text())
            prediction = ledger / f"{experiment['prediction_sha256']}.json"
            scores = json.loads(prediction.read_text()) if prediction.exists() else {}
            validation = experiment.get("local_validation", {})
            dice = validation.get("dice_by_class", {})
            row = {key: experiment.get(key) for key in columns}
            row["rle_order"] = experiment.get("rle_order", "F")
            for key in ("model", "initialization", "views_per_image", "consistency_weight"):
                row[key] = experiment["model_config"].get(key)
            row["inference_tta"] = experiment.get("inference_tta", "none")
            row.update({key: scores.get(key) for key in SCORE_FIELDS})
            row.update(synthetic_mean_dice=validation.get("mean_dice"),
                       experiment_record=file.relative_to(ledger).as_posix())
            row.update({f"synthetic_dice_{name.lower()}": dice.get(name)
                        for name in ("Other", "Buildings", "Water", "Trees")})
            rows.append(row)
        temporary = path.with_suffix(".tmp")
        with temporary.open("w", newline="", encoding="utf-8-sig") as stream:
            writer = csv.DictWriter(stream, fieldnames=columns)
            writer.writeheader()
            writer.writerows(sorted(rows, key=lambda row: (row["recorded_at"], row["experiment_record"])))
        temporary.replace(path)
    return path


def validate(csv_path, official, rle_order="F"):
    pixels = {}
    for path in sorted((official / "real_test").glob("*.png")):
        with path.open("rb") as stream:
            header = stream.read(24)
        if header[:16] != b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR":
            raise ValueError(f"Invalid PNG header: {path.name}")
        width, height = struct.unpack(">II", header[16:24])
        pixels[path.stem] = width * height
    order = [(f"{name}_{label}", str(label)) for name in pixels for label in range(4)]
    if len(pixels) != 946:
        raise ValueError("Expected all 946 official test images")
    # Each nonempty run consumes at least one pixel and has two integers plus spaces.
    largest_image = max(pixels.values())
    rle_field_limit = 2 * largest_image * (len(str(largest_image)) + 1)
    intervals = []
    with csv_path.open(newline="", encoding="utf-8-sig") as stream, ExitStack() as cleanup:
        previous_limit = csv.field_size_limit()
        if rle_field_limit > previous_limit:
            csv.field_size_limit(rle_field_limit)
            cleanup.callback(csv.field_size_limit, previous_limit)
        rows = csv.DictReader(stream)
        if rows.fieldnames != COLUMNS:
            raise ValueError(f"Expected columns {COLUMNS}")
        for row, expected in zip(rows, order, strict=True):
            if None in row or row["predicted"] is None or (row["id"], row["class"]) != expected:
                raise ValueError(f"Invalid row for {expected[0]}")
            name = expected[0].rsplit("_", 1)[0]
            tokens = row["predicted"].split()
            if len(tokens) % 2:
                raise ValueError(f"Incomplete RLE for {row['id']}")
            previous_end = 0
            for index in range(0, len(tokens), 2):
                start, length = map(int, tokens[index:index + 2])
                end = start + length - 1
                if length <= 0 or start <= previous_end or end > pixels[name]:
                    raise ValueError(f"Out-of-bounds or overlapping RLE for {row['id']}")
                previous_end = end
                intervals.append((start, end))
            if row["class"] == "3":
                previous_end = 0
                for start, end in sorted(intervals):
                    if start != previous_end + 1:
                        raise ValueError(f"Gap or overlap across classes for image {name}")
                    previous_end = end
                if previous_end != pixels[name]:
                    raise ValueError(f"RLE does not cover image {name}")
                intervals.clear()
    ordering = "Fortran column-major" if rle_order == "F" else "C row-major (official starter)"
    return {"images": len(pixels), "rows": len(order), "columns": COLUMNS,
            "ordering": f"{ordering}, 1-indexed"}


class KaggleMCP:
    name = "mcp"

    def __init__(self):
        token = (Path.home() / ".kaggle" / "access_token").read_text().strip()
        if not token:
            raise RuntimeError("Kaggle access_token is empty")
        self.session = requests.Session()
        self.session.headers.update({"Authorization": f"Bearer {token}",
                                     "Accept": "application/json, text/event-stream"})
        self.counter = 0

    def __enter__(self):
        try:
            result = self.rpc("initialize", {"protocolVersion": "2025-06-18",
                                             "capabilities": {},
                                             "clientInfo": {"name": "groundcover", "version": "1.0"}})
            self.session.headers["MCP-Protocol-Version"] = result["protocolVersion"]
            self.rpc("notifications/initialized", {}, notification=True)
        except Exception:
            self.session.close()
            raise
        return self

    def __exit__(self, *exc):
        self.session.close()

    def rpc(self, method, params, notification=False):
        payload = {"jsonrpc": "2.0", "method": method, "params": params}
        if not notification:
            self.counter += 1
            payload["id"] = self.counter
        try:
            with self.session.post(URL, json=payload, stream=True, timeout=(8, 25),
                                   allow_redirects=False) as response:
                if not 200 <= response.status_code < 300:
                    raise RuntimeError(f"MCP {method}: HTTP {response.status_code}")
                if session_id := response.headers.get("Mcp-Session-Id"):
                    self.session.headers["Mcp-Session-Id"] = session_id
                if notification:
                    return None
                if "text/event-stream" in response.headers.get("Content-Type", ""):
                    for line in response.iter_lines():
                        if not line.startswith(b"data: "):
                            continue
                        result = json.loads(line[6:])
                        if result.get("id") == self.counter:
                            break
                    else:
                        raise RuntimeError(f"MCP {method}: stream ended without result")
                else:
                    result = response.json()
        except requests.RequestException as exc:
            raise RuntimeError(f"MCP {method}: {type(exc).__name__}") from None
        if "error" in result:
            raise RuntimeError(f"MCP {method}: JSON-RPC error {result['error']['code']}")
        return result["result"]

    def call(self, name, request):
        result = self.rpc("tools/call", {"name": name, "arguments": {"request": request}})
        if result.get("isError"):
            raise RuntimeError(f"MCP tool {name} returned an error")
        if "structuredContent" in result:
            return result["structuredContent"]
        return json.loads(next(item["text"] for item in result["content"] if item["type"] == "text"))


class KaggleSDK:
    """The same official Kaggle API used by the Kaggle CLI."""
    name = "sdk"

    def __init__(self, api):
        self.api = api

    def call(self, name, params):
        from kagglesdk.competitions.types import competition_api_service as types

        method, request_type = {
            "search_competition_submissions": ("list_submissions", types.ApiListSubmissionsRequest),
            "get_competition_submission": ("get_submission", types.ApiGetSubmissionRequest),
            "start_competition_submission_upload": ("start_submission_upload", types.ApiStartSubmissionUploadRequest),
            "submit_to_competition": ("create_submission", types.ApiCreateSubmissionRequest),
        }[name]
        with self.api.build_kaggle_client() as kaggle:
            service = kaggle.competitions.competition_api_client
            try:
                return getattr(service, method)(request_type.from_dict(params)).to_dict()
            except requests.HTTPError as exc:
                status = exc.response.status_code if exc.response is not None else "unknown"
                raise RuntimeError(f"Kaggle SDK {method}: HTTP {status}") from None
            except requests.RequestException as exc:
                raise RuntimeError(f"Kaggle SDK {method}: {type(exc).__name__}") from None


def kaggle_sdk():
    from kaggle.api.kaggle_api_extended import KaggleApi

    api = KaggleApi()
    api.authenticate()
    return KaggleSDK(api)


@contextmanager
def kaggle_client(transport):
    with ExitStack() as stack:
        if transport != "sdk":
            try:
                client = stack.enter_context(KaggleMCP())
            except (OSError, RuntimeError) as exc:
                if transport == "mcp":
                    raise
                # Choose the fallback before any upload or submission is attempted.
                print(f"{exc}; using the official Kaggle SDK.", file=sys.stderr)
            else:
                yield client
                return
        yield kaggle_sdk()


def remote_digest(submission_id):
    from kagglesdk.competitions.types.competition_api_service import ApiDownloadSubmissionRequest

    api = kaggle_sdk().api
    request = ApiDownloadSubmissionRequest.from_dict({"submissionId": submission_id})
    digest = hashlib.sha256()
    try:
        with api.build_kaggle_client() as client:
            with client.competitions.competition_api_client.download_submission(request) as response:
                for block in response.iter_content(chunk_size=1024 * 1024):
                    digest.update(block)
    except requests.RequestException as exc:
        raise RuntimeError(f"Cannot verify existing Kaggle submission {submission_id}: {type(exc).__name__}") from None
    return digest.hexdigest()


def existing(client, digest, size):
    request = {"competitionName": COMPETITION, "pageSize": 100, "hasPageSize": True}
    while True:
        result = client.call("search_competition_submissions", request)
        for row in result.get("submissions", []):
            if f"sha256:{digest}" in (row.get("description") or ""):
                return row
            # Manual uploads may not have a hash in their description.
            if (row.get("fileName") or "").lower().endswith(".csv") and row.get("totalBytes") in (None, 0, size):
                if remote_digest(row["ref"]) == digest:
                    return row
        token = result.get("nextPageToken")
        if not token:
            return None
        request.update({"pageToken": token, "hasPageToken": True})


def update(record, submission):
    record.update(submission_id=submission["ref"], status=submission.get("status") or "submitted")
    for target, source in (("submitted_at", "date"), ("public_score", "publicScore"),
                           ("private_score", "privateScore")):
        if submission.get(source) not in (None, ""):
            record[target] = submission[source]


def submit(client, args, record, record_path):
    digest = record["sha256"]
    with TemporaryDirectory(dir=record_path.parent) as staging:
        path = Path(staging) / f"groundcover-{digest}.csv"
        shutil.copyfile(args.csv, path)
        if sha256(path) != digest:
            raise ValueError("Prediction file changed after validation")
        upload = client.call("start_competition_submission_upload", {
            "competitionName": COMPETITION, "hasCompetitionName": True, "fileName": path.name,
            "contentLength": path.stat().st_size, "lastModifiedEpochSeconds": int(path.stat().st_mtime)})
        url = upload["createUrl"]
        if urlsplit(url).scheme != "https":
            raise RuntimeError("Kaggle did not return an HTTPS upload URL")
        with path.open("rb") as stream:
            try:
                result = requests.put(url, data=stream, allow_redirects=False, timeout=(8, 120))
            except requests.RequestException as exc:
                raise RuntimeError(f"Signed upload failed: {type(exc).__name__}") from None
        if not 200 <= result.status_code < 300:
            raise RuntimeError(f"Signed upload failed: HTTP {result.status_code}")
        # Persist before the only non-idempotent step. Reconcile by digest before retrying.
        record.update(status="submission_outcome_unknown", requested_at=datetime.now(timezone.utc).isoformat(),
                      submission_transport=client.name)
        save(record_path, record)
        result = client.call("submit_to_competition", {
            "competitionName": COMPETITION, "blobFileTokens": upload["token"],
            "submissionDescription": f"course-eval {record['experiment']} training={record['training_source']} sha256:{digest}",
            "hasSubmissionDescription": True})
        if not result.get("ref"):
            raise RuntimeError("Kaggle did not return a submission ID; do not automatically retry")
        record.update(submission_id=result["ref"], status="submitted")
        save(record_path, record)


def score(client, args, record, path):
    if not record["submission_id"]:
        previous = existing(client, record["sha256"], args.csv.stat().st_size)
        if previous:
            update(record, previous)
            record["score_source"] = f"Kaggle {client.name.upper()}"
            save(path, record)
        elif args.action == "submit" and not record.get("requested_at"):
            submit(client, args, record, path)
        elif record.get("requested_at"):
            raise RuntimeError("No matching ID yet; do not resend a submission with an unknown outcome")
        else:
            return
    deadline = time.monotonic() + args.wait_seconds
    while True:
        update(record, client.call("get_competition_submission", {"ref": record["submission_id"]}))
        record["score_source"] = f"Kaggle {client.name.upper()}"
        save(path, record)
        remaining = deadline - time.monotonic()
        status = str(record["status"]).rsplit(".", 1)[-1].lower()
        if remaining <= 0 or status not in {"pending", "running", "submitted"}:
            return
        time.sleep(min(10, remaining))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("check", "tools", "submit", "status", "export"))
    parser.add_argument("--csv", type=Path)
    parser.add_argument("--official", type=Path, default=ROOT / "data/kaggle/official")
    parser.add_argument("--config", type=Path)
    parser.add_argument("--ledger", type=Path, default=ROOT / "runs/scratch/kaggle_submissions")
    parser.add_argument("--run-id", help="Label for this experiment; reuse it when refreshing the same run")
    parser.add_argument("--rle-order", choices=("F", "C"),
                        help="Require this order to match the inference metadata")
    parser.add_argument("--transport", choices=("auto", "mcp", "sdk"), default="auto")
    parser.add_argument("--wait-seconds", type=int, default=0)
    args = parser.parse_args()
    if args.wait_seconds < 0:
        parser.error("--wait-seconds must not be negative")

    if args.action == "tools":
        with KaggleMCP() as client:
            for tool in client.rpc("tools/list", {})["tools"]:
                if "competition" in tool["name"]:
                    print(tool["name"])
        return
    if args.action == "export":
        print(export_scores(args.ledger))
        return 0

    if args.csv is None or args.config is None:
        parser.error("check, submit, and status require --csv and --config")
    config = json.loads(args.config.read_text())
    if config.get("model") not in MODELS or (config.get("experiment"), config.get("initialization"), config.get("data_revision")) != (
        COURSE_EXPERIMENT, INITIALIZATION, COURSE_REVISION
    ):
        parser.error("Only full-data, randomly initialized course runs are eligible for this course workflow")
    inference = json.loads(args.csv.resolve().with_name("inference.json").read_text())
    inferred_order = inference.get("rle_order")
    if (inference.get("model_setup") != config or inference.get("split") != "real_test"
            or inferred_order not in ("C", "F")):
        parser.error("Inference metadata must match the scratch config, real_test split and valid RLE order")
    if args.rle_order and args.rle_order != inferred_order:
        parser.error("--rle-order differs from the inference metadata")
    args.rle_order = inferred_order
    digest = sha256(args.csv)
    training_source = "syntheworld"
    args.ledger.mkdir(parents=True, exist_ok=True)
    path = args.ledger / f"{digest}.json"
    with (args.ledger / f"{digest}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        record = json.loads(path.read_text()) if path.exists() else {}
        if not (record.get("submission_id") or record.get("requested_at")):
            record.update(experiment=config["experiment"], model_config=config, training_source=training_source)
        record.update(sha256=digest, competition=COMPETITION,
                      format=validate(args.csv, args.official, args.rle_order),
                      evaluation_purpose="post_deadline_course_evaluation")
        record.setdefault("submission_id", None)
        record.setdefault("submitted_at", None)
        record.setdefault("public_score", None)
        record.setdefault("private_score", None)
        if record.get("status") in (None, "ineligible_training_data"):
            record["status"] = "validated"
        if record.get("training_source") == "syntheworld":
            record["training_data_eligibility"] = "ineligible_training_data"
        save(path, record)
        experiment_path, experiment = record_experiment(args, config, training_source, digest)
        try:
            if args.action in ("submit", "status"):
                with kaggle_client(args.transport) as client:
                    score(client, args, record, path)
        finally:
            export_scores(args.ledger)
        print(json.dumps({**record, "run": experiment,
                          "experiment_record": str(experiment_path)}, indent=2))
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (RuntimeError, ValueError, OSError) as exc:
        sys.exit(str(exc))
