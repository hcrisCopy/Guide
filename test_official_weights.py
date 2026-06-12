import argparse
import csv
import json
import sys
import traceback
from pathlib import Path
from types import SimpleNamespace

from download_weights import download_one
from infer_depth import run_inference
from official_config import OFFICIAL_DEPTH_WEIGHTS, default_weights_dir


def parse_args():
    parser = argparse.ArgumentParser(
        description="Run single-image PyTorch inference tests for all author-provided depth weights."
    )
    parser.add_argument("--image", type=Path, default=Path("image.jpg"))
    parser.add_argument("--weights-dir", type=Path, default=default_weights_dir())
    parser.add_argument("--output-dir", type=Path, default=Path("outputs") / "official_weight_tests")
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument(
        "--download-missing",
        action="store_true",
        help="Download missing author-provided depth weights before testing.",
    )
    parser.add_argument(
        "--stop-on-fail",
        action="store_true",
        help="Stop immediately if one weight fails.",
    )
    return parser.parse_args()


def make_infer_args(args, item, weight_path):
    stem = "{}_{}_{}_{}".format(
        args.image.stem,
        item.dataset,
        item.resolution,
        item.model.replace("-", "_"),
    )
    return SimpleNamespace(
        image=args.image,
        weights=weight_path,
        output_dir=args.output_dir / stem,
        output_stem=stem,
        model=item.model,
        dataset=item.dataset,
        resolution=item.resolution,
        device=args.device,
    )


def write_summary(output_dir, records):
    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / "official_weight_test_summary.json"
    csv_path = output_dir / "official_weight_test_summary.csv"

    json_path.write_text(json.dumps(records, indent=2), encoding="utf-8")

    fieldnames = [
        "status",
        "dataset",
        "resolution",
        "model",
        "weights",
        "depth_shape",
        "depth_min_m",
        "depth_max_m",
        "model_input_resolution",
        "author_output_resize",
        "error",
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for record in records:
            writer.writerow({name: record.get(name, "") for name in fieldnames})

    return json_path, csv_path


def main():
    args = parse_args()
    records = []

    for item in OFFICIAL_DEPTH_WEIGHTS:
        weight_path = args.weights_dir / item.filename
        record = {
            "dataset": item.dataset,
            "resolution": item.resolution,
            "model": item.model,
            "weights": str(weight_path),
            "note": item.note,
        }

        try:
            if not weight_path.is_file():
                if args.download_missing:
                    download_one(item, args.weights_dir)
                else:
                    raise FileNotFoundError(
                        "Missing weight file. Re-run with --download-missing or download it first."
                    )

            infer_args = make_infer_args(args, item, weight_path)
            metadata = run_inference(infer_args)
            record.update(
                {
                    "status": "passed",
                    "depth_shape": metadata["depth_shape"],
                    "depth_min_m": metadata["depth_min_m"],
                    "depth_max_m": metadata["depth_max_m"],
                    "model_input_resolution": metadata["model_input_resolution"],
                    "author_output_resize": metadata["author_output_resize"],
                    "saved_files": metadata["saved_files"],
                    "error": "",
                }
            )
            print(
                "PASS {} {} {} -> shape {}".format(
                    item.dataset, item.resolution, item.model, metadata["depth_shape"]
                )
            )
        except Exception as exc:
            record.update(
                {
                    "status": "failed",
                    "error": "{}: {}".format(type(exc).__name__, exc),
                    "traceback": traceback.format_exc(),
                }
            )
            print(
                "FAIL {} {} {} -> {}".format(
                    item.dataset, item.resolution, item.model, record["error"]
                )
            )
            if args.stop_on_fail:
                records.append(record)
                break

        records.append(record)

    json_path, csv_path = write_summary(args.output_dir, records)
    print("Summary JSON: {}".format(json_path))
    print("Summary CSV: {}".format(csv_path))

    failed = [record for record in records if record["status"] != "passed"]
    if failed:
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
