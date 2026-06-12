import argparse
from pathlib import Path

from official_config import (
    OFFICIAL_DEPTH_WEIGHTS,
    OPTIONAL_BACKBONE_WEIGHT,
    default_weights_dir,
    get_official_depth_weight,
)


def parse_args():
    parser = argparse.ArgumentParser(description="Download official GuidedDecoding weights.")
    parser.add_argument("--output-dir", type=Path, default=default_weights_dir())
    parser.add_argument("--dataset", choices=["nyu_reduced", "kitti"], default="nyu_reduced")
    parser.add_argument("--resolution", choices=["half", "full"], default="half")
    parser.add_argument("--model", choices=["GuideDepth", "GuideDepth-S"], default="GuideDepth")
    parser.add_argument("--all", action="store_true", help="Download all available depth weights.")
    parser.add_argument(
        "--backbone",
        action="store_true",
        help="Download optional DDRNet23s ImageNet backbone weights.",
    )
    parser.add_argument("--list", action="store_true", help="List available weights and exit.")
    parser.add_argument("--force", action="store_true", help="Re-download existing files.")
    return parser.parse_args()


def list_weights():
    for item in OFFICIAL_DEPTH_WEIGHTS:
        print("{} -> {} ({})".format(item.key, item.filename, item.note))
    print(
        "{} -> {} ({})".format(
            ("backbone", "imagenet", "DDRNet23s"),
            OPTIONAL_BACKBONE_WEIGHT["filename"],
            OPTIONAL_BACKBONE_WEIGHT["note"],
        )
    )


def selected_keys(args):
    if args.list:
        return []
    if args.all:
        return list(OFFICIAL_DEPTH_WEIGHTS)
    if args.backbone:
        return [OPTIONAL_BACKBONE_WEIGHT]

    return [get_official_depth_weight(args.dataset, args.resolution, args.model)]


def download_one(item, output_dir, force=False):
    try:
        import gdown
    except ImportError as exc:
        raise RuntimeError("Please install gdown first: pip install gdown") from exc

    output_dir.mkdir(parents=True, exist_ok=True)
    if isinstance(item, dict):
        filename = item["filename"]
        note = item["note"]
        file_id = item["file_id"]
    else:
        filename = item.filename
        note = item.note
        file_id = item.file_id
    output_path = output_dir / filename

    if output_path.exists() and not force:
        print("Exists, skip: {}".format(output_path))
        return output_path

    url = "https://drive.google.com/uc?id={}".format(file_id)
    print("Downloading {} -> {}".format(note, output_path))
    result = gdown.download(url, str(output_path), quiet=False)
    if result is None:
        raise RuntimeError("gdown failed to download {}".format(note))
    return output_path


def main():
    args = parse_args()
    if args.list:
        list_weights()
        return

    paths = []
    for key in selected_keys(args):
        paths.append(download_one(key, args.output_dir, force=args.force))

    print("Downloaded/available files:")
    for path in paths:
        print(path)


if __name__ == "__main__":
    main()
