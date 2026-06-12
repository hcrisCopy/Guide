import argparse
import json
from pathlib import Path

import matplotlib
import numpy as np
import torch
import torchvision
from PIL import Image

from model import loader
from official_config import MAX_DEPTHS, RESOLUTIONS, default_weights_dir, get_official_depth_weight


def parse_args():
    parser = argparse.ArgumentParser(
        description="Pure PyTorch single-image inference for GuidedDecoding."
    )
    parser.add_argument("--image", type=Path, default=Path("image.jpg"))
    parser.add_argument("--weights", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"))
    parser.add_argument("--output-stem", type=str, default=None)
    parser.add_argument(
        "--model", choices=["GuideDepth", "GuideDepth-S"], default="GuideDepth"
    )
    parser.add_argument(
        "--dataset", choices=["nyu_reduced", "kitti"], default="nyu_reduced"
    )
    parser.add_argument("--resolution", choices=["half", "full"], default="half")
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    return parser.parse_args()


def choose_device(requested):
    if requested == "auto":
        return torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    if requested == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but torch.cuda.is_available() is False.")
    return torch.device(requested)


def default_weights_path(args):
    if args.weights is not None:
        return args.weights

    official_weight = get_official_depth_weight(args.dataset, args.resolution, args.model)
    return default_weights_dir() / official_weight.filename


def image_to_tensor_like_author(image):
    image_np = np.array(image).astype(np.float32) / 255.0
    tensor = torchvision.transforms.ToTensor()(image_np)
    return torch.clamp(tensor, 0.0, 1.0)


def inverse_depth_norm(inv_depth, max_depth):
    depth = max_depth / inv_depth
    depth = torch.clamp(depth, max_depth / 100.0, max_depth)
    return depth


def resize_prediction_like_author(depth, dataset, resolution):
    if resolution == "half":
        return torchvision.transforms.Resize(RESOLUTIONS[dataset]["full"])(depth)
    return depth


def colorize_depth(depth, max_depth, cmap_name="viridis", vmin=None, vmax=None):
    depth = depth.astype(np.float32)
    finite = np.isfinite(depth)
    if vmin is None:
        vmin = max_depth / 100.0
    if vmax is None:
        vmax = max_depth

    denom = max(vmax - vmin, 1e-6)
    normalized = np.clip((depth - vmin) / denom, 0.0, 1.0)
    normalized[~finite] = 0.0

    cmap = matplotlib.colormaps.get_cmap(cmap_name)
    rgb = (cmap(normalized)[..., :3] * 255.0).astype(np.uint8)
    return rgb


def save_outputs(depth, input_image, args, max_depth):
    args.output_dir.mkdir(parents=True, exist_ok=True)
    stem = args.output_stem or args.image.stem

    depth_npy = args.output_dir / "{}_depth_m.npy".format(stem)
    depth_png = args.output_dir / "{}_depth_color.png".format(stem)
    depth_mm_png = args.output_dir / "{}_depth_16bit_mm.png".format(stem)
    input_copy = args.output_dir / "{}_input.png".format(stem)
    metadata_path = args.output_dir / "{}_metadata.json".format(stem)

    np.save(depth_npy, depth.astype(np.float32))

    color = colorize_depth(depth, max_depth)
    Image.fromarray(color).save(depth_png)

    depth_mm = np.clip(depth * 1000.0, 0, 65535).astype(np.uint16)
    Image.fromarray(depth_mm).save(depth_mm_png)
    input_image.save(input_copy)

    finite_depth = depth[np.isfinite(depth)]
    metadata = {
        "image": str(args.image),
        "weights": str(default_weights_path(args)),
        "model": args.model,
        "dataset": args.dataset,
        "resolution": args.resolution,
        "depth_unit": "meter",
        "depth_shape": list(depth.shape),
        "depth_min_m": float(finite_depth.min()) if finite_depth.size else None,
        "depth_max_m": float(finite_depth.max()) if finite_depth.size else None,
        "saved_files": {
            "depth_npy": str(depth_npy),
            "depth_color_png": str(depth_png),
            "depth_16bit_mm_png": str(depth_mm_png),
            "input_png": str(input_copy),
            "metadata_json": str(metadata_path),
        },
    }
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    return metadata


def main():
    args = parse_args()
    metadata = run_inference(args)

    print("Done.")
    print("Device: {}".format(metadata["device"]))
    print("Depth shape: {}".format(metadata["depth_shape"]))
    print("Depth min/max (m): {:.4f} / {:.4f}".format(
        metadata["depth_min_m"], metadata["depth_max_m"]
    ))
    for label, path in metadata["saved_files"].items():
        print("{}: {}".format(label, path))


def run_inference(args):
    device = choose_device(args.device)
    weights_path = default_weights_path(args)

    if not args.image.is_file():
        raise FileNotFoundError("Input image not found: {}".format(args.image))
    if not weights_path.is_file():
        raise FileNotFoundError(
            "Weights not found: {}. Run download_weights.py or pass --weights.".format(
                weights_path
            )
        )

    max_depth = MAX_DEPTHS[args.dataset]
    model_resolution = RESOLUTIONS[args.dataset][args.resolution]

    original_image = Image.open(args.image).convert("RGB")
    image_tensor = image_to_tensor_like_author(original_image).unsqueeze(0)
    image_tensor = torchvision.transforms.Resize(model_resolution)(image_tensor)
    image_tensor = image_tensor.to(device)

    model = loader.load_model(
        args.model,
        weights_path,
        map_location="cpu",
        pretrained_backbone=False,
    )
    model = model.to(device).eval()

    with torch.inference_mode():
        inv_depth = model(image_tensor)
        depth = inverse_depth_norm(inv_depth, max_depth)
        depth = resize_prediction_like_author(depth, args.dataset, args.resolution)

    depth_np = depth.squeeze(0).squeeze(0).detach().cpu().numpy()
    metadata = save_outputs(depth_np, original_image, args, max_depth)
    metadata["device"] = str(device)
    metadata["model_input_resolution"] = list(model_resolution)
    metadata["author_output_resize"] = (
        "half_to_full" if args.resolution == "half" else "none"
    )
    Path(metadata["saved_files"]["metadata_json"]).write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )
    return metadata


if __name__ == "__main__":
    main()
