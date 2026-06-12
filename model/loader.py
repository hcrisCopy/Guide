import torch

from model.GuideDepth import GuideDepth

def _extract_state_dict(checkpoint):
    if isinstance(checkpoint, dict):
        for key in ("state_dict", "model", "model_state_dict"):
            if key in checkpoint and isinstance(checkpoint[key], dict):
                checkpoint = checkpoint[key]
                break

    if not isinstance(checkpoint, dict):
        raise TypeError("Checkpoint must be a state_dict or contain one.")

    if any(k.startswith("module.") for k in checkpoint.keys()):
        checkpoint = {k.replace("module.", "", 1): v for k, v in checkpoint.items()}

    return checkpoint


def load_model(model_name, weights_pth=None, map_location="cpu", strict=True,
               pretrained_backbone=False):
    model = model_builder(model_name, pretrained_backbone=pretrained_backbone)

    if weights_pth is not None:
        checkpoint = torch.load(weights_pth, map_location=map_location)
        state_dict = _extract_state_dict(checkpoint)
        model.load_state_dict(state_dict, strict=strict)

    return model

def model_builder(model_name, pretrained_backbone=False):
    if model_name == 'GuideDepth':
        return GuideDepth(pretrained=pretrained_backbone)
    if model_name == 'GuideDepth-S':
        return GuideDepth(pretrained=pretrained_backbone,
                          up_features=[32, 8, 4],
                          inner_features=[32, 8, 4])

    raise ValueError("Invalid model '{}'. Use GuideDepth or GuideDepth-S.".format(model_name))
