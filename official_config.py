from dataclasses import dataclass
from pathlib import Path


MAX_DEPTHS = {
    "kitti": 80.0,
    "nyu_reduced": 10.0,
}

RESOLUTIONS = {
    "nyu_reduced": {
        "full": (480, 640),
        "half": (240, 320),
    },
    "kitti": {
        "full": (384, 1280),
        "half": (192, 640),
    },
}


@dataclass(frozen=True)
class OfficialDepthWeight:
    dataset: str
    resolution: str
    model: str
    file_id: str
    filename: str
    note: str

    @property
    def key(self):
        return (self.dataset, self.resolution, self.model)


OFFICIAL_DEPTH_WEIGHTS = (
    OfficialDepthWeight(
        dataset="nyu_reduced",
        resolution="half",
        model="GuideDepth",
        file_id="16oC0YW2yRNO_Sn4on0KsumkrhHtydikI",
        filename="GuideDepth_nyu_reduced_half.pth",
        note="NYU Depth V2, 240x320, GuideDepth",
    ),
    OfficialDepthWeight(
        dataset="nyu_reduced",
        resolution="half",
        model="GuideDepth-S",
        file_id="1ZA80WcgKJsOWaOeBuSn3oupzKHV4eonv",
        filename="GuideDepth-S_nyu_reduced_half.pth",
        note="NYU Depth V2, 240x320, GuideDepth-S",
    ),
    OfficialDepthWeight(
        dataset="nyu_reduced",
        resolution="full",
        model="GuideDepth",
        file_id="1TNTUUve5LHEv6ERN6v9aX2eYw1-a-4bO",
        filename="GuideDepth_nyu_reduced_full.pth",
        note="NYU Depth V2, 480x640, GuideDepth",
    ),
    OfficialDepthWeight(
        dataset="nyu_reduced",
        resolution="full",
        model="GuideDepth-S",
        file_id="1HhKSpshT4RZe-wG6nSB2zwC-ooBwuVo9",
        filename="GuideDepth-S_nyu_reduced_full.pth",
        note="NYU Depth V2, 480x640, GuideDepth-S",
    ),
    OfficialDepthWeight(
        dataset="kitti",
        resolution="half",
        model="GuideDepth",
        file_id="1dqatUdck6nHPL0BOI5Xk9nKb_Ei954Hq",
        filename="GuideDepth_kitti_half.pth",
        note="KITTI, 192x640, GuideDepth",
    ),
    OfficialDepthWeight(
        dataset="kitti",
        resolution="full",
        model="GuideDepth",
        file_id="1rj629jYCjdGwXkW73-Lr868FPORFF2gR",
        filename="GuideDepth_kitti_full.pth",
        note="KITTI, 384x1280, GuideDepth",
    ),
)

OPTIONAL_BACKBONE_WEIGHT = {
    "file_id": "1mg5tMX7TJ9ZVcAiGSB4PEihPtrJyalB4",
    "filename": "DDRNet23s_imagenet.pth",
    "note": "Optional DDRNet-23-slim ImageNet weights for training initialization",
}


def official_weight_map():
    return {item.key: item for item in OFFICIAL_DEPTH_WEIGHTS}


def get_official_depth_weight(dataset, resolution, model):
    key = (dataset, resolution, model)
    weights = official_weight_map()
    if key not in weights:
        raise ValueError(
            "No author-provided depth weight for dataset={}, resolution={}, model={}.".format(
                dataset, resolution, model
            )
        )
    return weights[key]


def default_weights_dir():
    return Path("..") / "weights"
