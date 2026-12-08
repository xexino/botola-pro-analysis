"""Build the analysis pipeline for one Botola Pro match."""
from __future__ import annotations

import json
from dataclasses import asdict

import numpy as np

from .match_config import MatchConfig

# Top-down keypoints of the 2D pitch image (input_videos/field_2d_v2.png), left->right, top->bottom.
TOP_DOWN_KEYPOINTS = np.array([
    [0, 0], [0, 57], [0, 122], [0, 229], [0, 293], [0, 351],             # 0-5 left goal line
    [32, 122], [32, 229],                                                # 6-7 left goal box corners
    [64, 176],                                                           # 8 left penalty spot
    [96, 57], [96, 122], [96, 229], [96, 293],                           # 9-12 left penalty box
    [263, 0], [263, 122], [263, 229], [263, 351],                        # 13-16 halfway line
    [431, 57], [431, 122], [431, 229], [431, 293],                       # 17-20 right penalty box
    [463, 176],                                                          # 21 right penalty spot
    [495, 122], [495, 229],                                              # 22-23 right goal box corners
    [527, 0], [527, 57], [527, 122], [527, 229], [527, 293], [527, 351], # 24-29 right goal line
    [210, 176], [317, 176],                                              # 30-31 centre circle left/right
])

FIELD_IMG_PATH = "input_videos/field_2d_v2.png"


def build_processor(cfg: MatchConfig):
    """Create a FootballVideoProcessor configured for this match."""
    # Imported lazily so that config/report tooling works without torch/ultralytics installed.
    from tracking import ObjectTracker, KeypointsTracker
    from club_assignment import ClubAssigner, Club
    from ball_to_player_assignment import BallToPlayerAssigner
    from annotation import FootballVideoProcessor

    obj_tracker = ObjectTracker(model_path=cfg.object_model, conf=cfg.object_conf, ball_conf=cfg.ball_conf)
    kp_tracker = KeypointsTracker(model_path=cfg.keypoints_model, conf=cfg.field_conf, kp_conf=cfg.keypoint_conf)

    home = Club(cfg.home.name, cfg.home.player_color, cfg.home.goalkeeper_color)
    away = Club(cfg.away.name, cfg.away.player_color, cfg.away.goalkeeper_color)

    out_dir = cfg.match_output_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "match.json").write_text(json.dumps(asdict(cfg), indent=2, default=str), encoding="utf-8")

    return FootballVideoProcessor(
        obj_tracker,
        kp_tracker,
        ClubAssigner(home, away),
        BallToPlayerAssigner(home, away),
        TOP_DOWN_KEYPOINTS,
        field_img_path=FIELD_IMG_PATH,
        save_tracks_dir=str(out_dir),
        draw_frame_num=True,
        real_field_length=cfg.pitch_length_m,
        real_field_width=cfg.pitch_width_m,
    )
