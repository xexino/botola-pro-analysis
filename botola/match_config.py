"""Per-match configuration for Botola Pro games."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional, Tuple

import yaml

RGB = Tuple[int, int, int]


@dataclass
class TeamConfig:
    name: str
    player_color: RGB
    goalkeeper_color: RGB


@dataclass
class MatchConfig:
    match_id: str
    competition: str
    season: str
    matchday: Optional[int]
    date: Optional[str]
    home: TeamConfig
    away: TeamConfig
    video_path: str
    youtube_url: Optional[str] = None
    output_dir: str = "data/outputs"
    start_seconds: int = 0
    pitch_length_m: float = 105.0
    pitch_width_m: float = 68.0
    object_model: str = "models/weights/object-detection.pt"
    keypoints_model: str = "models/weights/keypoints-detection.pt"
    object_conf: float = 0.5
    ball_conf: float = 0.05
    field_conf: float = 0.3
    keypoint_conf: float = 0.7
    batch_size: int = 10
    save_video: bool = True
    extra: dict = field(default_factory=dict)

    @property
    def match_output_dir(self) -> Path:
        return Path(self.output_dir) / self.match_id


def _rgb(value, where: str) -> RGB:
    if not (isinstance(value, (list, tuple)) and len(value) == 3 and all(isinstance(v, int) and 0 <= v <= 255 for v in value)):
        raise ValueError(f"{where} must be a list of three integers 0-255 (RGB), got {value!r}")
    return tuple(value)  # type: ignore[return-value]


def _team(data: dict, side: str) -> TeamConfig:
    if not isinstance(data, dict) or "name" not in data:
        raise ValueError(f"'{side}' must have at least a 'name'")
    return TeamConfig(
        name=str(data["name"]),
        player_color=_rgb(data.get("player_color"), f"{side}.player_color"),
        goalkeeper_color=_rgb(data.get("goalkeeper_color"), f"{side}.goalkeeper_color"),
    )


def load_match_config(path: str | Path) -> MatchConfig:
    """Load and validate a match YAML file (see configs/matches/example.yaml)."""
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    match = raw.get("match", {})
    video = raw.get("video", {})
    pitch = raw.get("pitch", {})
    models = raw.get("models", {})
    proc = raw.get("processing", {})

    if "id" not in match:
        raise ValueError("match.id is required (e.g. 2026-27_md05_RCA_WAC)")
    if "path" not in video:
        raise ValueError("video.path is required")

    home = _team(raw.get("home"), "home")
    away = _team(raw.get("away"), "away")
    if home.name == away.name:
        raise ValueError("home and away team names must differ")

    return MatchConfig(
        match_id=str(match["id"]),
        competition=str(match.get("competition", "Botola Pro")),
        season=str(match.get("season", "")),
        matchday=match.get("matchday"),
        date=None if match.get("date") is None else str(match.get("date")),
        home=home,
        away=away,
        video_path=str(video["path"]),
        youtube_url=video.get("youtube_url"),
        output_dir=str(proc.get("output_dir", "data/outputs")),
        start_seconds=int(video.get("start_seconds", 0)),
        pitch_length_m=float(pitch.get("length_m", 105.0)),
        pitch_width_m=float(pitch.get("width_m", 68.0)),
        object_model=str(models.get("object_detection", "models/weights/object-detection.pt")),
        keypoints_model=str(models.get("keypoints_detection", "models/weights/keypoints-detection.pt")),
        object_conf=float(models.get("object_conf", 0.5)),
        ball_conf=float(models.get("ball_conf", 0.05)),
        field_conf=float(models.get("field_conf", 0.3)),
        keypoint_conf=float(models.get("keypoint_conf", 0.7)),
        batch_size=int(proc.get("batch_size", 10)),
        save_video=bool(proc.get("save_video", True)),
        extra=raw.get("extra", {}) or {},
    )
