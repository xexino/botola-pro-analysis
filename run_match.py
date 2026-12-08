"""Analyse one Botola Pro match from a YAML config.

    python run_match.py configs/matches/my_match.yaml [--no-preview] [--no-video]

Outputs go to <output_dir>/<match.id>/:
    match.json              the config used
    object_tracks.jsonl     per-frame player/ball/referee tracks (one line per frame)
    keypoint_tracks.jsonl   per-frame pitch keypoints
    annotated.mp4           annotated video (unless --no-video / save_video: false)
    report.md, team_summary.json, track_stats.csv
"""
import argparse
import json
import os
import sys

import cv2

from botola.match_config import load_match_config
from botola.pipeline import build_processor
from botola.report import compute_report, write_report
from utils import process_video


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("config", help="match YAML (see configs/matches/example.yaml)")
    ap.add_argument("--no-preview", action="store_true", help="no live window (servers, Colab)")
    ap.add_argument("--no-video", action="store_true", help="do not write the annotated video")
    args = ap.parse_args()

    cfg = load_match_config(args.config)
    for path in (cfg.video_path, cfg.object_model, cfg.keypoints_model):
        if not os.path.exists(path):
            print(f"Missing file: {path}", file=sys.stderr)
            return 1

    cap = cv2.VideoCapture(cfg.video_path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    cap.release()

    processor = build_processor(cfg)
    out_dir = cfg.match_output_dir
    output_video = None if (args.no_video or not cfg.save_video) else str(out_dir / "annotated.mp4")

    process_video(processor,
                  video_source=cfg.video_path,
                  output_video=output_video,
                  batch_size=cfg.batch_size,
                  skip_seconds=cfg.start_seconds,
                  show_preview=not args.no_preview,
                  force_exit=False)

    (out_dir / "run.json").write_text(json.dumps({"fps": fps, "start_seconds": cfg.start_seconds}, indent=2))
    report = compute_report(out_dir / "object_tracks.jsonl", fps, cfg.home.name, cfg.away.name,
                            cfg.pitch_length_m, cfg.pitch_width_m)
    write_report(report, out_dir, f"{cfg.home.name} vs {cfg.away.name} — {cfg.competition} {cfg.season}")
    print(f"Report written to {out_dir / 'report.md'}")
    # Upstream worker threads may linger; exit hard like the original script did.
    os._exit(0)


if __name__ == "__main__":
    sys.exit(main())
