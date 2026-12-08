"""Suggest broadcast jersey colours for a match config.

Samples frames from the video, detects players/goalkeepers with the object-detection model,
extracts each shirt colour the same way the pipeline does, and clusters them into two teams.

    python scripts/suggest_jersey_colors.py --video data/videos/match.mp4 [--start 300 --frames 40]

Paste the printed RGB values into your match YAML, then check the saved crops in
data/outputs/_jersey_samples/ to confirm which cluster is home and which is away.
"""
import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
from sklearn.cluster import KMeans

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from club_assignment import Club, ClubAssigner  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--video", required=True)
    ap.add_argument("--model", default="models/weights/object-detection.pt")
    ap.add_argument("--start", type=float, default=0, help="first second to sample from")
    ap.add_argument("--end", type=float, help="last second to sample from (default: end of video)")
    ap.add_argument("--frames", type=int, default=40)
    ap.add_argument("--conf", type=float, default=0.5)
    ap.add_argument("--samples-dir", default="data/outputs/_jersey_samples")
    ap.add_argument("--json-out", help="also write the suggested colours to this JSON file")
    args = ap.parse_args()

    from ultralytics import YOLO
    model = YOLO(args.model)
    names = model.names

    cap = cv2.VideoCapture(args.video)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    first = int(args.start * fps)
    last = min(total - 1, int(args.end * fps)) if args.end else total - 1
    idxs = np.linspace(first, last, num=args.frames, dtype=int)

    # Reuse the pipeline's shirt-colour extraction (green masking + 2-means on the upper body).
    dummy = ClubAssigner(Club("a", (0, 0, 0), (0, 0, 0)), Club("b", (255, 255, 255), (255, 255, 255)))
    player_cols, gk_cols, crops = [], [], []

    for i in idxs:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(i))
        ok, frame = cap.read()
        if not ok:
            continue
        frame = cv2.resize(frame, (1920, 1080))  # same as the pipeline
        res = model.predict(cv2.resize(frame, (1280, 1280)), conf=args.conf, verbose=False)[0]
        sx, sy = 1920 / 1280, 1080 / 1280
        for box, cls in zip(res.boxes.xyxy.cpu().numpy(), res.boxes.cls.cpu().numpy().astype(int)):
            label = names[cls]
            if label not in ("player", "goalkeeper"):
                continue
            x1, y1, x2, y2 = box * [sx, sy, sx, sy]
            if (x2 - x1) < 12 or (y2 - y1) < 24:
                continue
            color = dummy.get_jersey_color(frame, (x1, y1, x2, y2), 0)
            (gk_cols if label == "goalkeeper" else player_cols).append(color)
            if label == "player" and len(crops) < 400:
                crops.append((color, frame[int(y1):int(y2), int(x1):int(x2)].copy()))
    cap.release()

    if len(player_cols) < 10:
        print(f"Only {len(player_cols)} player detections — try other --start/--end (wide camera shots).")
        return 1

    km = KMeans(n_clusters=2, n_init=10, random_state=0).fit(np.array(player_cols, dtype=float))
    centers = km.cluster_centers_.round().astype(int)
    counts = np.bincount(km.labels_, minlength=2)

    out = Path(args.samples_dir)
    out.mkdir(parents=True, exist_ok=True)
    for k in range(2):
        tiles = [cv2.resize(c, (48, 96)) for col, c in crops
                 if km.predict(np.array([col], dtype=float))[0] == k and c.size][:24]
        if tiles:
            cv2.imwrite(str(out / f"team_cluster_{k}.jpg"), np.hstack(tiles))

    print(f"\nSampled {len(idxs)} frames: {len(player_cols)} player and {len(gk_cols)} goalkeeper shirts.\n")
    for k in range(2):
        print(f"team cluster {k}: player_color: [{', '.join(map(str, centers[k]))}]   ({counts[k]} shirts)"
              f"  -> see {out / f'team_cluster_{k}.jpg'}")
    gk_centers = []
    if len(gk_cols) >= 2:
        gk = KMeans(n_clusters=2, n_init=10, random_state=0).fit(np.array(gk_cols, dtype=float))
        gk_centers = gk.cluster_centers_.round().astype(int).tolist()
        for k, c in enumerate(gk_centers):
            print(f"goalkeeper cluster {k}: goalkeeper_color: [{', '.join(map(str, c))}]")
        print("(Which goalkeeper belongs to which team is not known — check visually.)")
    else:
        print("Too few goalkeeper detections; pick goalkeeper colours manually from a frame.")

    if args.json_out:
        Path(args.json_out).write_text(json.dumps({
            "team_clusters": centers.tolist(),
            "team_cluster_counts": counts.tolist(),
            "goalkeeper_clusters": gk_centers,
            "sample_images": [str(out / f"team_cluster_{k}.jpg") for k in range(2)],
        }, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
