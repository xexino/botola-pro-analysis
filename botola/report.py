"""Post-match statistics computed from saved tracks (object_tracks.jsonl).

Important caveats (broadcast footage):
- Track IDs come from ByteTrack and are NOT player identities. A player gets a new ID after
  camera cuts, replays or occlusions, so per-track numbers describe track *segments*.
  Mapping tracks to named players (shirt numbers / line-ups) is a later step.
- Only what the camera shows is measured: distances and zone shares are for visible time.
- Pitch zones are "as seen on the broadcast" (left/right of the TV picture); teams swap ends
  at half-time, so analyse halves separately when you need attacking-direction stats.
"""
from __future__ import annotations

import csv
import json
import math
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterable, Optional, Tuple

FIELD_PX: Tuple[int, int] = (528, 352)  # size of input_videos/field_2d_v2.png
MAX_HUMAN_SPEED_MS = 12.0                # steps faster than this are tracking jumps, not running
PEOPLE = ("player", "goalkeeper")


@dataclass
class TrackStats:
    track_id: str
    kind: str
    clubs: Counter = field(default_factory=Counter)
    frames: int = 0
    distance_m: float = 0.0
    max_speed_kmh: float = 0.0
    speed_sum: float = 0.0
    ball_frames: int = 0
    first_frame: int = -1
    last_frame: int = -1
    _last_pos: Optional[Tuple[float, float]] = None
    _last_seen: int = -10

    @property
    def club(self) -> str:
        return self.clubs.most_common(1)[0][0] if self.clubs else ""


def iter_frames(path: Path) -> Iterable[dict]:
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                yield json.loads(line)


def _to_metres(p, length_m: float, width_m: float) -> Tuple[float, float]:
    return p[0] * length_m / FIELD_PX[0], p[1] * width_m / FIELD_PX[1]


def compute_report(tracks_path: Path, fps: float, home: str, away: str,
                   length_m: float = 105.0, width_m: float = 68.0) -> dict:
    tracks: Dict[Tuple[str, str], TrackStats] = {}
    possession = Counter()
    zone = {home: Counter(), away: Counter()}
    n_frames = 0
    max_step = MAX_HUMAN_SPEED_MS / fps

    for frame_idx, frame in enumerate(iter_frames(tracks_path)):
        n_frames += 1
        for kind in (*PEOPLE, "referee"):
            for tid, t in (frame.get(kind) or {}).items():
                key = (kind, tid)
                st = tracks.get(key)
                if st is None:
                    st = tracks[key] = TrackStats(track_id=tid, kind=kind, first_frame=frame_idx)
                st.frames += 1
                st.last_frame = frame_idx
                club = t.get("club")
                if club:
                    st.clubs[club] += 1
                speed = float(t.get("speed", 0.0) or 0.0)
                st.speed_sum += speed
                st.max_speed_kmh = max(st.max_speed_kmh, speed)
                if t.get("has_ball"):
                    st.ball_frames += 1
                    if club:
                        possession[club] += 1

                proj = t.get("projection")
                if proj is None:
                    continue
                pos = _to_metres(proj, length_m, width_m)
                if st._last_pos is not None and frame_idx - st._last_seen == 1:
                    step = math.dist(pos, st._last_pos)
                    if step <= max_step:
                        st.distance_m += step
                st._last_pos, st._last_seen = pos, frame_idx

                if kind in PEOPLE and club in zone:
                    third = min(2, max(0, int(3 * pos[0] / length_m)))
                    zone[club][("left", "middle", "right")[third]] += 1

    poss_total = sum(possession[c] for c in (home, away))
    teams = {}
    for club in (home, away):
        people = [s for (k, _), s in tracks.items() if k in PEOPLE and s.club == club]
        z_total = sum(zone[club].values())
        teams[club] = {
            "possession_pct": round(100 * possession[club] / poss_total, 1) if poss_total else None,
            "possession_seconds": round(possession[club] / fps, 1),
            "tracks": len(people),
            "visible_distance_km": round(sum(s.distance_m for s in people) / 1000, 2),
            "top_speed_kmh": round(max((s.max_speed_kmh for s in people), default=0.0), 1),
            "zone_share_pct": {z: round(100 * zone[club][z] / z_total, 1) if z_total else None
                               for z in ("left", "middle", "right")},
        }

    rows = []
    for (kind, tid), s in sorted(tracks.items(), key=lambda kv: (-kv[1].frames, kv[0])):
        rows.append({
            "track_id": tid,
            "type": kind,
            "club": s.club if kind in PEOPLE else "",
            "first_second": round(s.first_frame / fps, 1),
            "last_second": round(s.last_frame / fps, 1),
            "visible_seconds": round(s.frames / fps, 1),
            "distance_m": round(s.distance_m, 1),
            "max_speed_kmh": round(s.max_speed_kmh, 1),
            "avg_speed_kmh": round(s.speed_sum / s.frames, 1) if s.frames else 0.0,
            "ball_seconds": round(s.ball_frames / fps, 1),
        })

    return {
        "frames": n_frames,
        "fps": fps,
        "duration_seconds": round(n_frames / fps, 1),
        "home": home,
        "away": away,
        "teams": teams,
        "tracks": rows,
    }


def write_report(report: dict, out_dir: Path, title: str) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "track_stats.csv", "w", newline="", encoding="utf-8") as f:
        if report["tracks"]:
            w = csv.DictWriter(f, fieldnames=list(report["tracks"][0].keys()))
            w.writeheader()
            w.writerows(report["tracks"])
    summary = {k: v for k, v in report.items() if k != "tracks"}
    (out_dir / "team_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    home, away = report["home"], report["away"]
    th, ta = report["teams"][home], report["teams"][away]

    def fmt(v, unit=""):
        return "n/a" if v is None else f"{v}{unit}"

    lines = [
        f"# {title}",
        "",
        f"Analysed footage: {report['duration_seconds']} s ({report['frames']} frames at {report['fps']:.2f} fps).",
        "",
        f"| | {home} | {away} |",
        "|---|---|---|",
        f"| Possession | {fmt(th['possession_pct'], '%')} | {fmt(ta['possession_pct'], '%')} |",
        f"| Possession time | {th['possession_seconds']} s | {ta['possession_seconds']} s |",
        f"| Distance covered (visible) | {th['visible_distance_km']} km | {ta['visible_distance_km']} km |",
        f"| Top speed | {th['top_speed_kmh']} km/h | {ta['top_speed_kmh']} km/h |",
        f"| Time in left third (TV view) | {fmt(th['zone_share_pct']['left'], '%')} | {fmt(ta['zone_share_pct']['left'], '%')} |",
        f"| Time in middle third | {fmt(th['zone_share_pct']['middle'], '%')} | {fmt(ta['zone_share_pct']['middle'], '%')} |",
        f"| Time in right third (TV view) | {fmt(th['zone_share_pct']['right'], '%')} | {fmt(ta['zone_share_pct']['right'], '%')} |",
        "",
        "## Longest tracks (top 15)",
        "",
        "| Track | Type | Club | Visible (s) | Distance (m) | Max km/h | Ball (s) |",
        "|---|---|---|---|---|---|---|",
    ]
    for r in [r for r in report["tracks"] if r["type"] in PEOPLE][:15]:
        lines.append(f"| {r['track_id']} | {r['type']} | {r['club']} | {r['visible_seconds']} | "
                     f"{r['distance_m']} | {r['max_speed_kmh']} | {r['ball_seconds']} |")
    lines += ["", "_Tracks are camera-tracking segments, not named players. Distances and zones cover "
              "only what the broadcast shows. See botola/report.py for caveats._", ""]
    (out_dir / "report.md").write_text("\n".join(lines), encoding="utf-8")
