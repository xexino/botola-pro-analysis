"""Rebuild the report for an already-processed match (no GPU / models needed).

    python scripts/match_report.py data/outputs/<match_id>
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from botola.report import compute_report, write_report  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("match_dir", type=Path)
    ap.add_argument("--fps", type=float, help="override fps (default: from run.json)")
    args = ap.parse_args()

    match = json.loads((args.match_dir / "match.json").read_text(encoding="utf-8"))
    run_path = args.match_dir / "run.json"
    fps = args.fps or (json.loads(run_path.read_text())["fps"] if run_path.exists() else None)
    if not fps:
        print("fps unknown: pass --fps", file=sys.stderr)
        return 1

    home, away = match["home"]["name"], match["away"]["name"]
    report = compute_report(args.match_dir / "object_tracks.jsonl", fps, home, away,
                            match.get("pitch_length_m", 105.0), match.get("pitch_width_m", 68.0))
    write_report(report, args.match_dir, f"{home} vs {away} — {match.get('competition', '')} {match.get('season', '')}")
    print((args.match_dir / "report.md").read_text(encoding="utf-8"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
