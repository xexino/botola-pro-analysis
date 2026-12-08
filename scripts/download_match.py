"""Download a Botola Pro match (or a section of it) from YouTube with yt-dlp.

    python scripts/download_match.py URL --name 2026-27_md05_RCA_WAC
    python scripts/download_match.py URL --name rca_wac_1st_half --section 00:02:30-00:48:00

Saves data/videos/<name>.mp4 at up to 1080p (the models work on 1920x1080 frames;
720p also works but small/far players and the ball are detected less reliably).

Only download footage you are allowed to use (official league/club uploads, your own
recordings, or with the rights holder's permission) and keep it out of git.
"""
import argparse
import shutil
import subprocess
import sys
from pathlib import Path


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("url")
    ap.add_argument("--name", required=True, help="output file name without extension")
    ap.add_argument("--section", help="time range START-END, e.g. 00:10:00-00:20:00")
    ap.add_argument("--max-height", type=int, default=1080)
    ap.add_argument("--out-dir", default="data/videos")
    args = ap.parse_args()

    if shutil.which("yt-dlp") is None:
        print("yt-dlp not found: pip install yt-dlp (and install ffmpeg)", file=sys.stderr)
        return 1

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    cmd = [
        "yt-dlp",
        "-f", f"bv*[height<={args.max_height}][ext=mp4]+ba[ext=m4a]/b[height<={args.max_height}]",
        "--merge-output-format", "mp4",
        "-o", str(out / f"{args.name}.%(ext)s"),
        "--write-info-json",
    ]
    if args.section:
        cmd += ["--download-sections", f"*{args.section}", "--force-keyframes-at-cuts"]
    cmd.append(args.url)
    print(" ".join(cmd))
    return subprocess.call(cmd)


if __name__ == "__main__":
    sys.exit(main())
