#!/usr/bin/env python3
"""render_reel.py - render a 9:16 Instagram Reel (1080x1920, 30 fps, H.264 + AAC) from a JSON storyboard.

Example:
  python3 render_reel.py --storyboard smoke_test/smoke_storyboard.json \
      --output smoke_test/smoke_reel.mp4 --contact-sheet smoke_test/smoke_contact_sheet.png
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time

from PIL import Image, ImageDraw

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import bgm_synth  # noqa: E402
import scenes  # noqa: E402
from scenes import Renderer, W, H, ascii_violations, font  # noqa: E402


def check_ascii_files(paths):
    bad = []
    for p in paths:
        with open(p, "rb") as fh:
            data = fh.read()
        for ln, line in enumerate(data.split(b"\n"), 1):
            if any(b > 127 for b in line):
                bad.append(f"{p}:{ln}")
    return bad


def probe(path):
    out = subprocess.run(["ffprobe", "-v", "error", "-show_entries",
                          "stream=codec_type,codec_name,width,height,r_frame_rate,sample_rate,channels,bit_rate:format=duration",
                          "-of", "json", path], capture_output=True, text=True, check=True)
    return json.loads(out.stdout)


def contact_sheet(frames, cols=4, thumb_w=360, safe=False):
    tw = thumb_w
    th = int(thumb_w * H / W)
    label_h = 40
    rows = (len(frames) + cols - 1) // cols
    pad = 16
    sheet = Image.new("RGB", (cols * tw + (cols + 1) * pad, rows * (th + label_h) + (rows + 1) * pad), (18, 20, 30))
    d = ImageDraw.Draw(sheet)
    f = font("source", 24)
    for k, (img, label) in enumerate(frames):
        r, c = divmod(k, cols)
        x = pad + c * (tw + pad)
        y = pad + r * (th + label_h + pad)
        t = img.copy()
        if safe:
            td = ImageDraw.Draw(t)
            x0, y0, x1, y1 = scenes.SAFE_X0, scenes.SAFE_Y0, scenes.SAFE_X1, scenes.SAFE_Y1
            td.rectangle([x0, y0, x1, y1], outline=(0, 255, 120), width=5)
            td.line([(x1 + 20, y0 - 20), (x1 + 20, y1 + 20)], fill=(255, 60, 60), width=4)
            td.line([(0, y0 - 20), (W, y0 - 20)], fill=(255, 60, 60), width=4)
            td.line([(0, y1 + 20), (W, y1 + 20)], fill=(255, 60, 60), width=4)
        sheet.paste(t.resize((tw, th), Image.LANCZOS), (x, y))
        d.text((x + 6, y + th + 8), label, font=f, fill=(230, 235, 245))
    return sheet


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--storyboard", required=True)
    ap.add_argument("--data", help="CSV / GeoJSON / Overpass JSON (overrides storyboard 'data')")
    ap.add_argument("--mascot-dir", help="folder with transparent mascot PNGs")
    ap.add_argument("--bgm", default="auto", help="'auto' for procedural BGM, or a .wav/.mp3 path")
    ap.add_argument("--output", required=True)
    ap.add_argument("--contact-sheet")
    ap.add_argument("--safe-sheet", help="optional contact sheet with safe-zone guides drawn")
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--target-duration", type=float, help="scale all beat durations so the reel lasts exactly this many seconds")
    ap.add_argument("--style-tokens", help="style tokens JSON (default: Bablu's CD-020 tokens if present, else built-in)")
    ap.add_argument("--crf", type=int, default=18)
    ap.add_argument("--allow-non-ascii", action="store_true")
    a = ap.parse_args()

    t0 = time.time()
    sb_path = os.path.abspath(a.storyboard)
    base_dir = os.path.dirname(sb_path)
    with open(sb_path, encoding="utf-8") as fh:
        sb = json.load(fh)

    bad = ascii_violations(sb)
    if bad and not a.allow_non_ascii:
        for p, s in bad:
            print(f"NON-ASCII in storyboard {p}: {s!r}", file=sys.stderr)
        sys.exit(2)

    data_path = a.data
    if data_path is None and sb.get("data"):
        data_path = os.path.join(base_dir, sb["data"])
    mascot_dir = a.mascot_dir or (os.path.join(base_dir, sb["mascot_dir"]) if sb.get("mascot_dir") else None)

    r = Renderer(sb, base_dir=base_dir, data_path=data_path, mascot_dir=mascot_dir, fps=a.fps,
                 style_tokens=a.style_tokens,
                 target_duration=a.target_duration)
    dur = r.duration
    n = int(round(dur * a.fps))
    print(r.tokens_desc)
    print(f"safe zone: x=[{scenes.SAFE_X0}, {scenes.SAFE_X1}] y=[{scenes.SAFE_Y0}, {scenes.SAFE_Y1}]")
    print(f"beats={len(r.beats)} duration={dur:.2f}s frames={n} data_rows={len(r.records)} points={len(r.points)}")

    out = os.path.abspath(a.output)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    work = os.path.join(os.path.dirname(out), ".render_tmp")
    os.makedirs(work, exist_ok=True)
    wav = os.path.join(work, os.path.splitext(os.path.basename(out))[0] + "_bgm.wav")
    bgm = a.bgm
    if bgm not in ("auto", "synth") and not os.path.isabs(bgm) and not os.path.exists(bgm):
        bgm = os.path.join(base_dir, bgm)
    _, bgm_desc = bgm_synth.make_bgm(n / a.fps, wav, bgm, bpm=float(sb.get("bpm", 120)))
    print("bgm:", bgm_desc)

    keys = r.keyframe_times()
    key_idx = {min(n - 1, int(round(t * a.fps))): (t, i, typ) for t, i, typ in keys}
    grabbed = []

    cmd = ["ffmpeg", "-v", "error", "-y",
           "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(a.fps), "-i", "-",
           "-i", wav,
           "-c:v", "libx264", "-preset", "medium", "-crf", str(a.crf), "-pix_fmt", "yuv420p",
           "-profile:v", "high", "-r", str(a.fps),
           "-af", "volume=-2dB", "-c:a", "aac", "-b:a", "192k", "-ar", "44100",
           "-movflags", "+faststart", "-shortest", out]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    for fi, img in enumerate(r.frames()):
        proc.stdin.write(img.tobytes())
        if fi in key_idx:
            t, i, typ = key_idx[fi]
            grabbed.append((img, f"{fi / a.fps:05.2f}s  beat {i + 1}: {typ}"))
        if fi % 60 == 0:
            print(f"  frame {fi}/{n}  ({time.time() - t0:.1f}s)", flush=True)
    proc.stdin.close()
    rc = proc.wait()
    if rc != 0:
        sys.exit(f"ffmpeg failed with code {rc}")

    if a.contact_sheet:
        contact_sheet(grabbed).save(a.contact_sheet)
        print("contact sheet:", a.contact_sheet)
    if a.safe_sheet:
        contact_sheet(grabbed, safe=True).save(a.safe_sheet)
        print("safe-zone sheet:", a.safe_sheet)
    for w in sorted(set(r.warnings)):
        print("warning:", w)
    print("basemap modes:", sorted(r.basemap.mode_used) or ["none"])
    print(json.dumps(probe(out), indent=1))
    print(f"done in {time.time() - t0:.1f}s -> {out}")


if __name__ == "__main__":
    main()
