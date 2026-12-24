#!/usr/bin/env python3
"""scenes.py - config-driven 1080x1920 @ 30fps scene/beat renderer (Pillow + NumPy).

Beat types: title_hook, map_zoom, pin_drop, heatmap_reveal, bar_comparison, stat_callout, outro_cta.
Per-beat overlays: caption pill, mascot pop-in, top progress bar, source attribution line.
All key content is laid out inside the Instagram Reels safe zone (see SAFE_* constants).
"""
from __future__ import annotations

import math
import os
import re

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont
from scipy.ndimage import gaussian_filter

from data_loader import load_data, points_array, summary_stats
from map_basemap import BasemapCache, Camera, vignette
from style_tokens import load_tokens, active_box

W, H = 1080, 1920

# Instagram Reels safe zones (pixels). Defaults follow Bablu's CD-020 style tokens:
# active content + mascot box x=[60, 900], y=[240, 1500]
# (top 0-220 reserved, bottom 1520-1920 reserved, right 920-1080 reserved).
SAFE_X0, SAFE_Y0, SAFE_X1, SAFE_Y1 = 60, 240, 900, 1500
SAFE_W = SAFE_X1 - SAFE_X0
SAFE_CX = (SAFE_X0 + SAFE_X1) / 2


def set_safe_zone(tokens):
    """Apply the active box from style tokens and derive overlay positions from it."""
    global SAFE_X0, SAFE_Y0, SAFE_X1, SAFE_Y1, SAFE_W, SAFE_CX
    global PROGRESS_Y, BRAND_Y, SOURCE_Y, CAPTION_BOTTOM, MASCOT_BOTTOM
    SAFE_X0, SAFE_Y0, SAFE_X1, SAFE_Y1 = active_box(tokens)
    SAFE_W = SAFE_X1 - SAFE_X0
    SAFE_CX = (SAFE_X0 + SAFE_X1) / 2
    PROGRESS_Y = SAFE_Y0 + 6            # thin chrome bar at the top of the active box
    BRAND_Y = SAFE_Y0 + 22              # brand tag
    SOURCE_Y = SAFE_Y1 - 16             # source attribution line, bottom inside active box
    CAPTION_BOTTOM = SOURCE_Y - 30      # caption pill bottom edge
    MASCOT_BOTTOM = CAPTION_BOTTOM - 10


PROGRESS_Y = BRAND_Y = SOURCE_Y = CAPTION_BOTTOM = MASCOT_BOTTOM = 0
set_safe_zone({})

FONT_DIR = "/usr/share/fonts/truetype/sand-box/google"
DEJAVU_B = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
# Font roles: (path, variable weight or None). Filled from style tokens in apply_fonts().
FONTS = {
    "display": [(os.path.join(FONT_DIR, "Anton", "Anton-Regular.ttf"), None), (DEJAVU_B, None)],
    "stat": [(os.path.join(FONT_DIR, "JetBrains Mono", "JetBrainsMono-VariableFont_wght.ttf"), 800), (DEJAVU_B, None)],
    "caption": [(os.path.join(FONT_DIR, "Inter", "Inter-VariableFont_opsz,wght.ttf"), 800), (DEJAVU_B, None)],
    "label": [(os.path.join(FONT_DIR, "Inter", "Inter-VariableFont_opsz,wght.ttf"), 700), (DEJAVU_B, None)],
    "source": [(os.path.join(FONT_DIR, "Inter", "Inter-VariableFont_opsz,wght.ttf"), 500),
               ("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", None)],
}


def apply_fonts(tokens):
    f = tokens.get("fonts", {})
    def pick(key, role, default_w):
        spec = f.get(key) or {}
        if spec.get("file") and os.path.exists(spec["file"]):
            FONTS[role][0] = (spec["file"], spec.get("variable_weight", default_w))
    pick("display_hook_headline", "display", None)
    pick("data_stat_number", "stat", 800)
    pick("caption_bold", "caption", 800)
    pick("label_bold", "label", 700)
    pick("label_source_caption", "source", 500)


UNKNOWN_VALUES = {"", "unknown", "n/a", "na", "none", "null", "-", "not available", "unspecified"}
BEAT_TYPES = ("title_hook", "map_zoom", "pin_drop", "heatmap_reveal", "bar_comparison", "stat_callout", "outro_cta")
MAP_BEATS = ("map_zoom", "pin_drop", "heatmap_reveal")

TEXT_KEYS = ("headline", "subtitle", "badge", "caption", "label", "source", "title", "text", "cta")


# ---------------------------------------------------------------- helpers
def hex_rgb(c, default=(255, 176, 32)):
    if c is None:
        return default
    if isinstance(c, (list, tuple)):
        return tuple(int(v) for v in c[:3])
    s = str(c).lstrip("#")
    if len(s) == 3:
        s = "".join(ch * 2 for ch in s)
    try:
        return tuple(int(s[i:i + 2], 16) for i in (0, 2, 4))
    except ValueError:
        return default


_font_cache = {}


def font(role, size):
    """role: display | stat | caption | label | source (or a list of paths)."""
    size = max(8, int(round(size)))
    cands = FONTS[role] if isinstance(role, str) else [(p, None) for p in role]
    key = (tuple(cands), size)
    if key not in _font_cache:
        f = None
        for p, w in cands:
            if os.path.exists(p):
                f = ImageFont.truetype(p, size)
                if w:
                    try:
                        axes = f.get_variation_axes()
                        vals = []
                        for ax in axes:
                            nm = ax.get("name", b"")
                            nm = nm.decode() if isinstance(nm, bytes) else str(nm)
                            vals.append(int(w) if "weight" in nm.lower() else ax.get("default"))
                        f.set_variation_by_axes(vals)
                    except Exception:
                        pass  # static font or Pillow without variable support
                break
        _font_cache[key] = f or ImageFont.load_default()
    return _font_cache[key]


def clamp(v, a=0.0, b=1.0):
    return max(a, min(b, v))


def ease_out_cubic(t):
    t = clamp(t)
    return 1 - (1 - t) ** 3


def ease_in_out_cubic(t):
    t = clamp(t)
    return 4 * t ** 3 if t < 0.5 else 1 - (-2 * t + 2) ** 3 / 2


def ease_out_back(t, s=1.70158):
    t = clamp(t)
    return 1 + (s + 1) * (t - 1) ** 3 + s * (t - 1) ** 2


def spring(t):
    """0 -> ~1 with a small overshoot."""
    t = clamp(t)
    return 1 - math.exp(-6.5 * t) * math.cos(9.0 * t)


def fmt_num(v, decimals=0, comma=True):
    if decimals:
        s = f"{v:,.{decimals}f}" if comma else f"{v:.{decimals}f}"
    else:
        s = f"{int(round(v)):,}" if comma else str(int(round(v)))
    return s


def text_size(draw, s, f, stroke=0):
    l, t, r, b = draw.textbbox((0, 0), s, font=f, stroke_width=stroke)
    return r - l, b - t, l, t


def fit_font(draw, s, paths, size, max_w, stroke=0, min_size=18):
    f = font(paths, size)
    while size > min_size and text_size(draw, s, f, stroke)[0] > max_w:
        size -= 2
        f = font(paths, size)
    return f


def wrap_text(draw, s, f, max_w):
    words = str(s).split()
    lines, cur = [], ""
    for w in words:
        trial = (cur + " " + w).strip()
        if not cur or text_size(draw, trial, f)[0] <= max_w:
            cur = trial
        else:
            lines.append(cur)
            cur = w
    if cur:
        lines.append(cur)
    return lines


def draw_center_text(draw, cx, cy, s, f, fill, stroke=0, stroke_fill=(0, 0, 0), alpha=255):
    """Draw text centered on (cx, cy)."""
    w, h, l, t = text_size(draw, s, f, stroke)
    if alpha < 255:
        fill = tuple(fill[:3]) + (int(alpha),)
        stroke_fill = tuple(stroke_fill[:3]) + (int(alpha),)
    draw.text((cx - w / 2 - l, cy - h / 2 - t), s, font=f, fill=fill, stroke_width=stroke, stroke_fill=stroke_fill)
    return w, h


def pill(draw, box, fill, radius=None, outline=None, width=0):
    x0, y0, x1, y1 = box
    r = radius if radius is not None else (y1 - y0) / 2
    draw.rounded_rectangle(box, radius=r, fill=fill, outline=outline, width=width)


def ascii_violations(obj, path="$"):
    bad = []
    if isinstance(obj, str):
        if any(ord(ch) > 127 for ch in obj):
            bad.append((path, obj))
    elif isinstance(obj, dict):
        for k, v in obj.items():
            bad += ascii_violations(v, f"{path}.{k}")
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            bad += ascii_violations(v, f"{path}[{i}]")
    return bad


# ---------------------------------------------------------------- sprites
def glow_sprite(radius, color, softness=0.55):
    size = int(radius * 4) | 1
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    d = np.sqrt((xx - size // 2) ** 2 + (yy - size // 2) ** 2) / radius
    a = np.exp(-(d ** 2) / (2 * softness ** 2 * 4)) * np.clip(1.6 - d / 2, 0, 1)
    img = np.zeros((size, size, 4), np.uint8)
    img[..., 0], img[..., 1], img[..., 2] = color
    img[..., 3] = (np.clip(a, 0, 1) * 255).astype(np.uint8)
    return Image.fromarray(img, "RGBA")


HEAT_STOPS = [(0.0, (20, 30, 90, 0)), (0.15, (40, 90, 220, 110)), (0.4, (0, 210, 230, 170)),
              (0.65, (255, 220, 60, 210)), (0.85, (255, 120, 30, 235)), (1.0, (255, 50, 80, 245))]


def heat_lut():
    lut = np.zeros((256, 4), np.float32)
    xs = np.linspace(0, 1, 256)
    for c in range(4):
        lut[:, c] = np.interp(xs, [s[0] for s in HEAT_STOPS], [s[1][c] for s in HEAT_STOPS])
    return lut


HEAT_LUT = heat_lut()


def placeholder_mascot(size=420):
    """Simple neutral placeholder used only when a mascot PNG is requested but missing."""
    img = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    d.ellipse([size * 0.1, size * 0.08, size * 0.9, size * 0.92], fill=(255, 176, 32, 255), outline=(20, 20, 30, 255), width=8)
    for ex in (0.36, 0.64):
        d.ellipse([size * ex - 26, size * 0.38 - 26, size * ex + 26, size * 0.38 + 26], fill=(255, 255, 255, 255))
        d.ellipse([size * ex - 12, size * 0.38 - 12, size * ex + 12, size * 0.38 + 12], fill=(20, 20, 30, 255))
    d.arc([size * 0.35, size * 0.5, size * 0.65, size * 0.72], 20, 160, fill=(20, 20, 30, 255), width=10)
    return img


# ---------------------------------------------------------------- renderer
class Renderer:
    def __init__(self, storyboard, base_dir=".", data_path=None, mascot_dir=None, fps=30, log=print,
                 style_tokens=None, target_duration=None):
        self._target_duration = target_duration
        self.sb = storyboard
        self.base_dir = base_dir
        self.fps = fps
        self.log = log
        self.warnings = []
        tok_path = style_tokens or self._resolve(storyboard.get("style_tokens"))
        self.tokens, self.tokens_desc = load_tokens(tok_path)
        set_safe_zone(self.tokens)
        apply_fonts(self.tokens)
        _font_cache.clear()
        C = self.tokens["colors"]
        self.theme = storyboard.get("theme", {}) or {}
        self.accent = hex_rgb(self.theme.get("accent", C.get("primary_accent_saffron")), (255, 159, 28))
        self.accent2 = hex_rgb(self.theme.get("accent2", C.get("secondary_accent_cyan")), (0, 229, 255))
        self.alert = hex_rgb(self.theme.get("alert", C.get("alert_highlight_coral")), (255, 77, 109))
        self.text_color = hex_rgb(self.theme.get("text", C.get("primary_text")), (248, 250, 252))
        self.muted = hex_rgb(C.get("muted_text"), (148, 163, 184))
        self.bg = hex_rgb(C.get("bg_dark_navy"), (11, 15, 26))
        self.surface = hex_rgb(C.get("map_surface"), (20, 30, 48))
        self.poses = dict((self.tokens.get("mascot") or {}).get("poses") or {})
        self.source = storyboard.get("source", "")
        self.show_progress = storyboard.get("progress_bar", True)
        self.mascot_dir = mascot_dir or self._resolve(storyboard.get("mascot_dir"))
        self.mascot_missing_mode = storyboard.get("mascot_missing", "placeholder")  # placeholder | skip
        self.beats = storyboard.get("beats", [])
        if not self.beats:
            raise ValueError("storyboard has no beats")
        for b in self.beats:
            if b.get("type") not in BEAT_TYPES:
                raise ValueError(f"unknown beat type: {b.get('type')!r}; allowed {BEAT_TYPES}")
        self.starts = []
        t = 0.0
        for b in self.beats:
            self.starts.append(t)
            t += float(b.get("duration", 3))
        self.duration = t
        self.transition = float(storyboard.get("transition", 0.3))
        target = getattr(self, "_target_duration", None) or storyboard.get("target_duration")
        if target:
            k = float(target) / self.duration
            for b in self.beats:
                b["duration"] = float(b.get("duration", 3)) * k
            self.starts = []
            t = 0.0
            for b in self.beats:
                self.starts.append(t)
                t += float(b["duration"])
            self.duration = t

        # data
        dp = data_path or self._resolve(storyboard.get("data"))
        self.data_path = dp
        self.records = load_data(dp) if dp else []
        self.points = points_array(self.records) if self.records else np.zeros((0, 2))
        self.stats = summary_stats(self.records) if self.records else {}
        self.boundaries = [self._resolve(p) for p in storyboard.get("boundaries", [])]
        pal = {"ocean": self.bg, "land": tuple(int(v * 0.82 + b * 0.18) for v, b in zip(self.surface, self.bg)),
               "land_hi": self.surface, "border": (58, 74, 104), "border_hi": self.accent2}
        self.basemap = BasemapCache(boundaries=self.boundaries, tiles=bool(storyboard.get("tiles", False)),
                                    highlight=storyboard.get("highlight", "India"), palette=pal)
        self.vign = vignette(W, H)
        self._bg_cache = {}
        self._heat_cache = {}
        self._mascots = {}
        self._backdrop = None

    def _resolve(self, p):
        if not p:
            return None
        return p if os.path.isabs(p) else os.path.normpath(os.path.join(self.base_dir, p))

    # ---------------------------------------------------------- cameras
    def default_camera_end(self):
        if len(self.points):
            b = self.points
            bbox = (b[:, 0].min(), b[:, 1].min(), b[:, 0].max(), b[:, 1].max())
            if bbox[2] - bbox[0] < 0.05 and bbox[3] - bbox[1] < 0.05:
                bbox = (bbox[0] - 0.05, bbox[1] - 0.05, bbox[2] + 0.05, bbox[3] + 0.05)
        else:
            bbox = (68.0, 6.5, 97.5, 37.5)
        c = Camera.fit_bbox(bbox, W, H, pad=1.35)
        return {"center": [c.cx, c.cy], "span": c.span}

    def india_camera(self):
        c = Camera.fit_bbox((68.0, 6.5, 97.5, 37.5), W, H, pad=1.2)
        # shift up a little so India sits in the visual stage above captions
        return {"center": [c.cx, c.cy - 1.5], "span": c.span}

    def camera_state(self, spec, default):
        if not spec:
            return dict(default)
        if spec == "india":
            return self.india_camera()
        if spec == "data":
            return self.default_camera_end()
        out = dict(default)
        if "bbox" in spec:
            c = Camera.fit_bbox(tuple(spec["bbox"]), W, H, pad=float(spec.get("pad", 1.3)))
            out = {"center": [c.cx, c.cy], "span": c.span}
        if "center" in spec:
            out["center"] = list(spec["center"])
        if "span" in spec:
            out["span"] = float(spec["span"])
        return out

    def beat_cameras(self, i):
        """Return (cam_from, cam_to) for beat i. If 'from' omitted, start from previous map beat end."""
        b = self.beats[i]
        prev_end = None
        for j in range(i - 1, -1, -1):
            if self.beats[j].get("type") in MAP_BEATS:
                prev_end = self.beat_cameras_end_cached(j)
                break
        if prev_end is None:
            prev_end = self.india_camera()
        cam_to = self.camera_state(b.get("camera"), prev_end if b.get("type") != "map_zoom" else self.default_camera_end())
        if b.get("type") == "map_zoom":
            cam_from = self.camera_state(b.get("from"), self.india_camera())
        else:
            cam_from = self.camera_state(b.get("from"), prev_end) if b.get("from") else cam_to
        return cam_from, cam_to

    def beat_cameras_end_cached(self, i):
        if not hasattr(self, "_end_cache"):
            self._end_cache = {}
        if i not in self._end_cache:
            self._end_cache[i] = self.beat_cameras(i)[1]
        return self._end_cache[i]

    @staticmethod
    def interp_cam(a, b, t):
        e = ease_in_out_cubic(t)
        cx = a["center"][0] + (b["center"][0] - a["center"][0]) * e
        cy = a["center"][1] + (b["center"][1] - a["center"][1]) * e
        span = math.exp(math.log(a["span"]) + (math.log(b["span"]) - math.log(a["span"])) * e)
        return Camera(cx, cy, span, W, H)

    def map_bg(self, cam):
        img = self.basemap.get(cam)
        k = cam.key()
        if k not in self._bg_cache:
            arr = np.asarray(img, dtype=np.float32) * self.vign
            if len(self._bg_cache) > 400:
                self._bg_cache.clear()
            self._bg_cache[k] = Image.fromarray(arr.astype(np.uint8), "RGB").convert("RGBA")
        return self._bg_cache[k].copy()

    # ---------------------------------------------------------- backdrops
    def backdrop(self, t, beat):
        if self._backdrop is None:
            yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
            g = np.clip(1 - np.sqrt(((xx - W / 2) / W) ** 2 + ((yy - H * 0.42) / H) ** 2) * 1.6, 0, 1)
            base = np.array(self.bg, np.float32)
            top = np.array(hex_rgb(self.theme.get("backdrop"), self.surface), np.float32) * 1.25
            arr = base + (top - base) * g[..., None]
            self._backdrop = arr
            self._bd_grid = (xx, yy)
        arr = self._backdrop.copy()
        xx, yy = self._bd_grid
        # subtle moving diagonal lines
        phase = (xx * 0.6 + yy * 0.8 + t * 40) / 90.0
        lines = (np.sin(phase * 2 * np.pi) > 0.93).astype(np.float32) * 10
        arr += lines[..., None]
        # soft accent glow drifting
        gx = W / 2 + math.sin(t * 0.7) * 160
        gy = H * 0.4 + math.cos(t * 0.5) * 120
        d = ((xx - gx) ** 2 + (yy - gy) ** 2) / (520 ** 2)
        glow = np.exp(-d) * 0.35
        arr += glow[..., None] * np.array(self.accent, np.float32)
        return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), "RGB").convert("RGBA")

    # ---------------------------------------------------------- mascot
    def mascot_image(self, spec):
        name = spec if isinstance(spec, str) else None
        if isinstance(spec, dict):
            name = spec.get("pose") or spec.get("image")
        key = name or "__default__"
        pose_path = None
        if name in self.poses:
            pose_path = self.poses[name]
        elif name is None and "curious_pointing" in self.poses and not self.mascot_dir:
            pose_path = self.poses["curious_pointing"]
        if key in self._mascots:
            return self._mascots[key]
        path = None
        if pose_path and os.path.exists(pose_path):
            path = pose_path
        elif self.mascot_dir and os.path.isdir(self.mascot_dir):
            if name and os.path.exists(os.path.join(self.mascot_dir, name)):
                path = os.path.join(self.mascot_dir, name)
            elif name and os.path.exists(name):
                path = name
            elif not name:
                pngs = sorted(f for f in os.listdir(self.mascot_dir) if f.lower().endswith(".png"))
                if pngs:
                    path = os.path.join(self.mascot_dir, pngs[0])
        img = None
        if path:
            img = Image.open(path).convert("RGBA")
            bbox = img.getbbox()
            if bbox:
                img = img.crop(bbox)
        elif self.mascot_missing_mode == "placeholder":
            img = placeholder_mascot()
            self.warnings.append(f"mascot '{key}' not found; placeholder used")
        else:
            self.warnings.append(f"mascot '{key}' not found; skipped")
        self._mascots[key] = img
        return img

    def draw_mascot(self, frame, beat, tb):
        spec = beat.get("mascot")
        if not spec:
            return
        img = self.mascot_image(spec)
        if img is None:
            return
        cfg = spec if isinstance(spec, dict) else {}
        target_h = int(cfg.get("height", 300))
        pos = cfg.get("position", "right")
        delay = float(cfg.get("delay", 0.15))
        p = spring((tb - delay) / 0.55)
        if tb < delay:
            return
        scale = target_h / img.height
        s = scale * (0.6 + 0.4 * p)
        w2, h2 = max(1, int(img.width * s)), max(1, int(img.height * s))
        # keep inside safe zone
        if w2 > SAFE_W:
            k = SAFE_W / w2
            w2, h2 = int(w2 * k), int(h2 * k)
        m = img.resize((w2, h2), Image.LANCZOS)
        if beat.get("type") in ("title_hook", "outro_cta") and not cfg.get("lock_bottom"):
            # keep the mascot in the lower part of the active box, below headline/badge/subtitle/CTA
            bottom = MASCOT_BOTTOM
        elif "bottom" in cfg:
            bottom = int(cfg["bottom"])
        elif beat.get("caption"):
            bottom = self.caption_top(beat) - 16   # sit just above the caption pill
        else:
            bottom = MASCOT_BOTTOM
        bottom = min(bottom, SAFE_Y1)
        if pos == "left":
            x = SAFE_X0
        elif pos == "center":
            x = int(SAFE_CX - w2 / 2)
        else:
            x = SAFE_X1 - w2
        x = max(SAFE_X0, min(x, SAFE_X1 - w2))
        y_final = bottom - h2
        y = int(y_final + (1 - p) * 260)  # slide up from below
        alpha = clamp((tb - delay) / 0.2)
        if alpha < 1:
            a = m.getchannel("A").point(lambda v: int(v * alpha))
            m.putalpha(a)
        # soft shadow
        sh = Image.new("RGBA", m.size, (0, 0, 0, 0))
        sh.putalpha(m.getchannel("A").point(lambda v: int(v * 0.45)))
        sh = sh.filter(ImageFilter.GaussianBlur(10))
        frame.alpha_composite(sh, (x + 6, max(0, y + 10)))
        frame.alpha_composite(m, (x, y))

    # ---------------------------------------------------------- overlays
    def caption_layout(self, beat):
        cap = beat.get("caption")
        d = ImageDraw.Draw(Image.new("RGB", (8, 8)))
        size = int(beat.get("caption_size", 58))
        max_w = SAFE_W - 70
        f = font("caption", size)
        lines = wrap_text(d, cap, f, max_w)
        while len(lines) > 3 and size > 34:
            size -= 4
            f = font("caption", size)
            lines = wrap_text(d, cap, f, max_w)
        lh = int(size * 1.22)
        tw = max(text_size(d, ln, f)[0] for ln in lines)
        pad_x, pad_y = 34, 22
        bw, bh = tw + pad_x * 2, lh * len(lines) + pad_y * 2 - int(size * 0.2)
        return f, lines, size, lh, pad_y, bw, bh

    def caption_top(self, beat):
        bh = self.caption_layout(beat)[-1]
        return CAPTION_BOTTOM - bh

    def draw_caption(self, frame, beat, tb, dur, mascot_side=None):
        cap = beat.get("caption")
        if not cap:
            return
        d = ImageDraw.Draw(frame)
        f, lines, size, lh, pad_y, bw, bh = self.caption_layout(beat)
        bottom = CAPTION_BOTTOM
        top = bottom - bh
        cx = SAFE_CX
        # entry: slide up + fade
        p = ease_out_cubic(tb / 0.35)
        alpha = int(255 * p)
        oy = int((1 - p) * 40)
        # exit fade at beat end
        fo = clamp((dur - tb) / 0.2)
        alpha = int(alpha * fo)
        if alpha <= 0:
            return
        layer = Image.new("RGBA", frame.size, (0, 0, 0, 0))
        ld = ImageDraw.Draw(layer)
        x0 = cx - bw / 2
        box = [x0, top + oy, x0 + bw, bottom + oy]
        style = beat.get("caption_style", "pill")
        if style == "pill":
            ld.rounded_rectangle(box, radius=28, fill=self.bg + (230,), outline=self.accent + (255,), width=4)
        for i, ln in enumerate(lines):
            cy = top + oy + pad_y + lh * i + lh / 2 - int(size * 0.1)
            col = self.text_color
            if style == "stroke":
                draw_center_text(ld, cx, cy, ln, f, col, stroke=8, stroke_fill=(0, 0, 0))
            else:
                draw_center_text(ld, cx, cy, ln, f, col)
        if alpha < 255:
            layer.putalpha(layer.getchannel("A").point(lambda v: int(v * alpha / 255)))
        frame.alpha_composite(layer)

    def draw_chrome(self, frame, gt, beat):
        d = ImageDraw.Draw(frame)
        if self.show_progress:
            x0, x1 = SAFE_X0, SAFE_X1
            d.rounded_rectangle([x0, PROGRESS_Y, x1, PROGRESS_Y + 8], radius=4, fill=(255, 255, 255, 45))
            p = clamp(gt / max(self.duration, 1e-6))
            if p > 0.005:
                d.rounded_rectangle([x0, PROGRESS_Y, x0 + max(8, (x1 - x0) * p), PROGRESS_Y + 8], radius=4,
                                    fill=self.accent + (230,))
        src = beat.get("source", self.source)
        if src:
            f = fit_font(d, src, "source", 28, SAFE_W)
            draw_center_text(d, SAFE_CX, SOURCE_Y, src, f, self.muted, stroke=3, stroke_fill=(0, 0, 0))
        tag = self.sb.get("brand")
        if tag:
            f = font("label", 30)
            w, h, l, t = text_size(d, tag, f)
            d.text((SAFE_X0 - l, BRAND_Y - t), tag, font=f, fill=self.accent + (235,))

    # ---------------------------------------------------------- beats
    def render_beat(self, i, tb):
        b = self.beats[i]
        dur = float(b.get("duration", 3))
        fn = getattr(self, "beat_" + b["type"])
        frame = fn(b, tb, dur, i)
        self.draw_mascot(frame, b, tb)
        self.draw_caption(frame, b, tb, dur)
        return frame

    def beat_title_hook(self, b, tb, dur, i):
        frame = self.backdrop(tb + self.starts[i], b)
        d = ImageDraw.Draw(frame)
        headline = str(b.get("headline", "")).upper()
        size = int(b.get("headline_size", 150))
        f = font("display", size)
        lines = b.get("headline_lines") or wrap_text(d, headline, f, SAFE_W)
        # shrink to fit
        while size > 50 and max(text_size(d, ln, f)[0] for ln in lines) > SAFE_W:
            size -= 4
            f = font("display", size)
            if not b.get("headline_lines"):
                lines = wrap_text(d, headline, f, SAFE_W)
        lh = int(size * 1.02)
        block_h = lh * len(lines)
        cy0 = float(b.get("headline_y", 760))
        top = cy0 - block_h / 2
        hi_words = set(w.upper() for w in b.get("highlight_words", []))
        wi = 0
        for li, ln in enumerate(lines):
            words = ln.split()
            widths = [text_size(d, w, f)[0] for w in words]
            space = text_size(d, " ", f)[0] + size * 0.18
            total = sum(widths) + space * (len(words) - 1)
            x = SAFE_CX - total / 2
            cy = top + lh * li + lh / 2
            for w, ww in zip(words, widths):
                delay = 0.08 * wi
                p = ease_out_back((tb - delay) / 0.45)
                a = clamp((tb - delay) / 0.18)
                wi += 1
                if a <= 0:
                    x += ww + space
                    continue
                col = self.accent if w.upper().strip(".,!?") in hi_words else self.text_color
                s = 0.7 + 0.3 * p
                # render word on its own layer for scaling
                pad = 30
                wl = Image.new("RGBA", (int(ww + pad * 2), int(lh + pad * 2)), (0, 0, 0, 0))
                wd = ImageDraw.Draw(wl)
                draw_center_text(wd, wl.width / 2, wl.height / 2, w, f, col + (int(255 * a),), stroke=6,
                                 stroke_fill=(0, 0, 0, int(230 * a)))
                if abs(s - 1) > 0.01:
                    wl = wl.resize((max(1, int(wl.width * s)), max(1, int(wl.height * s))), Image.BICUBIC)
                frame.alpha_composite(wl, (int(x + ww / 2 - wl.width / 2), int(cy - wl.height / 2 + (1 - p) * 30)))
                x += ww + space
        y = top + block_h + 40
        badge = b.get("badge")
        if badge:
            delay = 0.1 * wi + 0.15
            p = ease_out_back((tb - delay) / 0.5)
            if tb > delay:
                bf = fit_font(d, badge, "caption", int(b.get("badge_size", 54)), SAFE_W - 120)
                tw, th, _, _ = text_size(d, badge, bf)
                bw, bh = tw + 80, max(th + 44, 96)
                s = 0.6 + 0.4 * p
                layer = Image.new("RGBA", (int(bw), int(bh)), (0, 0, 0, 0))
                ld = ImageDraw.Draw(layer)
                ld.rounded_rectangle([0, 0, bw - 1, bh - 1], radius=bh / 2, fill=self.accent + (255,))
                draw_center_text(ld, bw / 2, bh / 2, badge, bf, (12, 14, 24))
                if abs(s - 1) > 0.01:
                    layer = layer.resize((max(1, int(bw * s)), max(1, int(bh * s))), Image.BICUBIC)
                frame.alpha_composite(layer, (int(SAFE_CX - layer.width / 2), int(y + bh / 2 - layer.height / 2)))
            y += 130
        sub = b.get("subtitle")
        if sub:
            delay = 0.1 * wi + 0.35
            a = clamp((tb - delay) / 0.4)
            if a > 0:
                sf = fit_font(d, sub, "label", int(b.get("subtitle_size", 50)), SAFE_W)
                draw_center_text(d, SAFE_CX, y + 20, sub, sf, (225, 232, 245), stroke=4, stroke_fill=(0, 0, 0),
                                 alpha=int(255 * a))
        return frame

    def _map_title(self, frame, b, tb):
        t = b.get("headline")
        if not t:
            return
        d = ImageDraw.Draw(frame)
        a = clamp(tb / 0.4)
        f = fit_font(d, t.upper(), "display", int(b.get("headline_size", 84)), SAFE_W)
        cy = SAFE_Y0 + (125 if self.sb.get("brand") else 70) + (1 - ease_out_cubic(tb / 0.4)) * -30
        draw_center_text(d, SAFE_CX, cy, t.upper(), f, self.text_color, stroke=6, stroke_fill=(0, 0, 0), alpha=int(255 * a))

    def beat_map_zoom(self, b, tb, dur, i):
        c0, c1 = self.beat_cameras(i)
        cam = self.interp_cam(c0, c1, tb / max(dur, 1e-6))
        frame = self.map_bg(cam)
        if b.get("show_points"):
            self._draw_points(frame, cam, self.points, self.accent2, radius=5, alpha=200)
        self._map_title(frame, b, tb)
        return frame

    def _splat(self, xs, ys, radius, shape="disk"):
        """Vectorized raster of dots: returns float mask HxW in [0, 1]-ish (counts clipped)."""
        m = np.zeros(H * W, np.float32)
        if len(xs) == 0:
            return m.reshape(H, W)
        xi = np.rint(xs).astype(np.int64)
        yi = np.rint(ys).astype(np.int64)
        r = max(0, int(round(radius)))
        for dy in range(-r - 1, r + 2):
            for dx in range(-r - 1, r + 2):
                d2 = dx * dx + dy * dy
                if shape == "disk":
                    cov = min(1.0, max(0.0, radius + 0.5 - math.sqrt(d2)))
                else:
                    cov = 1.0
                if cov <= 0:
                    continue
                X = xi + dx
                Y = yi + dy
                ok = (X >= 0) & (X < W) & (Y >= 0) & (Y < H)
                if ok.any():
                    m += np.bincount(Y[ok] * W + X[ok], weights=None, minlength=H * W).astype(np.float32) * cov
        return np.clip(m.reshape(H, W), 0, 1) if shape == "disk" else m.reshape(H, W)

    @staticmethod
    def _overlay_mask(frame, mask, color, alpha):
        if mask.max() <= 0:
            return
        a = np.clip(mask, 0, 1) * (alpha / 255.0)
        layer = np.zeros((H, W, 4), np.uint8)
        layer[..., 0], layer[..., 1], layer[..., 2] = tuple(color)[:3]
        layer[..., 3] = (a * 255).astype(np.uint8)
        frame.alpha_composite(Image.fromarray(layer, "RGBA"))

    def _auto_radius(self, b, n):
        if "dot_radius" in b:
            return float(b["dot_radius"])
        if n > 20000:
            return 2.0
        if n > 5000:
            return 3.0
        if n > 1000:
            return 4.5
        return 7.0

    def _draw_points(self, frame, cam, pts, color, radius=6, alpha=255, upto=None):
        if len(pts) == 0:
            return
        if upto is not None:
            pts = pts[:upto]
        xs, ys = cam.project(pts[:, 0], pts[:, 1])
        self._overlay_mask(frame, self._splat(xs, ys, radius), color, alpha)

    def _order_points(self, b):
        pts = self.points
        order = b.get("order", "north_south")
        if len(pts) == 0:
            return pts
        if order == "north_south":
            idx = np.argsort(-pts[:, 1], kind="stable")
        elif order == "south_north":
            idx = np.argsort(pts[:, 1], kind="stable")
        elif order == "west_east":
            idx = np.argsort(pts[:, 0], kind="stable")
        else:
            idx = np.arange(len(pts))
        return pts[idx]

    def _counter(self, frame, value, label, tb, pos="top", accent=None):
        d = ImageDraw.Draw(frame)
        accent = accent or self.accent
        txt = fmt_num(value)
        f = font("stat", 104)
        lf = font("label", 36)
        tw, th, _, _ = text_size(d, txt, f)
        lw = text_size(d, label, lf)[0] if label else 0
        bw = max(tw, lw) + 90
        bh = 190 if label else 150
        bw = min(max(bw, 300), SAFE_W)
        if pos == "top":
            top = SAFE_Y0 + 130
        else:
            top = 1000
        x0 = SAFE_CX - bw / 2
        layer = Image.new("RGBA", frame.size, (0, 0, 0, 0))
        ld = ImageDraw.Draw(layer)
        ld.rounded_rectangle([x0, top, x0 + bw, top + bh], radius=32, fill=self.surface + (228,), outline=self.accent + (255,), width=4)
        draw_center_text(ld, SAFE_CX, top + (72 if label else bh / 2), txt, f, accent)
        if label:
            draw_center_text(ld, SAFE_CX, top + 150, label.upper(), lf, (230, 236, 246))
        frame.alpha_composite(layer)

    def beat_pin_drop(self, b, tb, dur, i):
        c0, c1 = self.beat_cameras(i)
        cam = self.interp_cam(c0, c1, tb / max(dur, 1e-6)) if b.get("from") else Camera(c1["center"][0], c1["center"][1], c1["span"], W, H)
        frame = self.map_bg(cam)
        pts = self._order_points(b)
        n = len(pts)
        total = int(b.get("count_to", n))
        start = float(b.get("drop_start", 0.2))
        end = float(b.get("drop_end", max(start + 0.5, dur - 0.6)))
        prog = clamp((tb - start) / max(end - start, 1e-6))
        k = int(round(n * prog))
        color = hex_rgb(b.get("color"), self.accent)
        r = self._auto_radius(b, n)
        if n:
            xs, ys = cam.project(pts[:, 0], pts[:, 1])
            landed = max(0, k - 6)
            # glow: blurred splat of landed pins, then scaled down (fast, independent of count)
            gm = self._splat(xs[:landed], ys[:landed], r * 1.6)
            if gm.max() > 0:
                gm = gaussian_filter(gm, sigma=6)
                gm = gm / max(gm.max(), 1e-6) * np.clip(gm * 6, 0, 1) ** 0.5
                self._overlay_mask(frame, np.clip(gm * 1.8, 0, 1), color, 150)
            # landed dots (vectorized)
            self._overlay_mask(frame, self._splat(xs[:landed], ys[:landed], r), color, 255)
            # newest pins: pop scale + ripple (at most 6 points, plain drawing)
            ripple = Image.new("RGBA", frame.size, (0, 0, 0, 0))
            rd = ImageDraw.Draw(ripple)
            for j in range(landed, k):
                tj = start + (j + 1) / max(n, 1) * (end - start)
                age = tb - tj
                x, y = float(xs[j]), float(ys[j])
                pop = 1 + 0.9 * math.exp(-age * 9) if age >= 0 else 1
                rr = r * pop
                rd.ellipse([x - rr, y - rr, x + rr, y + rr], fill=color + (255,), outline=(255, 255, 255, 220), width=2)
                if 0 <= age < 0.6:
                    q = age / 0.6
                    rad = r * 2 + q * 46
                    rd.ellipse([x - rad, y - rad, x + rad, y + rad], outline=color + (int(200 * (1 - q)),), width=4)
            frame.alpha_composite(ripple)
        if b.get("counter", True):
            val = total * prog
            self._counter(frame, val, b.get("counter_label", "mapped"), tb, pos=b.get("counter_position", "top"))
        self._map_title(frame, b, tb)
        return frame

    def _heat(self, cam, pts, sigma):
        k = (cam.key(), round(sigma, 2), len(pts))
        if k in self._heat_cache:
            return self._heat_cache[k]
        acc = np.zeros((H, W), np.float32)
        if len(pts):
            xs, ys = cam.project(pts[:, 0], pts[:, 1])
            m = (xs >= 0) & (xs < W) & (ys >= 0) & (ys < H)
            np.add.at(acc, (ys[m].astype(int), xs[m].astype(int)), 1.0)
        dens = gaussian_filter(acc, sigma=sigma)
        if dens.max() > 0:
            # log compression keeps small clusters visible next to big hotspots
            norm = np.log1p(dens / dens.max() * 60) / math.log1p(60)
        else:
            norm = dens
        idx = np.clip(norm * 255, 0, 255).astype(np.uint8)
        rgba = HEAT_LUT[idx].astype(np.uint8)
        rgba[..., 3] = (rgba[..., 3] * np.clip(norm * 3.0, 0, 1)).astype(np.uint8)
        img = Image.fromarray(rgba, "RGBA")
        self._heat_cache[k] = (img, dens)
        return img, dens

    def _peaks(self, dens, k, min_dist=170):
        peaks = []
        d = dens.copy()
        for _ in range(k):
            j = int(np.argmax(d))
            y, x = divmod(j, W)
            if d[y, x] <= 0:
                break
            peaks.append((x, y))
            y0, y1 = max(0, y - min_dist), min(H, y + min_dist)
            x0, x1 = max(0, x - min_dist), min(W, x + min_dist)
            d[y0:y1, x0:x1] = 0
        return peaks

    def beat_heatmap_reveal(self, b, tb, dur, i):
        c0, c1 = self.beat_cameras(i)
        cam = Camera(c1["center"][0], c1["center"][1], c1["span"], W, H)
        frame = self.map_bg(cam)
        sigma = float(b.get("sigma", 34))
        heat, dens = self._heat(cam, self.points, sigma)
        p = ease_in_out_cubic(tb / max(dur * float(b.get("reveal_fraction", 0.55)), 1e-6))
        if p > 0:
            layer = heat.copy()
            if p < 1:
                # radial reveal from the hottest point
                peaks = self._peaks(dens, 1)
                cx, cy = peaks[0] if peaks else (W / 2, H / 2)
                yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
                dist = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
                maxd = math.hypot(W, H)
                mask = np.clip((p * maxd * 1.05 - dist) / 160.0, 0, 1)
                a = np.asarray(layer.getchannel("A"), dtype=np.float32) * mask
                layer.putalpha(Image.fromarray(a.astype(np.uint8)))
            op = float(b.get("opacity", 0.85))
            layer.putalpha(layer.getchannel("A").point(lambda v: int(v * op)))
            frame.alpha_composite(layer)
        if b.get("show_points", True):
            self._draw_points(frame, cam, self.points, (255, 255, 255), radius=2.5, alpha=110)
        # hotspot callout pills
        calls = b.get("hotspots", [])
        if calls:
            peaks = self._peaks(dens, len(calls))
            placed = self._place_callouts(b, peaks[:len(calls)], calls)
            t0 = dur * float(b.get("reveal_fraction", 0.55)) * 0.8
            for ci, (c, (px_, py_), box) in enumerate(zip(calls, peaks, placed)):
                delay = t0 + ci * 0.25
                q = ease_out_back((tb - delay) / 0.45)
                if tb < delay:
                    continue
                label = c if isinstance(c, str) else c.get("label", "")
                self._callout(frame, px_, py_, label, q, ci, box)
        self._map_title(frame, b, tb)
        return frame

    def _mascot_box(self, beat):
        spec = beat.get("mascot")
        if not spec:
            return None
        img = self.mascot_image(spec)
        if img is None:
            return None
        cfg = spec if isinstance(spec, dict) else {}
        h = int(cfg.get("height", 300))
        w = int(img.width * h / img.height)
        pos = cfg.get("position", "right")
        if "bottom" in cfg and beat.get("type") not in ("title_hook", "outro_cta"):
            bottom = int(cfg["bottom"])
        elif beat.get("caption"):
            bottom = self.caption_top(beat) - 16
        else:
            bottom = MASCOT_BOTTOM
        bottom = min(bottom, SAFE_Y1)
        x0 = SAFE_X0 if pos == "left" else (SAFE_X1 - w if pos != "center" else SAFE_CX - w / 2)
        return (x0, bottom - h, x0 + w, bottom)

    @staticmethod
    def _overlap(a, b, pad=10):
        return not (a[2] + pad <= b[0] or b[2] + pad <= a[0] or a[3] + pad <= b[1] or b[3] + pad <= a[1])

    def _place_callouts(self, beat, peaks, calls):
        """Pick a pill box for each hotspot that stays in the safe zone and avoids caption, mascot, other pills."""
        d = ImageDraw.Draw(Image.new("RGB", (8, 8)))
        f = font("caption", 38)
        obstacles = []
        if beat.get("caption"):
            _, _, _, _, _, bw, bh = self.caption_layout(beat)
            obstacles.append((SAFE_CX - bw / 2, CAPTION_BOTTOM - bh, SAFE_CX + bw / 2, CAPTION_BOTTOM))
        mb = self._mascot_box(beat)
        if mb:
            obstacles.append(mb)
        if beat.get("headline"):
            obstacles.append((SAFE_X0, SAFE_Y0 + 60, SAFE_X1, SAFE_Y0 + 170))
        placed = []
        for (x, y), c in zip(peaks, calls):
            label = c if isinstance(c, str) else c.get("label", "")
            tw = text_size(d, label, f)[0]
            bw, bh = tw + 48, 70
            best, best_cost = None, None
            for dist in (40, 90, 150, 220, 300):
                for ang in range(0, 360, 15):
                    cx = x + (dist + bw / 2) * math.cos(math.radians(ang))
                    cy = y + (dist + bh / 2) * math.sin(math.radians(ang))
                    box = (cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2)
                    if box[0] < SAFE_X0 or box[2] > SAFE_X1 or box[1] < SAFE_Y0 + 20 or box[3] > SAFE_Y1:
                        continue
                    if any(self._overlap(box, o) for o in obstacles + placed):
                        continue
                    # avoid covering other hotspot peaks
                    if any(box[0] - 20 < px < box[2] + 20 and box[1] - 20 < py < box[3] + 20
                           for px, py in peaks if (px, py) != (x, y)):
                        continue
                    cost = dist + (15 if math.sin(math.radians(ang)) > 0.3 else 0)
                    if best_cost is None or cost < best_cost:
                        best, best_cost = box, cost
                if best is not None:
                    break
            if best is None:
                best = (max(SAFE_X0, min(x - bw / 2, SAFE_X1 - bw)), max(SAFE_Y0 + 20, y - bh - 40),
                        0, 0)
                best = (best[0], best[1], best[0] + bw, best[1] + bh)
            placed.append(best)
        return placed

    def _callout(self, frame, x, y, label, q, idx, box=None):
        d = ImageDraw.Draw(frame)
        col = self.accent
        # pulsing ring on the hotspot
        pulse = 18 + 6 * math.sin(q * 6 + idx)
        d.ellipse([x - pulse, y - pulse, x + pulse, y + pulse], outline=col + (int(230 * clamp(q)),), width=5)
        f = font("caption", 38)
        tw, th, _, _ = text_size(d, label, f)
        bw, bh = tw + 48, 70
        # place pill to the right of the point if it fits in safe zone, else left; above or below alternately
        if box is not None:
            bx0, by0, bx1, by1 = box
            right = (bx0 + bx1) / 2 >= x
        else:
            right = x + 40 + bw <= SAFE_X1
            bx0 = x + 40 if right else x - 40 - bw
            bx0 = max(SAFE_X0, min(bx0, SAFE_X1 - bw))
            by0 = y - bh - 40 if idx % 2 == 0 else y + 40
            by0 = max(SAFE_Y0 + 120, min(by0, 1180 - bh))
        s = 0.7 + 0.3 * q
        layer = Image.new("RGBA", frame.size, (0, 0, 0, 0))
        ld = ImageDraw.Draw(layer)
        # leader line from hotspot to the nearest point on the pill edge
        tx = min(max(x, bx0), bx0 + bw)
        ty = min(max(y, by0), by0 + bh)
        if not (bx0 <= x <= bx0 + bw and by0 <= y <= by0 + bh):
            ld.line([(x, y), (tx, ty)], fill=col + (230,), width=4)
        ld.rounded_rectangle([bx0, by0, bx0 + bw, by0 + bh], radius=bh / 2, fill=self.bg + (238,), outline=col + (255,), width=4)
        draw_center_text(ld, bx0 + bw / 2, by0 + bh / 2, label, f, (255, 255, 255))
        if q < 1:
            layer.putalpha(layer.getchannel("A").point(lambda v: int(v * clamp(q * 1.5))))
        frame.alpha_composite(layer)

    def beat_bar_comparison(self, b, tb, dur, i):
        frame = self.backdrop(tb + self.starts[i], b)
        d = ImageDraw.Draw(frame)
        title = b.get("headline", "")
        if title:
            f = fit_font(d, title.upper(), "display", int(b.get("headline_size", 92)), SAFE_W)
            a = clamp(tb / 0.35)
            draw_center_text(d, SAFE_CX, SAFE_Y0 + 70, title.upper(), f, self.text_color, stroke=6,
                             stroke_fill=(0, 0, 0), alpha=int(255 * a))
        items = b.get("items", [])
        if not items and b.get("group_by"):
            st = summary_stats(self.records, b["group_by"], top_n=10 ** 6)
            skip = set(x.lower() for x in b.get("exclude", [])) | UNKNOWN_VALUES
            items = [{"label": k, "value": v} for k, v in st["top_categories"]
                     if str(k).strip() and str(k).strip().lower() not in skip][:int(b.get("top_n", 6))]
        if not items:
            return frame
        vals = [float(it.get("value", 0)) for it in items]
        vmax = max(max(vals), 1e-9)
        n = len(items)
        top = SAFE_Y0 + 190
        bottom_limit = 1180 if b.get("mascot") else 1230
        gap = 26
        row_h = min(150, (bottom_limit - top - gap * (n - 1)) / n)
        lf = font("label", int(min(44, row_h * 0.36)))
        vf = font("stat", int(min(56, row_h * 0.46)))
        suffix = b.get("value_suffix", "")
        prefix = b.get("value_prefix", "")
        decimals = int(b.get("decimals", 0))
        highlight = b.get("highlight_index")
        for j, it in enumerate(items):
            y0 = top + j * (row_h + gap)
            delay = 0.25 + j * 0.14
            p = ease_out_cubic((tb - delay) / 0.8)
            a = clamp((tb - delay + 0.15) / 0.25)
            if a <= 0:
                continue
            col = hex_rgb(it.get("color"), self.accent if (highlight is None or highlight == j) else self.accent2)
            card = Image.new("RGBA", frame.size, (0, 0, 0, 0))
            cd = ImageDraw.Draw(card)
            cd.rounded_rectangle([SAFE_X0, y0, SAFE_X1, y0 + row_h], radius=26, fill=self.surface + (224,)) 
            # label
            lab = str(it.get("label", ""))
            lfit = fit_font(cd, lab, "label", lf.size, SAFE_W * 0.62)
            cd.text((SAFE_X0 + 32, y0 + row_h * 0.30), lab, font=lfit, fill=(235, 240, 250), anchor="lm")
            # value
            vtxt = prefix + fmt_num(vals[j] * p, decimals) + suffix
            cd.text((SAFE_X1 - 32, y0 + row_h * 0.30), vtxt, font=vf, fill=col, anchor="rm")
            # bar track + fill
            tx0, tx1 = SAFE_X0 + 32, SAFE_X1 - 32
            by = y0 + row_h * 0.72
            bh = max(14, row_h * 0.2)
            cd.rounded_rectangle([tx0, by - bh / 2, tx1, by + bh / 2], radius=bh / 2, fill=(255, 255, 255, 28))
            fw = (tx1 - tx0) * (vals[j] / vmax) * p
            if fw > 2:
                cd.rounded_rectangle([tx0, by - bh / 2, tx0 + max(fw, bh), by + bh / 2], radius=bh / 2, fill=col + (255,))
            if a < 1:
                card.putalpha(card.getchannel("A").point(lambda v: int(v * a)))
            ox = int((1 - a) * -40)
            frame.alpha_composite(card, (ox, 0))
        return frame

    def beat_stat_callout(self, b, tb, dur, i):
        if b.get("background") == "map":
            c = self.camera_state(b.get("camera"), self.india_camera())
            frame = self.map_bg(Camera(c["center"][0], c["center"][1], c["span"], W, H))
            if b.get("show_points", True):
                self._draw_points(frame, Camera(c["center"][0], c["center"][1], c["span"], W, H), self.points,
                                  self.accent, radius=4, alpha=170)
            shade = Image.new("RGBA", frame.size, (5, 7, 14, 110))
            frame.alpha_composite(shade)
        else:
            frame = self.backdrop(tb + self.starts[i], b)
        d = ImageDraw.Draw(frame)
        value = b.get("value", "count")
        if value == "count":
            value = len(self.points) if len(self.points) else len(self.records)
        p = ease_out_cubic(tb / float(b.get("count_duration", min(1.6, dur * 0.6))))
        pre, suf = str(b.get("value_prefix", "")), str(b.get("value_suffix", ""))
        decimals = b.get("decimals")
        target = None
        if isinstance(value, (int, float)):
            target = float(value)
        else:
            m = re.match(r"^(\D*?)(\d[\d,]*(?:\.\d+)?)(.*)$", str(value).strip())
            if m:
                pre = pre or m.group(1)
                suf = m.group(3) + suf
                num = m.group(2)
                target = float(num.replace(",", ""))
                if decimals is None:
                    decimals = len(num.split(".")[1]) if "." in num else 0
        decimals = int(decimals or 0)
        if target is None:
            final_txt = str(value)
            txt = final_txt
        else:
            final_txt = pre + fmt_num(target, decimals) + suf
            txt = pre + fmt_num(target * p, decimals) + suf
        label = str(b.get("label", "")).upper()
        sub = b.get("subtitle")
        # hero card
        cw = SAFE_W
        ch = 520 if sub else 440
        cy = float(b.get("card_y", 760))
        x0, y0 = SAFE_CX - cw / 2, cy - ch / 2
        s_in = ease_out_back(tb / 0.5)
        layer = Image.new("RGBA", frame.size, (0, 0, 0, 0))
        ld = ImageDraw.Draw(layer)
        ld.rounded_rectangle([x0, y0, x0 + cw, y0 + ch], radius=44, fill=self.surface + (228,), outline=self.accent + (255,), width=4)
        if label:
            lf = fit_font(ld, label, "label", 48, cw - 80)
            draw_center_text(ld, SAFE_CX, y0 + 80, label, lf, (225, 232, 245))
        vf = fit_font(ld, final_txt, "stat", 190, cw - 80)
        draw_center_text(ld, SAFE_CX, y0 + (250 if label else 210), txt, vf, self.accent)
        if sub:
            sf = fit_font(ld, sub, "label", 46, cw - 80)
            draw_center_text(ld, SAFE_CX, y0 + ch - 80, sub, sf, self.text_color)
        if s_in < 0.999:
            sc = 0.8 + 0.2 * s_in
            nw, nh = int(W * sc), int(H * sc)
            small = layer.resize((nw, nh), Image.BICUBIC)
            canvas = Image.new("RGBA", frame.size, (0, 0, 0, 0))
            canvas.paste(small, (int(SAFE_CX - SAFE_CX * sc), int(cy - cy * sc)))
            layer = canvas
            layer.putalpha(layer.getchannel("A").point(lambda v: int(v * clamp(tb / 0.25))))
        frame.alpha_composite(layer)
        return frame

    def beat_outro_cta(self, b, tb, dur, i):
        frame = self.backdrop(tb + self.starts[i], b)
        d = ImageDraw.Draw(frame)
        headline = str(b.get("headline", "FOLLOW FOR MORE")).upper()
        lines = b.get("headline_lines") or None
        size = int(b.get("headline_size", 130))
        f = font("display", size)
        if lines is None:
            lines = wrap_text(d, headline, f, SAFE_W)
        while size > 50 and max(text_size(d, ln, f)[0] for ln in lines) > SAFE_W:
            size -= 4
            f = font("display", size)
        p = ease_out_back(tb / 0.5)
        a = clamp(tb / 0.3)
        lh = int(size * 1.04)
        cy0 = 700
        for li, ln in enumerate(lines):
            draw_center_text(d, SAFE_CX, cy0 + (li - (len(lines) - 1) / 2) * lh + (1 - p) * 40, ln, f,
                             self.accent if li == len(lines) - 1 and len(lines) > 1 else self.text_color,
                             stroke=6, stroke_fill=(0, 0, 0), alpha=int(255 * a))
        y = cy0 + lh * len(lines) / 2 + 80
        cta = b.get("cta")
        if cta:
            delay = 0.35
            q = ease_out_back((tb - delay) / 0.45)
            if tb > delay:
                pulse = 1 + 0.025 * math.sin((tb - delay) * 7)
                cf = fit_font(d, cta, "caption", 56, SAFE_W - 140)
                tw, th, _, _ = text_size(d, cta, cf)
                bw, bh = tw + 110, 120
                layer = Image.new("RGBA", (int(bw), int(bh)), (0, 0, 0, 0))
                ld = ImageDraw.Draw(layer)
                ld.rounded_rectangle([0, 0, bw - 1, bh - 1], radius=bh / 2, fill=self.accent + (255,))
                draw_center_text(ld, bw / 2, bh / 2, cta, cf, (12, 14, 24))
                s = (0.6 + 0.4 * q) * pulse
                layer = layer.resize((max(1, int(bw * s)), max(1, int(bh * s))), Image.BICUBIC)
                frame.alpha_composite(layer, (int(SAFE_CX - layer.width / 2), int(y + 60 - layer.height / 2)))
            y += 170
        sub = b.get("subtitle")
        if sub:
            aa = clamp((tb - 0.6) / 0.4)
            if aa > 0:
                sf = fit_font(d, sub, "label", 46, SAFE_W)
                draw_center_text(d, SAFE_CX, y + 20, sub, sf, (225, 232, 245), stroke=4, stroke_fill=(0, 0, 0), alpha=int(255 * aa))
        credit = b.get("credit")
        if credit:
            aa = clamp((tb - 0.8) / 0.4)
            cf = fit_font(d, credit, "source", 32, SAFE_W)
            draw_center_text(d, SAFE_CX, SOURCE_Y - 60, credit, cf, (190, 200, 220), stroke=3, stroke_fill=(0, 0, 0),
                             alpha=int(255 * aa))
        return frame

    # ---------------------------------------------------------- timeline
    def beat_index(self, gt):
        for i in range(len(self.beats) - 1, -1, -1):
            if gt >= self.starts[i] - 1e-9:
                return i
        return 0

    def frame_at(self, gt):
        i = self.beat_index(gt)
        tb = gt - self.starts[i]
        frame = self.render_beat(i, tb)
        # crossfade from previous beat
        if i > 0 and tb < self.transition:
            prev = self.beats[i - 1]
            prev_dur = float(prev.get("duration", 3))
            pf = self.render_beat(i - 1, prev_dur + tb)
            frame = Image.blend(pf, frame, ease_in_out_cubic(tb / self.transition))
        self.draw_chrome(frame, gt, self.beats[i])
        # global fade in/out
        fi = float(self.sb.get("fade_in", 0.25))
        fo = float(self.sb.get("fade_out", 0.4))
        k = min(1.0, gt / fi if fi > 0 else 1.0, (self.duration - gt) / fo if fo > 0 else 1.0)
        rgb = frame.convert("RGB")
        if k < 1:
            rgb = Image.blend(Image.new("RGB", rgb.size, (0, 0, 0)), rgb, clamp(k))
        return rgb

    def frames(self):
        n = int(round(self.duration * self.fps))
        for f in range(n):
            yield self.frame_at(f / self.fps)

    def keyframe_times(self):
        out = []
        for i, b in enumerate(self.beats):
            dur = float(b.get("duration", 3))
            out.append((self.starts[i] + dur * float(b.get("keyframe", 0.85)), i, b["type"]))
        return out
