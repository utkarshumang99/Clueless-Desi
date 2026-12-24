#!/usr/bin/env python3
"""style_tokens.py - load design tokens (palette, fonts, safe zones, mascot poses).

Default: Bablu's CD-020 style tokens if present at
  /workspace/team/outputs/CD-020/mascot/CD-020_style-tokens_v01_20261225.json
Fallback: built-in tokens below (same values), used when the file is missing or unreadable.
Override with --style-tokens on render_reel.py.
"""
from __future__ import annotations

import copy
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_TOKENS_PATH = os.path.normpath(os.path.join(HERE, "..", "mascot", "CD-020_style-tokens_v01_20261225.json"))
MASCOT_DIR = os.path.normpath(os.path.join(HERE, "..", "mascot"))
GF = "/usr/share/fonts/truetype/sand-box/google"

BUILTIN = {
    "colors": {
        "bg_dark_navy": "#0B0F1A",
        "map_surface": "#141E30",
        "primary_accent_saffron": "#FF9F1C",
        "secondary_accent_cyan": "#00E5FF",
        "alert_highlight_coral": "#FF4D6D",
        "primary_text": "#F8FAFC",
        "muted_text": "#94A3B8",
    },
    "fonts": {
        "display_hook_headline": {"file": GF + "/Anton/Anton-Regular.ttf"},
        "data_stat_number": {"file": GF + "/JetBrains Mono/JetBrainsMono-VariableFont_wght.ttf", "variable_weight": 800},
        "label_source_caption": {"file": GF + "/Inter/Inter-VariableFont_opsz,wght.ttf", "variable_weight": 500},
        "caption_bold": {"file": GF + "/Inter/Inter-VariableFont_opsz,wght.ttf", "variable_weight": 800},
        "label_bold": {"file": GF + "/Inter/Inter-VariableFont_opsz,wght.ttf", "variable_weight": 700},
    },
    "safe_zones": {"active_content_and_mascot": {"x": [60, 900], "y": [240, 1500]}},
    "mascot": {
        "poses": {
            "curious_pointing": MASCOT_DIR + "/CD-020_mascot_curious-pointing_v01_20261225.png",
            "shocked_mindblown": MASCOT_DIR + "/CD-020_mascot_shocked-mindblown_v01_20261225.png",
            "proud_stat": MASCOT_DIR + "/CD-020_mascot_proud-stat_v01_20261225.png",
            "waving_outro": MASCOT_DIR + "/CD-020_mascot_waving-outro_v01_20261225.png",
        }
    },
}


def _merge(base, over):
    for k, v in (over or {}).items():
        if isinstance(v, dict) and isinstance(base.get(k), dict):
            _merge(base[k], v)
        else:
            base[k] = v
    return base


def load_tokens(path=None):
    """Return (tokens dict, description of where they came from)."""
    tokens = copy.deepcopy(BUILTIN)
    use = path or DEFAULT_TOKENS_PATH
    if path and not os.path.exists(path):
        raise FileNotFoundError(path)
    if os.path.exists(use):
        try:
            with open(use, encoding="utf-8") as fh:
                data = json.load(fh)
            _merge(tokens, {k: v for k, v in data.items() if k in ("colors", "fonts", "safe_zones", "mascot")})
            return tokens, "style tokens: " + use
        except Exception as e:  # unreadable -> fallback
            return tokens, f"style tokens: built-in fallback ({use} unreadable: {e})"
    return tokens, "style tokens: built-in fallback (no tokens file found)"


def active_box(tokens):
    a = tokens.get("safe_zones", {}).get("active_content_and_mascot", {})
    x = a.get("x", [60, 900])
    y = a.get("y", [240, 1500])
    return int(x[0]), int(y[0]), int(x[1]), int(y[1])
