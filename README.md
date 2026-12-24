# CD-020 Clueless Desi Data-to-Reel MVP

Reusable Python pipeline that turns a geo/tabular dataset (CSV, GeoJSON or Overpass JSON),
a JSON storyboard, optional mascot PNGs and BGM into a 9:16 Instagram Reel:
1080x1920, 30 fps, H.264 (yuv420p, +faststart) + AAC 192k. English on-screen text + BGM only, zero voiceover.

## Files

| File | Purpose |
| :--- | :--- |
| `render_reel.py` | Main CLI: renders frames, pipes RGB to FFmpeg, muxes BGM, writes MP4 + contact sheet |
| `scenes.py` | Config-driven beat renderer (Pillow + NumPy), overlays, safe-zone layout |
| `map_basemap.py` | Dark vector basemap (Natural Earth 1:110m, public domain, in `assets/`), graticule, optional cached OSM tiles with offline fallback |
| `data_loader.py` | CSV / GeoJSON / Overpass JSON loader, Overpass helper with disk cache (`cache/`), summary stats |
| `bgm_synth.py` | Procedural 120 BPM upbeat BGM (self-generated, royalty-free) or prepares an external .wav/.mp3 |
| `style_tokens.py` | Loads Bablu's style tokens (palette, fonts, safe zone, mascot poses) with built-in fallback |
| `smoke_test/` | Synthetic 300-point dataset, 7-beat 10 s storyboard, smoke outputs |
| `requirements.txt` | Dependencies (all already installed on the box) |

## Dependencies

Python 3.13 with Pillow, NumPy, SciPy (all preinstalled). FFmpeg/ffprobe 7.1 with libx264 and AAC.
No MoviePy, no cairo, no geopandas. Optional: `requests` is not required (urllib is used).
Map tiles are optional (`"tiles": true` in the storyboard); any network failure falls back to the offline vector basemap.

Fonts (from style tokens): Anton (headlines), JetBrains Mono ExtraBold weight 800 (numbers/counters),
Inter weight 800/700/500 (captions, labels, source line). Variable weights are set with
`set_variation_by_axes` inside try/except.

## Style tokens

Default: `../mascot/CD-020_style-tokens_v01_20261225.json` if present, else built-in values.
Override with `--style-tokens path.json`. Used values:
bg `#0B0F1A`, map surface `#141E30`, saffron `#FF9F1C`, cyan `#00E5FF`, coral `#FF4D6D`,
text `#F8FAFC`, muted `#94A3B8`. Mascot poses: `curious_pointing`, `shocked_mindblown`, `proud_stat`, `waving_outro`.

## Instagram Reels safe zone

Active content and mascot box from the style tokens: `x = [60, 900]`, `y = [240, 1500]`.
Reserved: top y 0-220, bottom y 1520-1920, right x 920-1080.
All headlines, counters, cards, bars, captions, callouts, mascot, progress bar and source line are laid out
inside this box. (This is stricter than the fallback minimums top >= 160, bottom >= 380, right >= 160, left >= 60.)
Layout constants live at the top of `scenes.py` (`set_safe_zone`).

## CLI

```
python3 render_reel.py --storyboard smoke_test/smoke_storyboard.json \
    --output smoke_test/smoke_reel.mp4 --contact-sheet smoke_test/smoke_contact_sheet.png

python3 render_reel.py --storyboard ../concepts/CD-020_storyboard_reel1-india-temples_v01_20261225.json \
    --target-duration 60 --bgm auto \
    --output ../reel/CD-020_reel1_india-temples_v01_20261225.mp4 \
    --contact-sheet ../reel/CD-020_reel1_india-temples_contact-sheet_v01_20261225.png
```

Options:
- `--storyboard` JSON beat sheet (required)
- `--data` CSV / GeoJSON / Overpass JSON, overrides storyboard `data`
- `--mascot-dir` folder of transparent PNGs (pose names from the tokens work without it)
- `--bgm` `auto` (procedural synth) or a .wav/.mp3 path (looped/trimmed to length, faded)
- `--output` .mp4 (required)
- `--contact-sheet` PNG with one keyframe per beat
- `--safe-sheet` optional contact sheet with safe-zone guides drawn (for review only)
- `--fps` default 30
- `--style-tokens` style tokens JSON
- `--target-duration` scale all beat durations to this total length in seconds
- `--crf` x264 quality, default 18

Other CLIs:
```
python3 data_loader.py --data ../research/india_hindu_temples.csv --category-field state
python3 bgm_synth.py --duration 60 --out bgm.wav
python3 map_basemap.py --center 79 22.5 --span 34 --out preview.png
```

All text fields in the storyboard are checked for non-ASCII characters; the render stops with exit code 2
if any are found (override with `--allow-non-ascii`).

## Storyboard JSON schema

Top level:
- `title` string, `brand` optional small tag at top-left of the safe box (e.g. "CLUELESS DESI")
- `data` path to CSV/GeoJSON/Overpass JSON (relative to the storyboard file, or absolute)
- `mascot_dir` optional folder; `mascot_missing` = `placeholder` (default) or `skip`
- `source` attribution line at the bottom of the safe box
- `theme` optional overrides: `accent`, `accent2`, `alert`, `text`, `backdrop` (hex)
- `style_tokens` optional path; `tiles` true to try OSM tiles; `boundaries` list of extra GeoJSON outlines
- `transition` crossfade seconds between beats (default 0.3), `fade_in`, `fade_out`, `bpm` (default 120)
- `target_duration` optional total seconds (same as `--target-duration`)
- `progress_bar` true/false (default true)
- `beats` list of beat objects

Every beat:
- `type` one of the types below, `duration` seconds
- `caption` optional bold caption pill near the bottom of the safe box
- `source` optional per-beat source line override
- `keyframe` fraction of the beat used for the contact sheet (default 0.85)
- `mascot` optional: pose name string (`"proud_stat"`) or object
  `{"pose": "proud_stat", "position": "left|right|center", "height": 280, "delay": 0.15, "bottom": 1230}`.
  `image` can name a PNG file in `mascot_dir` instead of `pose`. On `title_hook` and `outro_cta` the mascot
  is anchored to the bottom of the safe box (below the text) unless `"lock_bottom": true`.
  With a caption, the mascot sits just above the caption pill. Missing PNG: placeholder or skip, never a crash.

Camera (map beats): `"india"`, `"data"` (fit to data points), or
`{"center": [lon, lat], "span": degrees_lon_across_frame}` or `{"bbox": [min_lon, min_lat, max_lon, max_lat], "pad": 1.3}`.

Beat types:
- `title_hook`: `headline`, optional `headline_lines`, `highlight_words`, `badge`, `subtitle`, `headline_size`, `headline_y`
- `map_zoom`: `from` camera, `camera` end camera, `headline`, `show_points`
- `pin_drop`: progressive dots with glow/ripple, `counter` (default true), `counter_label`, `count_to`,
  `order` (`north_south` default, `south_north`, `west_east`, `data`), `drop_start`, `drop_end`, `dot_radius`
  (auto by point count), `color`, `camera`, `from`. Dots are rasterized with vectorized NumPy (tested on 41,624 points).
- `heatmap_reveal`: `sigma` (default 34), `opacity`, `reveal_fraction`, `show_points`,
  `hotspots` list of labels (strings or `{"label": ...}`) placed on the densest peaks; pill placement avoids
  caption, mascot, other pills and the safe-zone edges. `camera`
- `bar_comparison`: `headline`, `items` list of `{"label", "value", "color"}`, or `group_by` field + `top_n`
  (empty and unknown values such as "", "unknown", "N/A" are skipped; add more with `exclude`),
  `value_prefix`, `value_suffix`, `decimals`, `highlight_index`
- `stat_callout`: `value` (number, `"count"` for row count, or formatted string like `"~374,510 km"`,
  `"312 DAYS"`, `"51.5%"`; the numeric part counts up), `label`, `subtitle`, `background` (`"map"` or backdrop),
  `camera`, `value_prefix`, `value_suffix`, `decimals`, `count_duration`, `card_y`
- `outro_cta`: `headline`, `headline_lines`, `cta`, `subtitle`, `credit`

## Smoke test

```
python3 smoke_test/make_smoke_data.py     # regenerates the SYNTHETIC smoke_points.csv
python3 render_reel.py --storyboard smoke_test/smoke_storyboard.json \
    --output smoke_test/smoke_reel.mp4 --contact-sheet smoke_test/smoke_contact_sheet.png \
    --safe-sheet smoke_test/smoke_contact_sheet_safezones.png
```

The smoke dataset is synthetic and labeled as such in its `note` column and source line.

## Credits

Basemap outlines: Natural Earth 1:110m Admin 0 Countries (public domain).
BGM: generated procedurally by `bgm_synth.py` (no samples), free to use.
Mascot PNGs and style tokens: Bablu, CD-020.
