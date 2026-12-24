#!/usr/bin/env python3
"""map_basemap.py - crisp dark-mode map backgrounds for India or any city bbox.

- Web Mercator projection helpers and a Camera (center lon/lat + degrees of longitude across the frame).
- Vector basemap from a bundled public-domain Natural Earth 1:110m country outlines file
  (assets/countries_110m.geojson), with India highlighted. Extra GeoJSON boundary outlines can be supplied.
- Faint coordinate graticule.
- Optional OSM raster tiles (cached in cache/tiles); any failure falls back to the vector basemap (100% offline).

CLI (preview):
  python3 map_basemap.py --center 79 22.5 --span 34 --out preview.png
"""
from __future__ import annotations

import argparse
import json
import math
import os
import urllib.request

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

HERE = os.path.dirname(os.path.abspath(__file__))
WORLD_PATH = os.path.join(HERE, "assets", "countries_110m.geojson")
TILE_CACHE = os.path.join(HERE, "cache", "tiles")
TILE_URL = "https://tile.openstreetmap.org/{z}/{x}/{y}.png"
USER_AGENT = "clueless-desi-reels-mvp/1.0 (data reel research)"

INDIA_BBOX = (68.0, 6.5, 97.5, 37.5)  # min_lon, min_lat, max_lon, max_lat

PALETTE = {
    "ocean": (9, 12, 22),
    "land": (24, 30, 48),
    "land_hi": (34, 44, 70),
    "border": (70, 84, 120),
    "border_hi": (120, 200, 255),
    "grid": (255, 255, 255),
}


def merc_x(lon):
    return np.radians(lon)


def merc_y(lat):
    lat = np.clip(lat, -85.05, 85.05)
    return np.log(np.tan(np.pi / 4 + np.radians(lat) / 2))


class Camera:
    """Maps lon/lat to pixels. cx, cy = center lon/lat; span = degrees of longitude across width."""

    def __init__(self, cx, cy, span, width, height):
        self.cx, self.cy, self.span = float(cx), float(cy), float(span)
        self.width, self.height = int(width), int(height)
        self.scale = self.width / math.radians(self.span)  # pixels per mercator unit

    @classmethod
    def fit_bbox(cls, bbox, width, height, pad=1.15):
        min_lon, min_lat, max_lon, max_lat = bbox
        cx = (min_lon + max_lon) / 2
        # center in mercator vertically
        my = (merc_y(min_lat) + merc_y(max_lat)) / 2
        cy = math.degrees(2 * math.atan(math.exp(my)) - math.pi / 2)
        span_x = (max_lon - min_lon) * pad
        span_y_px = (merc_y(max_lat) - merc_y(min_lat)) * pad
        span_from_y = math.degrees(span_y_px) * width / height
        return cls(cx, cy, max(span_x, span_from_y), width, height)

    def project(self, lon, lat):
        x = (merc_x(np.asarray(lon, dtype=float)) - merc_x(self.cx)) * self.scale + self.width / 2
        y = self.height / 2 - (merc_y(np.asarray(lat, dtype=float)) - merc_y(self.cy)) * self.scale
        return x, y

    def key(self):
        return (round(self.cx, 6), round(self.cy, 6), round(self.span, 6), self.width, self.height)


_world_cache = None


def load_world(path=WORLD_PATH):
    global _world_cache
    if _world_cache is None or _world_cache[0] != path:
        with open(path, encoding="utf-8") as fh:
            gj = json.load(fh)
        polys = []
        for f in gj.get("features", []):
            name = (f.get("properties") or {}).get("ADMIN") or (f.get("properties") or {}).get("NAME")
            g = f.get("geometry") or {}
            if g.get("type") == "Polygon":
                rings = [g["coordinates"]]
            elif g.get("type") == "MultiPolygon":
                rings = g["coordinates"]
            else:
                continue
            for poly in rings:
                polys.append((name, [np.asarray(r, dtype=float)[:, :2] for r in poly]))
        _world_cache = (path, polys)
    return _world_cache[1]


def load_boundary_rings(path):
    with open(path, encoding="utf-8") as fh:
        gj = json.load(fh)
    feats = gj.get("features", [gj]) if gj.get("type") == "FeatureCollection" else [gj]
    rings = []
    for f in feats:
        g = f.get("geometry", f) or {}
        t = g.get("type")
        if t == "Polygon":
            rings += [np.asarray(r, dtype=float)[:, :2] for r in g["coordinates"]]
        elif t == "MultiPolygon":
            for poly in g["coordinates"]:
                rings += [np.asarray(r, dtype=float)[:, :2] for r in poly]
        elif t == "LineString":
            rings.append(np.asarray(g["coordinates"], dtype=float)[:, :2])
        elif t == "MultiLineString":
            rings += [np.asarray(r, dtype=float)[:, :2] for r in g["coordinates"]]
    return rings


def _grid_step(span):
    for s in (0.01, 0.02, 0.05, 0.1, 0.25, 0.5, 1, 2, 5, 10, 20):
        if span / s <= 8:
            return s
    return 30


def render_vector(cam: Camera, boundaries=None, graticule=True, highlight="India", palette=None):
    pal = dict(PALETTE)
    if palette:
        pal.update(palette)
    img = Image.new("RGB", (cam.width, cam.height), pal["ocean"])
    draw = ImageDraw.Draw(img)
    world = load_world()
    # draw neighbours first, highlighted country last
    order = sorted(world, key=lambda p: p[0] == highlight)
    for name, rings in order:
        hi = name == highlight
        outer = rings[0]
        xs, ys = cam.project(outer[:, 0], outer[:, 1])
        if xs.max() < 0 or xs.min() > cam.width or ys.max() < 0 or ys.min() > cam.height:
            continue
        pts = list(zip(xs.tolist(), ys.tolist()))
        if len(pts) >= 3:
            draw.polygon(pts, fill=pal["land_hi"] if hi else pal["land"])
        for hole in rings[1:]:
            hx, hy = cam.project(hole[:, 0], hole[:, 1])
            draw.polygon(list(zip(hx.tolist(), hy.tolist())), fill=pal["ocean"])
    for name, rings in order:
        hi = name == highlight
        for ring in rings:
            xs, ys = cam.project(ring[:, 0], ring[:, 1])
            if xs.max() < 0 or xs.min() > cam.width or ys.max() < 0 or ys.min() > cam.height:
                continue
            pts = list(zip(xs.tolist(), ys.tolist()))
            if len(pts) >= 2:
                draw.line(pts, fill=pal["border_hi"] if hi else pal["border"], width=3 if hi else 1, joint="curve")
    if boundaries:
        for path in boundaries:
            for ring in load_boundary_rings(path):
                xs, ys = cam.project(ring[:, 0], ring[:, 1])
                pts = list(zip(xs.tolist(), ys.tolist()))
                if len(pts) >= 2:
                    draw.line(pts, fill=tuple(pal["border_hi"]), width=3, joint="curve")
    if graticule:
        overlay = Image.new("RGBA", img.size, (0, 0, 0, 0))
        od = ImageDraw.Draw(overlay)
        step = _grid_step(cam.span)
        half_lat = cam.span * cam.height / cam.width
        lon0 = math.floor((cam.cx - cam.span) / step) * step
        lon = lon0
        while lon <= cam.cx + cam.span:
            x, _ = cam.project(lon, cam.cy)
            od.line([(float(x), 0), (float(x), cam.height)], fill=pal["grid"] + (16,), width=1)
            lon += step
        lat = math.floor((cam.cy - half_lat * 1.5) / step) * step
        while lat <= cam.cy + half_lat * 1.5:
            _, y = cam.project(cam.cx, lat)
            od.line([(0, float(y)), (cam.width, float(y))], fill=pal["grid"] + (16,), width=1)
            lat += step
        img = Image.alpha_composite(img.convert("RGBA"), overlay).convert("RGB")
    return img


def _tile_xy(lon, lat, z):
    n = 2 ** z
    x = (lon + 180.0) / 360.0 * n
    y = (1 - math.asinh(math.tan(math.radians(lat))) / math.pi) / 2 * n
    return x, y


def render_tiles(cam: Camera, timeout=8):
    """Fetch OSM tiles covering the camera view, stitch, darken. Raises on any failure."""
    z = int(round(math.log2(360.0 / cam.span * cam.width / 256.0)))
    z = max(2, min(16, z))
    # pixel position of world tile origin relative to frame
    cx_t, cy_t = _tile_xy(cam.cx, cam.cy, z)
    px_per_tile = 256
    left = cx_t * px_per_tile - cam.width / 2
    top = cy_t * px_per_tile - cam.height / 2
    tx0, ty0 = int(math.floor(left / px_per_tile)), int(math.floor(top / px_per_tile))
    tx1 = int(math.floor((left + cam.width) / px_per_tile))
    ty1 = int(math.floor((top + cam.height) / px_per_tile))
    n = 2 ** z
    mosaic = Image.new("RGB", ((tx1 - tx0 + 1) * 256, (ty1 - ty0 + 1) * 256))
    os.makedirs(TILE_CACHE, exist_ok=True)
    for tx in range(tx0, tx1 + 1):
        for ty in range(ty0, ty1 + 1):
            if ty < 0 or ty >= n:
                continue
            wx = tx % n
            cp = os.path.join(TILE_CACHE, f"{z}_{wx}_{ty}.png")
            if not os.path.exists(cp):
                req = urllib.request.Request(TILE_URL.format(z=z, x=wx, y=ty), headers={"User-Agent": USER_AGENT})
                with urllib.request.urlopen(req, timeout=timeout) as resp:
                    data = resp.read()
                with open(cp, "wb") as fh:
                    fh.write(data)
            mosaic.paste(Image.open(cp).convert("RGB"), ((tx - tx0) * 256, (ty - ty0) * 256))
    ox, oy = left - tx0 * 256, top - ty0 * 256
    crop = mosaic.crop((int(round(ox)), int(round(oy)), int(round(ox)) + cam.width, int(round(oy)) + cam.height))
    arr = np.asarray(crop, dtype=np.float32) / 255.0
    lum = arr.mean(axis=2, keepdims=True)
    dark = (1.0 - lum) * np.array([0.16, 0.2, 0.32], dtype=np.float32) + np.array([0.03, 0.04, 0.08])
    return Image.fromarray((np.clip(dark, 0, 1) * 255).astype(np.uint8), "RGB")


class BasemapCache:
    """Caches rendered basemaps by camera key. Tiles are optional and always fall back to vector."""

    def __init__(self, boundaries=None, tiles=False, graticule=True, highlight="India", palette=None):
        self.palette = palette
        self.boundaries = boundaries or []
        self.tiles = tiles
        self.graticule = graticule
        self.highlight = highlight
        self.cache = {}
        self.tiles_failed = False
        self.mode_used = set()

    def get(self, cam: Camera):
        k = cam.key()
        if k in self.cache:
            return self.cache[k]
        img = None
        if self.tiles and not self.tiles_failed:
            try:
                img = render_tiles(cam)
                self.mode_used.add("tiles")
            except Exception:
                self.tiles_failed = True
        if img is None:
            img = render_vector(cam, self.boundaries, self.graticule, self.highlight, self.palette)
            self.mode_used.add("vector")
        if len(self.cache) > 400:
            self.cache.clear()
        self.cache[k] = img
        return img


def vignette(width, height, strength=0.55):
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
    nx = (xx - width / 2) / (width / 2)
    ny = (yy - height / 2) / (height / 2)
    r = np.sqrt(nx * nx * 0.8 + ny * ny * 0.5)
    v = 1 - strength * np.clip(r - 0.35, 0, 1) ** 1.5
    # darken top and bottom bands a little so text reads well
    band = np.clip((yy - height * 0.72) / (height * 0.28), 0, 1) * 0.45
    band += np.clip((height * 0.12 - yy) / (height * 0.12), 0, 1) * 0.35
    return np.clip(v - band, 0.15, 1).astype(np.float32)[..., None]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--center", nargs=2, type=float, default=[79.0, 22.5])
    ap.add_argument("--span", type=float, default=34.0)
    ap.add_argument("--tiles", action="store_true")
    ap.add_argument("--out", default="basemap_preview.png")
    a = ap.parse_args()
    cam = Camera(a.center[0], a.center[1], a.span, 1080, 1920)
    bc = BasemapCache(tiles=a.tiles)
    bc.get(cam).save(a.out)
    print(a.out, sorted(bc.mode_used))


if __name__ == "__main__":
    main()
