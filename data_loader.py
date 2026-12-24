#!/usr/bin/env python3
"""data_loader.py - load CSV / GeoJSON (points, polygons) into normalized records,
an Overpass/OSM query helper with local disk cache, and a summary stats helper.

CLI:
  python3 data_loader.py --data path/to/file.csv [--category-field amenity]
  python3 data_loader.py --overpass query.overpassql --out cache_copy.geojson
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import sys
import urllib.parse
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
CACHE_DIR = os.path.join(HERE, "cache")
OVERPASS_URL = "https://overpass-api.de/api/interpreter"
USER_AGENT = "clueless-desi-reels-mvp/1.0 (data reel research)"

LAT_KEYS = ("lat", "latitude", "y", "LAT", "Latitude")
LON_KEYS = ("lon", "lng", "long", "longitude", "x", "LON", "Longitude")
NAME_KEYS = ("name", "Name", "NAME", "title", "label")
CAT_KEYS = ("category", "type", "amenity", "shop", "kind", "class", "group")


def _num(v):
    try:
        f = float(str(v).strip())
        return f if math.isfinite(f) else None
    except (TypeError, ValueError):
        return None


def _first(d, keys):
    for k in keys:
        if k in d and d[k] not in (None, ""):
            return d[k]
    return None


def _ring_centroid(ring):
    xs = [p[0] for p in ring]
    ys = [p[1] for p in ring]
    return sum(xs) / len(xs), sum(ys) / len(ys)


def _geom_points(geom):
    """Return representative (lon, lat) points for any GeoJSON geometry."""
    if not geom:
        return []
    t = geom.get("type")
    c = geom.get("coordinates")
    if t == "Point":
        return [(c[0], c[1])]
    if t == "MultiPoint":
        return [(p[0], p[1]) for p in c]
    if t == "LineString":
        return [_ring_centroid(c)] if c else []
    if t == "MultiLineString":
        pts = [p for line in c for p in line]
        return [_ring_centroid(pts)] if pts else []
    if t == "Polygon":
        return [_ring_centroid(c[0])] if c and c[0] else []
    if t == "MultiPolygon":
        rings = [poly[0] for poly in c if poly and poly[0]]
        if not rings:
            return []
        big = max(rings, key=len)
        return [_ring_centroid(big)]
    if t == "GeometryCollection":
        out = []
        for g in geom.get("geometries", []):
            out += _geom_points(g)
        return out
    return []


def load_csv(path, lat_field=None, lon_field=None):
    records = []
    with open(path, newline="", encoding="utf-8-sig") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            lat = _num(row.get(lat_field)) if lat_field else _num(_first(row, LAT_KEYS))
            lon = _num(row.get(lon_field)) if lon_field else _num(_first(row, LON_KEYS))
            rec = {"lat": lat, "lon": lon, "props": dict(row)}
            records.append(rec)
    return records


def load_geojson(path):
    with open(path, encoding="utf-8") as fh:
        gj = json.load(fh)
    return geojson_to_records(gj)


def geojson_to_records(gj):
    records = []
    if gj.get("type") == "FeatureCollection":
        feats = gj.get("features", [])
    elif gj.get("type") == "Feature":
        feats = [gj]
    else:
        feats = [{"type": "Feature", "geometry": gj, "properties": {}}]
    for f in feats:
        geom = f.get("geometry")
        props = dict(f.get("properties") or {})
        pts = _geom_points(geom)
        if not pts:
            lat = _num(_first(props, LAT_KEYS))
            lon = _num(_first(props, LON_KEYS))
            pts = [(lon, lat)] if lat is not None and lon is not None else []
        for lon, lat in pts:
            records.append({"lat": lat, "lon": lon, "props": props,
                            "geom_type": (geom or {}).get("type")})
    return records


def overpass_to_records(data):
    """Convert an Overpass JSON response (out center;) into records."""
    records = []
    for el in data.get("elements", []):
        lat = el.get("lat", (el.get("center") or {}).get("lat"))
        lon = el.get("lon", (el.get("center") or {}).get("lon"))
        if lat is None or lon is None:
            continue
        props = dict(el.get("tags") or {})
        props["osm_type"] = el.get("type")
        props["osm_id"] = el.get("id")
        records.append({"lat": float(lat), "lon": float(lon), "props": props})
    return records


def load_data(path, lat_field=None, lon_field=None):
    """Load CSV, GeoJSON or Overpass JSON. Returns list of records with lat/lon (may be None)."""
    ext = os.path.splitext(path)[1].lower()
    if ext == ".csv":
        recs = load_csv(path, lat_field, lon_field)
    else:
        with open(path, encoding="utf-8") as fh:
            obj = json.load(fh)
        if isinstance(obj, dict) and "elements" in obj:
            recs = overpass_to_records(obj)
        else:
            recs = geojson_to_records(obj)
    for r in recs:
        p = r["props"]
        r["name"] = _first(p, NAME_KEYS)
        r["category"] = _first(p, CAT_KEYS)
    return recs


def points_array(records):
    """Return Nx2 float array of [lon, lat] for records that have coordinates."""
    import numpy as np
    pts = [(r["lon"], r["lat"]) for r in records
           if r.get("lat") is not None and r.get("lon") is not None
           and -90 <= r["lat"] <= 90 and -180 <= r["lon"] <= 180]
    return np.asarray(pts, dtype=float).reshape(-1, 2)


def fetch_overpass(query, cache_dir=CACHE_DIR, timeout=180, offline=False):
    """Run an Overpass QL query with a local disk cache keyed by query hash."""
    os.makedirs(cache_dir, exist_ok=True)
    key = hashlib.sha1(query.encode("utf-8")).hexdigest()[:16]
    path = os.path.join(cache_dir, f"overpass_{key}.json")
    if os.path.exists(path):
        with open(path, encoding="utf-8") as fh:
            return json.load(fh), path, "cache"
    if offline:
        raise FileNotFoundError(f"offline and no cache for query {key}")
    body = urllib.parse.urlencode({"data": query}).encode("utf-8")
    req = urllib.request.Request(OVERPASS_URL, data=body, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        raw = resp.read()
    data = json.loads(raw.decode("utf-8"))
    with open(path, "wb") as fh:
        fh.write(raw)
    return data, path, "network"


def summary_stats(records, category_field=None, top_n=8, grid=4):
    """Row counts, bounding box, top categories, and coarse spatial clusters."""
    pts = points_array(records)
    stats = {"rows": len(records), "with_coords": int(len(pts))}
    if len(pts):
        stats["bbox"] = {"min_lon": float(pts[:, 0].min()), "min_lat": float(pts[:, 1].min()),
                         "max_lon": float(pts[:, 0].max()), "max_lat": float(pts[:, 1].max())}
    counts = {}
    for r in records:
        v = r["props"].get(category_field) if category_field else r.get("category")
        if v not in (None, ""):
            counts[str(v)] = counts.get(str(v), 0) + 1
    stats["top_categories"] = sorted(counts.items(), key=lambda kv: -kv[1])[:top_n]
    clusters = {}
    for r in records:
        if r.get("lat") is None or r.get("lon") is None:
            continue
        cell = None
        for k in ("state", "city", "district", "addr:state", "addr:city"):
            if r["props"].get(k):
                cell = str(r["props"][k])
                break
        if cell is None and len(pts):
            b = stats["bbox"]
            gx = int((r["lon"] - b["min_lon"]) / max(1e-9, b["max_lon"] - b["min_lon"]) * grid)
            gy = int((r["lat"] - b["min_lat"]) / max(1e-9, b["max_lat"] - b["min_lat"]) * grid)
            cell = f"grid_{min(gx, grid - 1)}_{min(gy, grid - 1)}"
        if cell:
            clusters[cell] = clusters.get(cell, 0) + 1
    stats["top_clusters"] = sorted(clusters.items(), key=lambda kv: -kv[1])[:top_n]
    return stats


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", help="CSV, GeoJSON or Overpass JSON file")
    ap.add_argument("--overpass", help="file containing an Overpass QL query")
    ap.add_argument("--out", help="write Overpass result / normalized records here")
    ap.add_argument("--category-field")
    ap.add_argument("--offline", action="store_true")
    a = ap.parse_args()
    if a.overpass:
        with open(a.overpass, encoding="utf-8") as fh:
            q = fh.read()
        data, path, src = fetch_overpass(q, offline=a.offline)
        recs = overpass_to_records(data)
        print(f"overpass: {src} -> {path}")
        if a.out:
            with open(a.out, "w", encoding="utf-8") as fh:
                json.dump(data, fh)
    elif a.data:
        recs = load_data(a.data)
    else:
        ap.error("give --data or --overpass")
    json.dump(summary_stats(recs, a.category_field), sys.stdout, indent=2)
    print()


if __name__ == "__main__":
    main()
