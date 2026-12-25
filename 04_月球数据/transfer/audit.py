"""Produce a second NAC pushbroom case from verified calibrated image strips."""
from datetime import datetime
import hashlib
import json
import re
import sys

import cv2
import numpy as np
import rasterio
import pyproj
import scipy
import tifffile

from catalog import catalog
from data import DATA, HERE, VIEWS, pds, require, verify, write_csv
from locate import locate
from matches import run_matching, strip
from terrain import terrain, R

FIELDS = ("PRODUCT_ID ORBIT_NUMBER FRAME_ID LRO:SPACECRAFT_CLOCK_PREROLL_COUNT "
          "START_TIME STOP_TIME LINE_EXPOSURE_DURATION CROSSTRACK_SUMMING LINES LINE_SAMPLES "
          "PRODUCT_VERSION_ID DATA_QUALITY_ID").split()


def scene(pid):
    raw = (DATA/(pid+".lbl")).read_bytes()
    end = re.search(rb"(?m)^END[ \t]*\r?\n", raw).end()
    meta = {k: v.strip().strip('"') for k, v in re.findall(
        r"(?m)^[ \t]*([\^A-Z:_0-9]+)[ \t]*=[ \t]*([^\n\r]+)", raw[:end].decode("ascii"))}
    expected = {"PRODUCT_ID": pid, "FRAME_ID": "RIGHT", "PRODUCT_VERSION_ID": "v1.9",
                "CROSSTRACK_SUMMING": "1", "PRODUCT_TYPE": "CDR", "LINES": "52224",
                "LINE_SAMPLES": "5064", "DATA_QUALITY_ID": "0", "SAMPLE_TYPE": "LSB_INTEGER",
                "UNIT": "Scaled I/F", "SAMPLE_BITS": "16", "VALID_MINIMUM": "-32752",
                "RECORD_BYTES": "5064", "^IMAGE": "2", "NULL": "-32768"}
    for key, val in expected.items():
        require(meta[key] == val, pid+" "+key)
    require(meta["LINE_EXPOSURE_DURATION"].endswith(" <ms>") and float(meta.get("OFFSET",0)) == 0, pid)
    xml = pds(pid)
    for field in ["ORBIT_NUMBER", "FRAME_ID", "PRODUCT_VERSION_ID", "DATA_QUALITY_ID",
                  "LRO:SPACECRAFT_CLOCK_PREROLL_COUNT", "SPACECRAFT_CLOCK_START_COUNT",
                  "SPACECRAFT_CLOCK_STOP_COUNT"]:
        require(meta[field] == xml.findtext(".//{*}"+field.split(":")[-1].lower()), field)
    for t in ("start", "stop"):
        require(datetime.fromisoformat(meta[t.upper()+"_TIME"]+"Z") ==
                datetime.fromisoformat(xml.findtext(".//{*}"+t+"_date_time")), pid)
    require(xml.findtext(".//{*}file_name") == pid+".IMG" and
            xml.findtext(".//{*}data_type") == "SignedLSB2" and
            int(xml.findtext(".//{*}Array_2D_Image/{*}offset")) == len(raw) == 5064 and
            int(xml.findtext(".//{*}file_size")) == 5064 + 52224*10128 and
            float(xml.findtext(".//{*}scaling_factor")) == float(meta["SCALING_FACTOR"]), pid)
    row = {k: meta[k] for k in FIELDS}
    row.update(label_bytes=end, label_sha256=hashlib.sha256(raw[:end]).hexdigest())
    page = (DATA/(pid+".html")).read_text("utf8")
    web = dict(re.findall(r"<td>([^<]+?)</th>\s*<td>([^<]+?)</td>", page))
    require(web["Orbit number"] == row["ORBIT_NUMBER"] and web["Product"] == pid[:-1]+"E"
            and web["Original product"] == meta["ORIGINAL_PRODUCT_ID"] and "/"+pid+".IMG" in page, pid)
    first, dn = strip(pid)
    use = dn >= -32752
    require(use[:, 24:5024].all() and not use[:, :24].any() and not use[:, 5024:].any(), pid)
    aux = dict(product=pid, first_line=first, stop_line=first+len(dn), scale_iof=meta["SCALING_FACTOR"],
               valid=int(use.sum()), valid_fraction=round(float(use.mean()), 8),
               flight_direction=web["Lro flight direction"], cross_scan_m=web["Scaled pixel width"],
               down_scan_m=web["Scaled pixel height"], altitude_km=web["Spacecraft altitude"])
    for k, val in zip(("p01_iof","p50_iof","p99_iof"), np.percentile(dn[use], (1,50,99))):
        aux[k] = round(float(val) * float(meta["SCALING_FACTOR"]), 9)
    for key in ["Incidence angle", "Emission angle", "Phase angle", "Slew angle", "Sub solar azimuth",
                "Sub spacecraft latitude", "Sub spacecraft longitude", "Center latitude", "Center longitude",
                "Upper left latitude", "Upper left longitude", "Upper right latitude", "Upper right longitude",
                "Lower right latitude", "Lower right longitude", "Lower left latitude", "Lower left longitude"]:
        aux[key.lower().replace(" ", "_")+"_deg"] = web[key]
    return row, aux


def vector(lat, lon, radius):
    p, t = np.radians([lat, lon])
    return radius*np.array([np.cos(p)*np.cos(t), np.cos(p)*np.sin(t), np.sin(p)])


def approx_angle(rows):
    # A scale check using rounded scene-center geometry, not a pixel ray solution.
    lat, lon = [np.mean([float(m["center_"+axis+"_deg"]) for m in rows])
                for axis in ("latitude", "longitude")]
    ground = vector(lat, lon, R)
    sight = []
    for m in rows:
        v = vector(float(m["sub_spacecraft_latitude_deg"]), float(m["sub_spacecraft_longitude_deg"]),
                   R+1000*float(m["altitude_km"])) - ground
        sight.append(v/np.linalg.norm(v))
    return round(float(np.degrees(np.arccos(sight[0] @ sight[1]))), 2)


def footprint(m, region):
    """Corner interpolation is a coarse strip locator only. No per-line pose."""
    corners = np.array([[float(m[prefix+"_"+axis+"_deg"]) for axis in ("longitude", "latitude")]
                        for prefix in ("upper_left", "upper_right", "lower_left", "lower_right")])
    w, s, e, n = region["bbox_wsen_deg"]
    xy = np.array([[w, s], [w, n], [e, s], [e, n]])
    a, b, c, d = corners
    u = v = .5
    for _ in range(8):
        u = (xy[:, 0]-a[0]-v*(c[0]-a[0]))/((b-a)[0]+v*(a-b-c+d)[0])
        v = (xy[:, 1]-a[1]-u*(b[1]-a[1]))/((c-a)[1]+u*(a-b-c+d)[1])
    sample, line = u*5064-.5, v*52224-.5
    return dict(product=m["product"], sample_min_max=[round(min(sample)), round(max(sample))],
                line_min_max=[round(min(line)), round(max(line))],
                min_line_margin_px=round(min(min(line)-m["first_line"], m["stop_line"]-max(line))))


def validate(rows, ties, tracks):
    # Verify original zero-based raw coordinates, never the reversed descriptors.
    def inside(p, x, y):
        m = next(r for r in rows if r["product"] == p)
        require(23.5 <= x < 5023.5 and m["first_line"]-.5 <= y < m["stop_line"]-.5, p)

    for obs in ties:
        for suffix in ("1", "2"):
            inside(obs["view"+suffix], obs["sample"+suffix], obs["line"+suffix])
    for obs in tracks:
        for p in VIEWS:
            inside(p, obs[p+"_sample"], obs[p+"_line"])


def main():
    verify()
    scenes, rows = zip(*(scene(pid) for pid in VIEWS))
    require([r["flight_direction"] for r in rows] == ["-X", "-X", "+X", "+X"], "row direction")
    inputs = catalog()
    region = terrain()
    ties, tracks, pairs = run_matching()
    validate(rows, ties, tracks)
    check = locate(region, ties, tracks)
    print("Ortho screen", check)
    write_csv("scenes.csv", scenes)
    write_csv("strips.csv", rows)
    write_csv("tie_points.csv", ties)
    write_csv("joint_tracks.csv", tracks)
    result = dict(catalog=inputs, terrain=region, views=VIEWS,
                  corner_estimates=[footprint(m, region) for m in rows],
                  approx_angles_deg=[approx_angle(rows[:2]), approx_angle(rows[2:])],
                  ortho_check=check, pairs=pairs, n_tracks=len(tracks), all_six=sum(r["edges"]==6 for r in tracks),
                  with_both_stereo_edges=sum("01" in r["pairs"] and "23" in r["pairs"] for r in tracks),
                  versions=dict(python=sys.version.split()[0], numpy=np.__version__, scipy=scipy.__version__,
                                pyproj=pyproj.__version__, tifffile=tifffile.__version__,
                                rasterio=rasterio.__version__, opencv=cv2.__version__))
    (HERE/"audit.json").write_text(json.dumps(result, indent=2, allow_nan=False)+"\n",
                                   encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
