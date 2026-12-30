"""
Why does the image move on the sensor? Compare its shift with the enclosure sensors.

The image translates by up to ~3 px relative to the fitted WCS. This measures the
shift for every archived night and fits it against the inside humidity and
temperature the camera's sensor board logs.

The shift comes from a few near-polar stars, which are above 20 deg all night
every night, as fitted centroid minus WCS prediction. That works for nights
measured before frame registration existed, which have no ``frame_dy`` (it needs
rollups made with ``--both``). Rollups are sorted by star name, so each star is
found by bisection rather than by reading ~500 MB a night.

Nights measured with different ALCOR_CALIBRATIONS epochs are put on the latest
one first: near the pole the 2024-09 and 2026-05 epochs differ by 1.3 px in y.

    frame_shift.py /Volumes/Seagate_24TB/skycam_products DataOut_Weather.csv \
        -o frame_shift.png [--start D] [--end D] [--cache stars.pkl]

The sensor log is the camera host's Documents/skywatch/Heater/DataOut_Weather.csv
(plain or .gz; dates are MST). Results: issue #25.
"""
import argparse
import io
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from astropy.time import Time

from skycam_utils.alcor import alcor_calibration, build_alcor_wcs

STARS = [b"2 UMi", b"HD 212710", b"HD 216446", b"HD 217382", b"HD 81817",
         b"HD 90089", b"Yildun"]
COLUMNS = {"name", "OBSTIME", "xcen", "ycen", "xcen_gauss", "ycen_gauss",
           "frame_dx", "frame_dy", "flux_g_ap"}
MST = pd.Timedelta(hours=7)


def _name(line):
    return line.split(b",", 1)[0].strip(b'"')


def star_rows(f, size, star):
    """The contiguous lines of ``star`` in an open, name-sorted rollup."""
    lo, hi = 0, size
    while hi - lo > 4096:
        mid = (lo + hi) // 2
        f.seek(mid)
        f.readline()
        line = f.readline()
        if not line or _name(line) >= star:
            hi = mid
        else:
            lo = mid
    f.seek(lo)
    f.readline()
    out = []
    for line in f:
        if _name(line) > star:
            break
        if _name(line) == star:
            out.append(line)
    return b"".join(out)


def read_night(products, night):
    path = products / night / f"{night}_phot.csv"
    if not path.exists():
        return None
    with open(path, "rb") as f:
        header = f.readline().decode().strip().split(",")
        if "xcen_gauss" not in header:
            return None
        blocks = [star_rows(f, path.stat().st_size, s) for s in STARS]
    parts = [pd.read_csv(io.BytesIO(b), names=header, usecols=lambda c: c in COLUMNS)
             for b in blocks if b]
    return pd.concat(parts).assign(night=night) if parts else None


def pole_pixel(when):
    c = alcor_calibration(Time(when))
    keys = ("xcen", "ycen", "rotation", "radial_coeffs", "horizon_radius",
            "tangential_coeffs", "axis_tilt")
    w = build_alcor_wcs(**{k: c[k] for k in keys if k in c})
    return np.array(w.all_world2pix([0.0, 5.0, 355.0], [32.0] * 3, 0)).mean(axis=1)


def frame_shifts(rows):
    """One (dx, dy) per frame, relative to the latest calibration epoch."""
    a = rows.copy()
    a["t"] = pd.to_datetime(a.OBSTIME, utc=True, format="ISO8601")
    ref = pole_pixel("2100-01-01")
    epoch = {n: pole_pixel(n) - ref for n in a.night.unique()}
    for i, x in enumerate("xy"):
        a[f"d{x}"] = a[f"{x}cen_gauss"] - a[f"{x}cen"] + a.night.map({n: e[i] for n, e in epoch.items()})
        if f"frame_d{x}" in a:          # registered: xcen/ycen already include the shift
            a[f"d{x}"] += a[f"frame_d{x}"].fillna(0)
    a = a[(a.dx.abs() < 5) & (a.dy.abs() < 5) & (a.flux_g_ap > 0)]
    f = a.groupby(["night", "t"]).agg(dx=("dx", "median"), dy=("dy", "median"),
                                      n=("dy", "size"), lo=("dy", "min"), hi=("dy", "max"))
    return f[(f.n >= 5) & (f.hi - f.lo < 1.5)].reset_index()


def read_sensors(path, start):
    names = ["day", "text", "temp_out", "temp_in", "temp_ring", "ccd", "rh_out", "rh_in"]
    w = pd.read_csv(path, sep=";", header=None, skiprows=1, usecols=range(8), names=names,
                    index_col=False, encoding="latin-1", on_bad_lines="skip", low_memory=False)
    w = w.drop(columns="text").apply(pd.to_numeric, errors="coerce")
    w["t"] = (pd.Timestamp("1899-12-30") + pd.to_timedelta(w.day, unit="D") + MST).dt.tz_localize("UTC")
    w = w[w.temp_out.between(-30, 50) & w.temp_in.between(-30, 80) & w.rh_in.between(0, 100)
          & (w.t > pd.Timestamp(start, tz="UTC") - pd.Timedelta(days=1))]
    return (w.sort_values("t").set_index("t")[["temp_out", "temp_in", "temp_ring", "rh_out", "rh_in"]]
            .resample("5min").mean().interpolate(limit=6))


def fit(d):
    return np.linalg.lstsq(design(d), d.dy, rcond=None)[0]


def design(d):
    return np.c_[np.ones(len(d)), d[["rh_in", "temp_in"]]]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("products", type=Path)
    p.add_argument("sensors")
    p.add_argument("-o", "--output", default="frame_shift.png")
    p.add_argument("--start", default="2025-01-01")
    p.add_argument("--end", default="2099-12-31")
    p.add_argument("--split", default="2026-10-10",
                   help="fit nights from here on, predict the earlier ones, and vice versa")
    p.add_argument("--cache", help="pickle of the extracted star rows, reused when present")
    args = p.parse_args()

    if args.cache and os.path.exists(args.cache):
        rows = pd.read_pickle(args.cache)
        rows = rows[rows.night.between(args.start, args.end)]
    else:
        nights = [d for d in sorted(os.listdir(args.products))
                  if len(d) == 10 and args.start <= d <= args.end]
        with ThreadPoolExecutor(6) as pool:
            rows = pd.concat([r for r in pool.map(lambda n: read_night(args.products, n), nights)
                              if r is not None])
        if args.cache:
            rows.to_pickle(args.cache)

    f = frame_shifts(rows)
    f["t"] = f.t.dt.floor("5min")
    o = (f.groupby(["night", "t"])[["dx", "dy"]].median().reset_index()
         .merge(read_sensors(args.sensors, args.start), left_on="t", right_index=True).dropna())
    print(f"{len(f)} frames, {o.night.nunique()} nights, {len(o)} five-minute bins")

    late = o.night >= args.split
    for lab, train in (("late", late), ("early", ~late)):
        if train.sum() < 50:
            continue
        k = fit(o[train])
        print(f"fit {lab:5s}: dy = {k[0]:+.2f} {k[1]:+.3f}*RH_in {k[2]:+.3f}*T_in")
        for lab2, test in (("late", late), ("early", ~late)):
            if test.sum() < 50:
                continue
            e = o.dy[test] - design(o[test]) @ k
            print(f"    on {lab2:5s}: offset {e.mean():+.2f} px, rms about it {e.std():.2f} "
                  f"of {o.dy[test].std():.2f}, variance explained {1 - e.var() / o.dy[test].var():.2f}")
    v = ["dy", "rh_in", "temp_in"]
    w = o[v] - o.groupby("night")[v].transform("median")
    print("within nights:", np.linalg.lstsq(w[v[1:]], w.dy, rcond=None)[0].round(3), "px per %RH, per C")

    k = fit(o)
    o["model"] = design(o) @ k
    # skip nights with under an hour of usable frames: cloud makes centroids unreliable
    n = o.groupby("night").filter(lambda x: len(x) >= 12).groupby("night")[["dy", "model"]].median()
    n.index = pd.to_datetime(n.index)
    fig, (a, b) = plt.subplots(2, 1, figsize=(11, 6.5), sharex=True, height_ratios=[2, 1],
                               layout="constrained")
    a.plot(n.index, n.dy, ".", ms=4, color="C0", label="measured (nightly median)")
    a.plot(n.index, n.model, "-", lw=1, color="C1",
           label=f"{k[0]:+.2f} {k[1]:+.3f} RH$_{{in}}$ {k[2]:+.3f} T$_{{in}}$")
    a.set_ylabel("image shift dy (px)")
    a.legend(frameon=False)
    a.set_title("Image shift follows humidity and temperature inside the camera housing")
    b.axhline(0, color="0.7", lw=0.8)
    b.plot(n.index, n.dy - n.model, ".", ms=4, color="0.3")
    b.set_ylabel("measured - model (px)")
    fig.savefig(args.output, dpi=140)
    print(args.output)


if __name__ == "__main__":
    main()
