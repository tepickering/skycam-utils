"""Nightly throughput of the camera, measured from isolated standard stars.

The dome soils over weeks and is washed by rain, so the camera's sensitivity
wanders by ~0.1 mag. This module measures it per night from the archive's
photometry rollups and maintains the packaged table that
:func:`~skycam_utils.alcor.alcor_zeropoint` interpolates.
"""

import io
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import astropy.units as u
from astropy.coordinates import AltAz, get_body, get_sun
from astropy.time import Time

from ..astrometry import MMT_LOCATION
from .config import (
    ALCOR_AIRMASS_TERM, ALCOR_BRIGHT_CUT, ALCOR_ZEROPOINT_REFERENCE,
    alcor_throughput_file
)
from .photometry import _airmass, _catalog_calibration_map, alcor_altitude_flat

# Isolated (aperture-blending term under ~0.012 mag), constant stars, spread in
# right ascension so that a dozen are up at any time of year, with each one's
# offset in G from its catalog magnitude as measured over 264 clear nights.
# The offsets are frozen so that measuring a new night never changes an old one.
# Isolation matters because it makes the measurement insensitive to where the
# aperture sat: nights from before frame registration can be used as they are.
ALCOR_THROUGHPUT_STARS = {
    "1 Aql": -0.029, "1 Gem": 0.051, "2 Cep": 0.037, "23 Boo": 0.013,
    "25 Oph": -0.006, "41 Ser": 0.000, "43 Com": -0.012, "46 Peg": -0.016,
    "49 Oph": -0.040, "5 Boo": -0.049, "50 Cas": 0.015, "51 Cet": -0.003,
    "51 Per": 0.002, "58 Dra": -0.022, "58 Her": -0.015, "61 Ori": -0.015,
    "67 Oph": -0.066, "78 Leo": 0.002, "84 Psc": 0.012, "90 Psc": -0.009,
    "Alterf": 0.001, "Asellus Borealis": 0.022, "Azha": 0.025, "Chara": 0.000,
    "G CMi": 0.039, "Gudja": -0.028, "Keid": -0.039, "Sadachbia": 0.020,
    "b Leo": -0.010, "b Tau": 0.064, "e Gem": 0.002, "iot Per": 0.029,
    "ksi Cep A": 0.059,
}

ALCOR_THROUGHPUT_MIN_ALTITUDE = 21.0
ALCOR_THROUGHPUT_SUN_ALT = -15.0
_WINDOW = "10min"
_PIVOT_AIRMASS = 1.25
_COLUMNS = ("night", "throughput", "haze", "nwindows")


def _mad(values):
    values = np.asarray(values, dtype=float)
    return 1.4826 * np.median(np.abs(values - np.median(values)))


def _star_name(line):
    return line.split(b",", 1)[0].strip(b'"')


def _rollup_star_rows(path, stars, columns):
    """
    Read only the rows of ``stars`` from a night's photometry rollup.

    A rollup (``<night>_phot.csv``) is ~500 MB and sorted by star name, so each
    star's block of rows is found by bisection instead of parsing the file.
    """
    size = Path(path).stat().st_size
    blocks = []
    with open(path, "rb") as f:
        header = f.readline().decode().strip().split(",")
        missing = [c for c in columns if c not in header]
        if missing:
            raise ValueError(f"{path}: no {', '.join(missing)} column")
        start = f.tell()
        for star in (s.encode() for s in stars):
            lo, hi = start, size
            while hi - lo > 4096:
                mid = (lo + hi) // 2
                f.seek(mid)
                f.readline()
                line = f.readline()
                if not line or _star_name(line) >= star:
                    hi = mid
                else:
                    lo = mid
            f.seek(lo)
            if lo > start:
                f.readline()
            for line in f:
                name = _star_name(line)
                if name > star:
                    break
                if name == star:
                    blocks.append(line)
    if not blocks:
        return pd.DataFrame(columns=list(columns))
    return pd.read_csv(io.BytesIO(b"".join(blocks)), names=header, usecols=list(columns))


def alcor_night_throughput(rows, min_windows=12, min_fraction=0.3):
    """
    One night's haze-free throughput from standard-star photometry.

    ``rows`` holds the :data:`ALCOR_THROUGHPUT_STARS` rows of a night's
    photometry: ``name``, ``OBSTIME`` (UT), ``altitude`` and the instrumental
    ``mag_g_ap`` (or ``mag_g``). Returns ``{"throughput", "haze", "nwindows"}``,
    or ``None`` when the night was not clear and stable for at least
    ``min_windows`` ten-minute windows and ``min_fraction`` of its dark time.

    Only frames with the Moon down count. Under a bright Moon Skywatch lowered
    the camera's gain and omea shortens the exposure, and the instrumental
    magnitudes in a rollup are corrected for neither.

    ``throughput`` is in mag relative to the reference zeropoint, positive when
    the camera is MORE sensitive. ``haze`` is the airmass slope left over after
    :data:`ALCOR_AIRMASS_TERM`, in mag/airmass. Separating the two is the point:
    haze dims low stars more than high ones while dirt on the dome dims all of
    them alike, and only the second may go into a zeropoint -- calibrating haze
    away would erase real extinction. Night to night the brightness at airmass
    1.25 moves by 1.21 times the slope, where pure haze gives 1.25.
    """
    mag = "mag_g_ap" if "mag_g_ap" in rows.columns else "mag_g"
    rows = rows[(rows["altitude"] > ALCOR_THROUGHPUT_MIN_ALTITUDE)
                & rows["name"].isin(ALCOR_THROUGHPUT_STARS)]
    if rows.empty:
        return None
    t = pd.to_datetime(rows["OBSTIME"], utc=True, format="ISO8601").dt.tz_localize(None)
    frames = np.sort(t.unique())
    times = Time(frames)
    altaz = AltAz(obstime=times, location=MMT_LOCATION)
    sun = get_sun(times).transform_to(altaz).alt.to_value(u.deg)
    moon = get_body("moon", times, MMT_LOCATION).transform_to(altaz).alt.to_value(u.deg)
    dark = t.isin(frames[(sun < ALCOR_THROUGHPUT_SUN_ALT) & (moon < 0)]).to_numpy()
    rows, t = rows[dark], t[dark]
    if rows.empty:
        return None

    catalog = _catalog_calibration_map()
    ref = ALCOR_ZEROPOINT_REFERENCE["g"]
    per_star = rows["name"].map({
        s: ref["zp"] + ref["color_coeff"] * catalog[s]["BV"] - catalog[s]["V"] - offset
        for s, offset in ALCOR_THROUGHPUT_STARS.items()})
    altitude = rows["altitude"].to_numpy(dtype=float)
    airmass = _airmass(altitude)
    instr = rows[mag].to_numpy(dtype=float)
    instr = np.where(instr > ALCOR_BRIGHT_CUT, instr, np.nan)
    work = pd.DataFrame({
        "name": rows["name"].to_numpy(), "window": t.dt.floor(_WINDOW).to_numpy(),
        "airmass": airmass,
        "dim": instr - ALCOR_AIRMASS_TERM * airmass
               - alcor_altitude_flat(altitude, "g") + per_star.to_numpy()})
    grouped = work.groupby(["window", "name"])
    stars = grouped.agg(dim=("dim", "median"), airmass=("airmass", "median"),
                        size=("dim", "size"), seen=("dim", "count")).reset_index()
    # a star lost in some frames of a window was behind cloud
    stars = stars[(stars["size"] >= 8) & (stars["seen"] > 0.95 * stars["size"])]

    # clear windows: the stars agree with each other, and the level is near the
    # night's bright end (cloud only ever dims)
    high = stars[stars["airmass"] < 2.0]
    windows = high.groupby("window")["dim"].agg(["median", _mad, "size"])
    windows = windows[windows["size"] >= 5]
    if windows.empty:
        return None
    clear = windows[windows["_mad"] < 0.05]
    if clear.empty:
        return None
    clear = clear[(clear["median"] - clear["median"].quantile(0.25)).abs() < 0.04]
    if len(clear) < min_windows or len(clear) < min_fraction * len(windows):
        return None

    good = stars[stars["window"].isin(clear.index)]
    x = good["airmass"].to_numpy() - _PIVOT_AIRMASS
    y = good["dim"].to_numpy()
    keep = np.abs(y - np.median(y)) < 0.12
    if np.ptp(x[keep]) < 0.5:
        return None
    slope, level = np.polyfit(x[keep], y[keep], 1)
    return {"throughput": -(level - _PIVOT_AIRMASS * slope), "haze": slope,
            "nwindows": len(clear)}


def _measure_rollup(path):
    try:
        rows = _rollup_star_rows(path, ALCOR_THROUGHPUT_STARS,
                                 ("name", "OBSTIME", "altitude", "mag_g_ap"))
        return alcor_night_throughput(rows), None
    except (OSError, ValueError) as err:
        return None, str(err)


def update_alcor_throughput_table(products_dir, output=None, start=None, end=None,
                                  rebuild=False, workers=4, log=None):
    """
    Measure archive nights and write the throughput table.

    ``products_dir`` is the ``alcor_process_archive`` output tree. By default
    only nights later than the last one in the table are measured and appended;
    ``rebuild`` measures everything between ``start`` and ``end`` and replaces
    those nights. Cloudy nights leave no row. Returns ``(path, table, added)``.
    """
    log = log or (lambda message: None)
    path = Path(output) if output is not None else alcor_throughput_file()
    if path.exists():
        table = pd.read_csv(path, comment="#", dtype={"night": str})
    else:
        table = pd.DataFrame(columns=list(_COLUMNS))
    if start is None and not rebuild and len(table):
        start = (pd.Timestamp(table["night"].max()) + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    start, end = start or "0000-00-00", end or "9999-99-99"
    nights = sorted(p.name for p in Path(products_dir).glob("[0-9]*-[0-9]*-[0-9]*")
                    if start <= p.name <= end and (p / f"{p.name}_phot.csv").exists())
    paths = [Path(products_dir) / n / f"{n}_phot.csv" for n in nights]
    log(f"measuring {len(nights)} night(s)")
    added = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for night, (result, error) in zip(nights, pool.map(_measure_rollup, paths)):
            if error:
                log(f"{night}: skipped, {error}")
            elif result is None:
                log(f"{night}: not clear enough")
            else:
                log(f"{night}: throughput {result['throughput']:+.3f} haze {result['haze']:+.3f}")
                added.append({"night": night, **result})
    new = pd.DataFrame(added, columns=list(_COLUMNS))
    kept = table[~table["night"].isin(nights)]
    table = (pd.concat([k for k in (kept, new) if len(k)]) if len(kept) or len(new)
             else table).sort_values("night")
    with open(path, "w") as f:
        f.write("# Nightly camera throughput (mag, positive = more sensitive) relative to\n"
                "# ALCOR_ZEROPOINT_REFERENCE; haze is the excess airmass slope (mag/airmass).\n"
                "# Written by alcor_throughput_table; read by alcor_zeropoint. Local nights.\n")
        table.to_csv(f, index=False, float_format="%.4f")
    return path, table, new
