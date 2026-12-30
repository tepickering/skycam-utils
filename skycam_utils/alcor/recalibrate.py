"""
Bring archived night products to the current photometric calibration.

Works from the magnitudes and sky brightnesses already stored, so no image is
re-measured. Every calibration term is an additive offset in magnitudes, which
makes the result exact. The one thing the products may lack is each frame's
gain, which is read from the raw frames' headers.
"""

import os
import shutil
import tempfile
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
from astropy.time import Time

from .config import ALCOR_AIRMASS_TERM, ALCOR_CALIB_GAIN, _zeropoint_arrays
from .frames import read_alcor_header
from .keogram import (
    _load_row_altitude, load_alcor_sb_keogram_fits, save_alcor_sb_keogram_fits,
    save_alcor_sb_keogram_plot
)
from .photometry import _airmass, _catalog_calibration_map, alcor_calibrate_photometry
from .timeutils import _alcor_exposure_term, _filename_ut_datetime


def _read_table(path):
    try:
        import pyarrow  # noqa: F401
    except ImportError:
        return pd.read_csv(path)
    return pd.read_csv(path, engine="pyarrow")


def _write_table(df, path):
    """``df.to_csv(index=False)``, ten times faster where pyarrow is installed."""
    try:
        import pyarrow as pa
        from pyarrow import csv
    except ImportError:
        df.to_csv(path, index=False)
        return
    df = df.assign(OBSTIME=df["OBSTIME"].astype("datetime64[s]"))
    # as pandas writes them, so a file reads the same whichever wrote it
    for col in df.columns[df.dtypes == bool]:
        df[col] = np.where(df[col], "True", "False")
    with open(path, "wb") as f:
        # pyarrow would quote the column names, which plain readers do not expect
        f.write((",".join(df.columns) + "\n").encode())
        csv.write_csv(pa.Table.from_pandas(df, preserve_index=False), f,
                      csv.WriteOptions(include_header=False, quoting_style="needed"))


def _old_g_zeropoint(phot, stamps):
    """
    The G zeropoint a rollup was calibrated with, at each of ``stamps``.

    Read from ``zp_g`` where the rollup has it. Before that column existed it is
    recovered from ``cal - mag``, which is linear in B-V once the airmass and
    altitude-flat terms are put back. The recovery is exact, so any real residual
    means the rollup was not calibrated the way this assumes, and is an error.
    """
    if "zp_g" in phot.columns:
        zp = phot.groupby("OBSTIME")["zp_g"].first()
        zp = zp.reindex(pd.DatetimeIndex(stamps), method="nearest")
        return zp.to_numpy(float)
    suffix = "_ap" if "mag_g_ap" in phot.columns else ""
    y = ((phot[f"cal_g{suffix}"] - phot[f"mag_g{suffix}"]).to_numpy(float)
         + ALCOR_AIRMASS_TERM * _airmass(phot["altitude"].to_numpy(float)))
    if "flat_g" in phot.columns:
        y = y + phot["flat_g"].to_numpy(float)
    colors = {name: row.get("BV", np.nan)
              for name, row in _catalog_calibration_map().items()}
    bv = phot["name"].astype(str).map(colors).to_numpy(float)
    ok = np.isfinite(y) & np.isfinite(bv)
    if ok.sum() < 3:
        raise ValueError("too few calibrated stars to recover the old zeropoint")
    design = np.column_stack([np.ones(ok.sum()), bv[ok]])
    coeff, *_ = np.linalg.lstsq(design, y[ok], rcond=None)
    worst = np.abs(y[ok] - design @ coeff).max()
    if worst > 1e-3:
        raise ValueError(f"old zeropoint not recovered: residual {worst:.3f} mag")
    return np.full(len(stamps), coeff[0])


def _frame_gains(summary, raw_night, threads=6):
    """Each frame's gain from its raw header; missing frames are an error."""
    def gain(name):
        value = read_alcor_header(Path(raw_night) / name).get("GAIN_ELE")
        return ALCOR_CALIB_GAIN if value is None else float(value)

    with ThreadPoolExecutor(threads) as pool:
        return np.array(list(pool.map(gain, summary["filename"])))


def alcor_recalibrate_night(night_dir, raw_night, out_dir=None):
    """
    Recalibrate one night's products from their stored measurements.

    Rewrites the photometry rollup (``<night>_phot.csv``), ``sky_brightness.csv``
    and the sky-brightness keogram (FITS and PNG). The per-frame ``*_phot.csv``
    files are left as measured, so the originals can always be rebuilt from them.
    Safe to repeat: the offset is taken from the calibration the files carry.

    Parameters
    ----------
    night_dir : str or `~pathlib.Path`
        The night's products directory, named ``YYYY-MM-DD``.
    raw_night : str or `~pathlib.Path`
        The night's raw frames, read (headers only) when the products do not
        record the gain.
    out_dir : str or `~pathlib.Path` or None (default=None)
        Where to write. None replaces the files in ``night_dir``, all together
        once every one of them is complete.

    Returns
    -------
    dict
        ``night``, ``frames``, and the medians over the night of the change in
        sky brightness (``d_sb``) and in ``ext_g`` (``d_ext``).
    """
    night_dir = Path(night_dir)
    night = night_dir.name
    out_dir = night_dir if out_dir is None else Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    summary = pd.read_csv(night_dir / "sky_brightness.csv")
    phot = _read_table(night_dir / f"{night}_phot.csv")
    phot["OBSTIME"] = pd.to_datetime(phot["OBSTIME"], format="ISO8601")
    stamps = pd.DatetimeIndex([_filename_ut_datetime(f) for f in summary["filename"]])

    had_gain = "gain" in summary.columns
    gain = (summary["gain"].to_numpy(float) if had_gain
            else _frame_gains(summary, raw_night))
    exposure = summary["exposure"].to_numpy(float)

    # sky brightness: the exposure was always applied, the gain only since the
    # column exists, and the airmass, flat and colour terms never
    old_zp = (summary["zp_g"].to_numpy(float) if "zp_g" in summary.columns
              else _old_g_zeropoint(phot, stamps))
    new_zp = _zeropoint_arrays(Time(stamps.to_numpy()).jd)[0]["g"]
    shift = new_zp - old_zp
    if not had_gain:
        shift = shift + _alcor_exposure_term(np.full(len(gain), np.nan), gain)
        summary.insert(summary.columns.get_loc("exposure") + 1, "gain", gain)
    for col in [c for c in summary.columns if c.startswith("allsky_mv_")]:
        summary[col] = summary[col] + shift
    summary["zp_g"] = new_zp

    keogram_name = f"{night}_sb_keogram.fits"
    keogram, times = load_alcor_sb_keogram_fits(night_dir / keogram_name)
    columns = pd.DatetimeIndex(pd.to_datetime(list(times), format="ISO8601")).round("s")
    by_time = pd.Series(shift, index=stamps)
    if len(columns) != len(stamps) or not columns.isin(stamps).all():
        raise ValueError("keogram columns do not match the sky_brightness.csv frames")
    keogram = keogram + by_time.reindex(columns).to_numpy()
    altitude = _load_row_altitude(night_dir / keogram_name)

    settings = pd.DataFrame({"exposure": exposure, "gain": gain}, index=stamps)
    old_ext = "ext_g_ap" if "ext_g_ap" in phot.columns else "ext_g"
    before = phot[old_ext].median()
    row_settings = settings.reindex(pd.DatetimeIndex(phot["OBSTIME"]))
    if row_settings.isna().any(axis=None):
        raise ValueError("photometry has frames that sky_brightness.csv lacks")
    phot = alcor_calibrate_photometry(phot.assign(
        exposure=row_settings["exposure"].to_numpy(),
        gain=row_settings["gain"].to_numpy()))

    stage = Path(tempfile.mkdtemp(prefix=".recalibrate_", dir=out_dir))
    try:
        save_alcor_sb_keogram_fits(keogram, times, stage / keogram_name,
                                   altitude=altitude)
        save_alcor_sb_keogram_plot(keogram, times, stage / f"{night}_sb_keogram.png",
                                   altitude=altitude)
        summary.to_csv(stage / "sky_brightness.csv", index=False)
        _write_table(phot, stage / f"{night}_phot.csv")
        for path in sorted(stage.iterdir()):
            os.replace(path, out_dir / path.name)
    finally:
        shutil.rmtree(stage, ignore_errors=True)
    return {"night": night, "frames": len(summary), "d_sb": float(np.median(shift)),
            "d_ext": float(phot[old_ext].median() - before)}


def alcor_recalibrate_archive(products_dir, raw_dir, out_dir=None, nights=None,
                              start=None, end=None, workers=3, log=print):
    """
    Run :func:`alcor_recalibrate_night` over an archive of night products.

    ``out_dir=None`` replaces the products in place. A night already on the
    current zeropoints is skipped, so an interrupted run can be repeated. A night
    that fails is reported and left as it was. Returns ``(results, failures)``.
    """
    products_dir, raw_dir = Path(products_dir), Path(raw_dir)
    if nights is None:
        nights = sorted(p.parent.name for p in products_dir.glob("*-*-*/sky_brightness.csv"))
    nights = [n for n in nights if (start is None or n >= start) and (end is None or n <= end)]
    results, failures = [], {}
    todo = []
    for night in nights:
        target = products_dir if out_dir is None else Path(out_dir)
        if _is_current(target / night / "sky_brightness.csv"):
            log(f"{night}: already current")
        else:
            todo.append(night)
    with ProcessPoolExecutor(workers) as pool:
        jobs = {pool.submit(alcor_recalibrate_night, products_dir / n, raw_dir / n,
                            None if out_dir is None else Path(out_dir) / n): n
                for n in todo}
        for done, job in enumerate(as_completed(jobs), start=1):
            night = jobs[job]
            try:
                r = job.result()
            except Exception as exc:                      # noqa: BLE001
                failures[night] = str(exc)
                log(f"[{done}/{len(todo)}] {night}: FAILED, left as it was: {exc}")
                continue
            results.append(r)
            log(f"[{done}/{len(todo)}] {night}: {r['frames']} frames, sky brightness "
                f"{r['d_sb']:+.3f}, ext_g {r['d_ext']:+.3f} (medians)")
    return results, failures


def _is_current(summary_file):
    if not Path(summary_file).exists():
        return False
    summary = pd.read_csv(summary_file)
    if "zp_g" not in summary.columns:
        return False
    stamps = pd.DatetimeIndex([_filename_ut_datetime(f) for f in summary["filename"]])
    zp = _zeropoint_arrays(Time(stamps.to_numpy()).jd)[0]["g"]
    return bool(np.allclose(summary["zp_g"], zp, atol=5e-4))
