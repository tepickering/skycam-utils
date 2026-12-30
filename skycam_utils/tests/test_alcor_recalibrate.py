# Licensed under a 3-clause BSD style license - see LICENSE
"""Archived products brought to the current calibration without re-measuring."""
import bz2
import os
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from astropy.io import fits

os.environ.setdefault("MPLBACKEND", "Agg")

from skycam_utils.alcor import (
    ALCOR_AIRMASS_TERM,
    _airmass,
    _catalog_calibration_map,
    alcor_process_night,
    alcor_recalibrate_archive,
    alcor_recalibrate_night,
    load_alcor_sb_keogram_fits,
    read_alcor_header,
    save_alcor_sb_keogram_fits,
)

TEST_FITS = Path(__file__).with_name("test.fits.bz2")
NIGHT = "2024-09-04"
STAMPS = ("2024_09_04__23_51_09", "2024_09_04__23_55_09")
GAIN = 210                      # half a magnitude below the reference
OLD_ZP, OLD_COLOR = 15.438, -0.023
SB = ["allsky_mv_zenith", "allsky_mv_tucson", "allsky_mv_nogales", "allsky_mv_best"]
PHOT, SUMMARY, KEOGRAM = f"{NIGHT}_phot.csv", "sky_brightness.csv", f"{NIGHT}_sb_keogram.fits"


def _tables(directory):
    return (pd.read_csv(directory / SUMMARY), pd.read_csv(directory / PHOT),
            load_alcor_sb_keogram_fits(directory / KEOGRAM)[0])


@pytest.fixture(scope="module")
def archive(tmp_path_factory):
    """
    ``(raw, old, truth)``: a night at reduced gain, processed by the current code
    (truth), and the same products as an old version would have left them.
    """
    root = tmp_path_factory.mktemp("recalibrate")
    raw = root / "raw" / NIGHT
    raw.mkdir(parents=True)
    with fits.open(TEST_FITS) as hdul:
        hdul[0].header["GAIN_ELE"] = GAIN
        for stamp in STAMPS:
            hdul.writeto(raw / f"{stamp}.fits.bz2")
    truth = root / "truth" / NIGHT
    alcor_process_night(raw, out_dir=truth, workers=1)
    old = root / "old" / NIGHT
    shutil.copytree(truth, old)

    summary, phot, keogram = _tables(truth)
    back = OLD_ZP - summary["zp_g"].iloc[0] - (GAIN - 250) / 80.0
    summary[SB] += back
    summary.drop(columns=["gain", "zp_g"]).to_csv(old / SUMMARY, index=False)
    _, times = load_alcor_sb_keogram_fits(truth / KEOGRAM)
    save_alcor_sb_keogram_fits(keogram + back, times, old / KEOGRAM, overwrite=True)
    bv = phot["name"].map({k: v.get("BV") for k, v in _catalog_calibration_map().items()})
    cal = (phot["mag_g"] - ALCOR_AIRMASS_TERM * _airmass(phot["altitude"].to_numpy())
           + OLD_ZP + OLD_COLOR * bv.fillna(0.0)).where(phot["cal_g"].notna())
    phot["ext_g"] += cal - phot["cal_g"]
    phot["cal_g"] = cal
    new_columns = ["exposure", "gain"] + [f"{k}_{b}" for k in ("blend", "flat", "zp", "expect")
                                          for b in "rgb"]
    phot.drop(columns=new_columns).to_csv(old / PHOT, index=False)
    return raw, old, truth


def test_recalibrated_products_equal_a_fresh_run(archive, tmp_path):
    raw, old, truth = archive
    before = {p.name: p.read_bytes() for p in old.iterdir()}
    result = alcor_recalibrate_night(old, raw, tmp_path / NIGHT)
    assert result["frames"] == 2
    (s, p, k), (s0, p0, k0) = _tables(tmp_path / NIGHT), _tables(truth)
    assert list(s.columns) == list(s0.columns)
    pd.testing.assert_frame_equal(s, s0, rtol=0, atol=1e-6)
    assert set(p.columns) == set(p0.columns)
    pd.testing.assert_frame_equal(p[p0.columns], p0, rtol=0, atol=2e-3, check_dtype=False)
    np.testing.assert_allclose(k, k0, atol=1e-4)
    assert {q.name: q.read_bytes() for q in old.iterdir()} == before


def test_in_place_run_repeats_without_changing_anything(archive, tmp_path):
    raw, old, _ = archive
    products = tmp_path / "products"
    shutil.copytree(old, products / NIGHT)
    lines = []
    done, failed = alcor_recalibrate_archive(products, raw.parent, workers=1, log=lines.append)
    assert len(done) == 1 and not failed
    first = _tables(products / NIGHT)
    assert not list((products / NIGHT).glob(".recalibrate_*"))
    done, _ = alcor_recalibrate_archive(products, raw.parent, workers=1, log=lines.append)
    assert done == [] and "already current" in lines[-1]
    alcor_recalibrate_night(products / NIGHT, raw)          # forced: still no drift
    again = _tables(products / NIGHT)
    pd.testing.assert_frame_equal(first[0], again[0])
    pd.testing.assert_frame_equal(first[1], again[1])
    np.testing.assert_allclose(first[2], again[2], atol=1e-5)


def test_a_failed_night_is_reported_and_left_alone(archive, tmp_path):
    raw, old, _ = archive
    products = tmp_path / "products"
    shutil.copytree(old, products / NIGHT)
    phot = pd.read_csv(products / NIGHT / PHOT)
    phot["cal_g"] += np.linspace(0, 0.5, len(phot))         # not a calibration we know
    phot.to_csv(products / NIGHT / PHOT, index=False)
    before = {p.name: p.read_bytes() for p in (products / NIGHT).iterdir()}
    done, failed = alcor_recalibrate_archive(products, raw.parent, workers=1,
                                             log=lambda message: None)
    assert done == [] and "old zeropoint not recovered" in failed[NIGHT]
    assert {p.name: p.read_bytes() for p in (products / NIGHT).iterdir()} == before


def test_missing_raw_frames_are_an_error_not_a_default_gain(archive, tmp_path):
    _, old, _ = archive
    with pytest.raises(OSError):
        alcor_recalibrate_night(old, tmp_path / "nowhere", tmp_path / "out")


def test_fast_bz2_header_matches_astropy(tmp_path):
    assert read_alcor_header(TEST_FITS) == fits.getheader(TEST_FITS)
    # one that is not a plain image header falls back to the full reader
    odd = tmp_path / "odd.fits.bz2"
    odd.write_bytes(bz2.compress(b"not fits"))
    with pytest.raises(OSError):
        read_alcor_header(odd)
