# Licensed under a 3-clause BSD style license - see LICENSE
"""Star photometry and sky brightness must not depend on exposure or gain."""
import numpy as np
import pandas as pd
import pytest
from astropy.io import fits
from astropy.time import Time

from skycam_utils.alcor import (
    ALCOR_CALIB_EXPTIME, ALCOR_CALIB_GAIN, _alcor_exposure_term,
    _alcor_sky_brightness_map, _read_frame_settings, alcor_calibrate_photometry,
    alcor_process_night, alcor_star_photometry, load_alcor_fits)
from skycam_utils.tests.test_alcor_skybright import TEST_FITS

STAMP = "2026_06_09__23_20_00"
TIME = Time("2026-06-10T06:20:00")


def _frame(path, exposure=20.0, gain=250):
    """The bundled frame as it would look at another exposure and gain."""
    with fits.open(TEST_FITS) as hdul:
        data, header = hdul[0].data.astype(float), hdul[0].header.copy()
    bias = np.median(data[:, :10, :10], axis=(1, 2))[:, None, None]
    scale = exposure / 20.0 * 10 ** ((gain - 250) / 200)
    header["EXPOSURE"], header["GAIN_ELE"] = exposure, gain
    fits.PrimaryHDU((bias + (data - bias) * scale).astype(np.float32), header).writeto(path)
    return path


def test_frame_settings_from_header_and_fallback(tmp_path):
    assert _read_frame_settings(TEST_FITS) == (20.0, 250.0)
    path = tmp_path / "a.fits"
    hdu = fits.PrimaryHDU(np.zeros((4, 4), dtype=np.int16))
    hdu.writeto(path)
    assert _read_frame_settings(path) == (ALCOR_CALIB_EXPTIME, ALCOR_CALIB_GAIN)
    hdu.header["EXPOSURE"], hdu.header["GAIN_ELE"] = 0.5, 0
    hdu.writeto(path, overwrite=True)
    assert _read_frame_settings(path) == (0.5, 0.0)     # gain 0 is a real setting
    assert _read_frame_settings(tmp_path / "missing.fits") == (20.0, 250.0)


def test_exposure_term():
    assert _alcor_exposure_term(20.0, 250) == pytest.approx(0.0)
    assert _alcor_exposure_term(10.0, 250) == pytest.approx(-0.7526, abs=1e-4)
    # ZWO gain is in 0.1 dB, so 80 steps are a factor 10**0.4: one magnitude
    assert _alcor_exposure_term(20.0, 170) == pytest.approx(-1.0)
    assert _alcor_exposure_term([np.nan, 20.0], [250, np.nan]) == pytest.approx([0, 0])


def test_calibration_uses_each_rows_exposure_and_gain():
    df = pd.DataFrame({"name": "Alterf", "altitude": 60.0, "mag_g": [-10.5, -9.5, -9.5],
                       "exposure": [20.0, 20.0, 20.0], "gain": [250.0, 170.0, np.nan]})
    out = alcor_calibrate_photometry(df, time=TIME)
    assert out["ext_g"].iloc[1] == pytest.approx(out["ext_g"].iloc[0])
    assert out["ext_g"].iloc[2] == pytest.approx(out["ext_g"].iloc[0] + 1.0)
    # the instrumental magnitude stays as measured
    assert out["mag_g"].tolist() == [-10.5, -9.5, -9.5]
    # CSVs from before the columns existed calibrate as 20 s at gain 250
    old = alcor_calibrate_photometry(df.drop(columns=["exposure", "gain"]), time=TIME)
    assert old["ext_g"].iloc[0] == pytest.approx(out["ext_g"].iloc[0])


def test_expected_magnitude_is_what_a_clear_sky_would_give():
    df = pd.DataFrame({"name": "Alterf", "altitude": 60.0, "mag_g": [-10.5, np.nan, -9.5],
                       "exposure": [20.0, 20.0, 10.0], "gain": 250.0})
    out = alcor_calibrate_photometry(df, time=TIME)
    np.testing.assert_allclose((out["mag_g"] - out["ext_g"])[[0, 2]], out["expect_g"][[0, 2]])
    # known even where the star was not detected, and fainter in a short exposure
    assert out["expect_g"].iloc[1] == pytest.approx(out["expect_g"].iloc[0])
    assert out["expect_g"].iloc[2] - out["expect_g"].iloc[0] == pytest.approx(0.7526, abs=1e-4)


def test_bright_cut_stays_on_the_measured_counts():
    # the CMOS non-linearity depends on the counts recorded, not the exposure
    df = pd.DataFrame({"name": "Alterf", "altitude": 60.0, "mag_g": [-12.0, -12.6],
                       "exposure": 5.0, "gain": 250.0})
    out = alcor_calibrate_photometry(df, time=TIME)
    assert np.isfinite(out["cal_g"].iloc[0]) and np.isnan(out["cal_g"].iloc[1])


@pytest.mark.parametrize("exposure,gain", [(10.0, 250), (20.0, 170)])
def test_measured_extinction_is_independent_of_the_settings(tmp_path, exposure, gain):
    ref = alcor_star_photometry(_frame(tmp_path / f"{STAMP}.fits"), sun_alt_max=90)[0]
    (tmp_path / "x").mkdir()
    new = alcor_star_photometry(
        _frame(tmp_path / "x" / f"{STAMP}.fits", exposure, gain), sun_alt_max=90)[0]
    assert set(new["exposure"]) == {exposure} and set(new["gain"]) == {gain}
    diff = (new["ext_g"] - ref["ext_g"]).dropna()
    assert len(diff) > 20
    assert np.abs(diff).max() < 0.01


def test_sky_brightness_is_independent_of_gain():
    cube, wcs, _ = load_alcor_fits(TEST_FITS)
    cube = cube.astype(float)
    bias = np.median(cube[:, :10, :10], axis=(1, 2))[:, None, None]
    ref, _ = _alcor_sky_brightness_map(cube, wcs, TIME, 20.0)
    low, _ = _alcor_sky_brightness_map(bias + (cube - bias) / 10 ** 0.4, wcs, TIME, 20.0,
                                       gain=170)
    assert np.nanmedian(np.abs(low - ref)) < 0.02


def test_night_records_the_settings(tmp_path):
    night = tmp_path / "2026-06-09"
    night.mkdir()
    _frame(night / f"{STAMP}.fits", 20.0, 170)
    result = alcor_process_night(night, out_dir=tmp_path / "out", pattern="*.fits",
                                 workers=1, sun_alt_max=90)
    assert result["summary"]["gain"].tolist() == [170.0]
    assert set(pd.read_csv(result["photometry_file"])["gain"]) == {170}
