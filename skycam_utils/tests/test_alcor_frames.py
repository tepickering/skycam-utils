# Licensed under a 3-clause BSD style license - see LICENSE
"""Frames in either format, .fits.bz2 or Rice-compressed .fits.fz."""
import os
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from astropy.io import fits

os.environ.setdefault("MPLBACKEND", "Agg")

from skycam_utils.alcor import (
    _default_alcor_photometry_check_plot_output,
    _default_alcor_photometry_output,
    _frame_time,
    _read_frame_date,
    _read_frame_settings,
    alcor_keogram,
    alcor_proc_fits,
    alcor_process_night,
    alcor_sky_brightness_fits,
    alcor_star_photometry,
    find_alcor_frames,
    load_alcor_fits,
    night_is_settled,
    read_alcor_frame,
    read_alcor_header,
)
from skycam_utils.alcor.badpix import build_alcor_median_stack
from skycam_utils.alcor.horizon import build_alcor_luminance_median

TEST_FITS = Path(__file__).with_name("test.fits.bz2")
STAMPS = ("2024_09_04__23_51_09", "2024_09_04__23_55_09")


def _write_fz(path, **changes):
    """The bundled frame as omea writes it: Rice, one tile per colour plane."""
    with fits.open(TEST_FITS) as hdul:
        data, header = hdul[0].data, hdul[0].header.copy()
    header.update(changes)
    ny, nx = data.shape[1:]
    hdu = fits.CompImageHDU(data=data, header=header, compression_type="RICE_1",
                            tile_shape=(1, ny, nx))
    fits.HDUList([fits.PrimaryHDU(), hdu]).writeto(path)
    return path


def test_fz_frame_reads_the_same_as_bz2(tmp_path):
    fz = _write_fz(tmp_path / f"{STAMPS[0]}.fits.fz")
    bz2 = Path(shutil.copy(TEST_FITS, tmp_path / f"{STAMPS[0]}.fits.bz2"))
    a, header_a = read_alcor_frame(bz2)
    b, header_b = read_alcor_frame(fz)
    assert a.dtype.kind == b.dtype.kind == "i"
    np.testing.assert_array_equal(a, b)
    assert header_a["DATE"] == header_b["DATE"]
    assert [read_alcor_header(fz)[f"NAXIS{i}"] for i in (3, 2, 1)] == list(a.shape)
    cube_a, wcs_a, _ = load_alcor_fits(bz2)
    cube_b, wcs_b, _ = load_alcor_fits(fz)
    np.testing.assert_array_equal(cube_a, cube_b)
    assert wcs_a.wcs.compare(wcs_b.wcs)


def test_fz_photometry_is_identical(tmp_path):
    tables = []
    for sub, make in (("bz2", lambda p: shutil.copy(TEST_FITS, p)), ("fz", _write_fz)):
        (tmp_path / sub).mkdir()
        frame = tmp_path / sub / f"{STAMPS[0]}.fits.{sub}"
        make(frame)
        alcor_star_photometry(frame)
        tables.append(pd.read_csv(frame.parent / f"{STAMPS[0]}_phot.csv"))
    pd.testing.assert_frame_equal(*tables)


def test_fz_settings_come_from_the_image_header(tmp_path):
    """The empty primary would read as the 20 s, gain 250 defaults, silently."""
    fz = _write_fz(tmp_path / "x.fits.fz", EXPOSURE=5.0, GAIN_ELE=130)
    assert _read_frame_settings(fz) == (5.0, 130.0)
    assert _read_frame_date(fz) == read_alcor_header(TEST_FITS)["DATE"]
    assert _frame_time(fz) == _frame_time(TEST_FITS)


def test_a_file_without_an_image_is_an_error(tmp_path):
    fits.PrimaryHDU().writeto(tmp_path / "empty.fits")
    with pytest.raises(OSError):
        read_alcor_frame(tmp_path / "empty.fits")


@pytest.mark.parametrize("suffix", [".fits.bz2", ".fits.fz", ".fits.gz", ".fits"])
def test_product_names_do_not_depend_on_the_format(suffix):
    name = f"night/{STAMPS[0]}{suffix}"
    assert _default_alcor_photometry_output(name) == Path(f"night/{STAMPS[0]}_phot.csv")
    assert _default_alcor_photometry_check_plot_output(name) == Path(
        f"night/{STAMPS[0]}_phot.pdf")


def test_fits_products_of_a_fz_frame_get_clean_names(tmp_path):
    fz = _write_fz(tmp_path / f"{STAMPS[0]}.fits.fz")
    assert alcor_proc_fits(fz).name == f"{STAMPS[0]}_proc.fits"
    assert alcor_sky_brightness_fits(fz).name == f"{STAMPS[0]}_sb.fits"


def test_find_frames_mixes_formats_in_time_order_without_duplicates(tmp_path):
    for name in ("b.fits.bz2", "a.fits.fz", "c.fits.fz", "c.fits.bz2",
                 "n_median.fits", "n_keogram.fits.gz", "a.jpg", ".d.fits.fz.tmp"):
        (tmp_path / name).write_bytes(b"x")
    assert [f.name for f in find_alcor_frames(tmp_path)] == [
        "a.fits.fz", "b.fits.bz2", "c.fits.fz"]
    assert [f.name for f in find_alcor_frames(tmp_path, "*.bz2")] == [
        "b.fits.bz2", "c.fits.bz2"]


def test_a_fz_night_settles(tmp_path):
    night = tmp_path / "2027-01-01"
    night.mkdir()
    (night / "2027_01_01__15_00_00.fits.fz").write_bytes(b"x")
    assert not night_is_settled(night)
    (night / "2027_01_02__11_59_58.fits.fz").write_bytes(b"x")
    assert night_is_settled(night)


def test_a_fz_night_settles_the_bz2_night_before(tmp_path):
    """The changeover, with an outage on the last .bz2 night."""
    for night, frame in (("2026-12-31", "2026_12_31__21_00_00.fits.bz2"),
                         ("2027-01-01", "2027_01_01__13_00_00.fits.fz")):
        (tmp_path / night).mkdir()
        (tmp_path / night / frame).write_bytes(b"x")
    assert night_is_settled(tmp_path / "2026-12-31")


def test_stacks_and_keogram_accept_both_formats(tmp_path):
    shutil.copy(TEST_FITS, tmp_path / f"{STAMPS[0]}.fits.bz2")
    _write_fz(tmp_path / f"{STAMPS[1]}.fits.fz")
    frames = find_alcor_frames(tmp_path)
    data, _ = read_alcor_frame(TEST_FITS)
    np.testing.assert_array_equal(
        build_alcor_median_stack(frames, scratch_dir=str(tmp_path)), data)
    np.testing.assert_array_equal(
        build_alcor_luminance_median(frames, scratch_dir=str(tmp_path)),
        data.astype(np.int32).sum(axis=0))
    keogram, stamps, *_ = alcor_keogram(tmp_path)
    np.testing.assert_array_equal(keogram[:, 0], keogram[:, 1])
    assert stamps[0] == stamps[1] != ""


def test_mixed_night_processes_and_resumes(tmp_path):
    night = tmp_path / "2024-09-04"
    night.mkdir()
    shutil.copy(TEST_FITS, night / f"{STAMPS[0]}.fits.bz2")
    _write_fz(night / f"{STAMPS[1]}.fits.fz")
    out = tmp_path / "out"
    df = alcor_process_night(night, out_dir=out, workers=1)["summary"]
    assert list(df["filename"]) == [f"{STAMPS[0]}.fits.bz2", f"{STAMPS[1]}.fits.fz"]
    np.testing.assert_allclose(df["allsky_mv_zenith"].iloc[0],
                               df["allsky_mv_zenith"].iloc[1], atol=1e-3)
    phot = [out / f"{s}_phot.csv" for s in STAMPS]

    before = [p.stat().st_mtime_ns for p in phot]
    alcor_process_night(night, out_dir=out, workers=1, overwrite=True)
    assert [p.stat().st_mtime_ns for p in phot] == before
