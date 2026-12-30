# Licensed under a 3-clause BSD style license - see LICENSE

import numpy as np
import pandas as pd
import pytest
from astropy.coordinates import AltAz, get_body
from astropy.time import Time

from skycam_utils.astrometry import MMT_LOCATION
from skycam_utils.alcor import (
    ALCOR_AIRMASS_TERM, ALCOR_THROUGHPUT_LEVEL, ALCOR_THROUGHPUT_STARS,
    ALCOR_ZEROPOINT_REFERENCE, _airmass, _catalog_calibration_map,
    _rollup_star_rows, alcor_altitude_flat, alcor_calibrate_photometry,
    alcor_extinction_stars, alcor_night_throughput, alcor_throughput_file,
    alcor_zeropoint, update_alcor_throughput_table)

HEADER = "night,throughput,haze,nwindows\n"


@pytest.fixture
def table(tmp_path, monkeypatch):
    """Point the zeropoint lookup at a throughput table with these nights."""
    path = tmp_path / "throughput.csv"

    def write(nights):
        path.write_text("# comment\n" + HEADER + "".join(
            f"{night},{value},0.0,30\n" for night, value in nights))
        return path

    monkeypatch.setenv("ALCOR_THROUGHPUT_FILE", str(path))
    return write


def _g(time):
    return alcor_zeropoint(Time(time))["g"]["zp"] - (
        ALCOR_ZEROPOINT_REFERENCE["g"]["zp"] + ALCOR_THROUGHPUT_LEVEL["g"])


def _night_rows(throughput=0.0, haze=0.0, cloud=0.0, moon_shift=0.0, seed=1):
    """Synthetic standard-star photometry; 2026-01-14 (the Moon rises near dawn)."""
    rng = np.random.default_rng(seed)
    times = pd.date_range("2026-01-15T02:30", "2026-01-15T13:05", freq="30s")
    catalog, ref = _catalog_calibration_map(), ALCOR_ZEROPOINT_REFERENCE["g"]
    frames = []
    for i, (name, offset) in enumerate(list(ALCOR_THROUGHPUT_STARS.items())[:12]):
        phase = (np.linspace(0, 1, len(times)) + i / 12) % 1
        alt = 30 + 55 * np.sin(np.pi * phase)
        mag = (catalog[name]["V"] + offset - ref["zp"] - ref["color_coeff"] * catalog[name]["BV"]
               + (ALCOR_AIRMASS_TERM + haze) * _airmass(alt) + alcor_altitude_flat(alt, "g")
               - throughput + rng.normal(0, 0.03, len(times)))
        frames.append(pd.DataFrame({"name": name, "OBSTIME": times, "altitude": alt,
                                    "mag_g_ap": mag}))
    rows = pd.concat(frames, ignore_index=True)
    if cloud:
        # patchy: every star dimmed by a different, changing amount
        rows["mag_g_ap"] += cloud * rng.random(len(rows) // 40 + 1).repeat(40)[:len(rows)]
    if moon_shift:
        t = Time(times.to_numpy())
        up = get_body("moon", t, MMT_LOCATION).transform_to(
            AltAz(obstime=t, location=MMT_LOCATION)).alt.deg > 0
        assert up.any() and not up.all()
        rows.loc[rows.OBSTIME.isin(times[up]), "mag_g_ap"] += moon_shift
    return rows


def test_lookup_interpolates_and_holds_the_last_night(table):
    table([("2026-01-01", 0.10), ("2026-01-21", 0.10), ("2026-01-22", 0.10),
           ("2026-03-01", 0.0), ("2026-03-02", 0.0), ("2026-03-03", 0.0)])
    assert _g("2026-01-10T07:00") == pytest.approx(0.10)
    # halfway between the 2026-01-22 and 2026-03-01 local midnights
    assert _g("2026-02-11T07:00") == pytest.approx(0.05, abs=0.002)
    assert _g("2027-01-01") == pytest.approx(0.0)
    assert alcor_zeropoint()["g"]["zp"] == alcor_zeropoint(Time("2027-01-01"))["g"]["zp"]


def test_lookup_median_rejects_one_odd_night(table):
    table([(f"2026-01-0{d}", 0.02) for d in (1, 2, 4, 5)] + [("2026-01-03", 0.20)])
    assert _g("2026-01-04T07:00") == pytest.approx(0.02)


def test_times_before_the_table_use_the_older_epoch(table):
    table([("2025-01-01", 0.05), ("2025-01-02", 0.05), ("2025-01-03", 0.05)])
    old = alcor_zeropoint(Time("2024-09-10"))
    assert (old["epoch"], old["throughput"]) == ("2024-09-05", 0.0)
    assert old["g"]["zp"] == pytest.approx(15.340)
    assert alcor_zeropoint(Time("2024-12-20"))["throughput"] == pytest.approx(0.05)


def test_rewritten_table_is_picked_up(table):
    path = table([("2026-01-01", 0.0)])
    assert _g("2026-01-02") == pytest.approx(0.0)
    stamp = path.stat().st_mtime_ns
    table([("2026-01-01", 0.08)])
    import os
    os.utime(path, ns=(stamp + 10**9, stamp + 10**9))
    assert _g("2026-01-02") == pytest.approx(0.08)


def test_empty_table_falls_back_to_the_reference(table):
    table([])
    assert _g("2026-01-01") == pytest.approx(0.0)
    assert _g("2026-12-31") == pytest.approx(0.0)


def test_calibration_uses_each_rows_own_time_and_records_it(table):
    table([("2026-01-01", 0.10), ("2026-01-02", 0.10), ("2026-01-03", 0.10),
           ("2026-06-01", 0.0), ("2026-06-02", 0.0), ("2026-06-03", 0.0)])
    df = pd.DataFrame({"name": ["Alterf", "Alterf"], "altitude": [60.0, 60.0],
                       "OBSTIME": pd.to_datetime(["2026-01-02T07:00", "2026-06-04T07:00"]),
                       "mag_g": [-10.5, -10.5]})
    out = alcor_calibrate_photometry(df)
    assert out["cal_g"].iloc[0] - out["cal_g"].iloc[1] == pytest.approx(0.10)
    for i, t in enumerate(df["OBSTIME"]):
        assert out["zp_g"].iloc[i] == pytest.approx(alcor_zeropoint(Time(t))["g"]["zp"])


def test_extinction_recalibrates_csvs_without_a_recorded_zeropoint():
    n = 10
    df = pd.DataFrame({
        "name": "Alterf", "OBSTIME": pd.date_range("2026-01-15T07:00", periods=n, freq="30s"),
        "altitude": 70.0, "azimuth": 180.0, "variable": False, "mag_g_ap": -10.5,
        "flux_g_ap": 1.0, "sat_g_ap": False})
    current = alcor_calibrate_photometry(df)
    old = current.drop(columns=[c for c in current if c.startswith(("zp_", "expect_"))])
    old["ext_g_ap"] += 0.5
    kwargs = {"horizon_margin": None}
    want = alcor_extinction_stars(current, **kwargs)[0]["ext"].iloc[0]
    assert alcor_extinction_stars(old, **kwargs)[0]["ext"].iloc[0] == pytest.approx(want)


def test_night_throughput_separates_haze_from_the_instrument():
    clean = alcor_night_throughput(_night_rows(throughput=0.06))
    assert clean["throughput"] == pytest.approx(0.06, abs=0.005)
    assert clean["haze"] == pytest.approx(0.0, abs=0.005)
    hazy = alcor_night_throughput(_night_rows(throughput=0.06, haze=0.04))
    assert hazy["throughput"] == pytest.approx(0.06, abs=0.006)
    assert hazy["haze"] == pytest.approx(0.04, abs=0.005)


def test_night_throughput_rejects_cloud():
    assert alcor_night_throughput(_night_rows(cloud=1.0)) is None
    assert alcor_night_throughput(_night_rows().iloc[:0]) is None


def test_night_throughput_ignores_frames_with_the_moon_up():
    a = alcor_night_throughput(_night_rows(throughput=0.03))
    b = alcor_night_throughput(_night_rows(throughput=0.03, moon_shift=1.0))
    assert b == a


def test_rollup_rows_found_by_bisection(tmp_path):
    names = sorted([f"HD {i}" for i in range(300)] + ["1 Aql", "Alterf", "zzz"])
    df = pd.DataFrame([(n, k, 0.1 * k, "x" * 50) for n in names for k in range(30)],
                      columns=["name", "OBSTIME", "altitude", "pad"])
    df.to_csv(tmp_path / "r.csv", index=False)
    stars = ["1 Aql", "Alterf", "zzz", "HD 299", "absent"]
    got = _rollup_star_rows(tmp_path / "r.csv", stars, ("name", "OBSTIME", "altitude"))
    want = df[df.name.isin(stars)]
    assert sorted(zip(got.name, got.OBSTIME)) == sorted(zip(want.name, want.OBSTIME))
    with pytest.raises(ValueError, match="mag_g_ap"):
        _rollup_star_rows(tmp_path / "r.csv", stars, ("name", "mag_g_ap"))


def test_update_appends_new_nights_only(tmp_path):
    products = tmp_path / "products"
    for night in ("2026-01-10", "2026-01-14"):
        (products / night).mkdir(parents=True)
        _night_rows(throughput=0.05).sort_values(["name", "OBSTIME"]).to_csv(
            products / night / f"{night}_phot.csv", index=False)
    out = tmp_path / "t.csv"
    out.write_text(HEADER + "2026-01-12,0.0100,0.0,40\n")
    _, table, new = update_alcor_throughput_table(products, output=out, workers=1)
    assert list(new.night) == ["2026-01-14"]
    assert list(table.night) == ["2026-01-12", "2026-01-14"]
    _, table, new = update_alcor_throughput_table(products, output=out, workers=1, rebuild=True)
    assert list(table.night) == ["2026-01-10", "2026-01-12", "2026-01-14"]
    again = pd.read_csv(out, comment="#")
    assert again.throughput.round(2).tolist() == [0.05, 0.01, 0.05]


def test_packaged_table_is_sane():
    t = pd.read_csv(alcor_throughput_file(), comment="#")
    assert len(t) > 200 and t.night.is_monotonic_increasing and t.night.is_unique
    assert t.throughput.abs().max() < 0.2
