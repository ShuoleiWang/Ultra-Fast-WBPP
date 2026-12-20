"""Automatic comet detection and the robust track on synthetic registered frames."""

from datetime import datetime, timedelta, timezone

from astropy.io import fits
import numpy as np
import pytest

from ufwbpp.comet.detect import find_pair
from ufwbpp.comet.options import CometOptions
from ufwbpp.comet.track import Measurement, track
from ufwbpp.image_io.fits import CalibrationError
from ufwbpp.recipe import Recipe

IDENTITY = ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))
SPEED = np.array([1.5, -2.0])  # px/min
OFFSETS = {"R": np.array([-0.8, -1.4]), "G": np.zeros(2), "B": np.array([-0.2, -0.7])}
START = np.array([170.0, 200.0])
CROSSING = 6  # middle third, away from the detection's two stacks


def frames(root, moving=True):
    rng = np.random.default_rng(7)
    shape = (300, 400)
    ys, xs = np.indices(shape, dtype=np.float64)
    stars = np.zeros(shape)
    trail = START + SPEED * np.arange(12)[:, None]
    for _ in range(60):
        x, y, flux = rng.uniform(15, 385), rng.uniform(15, 285), rng.uniform(500, 8000)
        if np.hypot(*(trail - (x, y)).T).min() < 30:
            continue  # field stars stay clear of the track; the crossing frame tests that
        stars += flux * np.exp(-((xs - x) ** 2 + (ys - y) ** 2) / (2 * 1.6**2))
    t0 = datetime(2026, 4, 13, 21, 30, tzinfo=timezone.utc)
    rows = []
    for i in range(12):
        band = "RGB"[i % 3]
        scale = {"R": 1.0, "G": 1.3, "B": 0.8}[band] * (1 + 0.03 * i)
        sky = 500 + 100 * i + 0.4 * xs + 0.2 * ys
        image = sky + scale * stars + rng.normal(0, 8, shape)
        nucleus = START + SPEED * i + OFFSETS[band]
        if moving:
            rho = np.hypot(xs - nucleus[0], ys - nucleus[1])
            image += scale * (4000 * np.exp(-(rho**2) / (2 * 3.0**2)) + 1200 / np.maximum(rho, 1.0))
        if i == CROSSING:
            # A bright source 8 px from the nucleus in one frame only.
            image += 12000 * np.exp(-((xs - nucleus[0] - 8) ** 2 + (ys - nucleus[1]) ** 2) / (2 * 1.5**2))
        path = root / f"{band}_{i:02}.fits"
        fits.writeto(path, image.astype(np.float32))
        rows.append(Measurement(f"sha256:{i:064x}", band, t0 + timedelta(minutes=i), "DATE-AVG", path, IDENTITY))
    return rows


def minutes(rows):
    epoch = rows[0].instant + (rows[-1].instant - rows[0].instant) / 2
    return np.array([(r.instant - epoch).total_seconds() / 60 for r in rows])


def test_automatic_detection_and_robust_fit(tmp_path):
    rows = frames(tmp_path)
    times = minutes(rows)
    ia, a, ib, b = find_pair([r.registered for r in rows], times)
    for i, point in ((ia, a), (ib, b)):
        truth = START + SPEED * i + OFFSETS[rows[i].band]
        assert np.linalg.norm(point - truth) < 5
    model = track(rows, CometOptions())
    assert model["anchorSource"] == "automatic"
    np.testing.assert_allclose(model["pixelsPerMinute"], SPEED, atol=0.02)
    for band in "RB":
        np.testing.assert_allclose(model["filterOffsets"][band], OFFSETS[band], atol=0.2)
    assert model["rejectedFromFit"] == [rows[CROSSING].digest]
    crossing = model["frames"][CROSSING]
    assert crossing["rejectedFromFit"] and crossing["shiftXY"] is not None


def test_static_field_is_not_a_comet(tmp_path):
    rows = frames(tmp_path, moving=False)
    with pytest.raises(CalibrationError) as error:
        find_pair([r.registered for r in rows], minutes(rows))
    assert error.value.code == "COMET_NOT_FOUND" and "two" in str(error.value)


def test_recipe_without_anchors_is_automatic():
    recipe = Recipe.from_dict({"comet": {"enabled": True}})
    assert recipe.comet is not None and recipe.comet.anchors == ()
    assert recipe.serializable()["comet"] == {"enabled": True, "gapMinutes": 90, "slices": 1}
