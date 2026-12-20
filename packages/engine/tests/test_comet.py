"""Direct moving-frame checks with original-sized pixels, independent of a star solver."""

from datetime import datetime, timedelta, timezone
import json

from astropy.io import fits
from PIL import Image
import numpy as np
import pytest

from ufwbpp.comet.options import Anchor, CometOptions
from ufwbpp.comet.sessions import midpoint, plan_sessions
from ufwbpp.comet.track import fit_positions
from ufwbpp.errors import RuntimeConfigurationError
from ufwbpp.image_io.fits import CalibrationError
from ufwbpp.integrity import sha256_digest
from ufwbpp.inventory import inventory_project
from ufwbpp.recipe import Recipe
from ufwbpp.stacking.comet import integrate_comet, shift_grid
from ufwbpp.stacking.drizzle_native import DrizzleFrame, DrizzleGroupInputs
from ufwbpp.stacking.parameters import PipelineParameters, PipelineResult


def series(root, n=8):
    start = datetime(2026, 4, 1, 23, 57, 0)
    ys, xs = np.indices((192, 256))
    rng = np.random.default_rng(2)
    for i in range(n):
        sky = rng.normal(1400, 12, xs.shape)
        star = 11000 * np.exp(-((xs - 60) ** 2 + (ys - 108) ** 2) / 10)
        coma = 19000 * np.exp(-((xs - 90 - 5 * i) ** 2 + (ys - 92) ** 2) / 19)
        frame = root / f"light-{i}.fits"
        hdr = fits.Header(
            dict(
                    FILTER="G",
                OBJECT="Comet",
                IMAGETYP="Light",
                EXPTIME=30.0,
                GAIN=1,
                OFFSET=1,
                XBINNING=1,
                YBINNING=1,
                INSTRUME="test",
                XPIXSZ=3.76,
                FOCALLEN=450,
            )
        )
        hdr["DATE-OBS"] = (start + timedelta(minutes=i, days=i // 8)).isoformat()
        fits.writeto(frame, (sky + star + coma).astype("uint16"), hdr)
        yield str(frame)


def test_recipe_preserves_ordinary_run_and_validates_anchors():
    assert (
        Recipe.from_dict({"comet": {"enabled": False}}).serializable() == Recipe.from_dict({}).serializable()
    )
    automatic = Recipe.from_dict({"comet": {"enabled": True}})
    assert automatic.comet.anchors == () and "anchors" not in automatic.serializable()["comet"]
    one = dict(sourceSha256="sha256:" + "a" * 64, x=100, y=30)
    two = dict(one, sourceSha256="sha256:" + "b" * 64)
    block = {"enabled": True, "anchors": [one, two]}
    assert Recipe.from_dict({"comet": block}).serializable()["comet"]["anchors"] == [one, two]
    for update in (
        dict(anchors=[one, one]),
        dict(slices=0),
        dict(gapMinutes=True),
        dict(anchors=[one, dict(two, x=float("nan"))]),
    ):
        with pytest.raises(ValueError):
            CometOptions.parse({**block, **update})


def test_midpoints_group_across_utc_midnight_and_allow_reselection(tmp_path):
    raw = list(series(tmp_path, 12))
    inv = inventory_project(raw[::-1])
    plan = plan_sessions(inv, images=True, indices=[[1, 6], [0, 3]])
    a, b = plan["sessions"]
    assert [len(a["frames"]), len(b["frames"])] == [8, 4]
    assert a["frames"][0]["midpointUtc"] == "2026-04-01T23:57:15+00:00"
    assert a["frames"][1]["sourceSha256"] == sha256_digest(raw[1])
    assert a["frames"][1]["preview"].startswith("data:image/jpeg;base64,")
    assert "preview" not in a["frames"][0]
    when, origin = midpoint({"DATE-AVG": "2026-04-02T00:00:12Z", "DATE-OBS": "2026-04-01T23:57:00"})
    assert origin == "DATE-AVG" and when == datetime(2026, 4, 2, 0, 0, 12, tzinfo=timezone.utc)
    with pytest.raises(RuntimeConfigurationError):
        plan_sessions(inv, indices=[[1, 1], [0, 3]])


def test_motion_distinguishes_band_offsets_and_rejects_bad_locks():
    times = np.arange(12) - 5.5
    bands = ["R", "G"] * 6
    points = np.column_stack([100 + 2 * times + (np.array(bands) == "R") * 3, 130 - times])
    _, fit = fit_positions(times, points, bands)
    np.testing.assert_allclose(fit["filterOffsets"]["R"], [3, 0], atol=1e-6)
    np.testing.assert_allclose(fit["pixelsPerMinute"], [2, -1])
    _, curve = fit_positions(times, points + np.column_stack([times**2 * 0.06, times * 0]), bands)
    assert curve["model"] == "quadratic"
    with pytest.raises(CalibrationError):
        fit_positions(times, np.ones_like(points), bands)
    # Two bad locks leave the fit one at a time instead of failing the run.
    _, robust = fit_positions(times, points + np.eye(12, 2) * 12, bands)
    assert robust["rejectedFromFit"] == [0, 1]
    np.testing.assert_allclose(robust["pixelsPerMinute"], [2, -1], atol=1e-9)


def test_moving_stack_ignores_stellar_rejection_and_reintegrates_slices(tmp_path):
    files = list(series(tmp_path))
    hashes = {p: sha256_digest(p) for p in files}
    matrix = ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))
    # Even an all-rejected stellar mask cannot erase moving signal in a new grid.
    frames = tuple(
        DrizzleFrame(p, p, matrix, 1.0, 30.0, accepted_mask_bits=np.zeros((192, 32), dtype=np.uint8))
        for p in files
    )
    group = DrizzleGroupInputs("G", frames, (192, 256), {"FILTER": "G"})
    pipeline = PipelineResult(str(tmp_path), "", "", (), (), drizzle_groups={"G": group})
    reg = {p: dict(qualityWeight=1.0, outputs={"G": {"path": p}}) for p in files}
    receipt = dict(registration=reg, statistics={"integrationGroups": {"G": {"crop": [0, 0, 192, 256]}}})
    opts = CometOptions((Anchor(hashes[files[0]], 92, 93), Anchor(hashes[files[-1]], 124, 91)), slices=2)
    root = tmp_path / "Comet"
    record = integrate_comet(pipeline, receipt, opts, hashes, PipelineParameters(), root, tmp_path / "work")
    assert record == json.loads((root / "track.json").read_text())
    assert record["track"]["leaveOneOutRmsPixels"] < 0.1
    assert [len(p["sources"]) for p in record["products"]] == [8, 4, 4]
    for part, n in [("", 8), ("T01", 4), ("T02", 4)]:
        pixels, hdr = fits.getdata(root / part / "G.fits", header=True)
        assert hdr["OAFWCS"] == "UNSOLVED" and "CTYPE1" not in hdr
        y, x = np.unravel_index(pixels.argmax(), pixels.shape)
        assert abs(x + 1 - hdr["CMTX0"]) < 1 and abs(y + 1 - hdr["CMTY0"]) < 1
        with Image.open(root / part / "G.png") as preview:
            assert 210 < np.asarray(preview).max() < 255
        assert fits.getdata(root / part / "G.accepted.fits")[y, x] == n
        assert fits.getdata(root / part / "G.rejected.fits")[y, x] == 0
    assert hashes == {p: sha256_digest(p) for p in files}


def test_grid_translation_clips_only_extrapolated_edges():
    values, x, y = shift_grid(((1, 11, 21), (2, 12, 22)), (0, 10, 20), (0, 10), 3, -2, (11, 21))
    np.testing.assert_allclose(x, [3, 13, 20])
    np.testing.assert_allclose(y, [0, 8])
    np.testing.assert_allclose(values, [[1.2, 11.2, 18.2], [2, 12, 19]])
