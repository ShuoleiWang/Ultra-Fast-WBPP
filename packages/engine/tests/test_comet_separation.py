"""Comet/star separation on small synthetic sessions with a known truth."""

import numpy as np
import pytest

from ufwbpp.comet.separation import BandFrames, aperture, detect_lines, separate, shift_image

SIZE = 760
ORIGIN = (380.0, 380.0)
FWHM = 3.2


def gaussian(xx, yy, x, y, flux, fwhm=FWHM):
    s = fwhm / 2.3548
    return flux / (2 * np.pi * s * s) * np.exp(-((xx - x) ** 2 + (yy - y) ** 2) / (2 * s * s))


def comet(xx, yy, x, y, amp):
    r = np.hypot(xx - x, yy - y)
    ang = np.arctan2(yy - y, xx - x)
    coma = 60 * np.exp(-r / 25.0) / (1 + r / 8.0)
    tail = 8 * np.exp(-((ang - 0.6) ** 2) / 0.02) * np.exp(-r / 220.0) * (r > 5)
    return amp * (gaussian(xx, yy, x, y, 4000, 3.0) + coma + tail)


def session(trail=True, twice=False):
    rng = np.random.default_rng(7)
    yy, xx = np.mgrid[0:SIZE, 0:SIZE].astype(np.float64)
    stars = rng.uniform(15, SIZE - 15, (150, 2))
    fluxes = 10 ** rng.uniform(3.0, 4.6, 150)
    colour = {"B": 0.8, "G": 1.0, "R": 1.2}
    gain = {"B": 0.7, "G": 1.0, "R": 0.5}  # the comet is blue: the coma has no red counterpart
    star_img = {b: sum(gaussian(xx, yy, x, y, f * colour[b]) for (x, y), f in zip(stars, fluxes)) for b in colour}
    frames = {b: ([], [], []) for b in colour}
    truth = {}
    times = np.arange(12)
    for k, t in enumerate(times):
        b = "BGR"[k % 3]
        head = np.array([ORIGIN[0] - 20 + 3.37 * t, ORIGIN[1] - 10 + 1.71 * t])
        shift = np.array(ORIGIN) - head
        img = 100 + star_img[b] + comet(xx, yy, *head, gain[b]) + rng.normal(0, 5, xx.shape)
        if trail and (k == 4 or (twice and k == 1)):
            dist = np.abs((xx - 50) * np.sin(0.3) - (yy - 700) * np.cos(0.3))
            img += 40 * np.exp(-(dist**2) / 2)
        star = img.astype(np.float32)
        frames[b][0].append(star)
        frames[b][1].append(shift_image(star, *shift))
        frames[b][2].append(shift)
    for b in colour:
        truth[b] = 100 + comet(xx, yy, *ORIGIN, gain[b])
    bands = {
        b: BandFrames(np.stack(s), np.stack(c), np.array(sh), np.ones(len(s)))
        for b, (s, c, sh) in frames.items()
    }
    return bands, truth, stars, star_img


@pytest.fixture(scope="module")
def result():
    bands, truth, stars, star_img = session()
    shifts = {b: bands[b].shifts.copy() for b in bands}
    return separate(bands, ORIGIN, threads=2), truth, stars, star_img, shifts


def test_comet_layer_flux_and_clean_star_tracks(result):
    res, truth, stars, _, shifts = result
    assert res.status == "PASS", res.gates
    for b, model in res.comet.items():
        sky = np.nanmedian(model[np.hypot(*np.mgrid[0:SIZE, 0:SIZE][::-1] - np.array(ORIGIN)[:, None, None]) > 340])
        got = aperture(model, *ORIGIN, 30, (300, 350))
        want = aperture(truth[b], *ORIGIN, 30, (300, 350))
        assert abs(got / want - 1) < 0.01, (b, got, want)
        diff = model - sky - (truth[b] - 100)
        rng = np.random.default_rng(1)
        blank = rng.uniform(40, SIZE - 40, (300, 2))

        def track_means(points):
            out = []
            for x, y in points:
                for dx, dy in shifts[b]:
                    xi, yi = int(round(x + dx)), int(round(y + dy))
                    if 3 <= xi < SIZE - 3 and 3 <= yi < SIZE - 3:
                        out.append(float(np.nanmean(diff[yi - 2:yi + 3, xi - 2:xi + 3])))
            return np.array(out)

        on_stars, on_blank = track_means(stars), track_means(blank)
        spread = np.std(on_blank)
        assert abs(np.mean(on_stars) - np.mean(on_blank)) < 3 * spread / np.sqrt(len(on_stars)) + 0.5 * spread


def test_star_layer_has_no_comet(result):
    res, truth, stars, star_img, shifts = result
    for b, layer in res.stars.items():
        heads = np.array(ORIGIN)[None] - shifts[b]
        rng = np.random.default_rng(3)
        blank = rng.uniform(40, SIZE - 40, (200, 2))
        far = [p for p in blank if np.min(np.hypot(*(stars - p).T)) > 12]
        ref = np.array([aperture(layer, x, y, 6) for x, y in far])
        clear = [h for h in heads if np.min(np.hypot(*(stars - h).T)) > 12]
        on_head = np.array([aperture(layer, x, y, 6) for x, y in clear])
        assert np.all(np.abs(on_head - ref.mean()) <= 3 * max(ref.std(), 1.0))
    assert res.gates["starFlux"]["status"] == "PASS"


def test_satellite_trail_in_neither_layer(result):
    # A trail in two of four G frames survives the median and enters the joint detection.
    seen = separate(session(twice=True)[0], ORIGIN, threads=2, detect_trails=False)
    assert seen.diagnostics["passes"][-1]["layer"]["lineLikeDropped"] >= 1
    _trail_absent(seen)
    res, *_ = result
    found = [t for frames in res.diagnostics["frames"].values() for f in frames for t in f["trails"]]
    assert any(not t["tailLike"] for t in found)
    _trail_absent(res)
    # A faint trail (2.7σ per pixel, 11 px wide) across only the corner of a full-size frame.
    rng = np.random.default_rng(5)
    h, w = 4176, 6252
    frame = rng.normal(0, 4.5, (h, w)).astype(np.float32)
    yy, xx = np.ogrid[0:h, 0:w]
    (x0, y0), (x1, y1) = (4915, 3348), (6187, 3898)
    across = np.abs((xx - x0) * (y0 - y1) + (yy - y0) * (x1 - x0)) / np.hypot(x1 - x0, y1 - y0)
    frame[(across <= 5.5) & (xx >= x0)] += 12
    assert detect_lines(rng.normal(0, 4.5, (h, w)).astype(np.float32), np.zeros((h, w), bool)) == []
    (line,) = detect_lines(frame, np.zeros((h, w), bool))
    t = np.radians(line["thetaDeg"])
    for x, y in ((x0, y0), (x1, y1)):
        assert abs(x * np.cos(t) + y * np.sin(t) - line["rhoPixels"]) < 4


def _trail_absent(res):
    yy, xx = np.mgrid[0:SIZE, 0:SIZE]
    dist = np.abs((xx - 50) * np.sin(0.3) - (yy - 700) * np.cos(0.3))
    band = dist < 1.5
    # The trail frames are G frames (index 1 and 4 → "BGR"[1]); only stars it crosses stay non-zero.
    assert np.mean(res.stars["G"][band] != 0) < 0.3
    assert np.nanmax(np.abs(res.stars["G"][band & (res.stars["G"] != 0)]), initial=0) < 200
    far = band & (np.hypot(xx - ORIGIN[0], yy - ORIGIN[1]) > 150)
    assert abs(np.nanmedian(res.comet["G"][far]) - np.nanmedian(res.comet["G"][np.hypot(xx - 380, yy - 380) > 300])) < 3


def test_deterministic():
    one = separate(session(trail=False)[0], ORIGIN, threads=2)
    two = separate(session(trail=False)[0], ORIGIN, threads=1)
    for b in one.comet:
        assert np.array_equal(one.comet[b], two.comet[b], equal_nan=True)
        assert np.array_equal(one.stars[b], two.stars[b])


def test_failed_separation_writes_no_separated_files(tmp_path):
    import json

    from test_comet import test_moving_stack_ignores_stellar_rejection_and_reintegrates_slices as run_tiny

    # The tiny moving-stack session cannot hold the sky annulus: the separation fails closed.
    run_tiny(tmp_path)
    root = tmp_path / "Comet"
    record = json.loads((root / "separation.json").read_text())
    assert record["status"] == "FAIL" and record["algorithm"] == "comet-separation-v1"
    assert not (root / "CometOnly").exists() and not (root / "StarsOnly").exists()
    assert json.loads((root / "track.json").read_text())["additionalFiles"] == ["separation.json"]
