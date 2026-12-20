"""The finished comet picture from separated linear layers, on synthetic layers."""

from astropy.io import fits
import numpy as np
from PIL import Image
import pytest

from ufwbpp.image_io.fits import CalibrationError
from ufwbpp.products.comet_picture import render_comet_picture

HEAD = (300.0, 250.0)
FWHM = 4.0


def layers(root, filters=("R", "G", "B")):
    rng = np.random.default_rng(7)
    ys, xs = np.indices((1024, 1536), dtype=np.float64)
    rho = np.hypot(xs - HEAD[0], ys - HEAD[1])
    coma = 400.0 / np.maximum(rho, 1.0) * np.exp(-((rho / 300.0) ** 2))
    along = (xs - HEAD[0]) * np.cos(np.radians(70)) + (ys - HEAD[1]) * np.sin(np.radians(70))
    across = -(xs - HEAD[0]) * np.sin(np.radians(70)) + (ys - HEAD[1]) * np.cos(np.radians(70))
    coma += np.where(along > 0, 4.0 * np.exp(-(across**2) / (2 * 40.0**2)), 0.0)
    scale = {"R": 0.3, "G": 1.0, "B": 0.6}
    sigma = FWHM / 2.3548
    star_xy = [(x, y) for x in range(1100, 1520, 40) for y in range(60, 1000, 80)]
    comet, stars = {}, {}
    for name in filters:
        # a plane plus a broad off-centre bump the plane + rho^2 model cannot take out
        sky = 50.0 + 0.002 * xs + 1.5 * np.exp(-((xs - 1000) ** 2 + (ys - 600) ** 2) / (2 * 700.0**2))
        noise = 3.0 if name == "B" else 2.0
        comet_layer = sky + scale.get(name, 1.0) * coma + rng.normal(0.0, noise, xs.shape)
        star_layer = np.zeros(xs.shape)
        for i, (x, y) in enumerate(star_xy):
            box = (np.abs(xs - x) <= 8) & (np.abs(ys - y) <= 8)
            psf = (300.0 + 20 * i) * np.exp(-((xs - x) ** 2 + (ys - y) ** 2) / (2 * sigma**2))
            star_layer[box] = psf[box] * {"R": 1.2, "G": 1.0, "B": 0.8}.get(name, 1.0) + rng.normal(0.0, 2.0, int(box.sum()))
        for kind, data, store in (("comet", comet_layer, comet), ("stars", star_layer, stars)):
            path = root / f"{kind}_{name}.fits"
            fits.PrimaryHDU(data.astype(np.float32)).writeto(path)
            store[name] = path
    return comet, stars


def render(root, comet, stars, name="picture.png", sixteen=None):
    return render_comet_picture(
        comet, stars, root / name, sixteen, head_xy=HEAD, stellar_fwhm_pixels=FWHM, flip_vertical=True
    )


def test_colour_picture_sky_ratios_and_head(tmp_path):
    comet, stars = layers(tmp_path)
    record = render(tmp_path, comet, stars, sixteen=tmp_path / "picture16.png")
    checks = record["checks"]
    assert record["mode"] == "colour"
    assert all(abs(m - 0.10) <= 0.004 for m in checks["sky"]["median_per_channel"])
    assert all(info["block_rms_after"] < 0.1 for info in record["sky"].values())
    # B has 1.5 x the noise of R and G, but colour differences fade out below the comet's S/N: the sky is neutral
    assert max(checks["sky"]["channel_over_luminance_noise"]) < 1.1
    assert checks["colour_kept"]["max_ratio_error"] < 0.01
    # one colour per footprint: the brightest stars have the same colour at the core and at 1 FWHM
    assert checks["bright_star_colour"]["pass_"]
    assert checks["head"]["profiles_monotonic"] and checks["head"]["pass_no_plateau"]
    assert checks["head"]["peak"] <= 0.96
    pixels = np.asarray(Image.open(tmp_path / "picture.png"))
    assert pixels.shape == (1024, 1536, 3)
    # rows are flipped: the nucleus (array row 250) is at picture row 773
    assert pixels[773, 300, 1] > 200 > pixels[250, 300, 1]
    assert np.asarray(Image.open(tmp_path / "picture16.png")).size > 0


def test_single_filter_renders_grayscale(tmp_path):
    comet, stars = layers(tmp_path, filters=("L",))
    record = render(tmp_path, comet, stars)
    assert record["mode"] == "grayscale"
    assert Image.open(tmp_path / "picture.png").mode == "L"


def test_existing_destination_is_never_overwritten(tmp_path):
    comet, stars = layers(tmp_path)
    (tmp_path / "picture.png").write_bytes(b"keep")
    with pytest.raises(CalibrationError) as error:
        render(tmp_path, comet, stars)
    assert error.value.code.startswith("COMET_PICTURE_")
    assert (tmp_path / "picture.png").read_bytes() == b"keep"


def test_identical_inputs_give_identical_bytes(tmp_path):
    comet, stars = layers(tmp_path)
    render(tmp_path, comet, stars, name="a.png")
    render(tmp_path, comet, stars, name="b.png")
    assert (tmp_path / "a.png").read_bytes() == (tmp_path / "b.png").read_bytes()
