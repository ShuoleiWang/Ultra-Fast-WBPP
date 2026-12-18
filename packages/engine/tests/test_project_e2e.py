from __future__ import annotations

from dataclasses import replace
import errno
import hashlib
import json
from pathlib import Path
import shutil
from typing import Any, Generator, Mapping

from astropy.io import fits
from astropy.wcs import Sip, WCS
import numpy as np
import pytest

from mosaic_synthetic import Sky, TruthCatalog, TruthSolver, make_sky, render, true_header, truth_cards
from receipt_audit import audit_published_digests
from ufwbpp.mosaic.astrometry import MosaicAstrometryError, PanelStars, SipFit
from ufwbpp.mosaic.canvas import canvas_window, celestial_wcs, frame_boundary, window_grid
from ufwbpp.workflows.single_target import (
    E2EError,
    E2ERequest,
    E2EResult,
    E2EState,
    ProgressStage,
    ReviewApproval,
)
from ufwbpp.workflows.contracts import ProgressEvent
from ufwbpp.cli import _load_project_request, _verify_expected_source_roles
from ufwbpp.inventory import inventory_project
from ufwbpp.products.reprojection import ReprojectProvider
from ufwbpp.solvers.catalogs import get_catalog_manifest
from ufwbpp.workflows.project import (
    ProjectE2EError,
    ProjectE2ERequest,
    ProjectLayout,
    SciencePanel,
    _ProjectProgress,
    _align_channel,
    _astrometry_gui_evidence,
    _crop_final_channels,
    classify_project_layout,
    run_project_e2e,
)
from ufwbpp.solvers.base import (
    AstrometricQuality,
    SolutionKind,
    SolverIndexArtifact,
    SolverResult,
    SolverStatus,
    WcsParity,
)


def _managed_quality() -> AstrometricQuality:
    return AstrometricQuality(
        matched_stars=40,
        rms_pixels=0.1,
        rms_arcsec=0.4,
        parity=WcsParity.NEGATIVE,
        catalog_identity="1" * 64,
        index_identities=("astrometry.net:index:4200:healpix:-1:hpnside:0",),
        correspondence_sha256="2" * 64,
        catalog_managed=True,
        installed_set_identity="3" * 64,
        catalog_manifest_sha256="4" * 64,
        index_artifacts=(
            SolverIndexArtifact(
                index_id="4200",
                relative_name="index-4200.fits",
                size_bytes=4096,
                sha256="5" * 64,
                manifest_sha256="4" * 64,
                installed_set_identity="3" * 64,
            ),
        ),
    )


def _output_wcs(*, crpix: tuple[float, float] = (7.5, 7.5), crval1: float = 150.0) -> WCS:
    value = WCS(naxis=2)
    value.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    value.wcs.crpix = list(crpix)
    value.wcs.crval = [crval1, 20.0]
    value.wcs.cd = np.asarray([[-0.001, 0.0], [0.0, 0.001]])
    return value


def _science_header(target: str, filter_name: str, *, role: str = "Light") -> fits.Header:
    header = fits.Header()
    header["IMAGETYP"] = role
    header["OBJECT"] = target
    header["FILTER"] = filter_name
    header["INSTRUME"] = "SYNTH-CAM"
    header["EXPTIME"] = 60.0 if role == "Light" else 2.0
    header["GAIN"] = 100
    header["OFFSET"] = 20
    header["XBINNING"] = 1
    header["YBINNING"] = 1
    header["READOUTM"] = "MODE-1"
    header["BAYERPAT"] = "NONE"
    header["CCD-TEMP"] = -10.0
    return header


def _write(path: Path, data: np.ndarray, header: fits.Header) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fits.writeto(path, np.asarray(data), header, overwrite=False, checksum=True)
    return path


def _opposite_axis_channels(
    tmp_path: Path, *, source_ra: float = 150.0, source_shift: float = 0.0,
) -> tuple[Path, Path, np.ndarray]:
    shape = (64, 80)
    y, x = np.indices(shape, dtype=np.float32)
    data = 100 + 0.4 * x + 0.3 * y + 20 * np.exp(-((x - 25) ** 2 + (y - 43) ** 2) / 80)
    reference_wcs = _output_wcs(crpix=((shape[1] + 1) / 2, (shape[0] + 1) / 2))
    source_wcs = _output_wcs(crpix=((shape[1] + 1) / 2 + source_shift, (shape[0] + 1) / 2), crval1=source_ra)
    source_wcs.wcs.cd = -reference_wcs.wcs.cd
    reference = _write(tmp_path / "R.fits", data, reference_wcs.to_header(relax=True))
    source = _write(tmp_path / "B.fits", data[::-1, ::-1], source_wcs.to_header(relax=True))
    return source, reference, data


def test_channel_alignment_accepts_same_sky_with_opposite_pixel_axes(tmp_path: Path) -> None:
    reproject = pytest.importorskip("reproject")
    source, reference, expected = _opposite_axis_channels(tmp_path)
    destination = tmp_path / "aligned-B.fits"
    result = _align_channel(
        source, reference, destination, filter_name="B", reference_filter="R",
        provider=replace(FakeReproject().provider(), reproject_function=reproject.reproject_interp),
        tolerance_pixels=0.05, minimum_coverage=0.98,
    )
    assert result["mode"] == "REPROJECTED_INDEPENDENT_SOLVE"
    assert result["maximumNinePointResidualPixelsBeforeAlignment"] > 70
    assert result["skyOverlapPreflight"]["centerSeparationDegrees"] < 1e-8
    assert result["skyOverlapPreflight"]["overlappingFootprintSamples"] == 81
    assert result["coverageFraction"] == 1.0
    assert result["maximumNinePointResidualPixelsAfterAlignment"] < 0.05
    np.testing.assert_allclose(fits.getdata(destination), expected, rtol=1e-6)


def test_rotated_channel_with_wrong_sky_center_is_rejected_before_reprojection(tmp_path: Path) -> None:
    source, reference, _ = _opposite_axis_channels(tmp_path, source_ra=152.0)
    def forbidden_reproject(*_args: Any, **_kwargs: Any) -> Any:
        pytest.fail("wrong-field source must be rejected before reprojection")
    with pytest.raises(ProjectE2EError) as captured:
        _align_channel(
            source, reference, tmp_path / "wrong-B.fits", filter_name="B", reference_filter="R",
            provider=replace(FakeReproject().provider(), reproject_function=forbidden_reproject),
            tolerance_pixels=0.05, minimum_coverage=0.98,
        )
    assert captured.value.code == "CHANNEL_WCS_GROSS_MISMATCH"
    assert "sky center differs" in str(captured.value)
    assert not (tmp_path / "wrong-B.fits").exists()


def test_rotated_overlapping_channel_still_requires_full_resolution_coverage(tmp_path: Path) -> None:
    reproject = pytest.importorskip("reproject")
    source, reference, _ = _opposite_axis_channels(tmp_path, source_shift=4.0)
    with pytest.raises(ProjectE2EError) as captured:
        _align_channel(
            source, reference, tmp_path / "partial-B.fits", filter_name="B", reference_filter="R",
            provider=replace(FakeReproject().provider(), reproject_function=reproject.reproject_interp),
            tolerance_pixels=0.05, minimum_coverage=0.98,
        )
    assert captured.value.code == "CHANNEL_ALIGNMENT_COVERAGE_FAILED"
    assert not (tmp_path / "partial-B.fits").exists()


PANEL_SHAPE = (160, 160)
PANEL_SCALE = 2.0
PANEL_STEP = 80
SKY = make_sky((150.0, 20.0), 0.12, 450, flux_range=(3.6, 4.6))


def _panel_truth(target_index: int) -> dict[str, Any]:
    column, row = target_index % 2, target_index // 2
    dx = (column - 0.5) * PANEL_STEP * PANEL_SCALE / 3600.0
    dy = (row - 0.5) * PANEL_STEP * PANEL_SCALE / 3600.0
    centre = (150.0 + dx / np.cos(np.deg2rad(20.0)), 20.0 + dy)
    return true_header(centre, PANEL_SHAPE, scale_arcsec=PANEL_SCALE, rotation_degrees=0.3)


def _project(
    tmp_path: Path,
    *,
    filters: tuple[str, ...] = ("R", "G", "B"),
    missing: Mapping[int, tuple[str, ...]] | None = None,
    stars: bool = False,
) -> tuple[Any, E2ERequest, list[Path]]:
    """Four mosaic panels (2x2, 48 px overlaps); the Lights carry their
    panel's true solution, which :class:`TruthSolver` reads back.
    ``missing`` names the filters a panel (by index) was not shot in;
    ``stars`` renders the sky into the Lights instead of a flat level."""

    lights: list[Path] = []
    for target_index in range(4):
        truth = _panel_truth(target_index)
        for filter_name in filters:
            if filter_name in (missing or {}).get(target_index, ()):
                continue
            for sequence in range(3):
                header = _science_header(f"dunpai{target_index + 1}", filter_name)
                for key, value in truth_cards(truth).items():
                    header[key] = value
                level = 100 + 10 * target_index + sequence
                data = (
                    np.clip(render(SKY, truth, PANEL_SHAPE, fwhm=3.0, background=level, noise=2.0, rng=np.random.default_rng(level)), 0, 65535).astype(np.uint16)
                    if stars
                    else np.full(PANEL_SHAPE, level, dtype=np.uint16)
                )
                lights.append(
                    _write(
                        tmp_path / "input" / f"dunpai{target_index + 1}" / filter_name / f"light-{sequence}.fits",
                        data,
                        header,
                    )
                )
    master_bias = _write(
        tmp_path / "input" / "masters" / "master-bias.fits",
        np.zeros(PANEL_SHAPE, dtype=np.float32),
        _science_header("calibration", "NONE", role="Master Bias"),
    )
    master_flats = [
        _write(
            tmp_path / "input" / "masters" / f"master-flat-{filter_name}.fits",
            np.ones(PANEL_SHAPE, dtype=np.float32),
            _science_header("calibration", filter_name, role="Master Flat"),
        )
        for filter_name in filters
    ]
    inventory = inventory_project([tmp_path / "input"])
    request = E2ERequest(
        light_files=tuple(str(path) for path in lights),
        flat_files=(),
        bias_files=(),
        master_bias_files=(str(master_bias),),
        master_flat_files=tuple(str(path) for path in master_flats),
        output_directory=str(tmp_path / "product"),
        ra_hint_degrees=150.0,
        dec_hint_degrees=20.0,
        field_of_view_degrees=PANEL_SHAPE[1] * PANEL_SCALE / 3600.0,
        search_radius_degrees=2.0,
    )
    return inventory, request, lights


def _mosaic_solver(**kwargs: Any) -> TruthSolver:
    return TruthSolver(SKY, scale_arcsec=PANEL_SCALE, **kwargs)


def _star_field(shape: tuple[int, int], filter_name: str) -> np.ndarray:
    """The same stars in every filter, at the filter's own flux scale, with
    the filter's own sky noise."""

    scale, noise = {"L": (1.0, 2.0), "R": (0.4, 1.5), "G": (0.5, 1.5), "B": (0.35, 1.5)}[filter_name]
    sky = np.random.default_rng(5)
    count = shape[0] * shape[1] // 1500
    rows, columns = sky.uniform(12, shape[0] - 12, count), sky.uniform(12, shape[1] - 12, count)
    fluxes = 10 ** sky.uniform(3.0, 4.0, count)
    sigma = 3.0 / 2.3548
    image = np.random.default_rng(ord(filter_name[-1])).normal(0.0, noise, shape)
    for row, column, flux in zip(rows, columns, fluxes):
        y0, x0 = int(row) - 8, int(column) - 8
        yy, xx = np.mgrid[y0 : y0 + 17, x0 : x0 + 17]
        image[y0 : y0 + 17, x0 : x0 + 17] += scale * flux / (2 * np.pi * sigma**2) * np.exp(
            -((yy - row) ** 2 + (xx - column) ** 2) / (2 * sigma**2)
        )
    return image.astype(np.float32)


class FakePanelRunner:
    def __init__(
        self,
        *,
        drift_source: Path | None = None,
        sip: bool = False,
        invalid_corner_filter: str | None = None,
        misplaced_panel: str | None = None,
        master_shape: tuple[int, int] = (8, 8),
        rotate_filter: str | None = None,
        inherited_filter: str | None = None,
        exclusive_stars_panel: str | None = None,
        stars: bool = False,
    ) -> None:
        self.calls = 0
        self.drift_source = drift_source
        # Masters with a SIP solution, one channel with an invalid corner
        # pixel, a canvas panel whose master is not on its window, one
        # channel solved 1 degree off the others, one that took R's solve,
        # and a canvas panel whose masters hold stars only where no other
        # panel reaches (its overlaps are starless: no photometric link).
        self.sip = sip
        self.invalid_corner_filter = invalid_corner_filter
        self.misplaced_panel = misplaced_panel
        self.master_shape = master_shape
        self.rotate_filter = rotate_filter
        self.inherited_filter = inherited_filter
        self.exclusive_stars_panel = exclusive_stars_panel
        # Single-target masters that hold a star field (see ``_star_field``).
        self.stars = stars
        # (panel, the placement the joint fit sent it), in run order.
        self.placements: list[tuple[str | None, Any]] = []

    def __call__(self, request: E2ERequest, **_kwargs: Any) -> Generator[PanelStars, Any, E2EResult]:
        # One run carries every filter of one target; every filter master of
        # the run shares the target's pixel grid, as the real pipeline does.
        self.calls += 1
        call = self.calls
        filters: dict[str, str] = {}
        target = ""
        for path in request.light_files:
            header = fits.getheader(Path(path))
            target = str(header["OBJECT"])
            filters.setdefault(str(header["FILTER"]), target)
        target_index = int(target[-1]) - 1
        starts = ((0, 0), (6, 0), (0, 6), (6, 6))
        start_x, start_y = starts[target_index]
        output = Path(request.output_directory)
        quality = _managed_quality().serializable()
        products: list[Path] = []
        astrometry: dict[str, Any] = {}
        if request.mosaic_canvas is not None:
            placement = yield self._reference_stars(target_index)
            self.placements.append((request.mosaic_panel, placement))
            products, astrometry = self._canvas_products(request, output, sorted(filters), target, target_index, quality)
        for filter_name in sorted(filters) if request.mosaic_canvas is None else ():
            solved_wcs = _output_wcs(crpix=(7.5 - start_x, 7.5 - start_y))
            if filter_name == self.rotate_filter:
                angle = np.deg2rad(1.0)
                rotation = np.asarray([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
                solved_wcs.wcs.cd = rotation @ solved_wcs.wcs.cd
            if self.sip:
                a = np.zeros((3, 3))
                b = np.zeros((3, 3))
                a[2, 0], b[0, 2] = 2e-4, -3e-4
                solved_wcs.sip = Sip(a, b, None, None, solved_wcs.wcs.crpix)
                solved_wcs.wcs.ctype = ["RA---TAN-SIP", "DEC--TAN-SIP"]
            solved_header = solved_wcs.to_header(relax=True)
            solved_header["IMAGETYP"] = "Master Light"
            solved_header["OBJECT"] = target
            solved_header["FILTER"] = filter_name
            solved_header["OAFSTATE"] = "SOLVED"
            solved_header["OAFWCS"] = "SOLVED"
            if filter_name == self.inherited_filter:
                solved_header["OAFWCSSG"] = "R"
                solved_header["OAFWCSPR"] = "INHERITED_SAME_GRID"
            product = output / "products" / filter_name / f"master_light_{filter_name}_wcs.fits"
            product.parent.mkdir(parents=True)
            value = {"R": 10.0, "G": 8.0, "B": 6.0, "L": 12.0}.get(filter_name, 5.0)
            local_y, local_x = np.indices(self.master_shape, dtype=np.float32)
            sky_signal = (
                value
                + 0.15 * (local_x + start_x)
                + 0.10 * (local_y + start_y)
            )
            panel_gain = 1.0 + 0.10 * target_index
            panel_offset = 2.0 * target_index
            master = (sky_signal * panel_gain + panel_offset).astype(np.float32)
            if self.stars:
                master += _star_field(self.master_shape, filter_name)
            if filter_name == self.invalid_corner_filter:
                master[0, -1] = np.nan
            fits.writeto(
                product,
                master,
                solved_header,
                checksum=True,
            )
            products.append(product)
            astrometry[filter_name] = {
                "status": "SOLVED",
                "output": str(product.relative_to(output)),
                "attempts": [
                    {
                        "accepted": True,
                        "result": {"astrometricQuality": quality},
                    }
                ],
            }
        receipt = output / "receipt.json"
        receipt.parent.mkdir(parents=True, exist_ok=True)
        # One excluded frame per target with a review preview, as the real
        # run records it, so the project receipt's aggregation is exercised.
        review = output / "qc" / "review" / "0000-excluded.png"
        review.parent.mkdir(parents=True)
        review.write_bytes(b"\x89PNG\r\n\x1a\n" + b"0" * 32)
        screening = {
            "counts": {"PASS": len(request.light_files) - 1, "REVIEW": 1, "HARD_FAIL": 0},
            "admitted": len(request.light_files) - 1,
            "excluded": 1,
            "frames": [{
                "path": request.light_files[0], "disposition": "REVIEW", "admitted": False,
                "summary": "fake review", "evidence": ["fake evidence"], "starCount": 3,
                "reviewPreview": "qc/review/0000-excluded.png",
            }],
        }
        receipt.write_text(
            json.dumps({
                "pipelineVersion": "fake-panel-e2e", "astrometry": {"filters": astrometry},
                "qualityControl": {"screening": screening},
            }),
            encoding="utf-8",
        )
        if self.drift_source is not None and call == 1:
            with self.drift_source.open("ab") as stream:
                stream.write(b"drift")
        return E2EResult(
            success=True,
            code="E2E_SUCCEEDED",
            state=E2EState.SOLVED,
            output_directory=str(output),
            evidence_directory=None,
            receipt_path=str(receipt),
            product_paths=tuple(str(product) for product in products),
            preview_paths=(),
            passed_light_paths=request.light_files,
            excluded_light_paths=(),
        )


    def _reference_stars(self, target_index: int) -> PanelStars:
        """What a real run measures on its reference frame: here the true
        sky through the panel's true solution."""

        truth = _panel_truth(target_index)
        pixels = np.column_stack(celestial_wcs(truth).all_world2pix(SKY.ra, SKY.dec, 0))
        inside = np.all((pixels >= 0.0) & (pixels <= np.asarray(PANEL_SHAPE[::-1]) - 1.0), axis=1)
        world = np.column_stack((SKY.ra, SKY.dec))[inside]
        fit = SipFit(truth, 1, int(inside.sum()), 0.0, 0.0, 0.0)
        return PanelStars(PANEL_SHAPE, 2.2, pixels[inside], pixels[inside], world, fit)

    def _canvas_products(
        self,
        request: E2ERequest,
        output: Path,
        filters: list[str],
        target: str,
        target_index: int,
        quality: dict[str, Any],
    ) -> tuple[list[Path], dict[str, Any]]:
        """The masters of a canvas run: rendered from the true sky on the
        panel's window of the canvas, as a real run resamples them."""

        canvas = request.mosaic_canvas
        truth = _panel_truth(target_index)
        sky = SKY
        if request.mosaic_panel == self.exclusive_stars_panel:
            # Stars inside this frame and 4 px clear of every other frame.
            def inside(header: Mapping[str, Any], margin: float) -> np.ndarray:
                x, y = celestial_wcs(header).all_world2pix(SKY.ra, SKY.dec, 0)
                return (x > margin) & (x < PANEL_SHAPE[1] - 1 - margin) & (y > margin) & (y < PANEL_SHAPE[0] - 1 - margin)

            exclusive = inside(truth, 0.0)
            for other in range(4):
                if other != target_index:
                    exclusive &= ~inside(_panel_truth(other), -4.0)
            sky = Sky(SKY.ra[exclusive], SKY.dec[exclusive], SKY.flux[exclusive])
        boundary = frame_boundary(PANEL_SHAPE, inset=2.5)
        ra, dec = celestial_wcs(truth).all_pix2world(boundary[:, 0], boundary[:, 1], 0)
        origin, shape = canvas_window(canvas, np.asarray(ra), np.asarray(dec), margin=1)
        grid = window_grid(canvas, origin, shape, truth, PANEL_SHAPE)
        (output / "receipts").mkdir(parents=True, exist_ok=True)
        (output / "receipts" / "canvas.json").write_text(
            json.dumps({"window": grid.serializable(), "panel": request.mosaic_panel}), encoding="utf-8"
        )
        (output / "coverage").mkdir(exist_ok=True)
        rng = np.random.default_rng(target_index)
        products: list[Path] = []
        astrometry: dict[str, Any] = {}
        for filter_name in filters:
            brightness = {"R": 1.0, "G": 0.8, "B": 0.6, "L": 1.2}.get(filter_name, 0.7)
            gain = brightness * (1.0 + 0.1 * target_index)
            image = render(sky, grid.wcs, shape, fwhm=2.2 + 0.2 * target_index, background=200.0 + 5.0 * target_index, noise=1.0, rng=rng, gain=gain)
            header = fits.Header()
            for key, value in grid.wcs.items():
                header[key] = value
            header["IMAGETYP"] = "Master Light"
            header["OBJECT"] = target
            header["FILTER"] = filter_name
            header["EXPTIME"] = 60.0
            header["OAFSTATE"] = "SOLVED"
            header["OAFWCS"] = "SOLVED"
            header["OAFGRID"] = grid.digest[:32] if request.mosaic_panel != self.misplaced_panel else "0" * 32
            product = output / "products" / filter_name / f"master_light_{filter_name}_wcs.fits"
            product.parent.mkdir(parents=True)
            fits.writeto(product, image.astype(np.float32), header, checksum=True)
            for map_name, value in (("coverageFraction", 1.0), ("acceptedSampleCount", 10.0)):
                fits.writeto(output / "coverage" / f"{filter_name}_{map_name}.fits", np.full(shape, value, dtype=np.float32))
            products.append(product)
            astrometry[filter_name] = {
                "status": "SOLVED",
                "output": str(product.relative_to(output)),
                "attempts": [{"accepted": True, "result": {"astrometricQuality": quality}}],
            }
        return products, astrometry


class FakeReproject:
    def __init__(self, *, sparse_coverage: bool = False) -> None:
        self.sparse_coverage = sparse_coverage

    def interp(
        self,
        input_data: Any,
        output_wcs: WCS,
        *,
        shape_out: tuple[int, int],
        return_footprint: bool = True,
    ) -> tuple[np.ndarray, np.ndarray]:
        data, input_wcs = input_data
        start_x = int(round(output_wcs.wcs.crpix[0] - input_wcs.wcs.crpix[0]))
        start_y = int(round(output_wcs.wcs.crpix[1] - input_wcs.wcs.crpix[1]))
        science = np.full(shape_out, np.nan, dtype=np.float32)
        footprint = np.zeros(shape_out, dtype=np.float32)
        height, width = data.shape
        science[start_y : start_y + height, start_x : start_x + width] = data
        footprint[start_y : start_y + height, start_x : start_x + width] = 1.0
        if self.sparse_coverage:
            footprint[:, 4:] = 0
            science[:, 4:] = np.nan
        assert return_footprint
        return science, footprint

    def provider(self) -> ReprojectProvider:
        return ReprojectProvider(backend_id="fake-reproject", version="1", reproject_function=self.interp)


class ManagedCopySolver:
    backend_id = "fake-managed-solver"

    def __init__(
        self,
        *,
        fail: bool = False,
        wrong_filter: str | None = None,
        sip: bool = False,
    ) -> None:
        self.fail = fail
        self.wrong_filter = wrong_filter
        self.sip = sip

    def solve(self, request: Any) -> SolverResult:
        if self.fail:
            return SolverResult(
                backend_id=self.backend_id,
                status=SolverStatus.FAILED,
                solution_kind=SolutionKind.NONE,
                backend_confirmed=False,
                error="injected failure",
            )
        with fits.open(request.input_path, mode="readonly", memmap=False) as hdul:
            header = hdul[0].header.copy()
            if self.wrong_filter is not None and str(header.get("FILTER")) == self.wrong_filter:
                header["CRVAL1"] = float(header["CRVAL1"]) + 1.0
            if self.sip:
                celestial = WCS(header, naxis=2)
                a = np.zeros((3, 3))
                b = np.zeros((3, 3))
                a[2, 0], b[0, 2] = 2e-4, -3e-4
                celestial.sip = Sip(a, b, None, None, celestial.wcs.crpix)
                celestial.wcs.ctype = ["RA---TAN-SIP", "DEC--TAN-SIP"]
                header.update(celestial.to_header(relax=True))
            hdul[0].header = header
            hdul.writeto(request.output_path, overwrite=False, checksum=True)
            shape = tuple(int(value) for value in hdul[0].data.shape)
        return SolverResult(
            backend_id=self.backend_id,
            status=SolverStatus.SOLVED,
            solution_kind=SolutionKind.SOLVED,
            backend_confirmed=True,
            header=header,
            image_shape=shape,
            output_path=request.output_path,
            astrometric_quality=_managed_quality(),
            evidence={"verified": True},
        )

    def verify_result(self, result: SolverResult) -> bool:
        return bool(result.evidence.get("verified")) and Path(result.output_path or "").is_file()


def test_four_panel_rgb_project_assembles_canvas_mosaics_and_color(tmp_path: Path) -> None:
    inventory, base, _lights = _project(tmp_path)
    layout = classify_project_layout(inventory)
    assert layout.target_keys == ("dunpai1", "dunpai2", "dunpai3", "dunpai4")
    assert len(layout.panels) == 12
    runner = FakePanelRunner()
    events = []

    def progressing_runner(request, **kwargs):
        callback = kwargs["progress"]
        callback(ProgressEvent(ProgressStage.QUALITY_CONTROL, "completed", 1, 1))
        callback(ProgressEvent(ProgressStage.INTEGRATION, "started"))
        result = yield from runner(request, **kwargs)
        callback(ProgressEvent(ProgressStage.COMPLETE, "completed", 1, 1))
        return result

    result = run_project_e2e(
        ProjectE2ERequest(inventory, base, base.output_directory),
        solver_backends=(_mosaic_solver(),),
        panel_runner=progressing_runner,
        progress=events.append,
        reproject_provider=FakeReproject().provider(),
    )

    assert result.success is True
    assert result.code == "PROJECT_COLOR_SUCCEEDED"
    assert result.mono_filters == ("B", "G", "R")
    # One multi-filter run per target keeps every filter master of a target
    # on one pixel grid.
    assert runner.calls == 4
    # Every panel is placed by one fit of all four, tied in the overlaps.
    assert [panel for panel, _ in runner.placements] == ["dunpai1", "dunpai2", "dunpai3", "dunpai4"]
    _, record = runner.placements[0][1]
    assert record["panels"] == 4 and len(record["overlaps"]) >= 4
    receipt = json.loads(Path(result.receipt_path).read_text(encoding="utf-8"))
    assert receipt["execution"]["canvas"]["astrometry"] == record
    fractions = [event.overall_fraction for event in events]
    assert fractions == sorted(fractions)
    assert all(0 <= value < 1 for value in fractions)
    assert fractions[-1] == 0.99  # Desktop receipt verification owns completion.
    panels = [event for event in events if event.scope == "panel"]
    assert {event.panel_index for event in panels} == set(range(1, 5))
    assert all(event.panel_count == 4 and event.panel is not None for event in panels)
    assert {event.panel.filter_name for event in panels} == {"B+G+R"}
    assert all(event.stage is not ProgressStage.COMPLETE for event in panels)
    assert max(event.overall_fraction for event in panels) < fractions[-1]
    phases = {event.project_stage for event in events if event.scope == "project"}
    assert phases == {"prepare", "mosaic", "alignment", "color", "verify", "publish"}
    assert next(event for event in events if event.project_stage == "alignment").current == 0
    assert result.color_product_path is not None
    receipt = json.loads(Path(result.receipt_path).read_text(encoding="utf-8"))
    canvas_box = receipt["execution"]["mosaics"]["canvas"]["canvasBox"]
    with fits.open(result.color_product_path) as hdul:
        # Every channel is on the one canvas: the colour cube spans it.
        assert hdul[0].data.shape == (3, canvas_box[3] - canvas_box[1], canvas_box[2] - canvas_box[0])
        assert hdul[0].header["OAFSTATE"] == "SOLVED"
    assert receipt["execution"]["sourceExtraction"]["deterministic"] is True
    assert receipt["execution"]["sharedCalibration"]["rawIntegrationCount"] == 0
    assert receipt["execution"]["canvas"]["canvas"]["projection"] == "TAN"
    for key in ("r", "g", "b"):
        mosaic = receipt["execution"]["mosaics"][key]
        assert mosaic["mode"] == "CANVAS_MOSAIC" and mosaic["panelCount"] == 4
        assert mosaic["gates"]["photometry"] in {"PASS", "WARN"}
        assert mosaic["gates"]["canvasWcs"] == "PASS"
        assert receipt["execution"]["alignment"][key]["mode"] == "CANVAS_GRID"
    # The mosaics are never solved blind: the canvas WCS is verified.
    assert receipt["execution"]["finalSolves"] == {}
    serialized = Path(result.receipt_path).read_text(encoding="utf-8")
    assert str(tmp_path) not in serialized
    assert "device" not in serialized.casefold()
    assert "inode" not in serialized.casefold()
    assert "mtime" not in serialized.casefold()


def test_filters_shot_on_some_panels_cover_those_panels_and_colour_needs_all_three(tmp_path: Path) -> None:
    # Panel 2 has no G or B and panel 4 no R or B: L covers four panels, R
    # and G three each, B two (the fixture's overlaps with enough stars run
    # 2-1-3-4).
    inventory, base, _lights = _project(tmp_path, filters=("L", "R", "G", "B"), missing={1: ("G", "B"), 3: ("R", "B")})
    result = run_project_e2e(
        ProjectE2ERequest(inventory, base, base.output_directory),
        solver_backends=(_mosaic_solver(),),
        panel_runner=FakePanelRunner(),
    )
    assert result.success is True, result
    receipt = json.loads(Path(result.receipt_path).read_text(encoding="utf-8"))
    mosaics = receipt["execution"]["mosaics"]
    assert {key: mosaics[key]["panelCount"] for key in ("l", "r", "g", "b")} == {"l": 4, "r": 3, "g": 3, "b": 2}
    output = Path(result.output_directory)
    planes = {name: fits.getdata(output / f"{name}.fits") for name in ("L", "R", "G", "B")}
    assert len({plane.shape for plane in planes.values()}) == 1
    finite = {name: np.isfinite(plane) for name, plane in planes.items()}
    # Each filter covers the panels shot in it.
    assert (finite["B"] <= finite["R"]).all() and (finite["B"] <= finite["G"]).all() and (finite["R"] <= finite["L"]).all()
    assert finite["L"].sum() > finite["R"].sum() > finite["B"].sum()
    # A colour pixel needs all three channels: the cube is NaN outside
    # their common support, even where L or one channel has data.
    common = finite["R"] & finite["G"] & finite["B"]
    cube = fits.getdata(result.color_product_path)
    assert np.array_equal(np.isfinite(cube).all(axis=0), common)
    assert not np.isfinite(cube[:, ~common]).any()


def test_project_progress_weights_lights_and_does_not_credit_failure_cleanup(tmp_path: Path) -> None:
    _inventory, base, _lights = _project(tmp_path)
    small = SciencePanel("small", "small", "R", "r", ("one",))
    large = SciencePanel("large", "large", "R", "r", ("two", "three", "four"))
    events = []
    tracker = _ProjectProgress(ProjectLayout((small, large)), base, events.append)
    small_progress = tracker.panel_callback(1, small)
    large_progress = tracker.panel_callback(2, large)
    small_progress(ProgressEvent(ProgressStage.QUALITY_CONTROL, "completed"))
    one_light = events[-1].overall_fraction
    large_progress(ProgressEvent(ProgressStage.QUALITY_CONTROL, "completed"))
    assert events[-1].overall_fraction == pytest.approx(4 * one_light)
    large_progress(ProgressEvent(ProgressStage.PUBLISH, "started", message="publishing UNSOLVED evidence"))
    large_progress(ProgressEvent(ProgressStage.FAILED, "completed"))
    assert events[-1].overall_fraction == pytest.approx(4 * one_light)
    assert events[-1].stage is ProgressStage.FAILED
    # A regressing or overlarge stage counter cannot move backwards or overflow.
    small_progress(ProgressEvent(ProgressStage.REGISTRATION, "progress", 9, 2))
    high = events[-1].overall_fraction
    small_progress(ProgressEvent(ProgressStage.REGISTRATION, "progress", 0, 2))
    assert events[-1].overall_fraction == high
    assert high == pytest.approx(5 * one_light)
    assert ProgressEvent(ProgressStage.QUALITY_CONTROL, "started").serializable() == {
        "stage": "quality-control", "status": "started", "current": 0, "total": 0, "message": "",
    }


def test_single_panel_review_approval_preserves_exact_raw_request(tmp_path: Path) -> None:
    input_root = tmp_path / "input"
    lights = [
        _write(
            input_root / "dunpai1" / "R" / f"light-{index}.fits",
            np.full((8, 8), 100 + index, dtype=np.float32),
            _science_header("dunpai1", "R"),
        )
        for index in range(3)
    ]
    master_bias = _write(
        input_root / "masters" / "master-bias.fits",
        np.zeros((8, 8), dtype=np.float32),
        _science_header("calibration", "NONE", role="Master Bias"),
    )
    master_flat = _write(
        input_root / "masters" / "master-flat-R.fits",
        np.ones((8, 8), dtype=np.float32),
        _science_header("calibration", "R", role="Master Flat"),
    )
    inventory = inventory_project([input_root])
    approval = ReviewApproval(
        source_sha256="sha256:" + "1" * 64,
        gate_policy_digest="sha256:" + "2" * 64,
        request_digest="sha256:" + "3" * 64,
    )
    base = E2ERequest(
        light_files=tuple(str(path) for path in lights),
        flat_files=(),
        bias_files=(),
        master_bias_files=(str(master_bias),),
        master_flat_files=(str(master_flat),),
        review_approvals=(approval,),
        output_directory=str(tmp_path / "product"),
    )
    observed: list[E2ERequest] = []
    runner = FakePanelRunner()

    def capture(request: E2ERequest, **kwargs: Any) -> E2EResult:
        observed.append(request)
        return runner(request, **kwargs)

    result = run_project_e2e(
        ProjectE2ERequest(inventory, base, base.output_directory),
        solver_backends=(_mosaic_solver(),),
        panel_runner=capture,
    )

    assert result.success is True
    assert observed[0].review_approvals == (approval,)
    assert observed[0].master_bias_files == base.master_bias_files
    assert observed[0].master_flat_files == base.master_flat_files
    receipt = json.loads(Path(result.receipt_path).read_text(encoding="utf-8"))
    assert receipt["execution"]["sharedCalibration"]["mode"] == (
        "SINGLE_PANEL_DIRECT_APPROVED_REQUEST"
    )


def test_review_selections_are_bound_per_target_run_in_a_multi_panel_project(tmp_path: Path) -> None:
    """A GUI reviewer admits frames of several targets and filters; each
    target run receives the approvals of its own Lights, bound to that run's
    request (its Lights, the shared masters it uses, the gate policy)."""

    inventory, base, lights = _project(tmp_path, filters=("R", "G", "B"))
    digest = lambda path: "sha256:" + hashlib.sha256(path.read_bytes()).hexdigest()  # noqa: E731
    policy = base.gate_policy.canonical_digest()
    chosen = [path for path in lights if path.parent.parent.name == "dunpai2" and path.parent.name == "R"][:2]
    chosen.append(next(path for path in lights if path.parent.parent.name == "dunpai3" and path.parent.name == "B"))
    selections = tuple({"sourceSha256": digest(path), "gatePolicyDigest": policy} for path in chosen)
    observed: list[E2ERequest] = []
    runner = FakePanelRunner()

    def capture(request: E2ERequest, **kwargs: Any) -> E2EResult:
        observed.append(request)
        return runner(request, **kwargs)

    result = run_project_e2e(
        ProjectE2ERequest(inventory, base, base.output_directory, review_selections=selections),
        solver_backends=(_mosaic_solver(),),
        panel_runner=capture,
        reproject_provider=FakeReproject().provider(),
    )

    assert result.success is True
    by_target = {Path(request.light_files[0]).parent.parent.name: request for request in observed}
    assert sorted(by_target) == ["dunpai1", "dunpai2", "dunpai3", "dunpai4"]
    assert by_target["dunpai1"].review_approvals == ()
    assert by_target["dunpai4"].review_approvals == ()
    assert sorted(item.source_sha256 for item in by_target["dunpai2"].review_approvals) == sorted(digest(path) for path in chosen[:2])
    assert [item.source_sha256 for item in by_target["dunpai3"].review_approvals] == [digest(chosen[2])]
    for request in (by_target["dunpai2"], by_target["dunpai3"]):
        assert {item.gate_policy_digest for item in request.review_approvals} == {policy}
        assert all(item.request_digest.startswith("sha256:") for item in request.review_approvals)
    # The two runs' approvals are bound to different requests.
    assert by_target["dunpai2"].review_approvals[0].request_digest != by_target["dunpai3"].review_approvals[0].request_digest

    stale_base = replace(base, output_directory=str(tmp_path / "product-stale"))
    stale = ProjectE2ERequest(
        inventory, stale_base, stale_base.output_directory,
        review_selections=(*selections, {"sourceSha256": "sha256:" + "f" * 64, "gatePolicyDigest": policy}),
    )
    with pytest.raises(ProjectE2EError) as excinfo:
        run_project_e2e(stale, solver_backends=(_mosaic_solver(),), panel_runner=FakePanelRunner(), reproject_provider=FakeReproject().provider())
    assert excinfo.value.code == "REVIEW_APPROVAL_SOURCE_AMBIGUOUS"

    malformed_base = replace(base, output_directory=str(tmp_path / "product-malformed"))
    malformed = ProjectE2ERequest(
        inventory, malformed_base, malformed_base.output_directory,
        review_selections=({"sourceSha256": digest(chosen[0]), "gatePolicyDigest": policy, "extra": "x"},),
    )
    with pytest.raises(ProjectE2EError) as excinfo:
        run_project_e2e(malformed, solver_backends=(_mosaic_solver(),), panel_runner=FakePanelRunner(), reproject_provider=FakeReproject().provider())
    assert excinfo.value.code == "REVIEW_SELECTION_INVALID"


def test_published_layout_is_channels_previews_receipt_and_details(tmp_path: Path) -> None:
    inventory, base, _ = _project(tmp_path, filters=("R", "G", "B", "L"))
    result = run_project_e2e(
        ProjectE2ERequest(inventory, base, base.output_directory),
        solver_backends=(_mosaic_solver(),),
        panel_runner=FakePanelRunner(),
        reproject_provider=FakeReproject().provider(),
    )
    assert result.success is True
    output = Path(result.output_directory)
    # Top level: one FITS per channel named after it (PixInsight labels an
    # opened image with the file stem), the color cube, previews, receipt.
    assert sorted(path.name for path in output.iterdir()) == [
        "B.fits", "G.fits", "L.fits", "LRGB.fits", "R.fits", "details", "previews", "receipt.json",
    ]
    assert sorted(path.name for path in (output / "previews").iterdir()) == [
        "B.png", "G.png", "L.png", "LRGB.png", "LRGB.tiff", "R.png",
    ]
    assert sorted(path.name for path in (output / "details").iterdir()) == [
        "color", "mosaics", "runs", "shared-calibration",
    ]
    for name in ("B", "G", "L", "R"):
        assert fits.getheader(output / f"{name}.fits")["FILTER"] == name
    receipt = json.loads(Path(result.receipt_path).read_text(encoding="utf-8"))
    assert receipt["execution"]["sharedCalibration"]["receipt"] == "details/shared-calibration/receipt.json"
    assert receipt["execution"]["color"]["receipt"] == "details/color/receipt.json"
    assert {item["relativePath"] for item in receipt["finalProducts"]["guiArtifacts"]} == {
        "B.fits", "G.fits", "L.fits", "R.fits", "LRGB.fits", "previews/B.png", "previews/G.png",
        "previews/L.png", "previews/R.png", "previews/LRGB.png", "previews/LRGB.tiff",
    }
    assert result.product_paths == tuple(
        str(output / name)
        for name in ("B.fits", "G.fits", "L.fits", "R.fits", "LRGB.fits", "previews/LRGB.tiff", "previews/LRGB.png")
    )
    assert result.color_product_path == str(output / "LRGB.fits")
    # A channel whose grid is final is the solved master itself, not a copy:
    # same storage, header untouched.
    alignment = receipt["execution"]["alignment"]
    assert alignment["l"]["mode"] == "CANVAS_GRID"
    assert alignment["l"]["publication"] == "HARDLINK"
    assert alignment["l"]["referenceFilter"] == "L"
    mosaic_l = output / "details" / "mosaics" / "l" / "mosaic_L.fits"
    assert (output / "L.fits").stat().st_ino == mosaic_l.stat().st_ino
    assert fits.getheader(output / "L.fits")["OAFWCSPR"] == "CANVAS_CATALOG_VERIFIED"
    assert (output / "LRGB.fits").stat().st_ino == (output / "details/color/LRGB.fits").stat().st_ino
    assert receipt["execution"]["color"]["publication"] == {
        "linearRgb": "HARDLINK", "previewTiff": "HARDLINK", "previewPng": "HARDLINK",
    }
    # Screening is summed over the four target runs; every frame that needed
    # a decision keeps its target and a preview path inside the project.
    screening = receipt["execution"]["screening"]
    assert screening["counts"] == {"PASS": 44, "REVIEW": 4, "HARD_FAIL": 0}
    assert (screening["admitted"], screening["excluded"]) == (44, 4)
    assert len(screening["frames"]) == 4
    for frame in screening["frames"]:
        assert frame["disposition"] == "REVIEW" and frame["admitted"] is False
        assert frame["target"].startswith("DUNPAI")
        assert frame["path"].startswith("source/")
        assert (output / frame["reviewPreview"]).is_file()
        assert frame["reviewPreview"].startswith("details/runs/")
    # Every digest the receipts cite is the digest of the published file: the
    # panel runs' receipts (the fake runner writes local paths, which the
    # publication rewrites), the mosaics', the shared calibration's, the colour product's.
    checked, problems = audit_published_digests(output)
    assert problems == []
    cited = {line.split(" -> ")[-1].split(" (")[0] for line in checked}
    assert {
        "details/shared-calibration/receipt.json", "details/color/receipt.json", "details/mosaics/l/receipt.json",
        *(f"details/runs/DUNPAI{panel}/receipt.json" for panel in range(1, 5)),
    } <= cited


def test_publish_file_links_and_gives_a_private_solver_output_normal_permissions(tmp_path: Path) -> None:
    import ufwbpp.workflows.project as project_module

    source = tmp_path / "master_light_L_wcs.fits"
    source.write_bytes(b"solved master")
    source.chmod(0o600)
    destination = tmp_path / "L.fits"
    assert project_module._publish_file(source, destination) == "HARDLINK"
    assert destination.stat().st_ino == source.stat().st_ino
    assert destination.stat().st_mode & 0o777 == 0o666 & ~project_module._current_umask()


def test_publish_file_copies_when_the_volume_has_no_hard_links(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import ufwbpp.workflows.project as project_module

    source = tmp_path / "source.bin"
    source.write_bytes(b"solved master")
    destination = tmp_path / "final.bin"

    def refuse_link(src: Any, dst: Any, **kwargs: Any) -> None:
        raise OSError(errno.EPERM, "hard links are not supported")

    monkeypatch.setattr(project_module.os, "link", refuse_link)
    assert project_module._publish_file(source, destination) == "COPY"
    assert destination.read_bytes() == b"solved master"
    assert destination.stat().st_ino != source.stat().st_ino
    with pytest.raises(FileExistsError):
        project_module._publish_file(source, destination)
    monkeypatch.undo()
    with pytest.raises(FileExistsError):
        project_module._publish_file(source, destination)


@pytest.mark.parametrize(
    ("layout", "green_provenance"),
    [
        ("mosaic", "CANVAS_CATALOG_VERIFIED"),
        ("single-target", "FRESH_SOLVE_UNCHANGED_GRID"),
        ("single-target-inherited-solve", "SAME_GRID_CATALOG_VERIFIED"),
    ],
)
def test_missing_rgb_channel_publishes_solved_mono_only(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, layout: str, green_provenance: str
) -> None:
    import ufwbpp.workflows.project as project_module

    # Channels on one grid never need the optional backend, installed or not.
    monkeypatch.setattr(project_module, "load_reproject_provider", lambda: (None, "reproject is not installed"))
    if layout == "mosaic":
        inventory, base, _ = _project(tmp_path, filters=("R", "G"))
        solver: Any = _mosaic_solver()
    else:
        inventory, base = _single_target_project(tmp_path, ("R", "G"))
        solver = ManagedCopySolver()
    inherited = layout.endswith("inherited-solve")
    result = run_project_e2e(
        ProjectE2ERequest(inventory, base, base.output_directory),
        solver_backends=(solver,),
        panel_runner=FakePanelRunner(inherited_filter="G" if inherited else None),
    )
    assert result.success is True
    assert result.code == "PROJECT_MONO_SUCCEEDED"
    assert result.color_product_path is None
    assert result.mono_filters == ("G", "R")
    receipt = json.loads(Path(result.receipt_path).read_text(encoding="utf-8"))
    assert receipt["execution"]["color"]["status"] == "NOT_CREATED_MISSING_RGB_CHANNELS"
    assert receipt["execution"]["color"]["missingRequiredChannels"] == ["b"]
    # Published byte for byte: the non-reference channel was not resampled.
    green = receipt["execution"]["alignment"]["g"]
    assert green["output"]["sha256"] == green["source"]["sha256"]
    # A channel that took its grid's solve does not claim a fresh solve of its own.
    assert green["astrometryProvenance"]["type"] == green_provenance
    assert green["astrometryProvenance"]["freshSolveOnThisPixelGrid"] is (green_provenance == "FRESH_SOLVE_UNCHANGED_GRID")
    assert green["astrometryProvenance"].get("sameGridSolveInherited") == ("R" if inherited else None)
    assert (green["wcsProvenance"] == "INHERITED_SAME_GRID") is inherited
    artifact = next(item for item in receipt["finalProducts"]["artifacts"] if item.get("filter") == "G")
    assert artifact["finalGate"]["freshSolveOnThisPixelGrid"] is (green_provenance == "FRESH_SOLVE_UNCHANGED_GRID")
    assert receipt["finalProducts"]["resultGate"]["propagatedAlignedChannelsVerified"] is True


def test_luminance_channel_participates_in_lrgb_instead_of_being_ignored(tmp_path: Path) -> None:
    inventory, base, _ = _project(tmp_path, filters=("R", "G", "B", "L"))
    result = run_project_e2e(
        ProjectE2ERequest(inventory, base, base.output_directory),
        solver_backends=(_mosaic_solver(),),
        panel_runner=FakePanelRunner(),
        reproject_provider=FakeReproject().provider(),
    )
    assert result.success is True
    with fits.open(result.color_product_path or "") as hdul:
        assert hdul[0].header["OAFLUM"]
    receipt = json.loads(Path(result.receipt_path).read_text(encoding="utf-8"))
    assert receipt["execution"]["color"]["status"] == "SOLVED_LRGB"
    assert receipt["execution"]["color"]["luminanceParticipated"] is True
    assert receipt["finalProducts"]["luminanceParticipated"] is True


def test_raw_calibration_library_is_integrated_once_for_all_panels(tmp_path: Path) -> None:
    inventory, supplied_base, _ = _project(tmp_path, filters=("R",))
    raw_biases = tuple(
        _write(
            tmp_path / "input" / "raw-bias" / f"bias-{index}.fits",
            np.full(PANEL_SHAPE, 100 + index - 1, dtype=np.uint16),
            _science_header("calibration", "NONE", role="Bias"),
        )
        for index in range(3)
    )
    raw_flats = tuple(
        _write(
            tmp_path / "input" / "raw-flat" / f"flat-{index}.fits",
            np.full(PANEL_SHAPE, 1100 + index, dtype=np.uint16),
            _science_header("calibration", "R", role="Flat"),
        )
        for index in range(3)
    )
    inventory = inventory_project([tmp_path / "input"])
    base = replace(
        supplied_base,
        bias_files=tuple(str(path) for path in raw_biases),
        flat_files=tuple(str(path) for path in raw_flats),
        master_bias_files=(),
        master_flat_files=(),
    )

    result = run_project_e2e(
        ProjectE2ERequest(inventory, base, base.output_directory),
        solver_backends=(_mosaic_solver(),),
        panel_runner=FakePanelRunner(),
        reproject_provider=FakeReproject().provider(),
    )

    assert result.success is True
    receipt = json.loads(Path(result.receipt_path).read_text(encoding="utf-8"))
    assert receipt["execution"]["sharedCalibration"]["rawIntegrationCount"] == 1
    assert receipt["execution"]["sharedCalibration"]["mode"] == "BUILT_ONCE_OR_REUSED"
    assert len(receipt["execution"]["subruns"]) == 4


def test_run_project_request_json_binds_all_source_roles_without_cli_path_echo(tmp_path: Path) -> None:
    _inventory, base, _ = _project(tmp_path)
    input_root = tmp_path / "input"
    sources = [
        {
            "sourceId": f"panel-{index}",
            "hostPath": str(input_root / f"dunpai{index}"),
            "expectedRole": "LIGHT",
            "recursive": True,
        }
        for index in range(1, 5)
    ]
    sources.append(
        {
            "sourceId": "bias",
            "hostPath": str(input_root / "masters" / "master-bias.fits"),
            "expectedRole": "MASTER_BIAS",
            "recursive": False,
        }
    )
    for filter_name in ("R", "G", "B"):
        sources.append(
            {
                "sourceId": f"flat-{filter_name}",
                "hostPath": str(input_root / "masters" / f"master-flat-{filter_name}.fits"),
                "expectedRole": "MASTER_FLAT",
                "recursive": False,
            }
        )
    request_path = tmp_path / "request.json"
    request_path.write_text(
        json.dumps(
            {
                "schemaVersion": 1,
                "sources": sources,
                "outputDirectory": base.output_directory,
                "projectName": "Shield four panel",
                "recipe": {},
                "solverHints": {
                    "raDegrees": 150.0,
                    "decDegrees": 20.0,
                    "fieldOfViewDegrees": 0.014,
                },
                "execution": {"workers": 2},
            }
        ),
        encoding="utf-8",
    )

    paths, name, output, _recipe, options = _load_project_request(str(request_path))
    inventory = inventory_project(paths, name=name)
    _verify_expected_source_roles(inventory, options["expectedRoles"])

    assert output == base.output_directory
    assert name == "Shield four panel"
    assert len(classify_project_layout(inventory).panels) == 12
    wrong = dict(options["expectedRoles"])
    wrong[str((input_root / "masters" / "master-bias.fits").resolve())] = "MASTER_FLAT"
    with pytest.raises(Exception, match="expected MASTER_FLAT"):
        _verify_expected_source_roles(inventory, wrong)


def test_panel_exception_detail_reaches_project_result(tmp_path: Path) -> None:
    inventory, base, _ = _project(tmp_path, filters=("R",))

    def failed_panel(*_args: Any, **_kwargs: Any) -> E2EResult:
        raise E2EError("REGISTRATION_FAILED", "at least two frames are required")

    result = run_project_e2e(
        ProjectE2ERequest(inventory, base, base.output_directory),
        solver_backends=(_mosaic_solver(),),
        panel_runner=failed_panel,
        reproject_provider=FakeReproject().provider(),
    )
    receipt = json.loads(Path(result.receipt_path).read_text())
    assert not result.success
    assert not Path(base.output_directory).exists()
    assert result.code == "REGISTRATION_FAILED"
    assert result.serializable()["message"] == receipt["message"]
    assert result.message == "REGISTRATION_FAILED: at least two frames are required"


@pytest.mark.parametrize("paused_first", [False, True], ids=["first-panel", "after-a-paused-panel"])
def test_panel_qc_failure_preserves_reason_and_evidence(tmp_path: Path, paused_first: bool) -> None:
    inventory, base, _ = _project(tmp_path, filters=("R",))
    detail = "quality gate admitted 1 Light frame; at least 2 are required"
    started: list[str] = []

    def failed_panel(request: E2ERequest, **_kwargs: Any) -> Generator[PanelStars, Any, E2EResult]:
        started.append(request.output_directory)
        if paused_first and len(started) == 1:
            # A panel paused for the joint fit removes its staging only when it is closed.
            staging = Path(request.output_directory).with_name(f".{Path(request.output_directory).name}.stage")
            (staging / "work").mkdir(parents=True)
            try:
                yield FakePanelRunner()._reference_stars(0)
            finally:
                shutil.rmtree(staging, ignore_errors=True)
            raise AssertionError("a paused panel is closed, not resumed, when another panel fails")
        yield from ()  # the run fails before it measures its reference stars
        evidence = Path(request.output_directory + ".unsolved")
        (evidence / "qc").mkdir(parents=True)
        (evidence / "qc" / "manifest.json").write_text('{"frames": []}')
        receipt = evidence / "receipt.json"
        receipt.write_text(json.dumps({"code": "QC_INSUFFICIENT_LIGHTS", "message": detail}))
        return E2EResult(
            success=False,
            code="QC_INSUFFICIENT_LIGHTS",
            state=E2EState.UNSOLVED_WORKING,
            output_directory=None,
            evidence_directory=str(evidence),
            receipt_path=str(receipt),
            product_paths=(),
            preview_paths=(),
            passed_light_paths=request.light_files[:1],
            excluded_light_paths=request.light_files[1:],
            message=detail,
        )

    result = run_project_e2e(
        ProjectE2ERequest(inventory, base, base.output_directory),
        solver_backends=(_mosaic_solver(),),
        panel_runner=failed_panel,
        reproject_provider=FakeReproject().provider(),
    )
    assert result.code == "QC_INSUFFICIENT_LIGHTS"
    assert result.serializable()["message"] == detail
    assert len(result.passed_light_paths) == 1
    assert len(result.excluded_light_paths) == 2
    assert not Path(base.output_directory).exists()
    # The paused panel was closed before the evidence was published, and no later panel started.
    assert len(started) == 1 + paused_first
    assert not list(Path(result.evidence_directory or "").rglob("*.stage"))
    receipt = json.loads(Path(result.receipt_path).read_text())
    sub_receipt = Path(result.evidence_directory or "") / receipt["execution"]["subruns"][0]["receipt"]
    assert json.loads(sub_receipt.read_text())["message"] == detail
    assert (sub_receipt.parent / "qc" / "manifest.json").is_file()


def test_a_panel_without_overlap_stars_is_a_photometric_component_of_its_own(tmp_path: Path) -> None:
    """Panel 4's masters hold stars only where no other panel reaches, so
    no overlap links it photometrically: every filter publishes panels 1-3
    as its mosaic and panel 4 beside it as component 2, with its own
    receipt and canvas verification; the filter is WARN.  The colour cube
    is built from the mosaics, so it covers the three linked panels."""

    inventory, base, _ = _project(tmp_path)
    # Panel 4's own area holds five catalog stars at this fixture's size:
    # its canvas verification is asked for four.
    base = replace(base, min_matches=4)
    result = run_project_e2e(
        ProjectE2ERequest(inventory, base, base.output_directory),
        solver_backends=(_mosaic_solver(),),
        panel_runner=FakePanelRunner(exclusive_stars_panel="dunpai4"),
        reproject_provider=FakeReproject().provider(),
    )
    assert result.success is True, result
    output = Path(result.output_directory)
    receipt = json.loads(Path(result.receipt_path).read_text(encoding="utf-8"))
    mosaics = receipt["execution"]["mosaics"]
    canvas_box = mosaics["canvas"]["canvasBox"]
    for key in ("r", "g", "b"):
        assert mosaics[key]["verdict"] == "WARN"
        assert mosaics[key]["gates"]["photometricComponents"] == "WARN"
        assert mosaics[key]["gates"]["canvasWcs"] == "PASS"
        (component,) = mosaics["canvas"]["photometricComponents"][key]
        assert component["component"] == 2 and component["panels"] == ["dunpai4"] and component["gates"]["canvasWcs"] == "PASS"
        directory = output / "details" / "mosaics" / key / "component2"
        assert component["directory"] == f"{key}/component2"
        assert (directory / f"mosaic_{key.upper()}_component2.fits").is_file()
        component_receipt = json.loads((directory / "receipt.json").read_text(encoding="utf-8"))
        assert component_receipt["component"] == 2 and component_receipt["componentCount"] == 2
        assert [panel["key"] for panel in component_receipt["panels"]] == ["dunpai4"]
        assert fits.getheader(directory / f"mosaic_{key.upper()}_component2.fits")["OAFWCSPR"] == "CANVAS_CATALOG_VERIFIED"
        main_receipt = json.loads((output / "details" / "mosaics" / key / "receipt.json").read_text(encoding="utf-8"))
        assert [panel["key"] for panel in main_receipt["panels"]] == ["dunpai1", "dunpai2", "dunpai3"]
        assert main_receipt["warnings"][0]["code"] == "MOSAIC_PHOTOMETRIC_COMPONENTS"
        assert main_receipt["components"][0]["component"] == 2
    # The mosaic covers the linked panels' windows; the component is panel
    # 4's window alone, where the mosaic is NaN wherever only panel 4 reaches.
    main = fits.getdata(output / "R.fits")
    other = fits.getdata(output / "details" / "mosaics" / "r" / "component2" / "mosaic_R_component2.fits")
    main_receipt = json.loads((output / "details" / "mosaics" / "r" / "receipt.json").read_text(encoding="utf-8"))
    covered = np.zeros(main.shape, dtype=bool)
    for panel in main_receipt["panels"]:
        x0, y0 = panel["origin"][0] - canvas_box[0], panel["origin"][1] - canvas_box[1]
        covered[y0 : y0 + panel["shape"][0], x0 : x0 + panel["shape"][1]] = True
    fourth = main_receipt["components"][0]["panels"][0]
    x0, y0 = fourth["origin"][0] - canvas_box[0], fourth["origin"][1] - canvas_box[1]
    window = np.zeros(main.shape, dtype=bool)
    window[y0 : y0 + fourth["shape"][0], x0 : x0 + fourth["shape"][1]] = True
    assert np.array_equal(np.isfinite(main), covered)
    assert other.shape == tuple(fourth["shape"]) and np.isfinite(other).all()
    assert (window & ~covered).sum() > 1000
    # The colour cube: the mosaics' common support, not the components'.
    cube = fits.getdata(result.color_product_path)
    assert np.array_equal(np.isfinite(cube).all(axis=0), covered)


def test_mosaic_failures_publish_unsolved_only(tmp_path: Path) -> None:
    """A canvas WCS the catalog does not confirm, a panel nobody can place,
    or a catalog too sparse to place a panel publishes evidence and never
    a success tree."""

    inventory, base, _ = _project(tmp_path / "catalog", filters=("R", "G"))
    solver = _mosaic_solver()
    verify = solver.canvas_verifier

    def refusing(image: np.ndarray, header: Mapping[str, Any], artifacts: Path) -> Mapping[str, Any]:
        # Only the R mosaic's canvas WCS is refused: G is gated and kept in the evidence.
        if artifacts.parent.name.casefold() == "r":
            return {**_managed_quality().serializable(), "matchedStars": 2}
        return verify(image, header, artifacts)

    solver.canvas_verifier = refusing
    unverified = run_project_e2e(
        ProjectE2ERequest(inventory, base, base.output_directory),
        solver_backends=(solver,),
        panel_runner=FakePanelRunner(),
    )
    assert unverified.success is False
    assert unverified.code == "MOSAIC_GATE_FAILED"
    assert not Path(base.output_directory).exists()
    assert Path(unverified.evidence_directory or "").is_dir()
    failure = json.loads(Path(unverified.receipt_path).read_text())["execution"]["mosaics"]["failure"]
    assert [key.casefold() for key in failure["filters"]] == ["r"] and [key.casefold() for key in failure["passedFilters"]] == ["g"]
    (failed,) = failure["filters"].values()
    assert failed["gates"]["canvasWcs"] == "FAIL"
    # An evidence tree cites its receipts by the digests of the files in it.
    checked, problems = audit_published_digests(Path(unverified.evidence_directory))
    assert problems == [] and sum("].receipt -> details/runs/" in line for line in checked) == 4

    inventory2, base2, _ = _project(tmp_path / "survey", filters=("R",))
    unplaced = run_project_e2e(
        ProjectE2ERequest(inventory2, base2, base2.output_directory),
        solver_backends=(ManagedCopySolver(fail=True),),
        panel_runner=FakePanelRunner(),
    )
    assert unplaced.success is False
    assert unplaced.code == "MOSAIC_SURVEY_UNSOLVED"
    assert not Path(base2.output_directory).exists()

    # About ten catalog stars per panel: refused before any panel runs.
    inventory3, base3, _ = _project(tmp_path / "sparse", filters=("R",))
    sparse_solver = _mosaic_solver()
    bright = np.argsort(-SKY.flux)[:60]
    sparse_solver.catalog_star_source = TruthCatalog(Sky(SKY.ra[bright], SKY.dec[bright], SKY.flux[bright]))
    runner = FakePanelRunner()
    sparse = run_project_e2e(
        ProjectE2ERequest(inventory3, base3, base3.output_directory),
        solver_backends=(sparse_solver,),
        panel_runner=runner,
    )
    assert sparse.success is False and sparse.code == "MOSAIC_CATALOG_TOO_SPARSE", sparse
    # The command it names is the checked manifest's, with that manifest's terms acceptance.
    terms = get_catalog_manifest("astrometry-net-5205-lite").acceptance_id
    assert f"astrometry-net-5205-lite --accept-provider-terms {terms}" in (sparse.message or "") and runner.calls == 0
    survey = json.loads(Path(sparse.receipt_path).read_text())["execution"]["canvas"]["survey"]
    assert [record["catalogStarsInFrame"] < 30 for record in survey] == [True] * 4, survey

    # A broken catalog keeps its own code, and a mosaic without a catalog is refused at once.
    class BrokenCatalog:
        def stars(self, *_args: Any) -> Any:
            raise MosaicAstrometryError("CATALOG_INSTALLED_SET_UNBOUND", "the installed set changed")

    for case, catalog, code in (
        ("broken", BrokenCatalog(), "CATALOG_INSTALLED_SET_UNBOUND"),
        ("none", None, "MOSAIC_CATALOG_UNAVAILABLE"),
    ):
        inventory4, base4, _ = _project(tmp_path / case, filters=("R",))
        solver = _mosaic_solver()
        solver.catalog_star_source = catalog
        refused = run_project_e2e(
            ProjectE2ERequest(inventory4, base4, base4.output_directory), solver_backends=(solver,), panel_runner=runner
        )
        assert refused.success is False and refused.code == code, refused
        assert runner.calls == 0


class CatalogDirectorySolver(TruthSolver):
    """A solver reading the managed catalog of one directory: its own set gives the panels few catalog
    matches (stars where the sky has none), the Gaia tiles all of the sky's stars."""

    def __init__(self, root: Path, manifests: Path) -> None:
        super().__init__(SKY, scale_arcsec=PANEL_SCALE)
        self.config_path = root / "astrometry.cfg"
        self.catalog_manifest_dir = manifests
        self.decoys = TruthCatalog(make_sky((150.0, 20.0), 0.12, 150, seed=23, flux_range=(3.6, 4.6)))

    @property
    def catalog_star_source(self) -> TruthCatalog:
        return TruthCatalog(self.sky) if (self.config_path.parent / "index-5205-00.fits").is_file() else self.decoys

    @catalog_star_source.setter
    def catalog_star_source(self, _value: Any) -> None:
        pass


@pytest.mark.parametrize("sibling", [False, True])
def test_a_catalog_short_of_matches_takes_the_gaia_tiles_another_directory_holds(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, sibling: bool
) -> None:
    """The survey Lights show enough stars and the catalog enough stars in their frames, yet too few of them
    match: without the Gaia tiles the mosaic is refused before any panel runs and names the install command;
    with the tiles in another catalog directory they are copied in, nothing is downloaded, and it publishes."""

    import ufwbpp.solvers.catalogs as catalogs
    import ufwbpp.workflows.mosaic as mosaic_stage
    from test_catalogs import _fixture_manifest

    # This fixture's 160 px panels show about twenty isolated stars each.
    needed = 15
    monkeypatch.setattr(mosaic_stage, "MINIMUM_REFERENCE_MATCHES", needed)
    monkeypatch.setenv(catalogs.ACCEPTED_TERMS_VARIABLE, "")

    class NoDownload:
        def open(self, *_args: Any, **_kwargs: Any) -> Any:
            raise AssertionError("nothing is downloaded")

    monkeypatch.setattr(catalogs, "UrllibDownloadTransport", NoDownload)
    manifests = tmp_path / "manifests"
    _fixture_manifest(manifests, b"gaia-tile", artifact_id="index-5205-00.fits", catalog_id="astrometry-net-5205-lite")
    root = tmp_path / "catalogs" / "astrometry-net"
    root.mkdir(parents=True)
    (root / "installed-set-astrometry-net-4107-4112-0000000000000000.json").write_text("{}", encoding="utf-8")
    if sibling:
        (tmp_path / "catalogs" / "astrometry-net-gaia").mkdir()
        (tmp_path / "catalogs" / "astrometry-net-gaia" / "index-5205-00.fits").write_bytes(b"gaia-tile")
    inventory, base, _ = _project(tmp_path / "project", stars=True)
    runner = FakePanelRunner()
    result = run_project_e2e(
        ProjectE2ERequest(inventory, base, base.output_directory),
        solver_backends=(CatalogDirectorySolver(root, manifests),),
        panel_runner=runner,
        reproject_provider=FakeReproject().provider(),
    )
    survey = json.loads(Path(result.receipt_path).read_text())["execution"]["canvas"]["survey"]
    assert all(record["catalogStarsInFrame"] >= needed for record in survey), survey
    if not sibling:
        assert result.success is False and result.code == "MOSAIC_CATALOG_TOO_SPARSE", result
        assert "too few of them isolated and matched" in (result.message or "")
        assert "CATALOG_TERMS_NOT_ACCEPTED" in (result.message or "")
        assert get_catalog_manifest("astrometry-net-5205-lite").acceptance_id in (result.message or "")
        assert runner.calls == 0 and not (root / "index-5205-00.fits").exists()
        assert all("referenceMatches" not in record for record in survey), survey
    else:
        assert result.success is True, result
        assert (root / "index-5205-00.fits").read_bytes() == b"gaia-tile"
        assert all(record["referenceMatches"] >= needed for record in survey), survey


def test_misplaced_master_and_source_drift_fail_without_success_tree(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import ufwbpp.workflows.project as project_module

    inventory, base, _ = _project(tmp_path / "misplaced", filters=("R",))
    misplaced = run_project_e2e(
        ProjectE2ERequest(inventory, base, base.output_directory),
        solver_backends=(_mosaic_solver(),),
        panel_runner=FakePanelRunner(misplaced_panel="dunpai3"),
    )
    assert misplaced.success is False
    assert misplaced.code == "MOSAIC_PANEL_WINDOW_MISMATCH"
    assert not Path(base.output_directory).exists()

    inventory2, base2, lights = _project(tmp_path / "drift", filters=("R",))
    drift = run_project_e2e(
        ProjectE2ERequest(inventory2, base2, base2.output_directory),
        solver_backends=(_mosaic_solver(),),
        panel_runner=FakePanelRunner(drift_source=lights[0]),
        reproject_provider=FakeReproject().provider(),
    )
    assert drift.success is False
    assert drift.code == "SOURCE_CHANGED"
    assert not Path(base2.output_directory).exists()

    # A channel on another grid with no backend to resample it: refused, not published unaligned.
    monkeypatch.setattr(project_module, "load_reproject_provider", lambda: (None, "reproject is not installed"))
    inventory3, base3 = _single_target_project(tmp_path / "off-grid", ("R", "G"))
    off_grid = run_project_e2e(
        ProjectE2ERequest(inventory3, base3, base3.output_directory),
        solver_backends=(ManagedCopySolver(),),
        panel_runner=FakePanelRunner(rotate_filter="G"),
    )
    assert off_grid.success is False
    assert off_grid.code == "CHANNEL_ALIGNMENT_BACKEND_UNAVAILABLE"
    assert "reproject is not installed" in str(off_grid.message)
    assert not Path(base3.output_directory).exists()


def _single_target_project(tmp_path: Path, filters: tuple[str, ...]) -> tuple[Any, E2ERequest]:
    lights = [
        _write(
            tmp_path / "input" / "dunpai1" / filter_name / f"light-{sequence}.fits",
            np.full((8, 8), 100 + sequence, dtype=np.uint16),
            _science_header("dunpai1", filter_name),
        )
        for filter_name in filters
        for sequence in range(3)
    ]
    master_bias = _write(
        tmp_path / "input" / "masters" / "master-bias.fits",
        np.zeros((8, 8), dtype=np.float32),
        _science_header("calibration", "NONE", role="Master Bias"),
    )
    master_flats = [
        _write(
            tmp_path / "input" / "masters" / f"master-flat-{filter_name}.fits",
            np.ones((8, 8), dtype=np.float32),
            _science_header("calibration", filter_name, role="Master Flat"),
        )
        for filter_name in filters
    ]
    request = E2ERequest(
        light_files=tuple(str(path) for path in lights),
        flat_files=(),
        bias_files=(),
        master_bias_files=(str(master_bias),),
        master_flat_files=tuple(str(path) for path in master_flats),
        output_directory=str(tmp_path / "product"),
        ra_hint_degrees=150.0,
        dec_hint_degrees=20.0,
        field_of_view_degrees=0.014,
        search_radius_degrees=2.0,
    )
    return inventory_project([tmp_path / "input"]), request


def test_rgb_sip_cube_publishes_spatial_gui_astrometry(tmp_path: Path) -> None:
    inventory, base = _single_target_project(tmp_path, ("R", "G", "B"))
    result = run_project_e2e(
        ProjectE2ERequest(inventory, base, base.output_directory),
        solver_backends=(ManagedCopySolver(),),
        panel_runner=FakePanelRunner(sip=True), reproject_provider=FakeReproject().provider(),
    )
    assert result.success is True
    assert result.code == "PROJECT_COLOR_SUCCEEDED"
    cube_header = fits.getheader(result.color_product_path)
    assert cube_header["NAXIS"] == 3
    assert cube_header["NAXIS3"] == 3
    assert cube_header["A_ORDER"] == cube_header["B_ORDER"] == 2
    receipt = json.loads(Path(result.receipt_path).read_text())
    artifacts = receipt["finalProducts"]["guiArtifacts"]
    rgb = next(item for item in artifacts if item["kind"] == "LINEAR_RGB_FITS")
    red = next(item for item in artifacts if item["kind"] == "SOLVED_MONO_FITS" and item["filter"] == "R")
    assert rgb["astrometry"]["imageShape"] == [8, 8]
    for key in ("centerRaDegrees", "centerDecDegrees", "pixelScaleArcsec", "rotationDegrees", "wcsSha256"):
        assert rgb["astrometry"][key] == red["astrometry"][key]
    assert receipt["finalProducts"]["resultGate"]["status"] == "PASS"


def test_reprojected_channel_uses_reference_quality_and_declares_propagated_provenance(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import ufwbpp.workflows.project as project_module

    # The backend is loaded only now that a channel's grid differs.
    monkeypatch.setattr(project_module, "load_reproject_provider", lambda: (FakeReproject().provider(), None))
    inventory, base = _single_target_project(tmp_path, ("R", "G", "B"))
    result = run_project_e2e(
        ProjectE2ERequest(inventory, base, base.output_directory),
        solver_backends=(ManagedCopySolver(),),
        panel_runner=FakePanelRunner(rotate_filter="G"),
    )
    assert result.success is True
    receipt = json.loads(Path(result.receipt_path).read_text(encoding="utf-8"))
    green_alignment = receipt["execution"]["alignment"]["g"]
    assert green_alignment["mode"] == "REPROJECTED_INDEPENDENT_SOLVE"
    provenance = green_alignment["astrometryProvenance"]
    assert provenance["type"] == "PROPAGATED_VERIFIED"
    assert provenance["freshSolveOnThisPixelGrid"] is False
    assert provenance["qualityAppliesTo"] == "REFERENCE_SOLVED_WCS_PROPAGATED_TO_VERIFIED_GRID"
    assert provenance["reprojection"]["backendId"] == "fake-reproject"
    assert provenance["reprojection"]["sampleCount"] == 9
    assert provenance["reprojection"]["maximumNinePointResidualPixelsBeforeAlignment"] > 0.05
    assert provenance["reprojection"]["maximumNinePointResidualPixelsAfterAlignment"] <= 0.05

    artifacts = receipt["finalProducts"]["guiArtifacts"]
    red = next(item for item in artifacts if item.get("filter") == "R")
    green = next(item for item in artifacts if item.get("filter") == "G")
    rgb = next(item for item in artifacts if item["kind"] == "LINEAR_RGB_FITS")
    assert green["astrometry"]["wcsSha256"] == red["astrometry"]["wcsSha256"]
    assert green["astrometry"]["wcsSha256"] == provenance["referenceSolution"]["wcsSha256"]
    assert green["astrometry"]["wcsSha256"] != provenance["sourceSolution"]["wcsSha256"]
    assert green["finalGate"]["freshSolveOnThisPixelGrid"] is False
    assert green["finalGate"]["propagatedReferenceWcsVerified"] is True
    assert rgb["astrometryProvenance"]["type"] == "PROPAGATED_VERIFIED"
    assert rgb["astrometryProvenance"]["freshSolveOnRgbCube"] is False
    assert rgb["finalGate"]["propagatedReferenceWcsVerified"] is True


def test_unexpected_final_metadata_error_preserves_completed_products_and_diagnostic(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    import ufwbpp.workflows.project as project_module
    inventory, base, _ = _project(tmp_path)
    original = project_module._astrometry_gui_evidence
    def fail_rgb_metadata(path: Path, quality: Any) -> Any:
        if path.name == "RGB.fits":
            raise ValueError("injected final RGB metadata failure")
        return original(path, quality)
    monkeypatch.setattr(project_module, "_astrometry_gui_evidence", fail_rgb_metadata)
    result = run_project_e2e(
        ProjectE2ERequest(inventory, base, base.output_directory),
        solver_backends=(_mosaic_solver(),), panel_runner=FakePanelRunner(),
        reproject_provider=FakeReproject().provider(),
    )
    assert result.success is False
    assert result.code == "PROJECT_UNEXPECTED_FAILURE"
    assert "ValueError: injected final RGB metadata failure" in result.message
    assert not Path(base.output_directory).exists()
    evidence = Path(result.evidence_directory)
    assert (evidence / "RGB.fits").is_file()
    assert (evidence / "details/color/RGB.fits").is_file()
    assert len(list((evidence / "details/runs").glob("*/receipt.json"))) == 4
    receipt = json.loads(Path(result.receipt_path).read_text())
    diagnostic = json.loads((evidence / receipt["execution"]["unexpectedFailure"]["diagnostic"]).read_text())
    assert diagnostic["exceptionType"] == "ValueError"
    assert diagnostic["message"] == "injected final RGB metadata failure"
    assert diagnostic["stack"][-1]["function"] == "fail_rgb_metadata"
    assert all(not Path(frame["file"]).is_absolute() for frame in diagnostic["stack"])
    assert receipt["publication"]["successDirectoryPublished"] is False


def test_rgb_gui_astrometry_rejects_noncelestial_cube(tmp_path: Path) -> None:
    cube = _write(tmp_path / "invalid-rgb.fits", np.ones((3, 8, 8)), fits.Header())
    with pytest.raises(ProjectE2EError) as captured:
        _astrometry_gui_evidence(cube, _managed_quality().serializable())
    assert captured.value.code == "FINAL_PRODUCT_WCS_INVALID"


def test_unexpected_error_keeps_private_diagnostics_if_evidence_writer_also_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    import ufwbpp.workflows.project as project_module
    inventory, base, _ = _project(tmp_path, filters=("R",))
    def failed_panel(*_args: Any, **_kwargs: Any) -> Any:
        raise ValueError("unexpected panel failure")
    calls = []
    def failed_evidence(**_kwargs: Any) -> Any:
        calls.append(True)
        raise TypeError("injected receipt serialization failure")
    monkeypatch.setattr(project_module, "_failure_result", failed_evidence)
    result = run_project_e2e(
        ProjectE2ERequest(inventory, base, base.output_directory),
        solver_backends=(_mosaic_solver(),), panel_runner=failed_panel,
        reproject_provider=FakeReproject().provider(),
    )
    assert result.success is False
    assert result.code == "PROJECT_UNEXPECTED_FAILURE"
    assert calls == [True]
    assert "evidence publication failed: TypeError" in result.message
    assert not Path(base.output_directory).exists()
    assert Path(result.evidence_directory).is_dir()
    diagnostic = json.loads(Path(result.receipt_path).read_text())
    assert diagnostic["exceptionType"] == "ValueError"
    assert diagnostic["message"] == "unexpected panel failure"


def test_a_stage_record_that_is_not_a_finite_number_still_leaves_published_evidence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A receipt states no NaN, so a project with one in a stage record does
    not publish.  Its evidence does: the failure receipt holds the record with
    the value as text instead of failing to be written in its turn."""

    import ufwbpp.workflows.project as project_module

    inventory, base = _single_target_project(tmp_path, ("R", "G", "B"))
    crop = project_module._crop_final_channels

    def unmeasured(*arguments: Any, **options: Any) -> dict[str, Any]:
        evidence = crop(*arguments, **options)
        evidence["unmeasured"] = [float("nan"), {"limit": float("-inf")}]
        return evidence

    monkeypatch.setattr(project_module, "_crop_final_channels", unmeasured)
    result = run_project_e2e(
        ProjectE2ERequest(inventory, base, base.output_directory),
        solver_backends=(ManagedCopySolver(),),
        panel_runner=FakePanelRunner(),
        reproject_provider=FakeReproject().provider(),
    )
    assert result.success is False and result.code == "PROJECT_UNEXPECTED_FAILURE"
    assert "ValueError" in result.message and "evidence publication failed" not in result.message
    evidence = Path(result.evidence_directory)
    assert sorted(path.name for path in tmp_path.iterdir()) == ["input", "product.unsolved"] and evidence.name == "product.unsolved"
    assert {"R.fits", "G.fits", "B.fits", "RGB.fits"} <= {path.name for path in evidence.iterdir()}
    receipt = json.loads(Path(result.receipt_path).read_text(encoding="utf-8"), parse_constant=pytest.fail)
    assert receipt["execution"]["finalCrop"]["unmeasured"] == ["nan", {"limit": "-inf"}]
    assert receipt["execution"]["unexpectedFailure"]["exceptionType"] == "ValueError"


@pytest.mark.parametrize("case", ["rename-refused", "output-appears", "no-rename-works", "receipt-held"])
def test_a_finished_project_whose_final_rename_fails_is_kept_and_reported_unpublished(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, case: str
) -> None:
    """The last step of a complete project is one directory rename.  When it
    fails (another program holds a file of the tree, the output name is taken
    meanwhile) nothing that was made is deleted or replaced: the failure says
    that publication failed, or that the output exists when it does, the
    products are kept as ``<output>.unsolved`` evidence (in the staging
    directory when that rename fails too), the result names that directory,
    and no receipt outside a published directory says SOLVED."""

    import ufwbpp.workflows.project as project_module
    from ufwbpp import platform as platform_services

    inventory, base = _single_target_project(tmp_path, ("R", "G", "B"))
    output = Path(base.output_directory)
    evidence = output.with_name(output.name + ".unsolved")
    services = platform_services.current()
    rename_directory = services.rename_directory_no_replace
    refused = {output, evidence} if case in ("no-rename-works", "receipt-held") else {output}

    def rename(source: Path, destination: Path) -> None:
        if Path(destination) in refused:
            if case == "output-appears":
                Path(destination).mkdir()  # another program took the name during the run
            else:
                raise PermissionError(errno.EACCES, "The process cannot access the file", str(destination))
        rename_directory(source, destination)

    monkeypatch.setattr(type(services), "rename_directory_no_replace", lambda self, source, destination: rename(source, destination))
    if case == "receipt-held":
        # The success receipt itself cannot be withdrawn.
        def held(path: Path, **kwargs: Any) -> bool:
            if Path(path).name == "receipt.json" and Path(path).parent.name.endswith(".pstage"):
                raise PermissionError(errno.EACCES, "The process cannot access the file", str(path))
            return platform_services.remove_file(path, **kwargs)

        monkeypatch.setattr(project_module, "remove_file", held)

    result = run_project_e2e(
        ProjectE2ERequest(inventory, base, base.output_directory),
        solver_backends=(ManagedCopySolver(),),
        panel_runner=FakePanelRunner(),
        reproject_provider=FakeReproject().provider(),
    )

    assert result.success is False and result.state is E2EState.UNSOLVED_WORKING
    assert result.code == ("OUTPUT_EXISTS" if case == "output-appears" else "PUBLICATION_FAILED")
    assert result.output_directory is None and result.product_paths == ()
    kept = Path(result.evidence_directory)
    # Create-only: a directory that took the output name is not touched, and nothing else was made.
    assert sorted(path.name for path in tmp_path.iterdir()) == sorted(
        {"input", kept.name, *(("product",) if case == "output-appears" else ())}
    )
    assert not output.exists() or list(output.iterdir()) == []
    if case in ("rename-refused", "output-appears"):
        assert kept == evidence
    else:
        assert kept.parent == output.parent and kept.name.startswith(".product.") and kept.name.endswith(".pstage")
    # The result says what happened and where the finished products are.
    assert "the finished project was not published" in result.message and str(kept) in result.message
    assert ("the directory could not be renamed" in result.message) is (case != "output-appears")
    # Every finished product is there.
    assert {"R.fits", "G.fits", "B.fits", "RGB.fits", "previews", "details"} <= {path.name for path in kept.iterdir()}
    assert fits.getheader(kept / "RGB.fits")["OAFSTATE"] == "SOLVED"
    if case == "receipt-held":
        # Nothing could replace the receipt: the result says so and names no result.
        assert "its failure receipt could not be written" in result.message
        assert "which is not a published result" in result.message
        return
    receipt_text = (kept / "receipt.json").read_text(encoding="utf-8")
    receipt = json.loads(receipt_text)
    assert Path(result.receipt_path) == kept / "receipt.json"
    assert (receipt["success"], receipt["state"], receipt["code"]) == (False, "UNSOLVED_WORKING", result.code)
    assert receipt["publication"]["successDirectoryPublished"] is False
    assert receipt["publication"]["evidenceDirectoryPublished"] is (kept == evidence)
    assert "the finished project was not published: product: " in receipt["message"]
    assert str(tmp_path) not in receipt_text
    assert audit_published_digests(kept)[1] == []


def _brute_valid_rectangle(mask: np.ndarray) -> tuple[int, int, int, int, int]:
    height, width = mask.shape
    return max(
        ((bottom - top) * (right - left), top, left, bottom, right)
        for top in range(height) for bottom in range(top + 1, height + 1)
        for left in range(width) for right in range(left + 1, width + 1)
        if mask[top:bottom, left:right].all()
    )


def test_final_crop_is_global_maximum_of_common_support_including_luminance(tmp_path: Path) -> None:
    rng = np.random.default_rng(71)
    shape = (9, 12)
    y, x = np.indices(shape)
    # Staircase edges model a rotated footprint; L adds an independent edge.
    masks = {
        "r": np.ones(shape, dtype=bool),
        "g": y >= x // 4,
        "b": x < 11 - y // 4,
        "l": x >= 2,
    }
    originals = {}
    paths = {}
    for key, mask in masks.items():
        data = rng.normal(size=shape).astype(np.float32)
        data[3:5, 4:7] = 0  # Zero and negative sky values remain valid pixels.
        data[~mask] = np.nan
        originals[key] = data.copy()
        paths[key] = _write(tmp_path / f"{key}.fits", data, _output_wcs().to_header())
    expected = _brute_valid_rectangle(np.logical_and.reduce(list(masks.values())))
    result = _crop_final_channels(paths, minimum_retained_fraction=0.25, max_memory_bytes=12 * 16 * 2)
    area, top, left, bottom, right = expected
    assert result["bounds"] == dict(top=top, left=left, bottom=bottom, right=right)
    assert result["retainedPixels"] == area
    assert result["invalidPixelsAfterCrop"] == dict.fromkeys(paths, 0)
    for key, path in paths.items():
        data = fits.getdata(path)
        assert np.isfinite(data).all()
        np.testing.assert_array_equal(data, originals[key][top:bottom, left:right])
        assert np.any(data == 0)


@pytest.mark.parametrize("sip", [False, True])
def test_final_crop_preserves_tan_and_sip_world_coordinates(tmp_path: Path, sip: bool) -> None:
    celestial = _output_wcs(crpix=(22.3, 18.7))
    if sip:
        a, b = np.zeros((4, 4)), np.zeros((4, 4))
        a[2, 0], a[1, 1], b[0, 2], b[2, 1] = 2e-4, 1e-5, -3e-4, 1e-7
        celestial.sip = Sip(a, b, None, None, celestial.wcs.crpix)
        celestial.wcs.ctype = ["RA---TAN-SIP", "DEC--TAN-SIP"]
    data = np.arange(40 * 50, dtype=np.float32).reshape(40, 50)
    data[:3] = np.nan
    data[:, :4] = np.nan
    data[-2:] = np.nan
    data[:, -5:] = np.nan
    path = _write(tmp_path / "R.fits", data, celestial.to_header(relax=True))
    result = _crop_final_channels({"r": path}, minimum_retained_fraction=0.5, max_memory_bytes=8192)
    assert result["bounds"] == dict(top=3, left=4, bottom=38, right=45)
    with fits.open(path, checksum=True) as hdul:
        assert hdul[0].verify_checksum() == 1
        assert hdul[0].verify_datasum() == 1
        final_wcs = WCS(hdul[0].header)
        np.testing.assert_array_equal(hdul[0].data, data[3:38, 4:45])
        np.testing.assert_allclose(final_wcs.wcs.crpix, celestial.wcs.crpix - [4, 3])
        if sip:
            np.testing.assert_array_equal(final_wcs.sip.a, celestial.sip.a)
            np.testing.assert_array_equal(final_wcs.sip.b, celestial.sip.b)
            np.testing.assert_allclose(final_wcs.sip.crpix, celestial.sip.crpix - [4, 3])
        points = np.random.default_rng(17).uniform([0, 0], [40, 34], size=(100, 2))
        np.testing.assert_allclose(
            final_wcs.all_pix2world(points, 0),
            celestial.all_pix2world(points + [4, 3], 0), rtol=0, atol=1e-11,
        )


def test_final_crop_retained_fraction_guard_does_not_modify_channels(tmp_path: Path) -> None:
    paths = {}
    before = {}
    for key in ("r", "l"):
        data = np.ones((10, 12), dtype=np.float32)
        if key == "l":
            data[:, :8] = np.nan
        path = _write(tmp_path / f"{key}.fits", data, _output_wcs().to_header())
        paths[key], before[key] = path, path.read_bytes()
    with pytest.raises(ProjectE2EError) as captured:
        _crop_final_channels(paths, minimum_retained_fraction=0.5, max_memory_bytes=8192)
    assert captured.value.code == "FINAL_AUTOCROP_TOO_SMALL"
    assert all(path.read_bytes() == before[key] for key, path in paths.items())


@pytest.mark.parametrize(("enabled", "luminance"), [(True, "L"), (True, "superL"), (False, "L")])
def test_project_publishes_the_super_luminance_of_its_broadband_channels(tmp_path: Path, enabled: bool, luminance: str) -> None:
    """The super luminance of the channels is published beside them with
    the reference's WCS and a preview unless the recipe turns it off; it is
    the LRGB luminance only when the recipe asks for it."""

    inventory, base = _single_target_project(tmp_path, ("R", "G", "B", "L"))
    base = replace(base, super_luminance=enabled, color_luminance=luminance)
    result = run_project_e2e(
        ProjectE2ERequest(inventory, base, base.output_directory),
        solver_backends=(ManagedCopySolver(),),
        panel_runner=FakePanelRunner(master_shape=(480, 480), stars=True),
        reproject_provider=FakeReproject().provider(),
    )
    assert result.success is True, result.code
    output = Path(result.output_directory)
    receipt = json.loads(Path(result.receipt_path).read_text(encoding="utf-8"))
    record = receipt["execution"]["superLuminance"]
    if not enabled:
        assert record["status"] == "DISABLED" and receipt["finalProducts"]["superLuminance"] is False
        assert not (output / "SuperL.fits").exists() and not (output / "previews" / "SuperL.png").exists()
        assert receipt["execution"]["color"]["luminanceSource"] == "L"
        return
    assert record["status"] == "CREATED" and record["referenceFilter"] == "L"
    assert sorted(record["channels"]) == ["b", "g", "l", "r"]
    assert all(entry["included"] for entry in record["channels"].values())
    assert record["effectiveGain"] > 1.1
    super_luminance = output / "SuperL.fits"
    header = fits.getheader(super_luminance)
    assert header["FILTER"] == "SuperL" and header["OAFSLCH"] == "L,R,G,B"
    assert header["CRVAL1"] == fits.getheader(output / "L.fits")["CRVAL1"]
    assert (output / "previews" / "SuperL.png").is_file()
    assert str(super_luminance) in result.product_paths and "SuperL" not in result.mono_filters
    assert receipt["finalProducts"]["superLuminance"] is True
    artifact = next(item for item in receipt["finalProducts"]["guiArtifacts"] if item.get("filter") == "SuperL")
    assert artifact["kind"] == "SOLVED_MONO_FITS" and artifact["finalGate"]["status"] == "PASS"
    assert artifact["astrometryProvenance"]["referenceFilter"] == "L"
    assert artifact["sha256"] == record["sha256"] == "sha256:" + hashlib.sha256(super_luminance.read_bytes()).hexdigest()
    assert audit_published_digests(output)[1] == []
    color = receipt["execution"]["color"]
    assert color["status"] == "SOLVED_LRGB" and color["luminanceRequested"] == luminance
    assert color["luminanceSource"] == ("SuperL" if luminance == "superL" else "L")
    inputs = json.loads((output / color["receipt"]).read_text(encoding="utf-8"))["inputs"]
    assert Path(inputs[-1]["path"]).name == ("SuperL.fits" if luminance == "superL" else "L.fits")


def test_project_crops_final_alignment_edges_before_rgb_and_gui_hashes(tmp_path: Path) -> None:
    inventory, base = _single_target_project(tmp_path, ("R", "G", "B", "L"))
    result = run_project_e2e(
        ProjectE2ERequest(inventory, base, base.output_directory),
        solver_backends=(ManagedCopySolver(),),
        panel_runner=FakePanelRunner(sip=True, invalid_corner_filter="G", master_shape=(10, 10)),
        reproject_provider=FakeReproject().provider(),
    )
    assert result.success is True
    receipt = json.loads(Path(result.receipt_path).read_text())
    crop = receipt["execution"]["finalCrop"]
    assert crop["applied"] is True
    assert crop["bounds"] == dict(top=1, left=0, bottom=10, right=10)
    assert crop["outputImageShape"] == [9, 10]
    assert crop["invalidPixelsBeforeCrop"] == dict(b=0, g=1, l=0, r=0)
    wcs_hashes = set()
    artifacts = [item for item in receipt["finalProducts"]["guiArtifacts"]
                 if item["kind"] in {"SOLVED_MONO_FITS", "LINEAR_RGB_FITS"}]
    assert len(artifacts) == 5
    for artifact in artifacts:
        path = Path(result.output_directory) / artifact["path"]
        assert artifact["sha256"] == "sha256:" + hashlib.sha256(path.read_bytes()).hexdigest()
        assert artifact["astrometry"]["imageShape"] == [9, 10]
        assert artifact["astrometryProvenance"]["type"] == "PROPAGATED_VERIFIED"
        wcs_hashes.add(artifact["astrometry"]["wcsSha256"])
        with fits.open(path) as hdul:
            assert hdul[0].data.shape[-2:] == (9, 10)
            assert np.isfinite(hdul[0].data).all()
    assert len(wcs_hashes) == 1
    for alignment in receipt["execution"]["alignment"].values():
        path = Path(result.output_directory) / alignment["output"]["path"].removeprefix("artifact/")
        assert alignment["output"]["sha256"] == "sha256:" + hashlib.sha256(path.read_bytes()).hexdigest()


def test_an_unlabelled_mosaic_is_split_into_panels_by_where_its_lights_point(tmp_path: Path) -> None:
    def light(name: str, ra: float, dec: float, *, pointing: bool = True) -> None:
        header = _science_header("M31", "L")
        header["FOCALLEN"] = 400.0
        header["XPIXSZ"] = 3.76  # 1.94 arcsec per pixel: a 64 px field is 2.1 arcmin
        if pointing:
            header["RA"] = ra
            header["DEC"] = dec
        _write(tmp_path / "input" / "M31" / f"{name}.fits", np.full((64, 64), 100, dtype=np.uint16), header)

    # Two pointings 1.6 arcmin apart (0.75 field), each dithered by seconds.
    for index in range(3):
        light(f"east-{index}", 10.70 + 0.0003 * index, 41.27)
        light(f"west-{index}", 10.70 - 0.0355, 41.27 + 0.0002 * index)
    layout = classify_project_layout(inventory_project([tmp_path / "input"]))
    assert layout.is_mosaic and len(layout.target_keys) == 2
    assert {panel.target for panel in layout.panels} == {"M31 PANEL 1", "M31 PANEL 2"}
    assert all(len(panel.light_files) == 3 for panel in layout.panels)
    by_target = {panel.target: {Path(path).name.split("-")[0] for path in panel.light_files} for panel in layout.panels}
    assert sorted(map(sorted, by_target.values())) == [["east"], ["west"]]

    # A single field's dithers stay one target, and a Light without a
    # pointing keeps the labels as they are.
    single = tmp_path / "single"
    for index in range(3):
        header = _science_header("NGC7331", "L")
        header["FOCALLEN"], header["XPIXSZ"] = 400.0, 3.76
        header["RA"], header["DEC"] = 339.27 + 0.001 * index, 34.41
        _write(single / "input" / f"light-{index}.fits", np.full((64, 64), 100, dtype=np.uint16), header)
    assert not classify_project_layout(inventory_project([single / "input"])).is_mosaic


def test_stable_project_publishes_verified_comparisons_and_preserves_ordinary_products(tmp_path: Path) -> None:
    from ufwbpp.stacking.proper_coaddition import ProperCoadditionParameters
    from ufwbpp.workflows.products import _promote_proper_coadds

    inventory, base = _single_target_project(tmp_path, ("R", "G", "B", "L"))
    options = ProperCoadditionParameters(enabled=True, mode="stable")
    base = replace(base, pipeline_parameters=replace(base.pipeline_parameters, proper_coaddition=options))
    runner = FakePanelRunner(master_shape=(480, 480), stars=True)

    def panels(request, **kwargs):
        result = yield from runner(request, **kwargs)
        root = Path(result.output_directory)
        receipt = json.loads(Path(result.receipt_path).read_text(encoding="utf-8"))
        solved = {fits.getheader(path)["FILTER"]: Path(path) for path in result.product_paths}
        extra = {}
        for name, source in solved.items():
            path = root / f"{name}_stable.fits"
            header = fits.Header({"FILTER": name, "OAFPCOAD": options.algorithm_id})
            fits.writeto(path, fits.getdata(source) + 3.0, header)
            extra[name] = str(path)
        _, records = _promote_proper_coadds(proper_paths=extra, options=options, solved_products=solved,
                                            products_dir=root / "products", staging=root)
        receipt["integration"] = {"properCoaddition": {"status": "PUBLISHED", "algorithm": options.algorithm_id, "filters": records}}
        Path(result.receipt_path).write_text(json.dumps(receipt), encoding="utf-8")
        return result

    result = run_project_e2e(
        ProjectE2ERequest(inventory, base, base.output_directory),
        solver_backends=(ManagedCopySolver(),), panel_runner=panels,
        reproject_provider=FakeReproject().provider(),
    )
    assert result.success, (result.code, result.message)
    root = Path(result.output_directory)
    receipt = json.loads(Path(result.receipt_path).read_text(encoding="utf-8"))
    assert receipt["execution"]["stable"]["superLuminance"]["status"] == "CREATED"
    artifacts = {a["relativePath"]: a for a in receipt["finalProducts"]["guiArtifacts"]}
    for name in ("L", "R", "G", "B", "SuperL"):
        for prefix, variant in (("", None), ("Stable/", "stable")):
            image = artifacts[f"{prefix}{name}.fits"]
            preview = artifacts[f"{prefix}previews/{name}.png"]
            assert image.get("variant") == preview.get("variant") == variant
            assert image["filter"] == preview["filter"] == name
        master = root / f"{name}.fits"
        companion = root / "Stable" / master.name
        assert fits.getheader(companion)["OAFPCOAD"] == options.algorithm_id
        assert fits.getheader(companion)["CRVAL1"] == fits.getheader(master)["CRVAL1"]
        assert "OAFPCOAD" not in fits.getheader(master)
        if name != "SuperL":
            np.testing.assert_allclose(fits.getdata(companion), fits.getdata(master) + 3.0)
