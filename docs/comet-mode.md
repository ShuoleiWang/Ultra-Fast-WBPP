# Comet mode (experimental)

One switch turns a night of comet Lights into a finished picture. The project starts from the same Lights and calibrations as an ordinary single-field project and adds, per observing session:

- the comet found and tracked without any marks;
- a **comet layer** without stars and a **star layer** without the comet, each linear and per filter;
- `Picture.png`: both layers put back together, stars sharp and comet sharp, on a neutral sky.

Everything runs locally in the engine. It uses no PixInsight installation, no StarXTerminator, no model weights and no online ephemeris. The usual [plate solver and managed indexes](recipes/offline-solver-catalogs.md) are still needed for the stellar masters. Use one target, monochrome FITS Lights through separate filters, automatic screening and Standard stacking. CFA cameras, explicit panels, drizzle, additional coadds and manual selection are refused.

## Desktop

1. Import Lights and calibration frames or masters.
2. Enable **Track a comet (experimental)** near **Stacking output** and start processing into a new output.

The result page shows the picture first, then the comet layer, the star layer and the ordinary masters. Optionally choose 2–8 extra time slices before starting.

**Locate the comet manually** is closed by default and is only needed when the automatic search fails (`COMET_NOT_FOUND`, `COMET_TRACK_UNCERTAIN`, `COMET_LOCK_LOST`): the failure card offers **Mark the comet**, which opens the two anchor frames of each session. Click the central condensation in each; the arrow keys move one native pixel, Shift and an arrow twelve. The picker shows the raw array in storage order.

A new session begins at a change in the SESSION grouping keyword, a local observing-night boundary when DATE-LOC is present, or a gap greater than 90 minutes. UTC midnight alone does not cut a continuous run. A comet that moved between nights gets one picture per night.

## CLI

```json
{
  "selection": {"policy": "unattended-v2"},
  "comet": {"enabled": true}
}
```

Use `ultra-fast-wbpp run-project --recipe recipe.json --output /path/to/new-result /path/to/lights /path/to/calibration`. Omitting the block or setting `{"enabled": false}` restores the ordinary recipe, and the stellar masters of a comet run are the ordinary run's masters bit for bit.

Optional fields: `slices` (2–8 extra time windows), `gapMinutes` (session gap, default 90) and `anchors`, two per session, as the manual override:

```json
"anchors": [
  {"sourceSha256": "sha256:aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa", "x": 1040.5, "y": 712.0},
  {"sourceSha256": "sha256:bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb", "x": 912.5, "y": 795.0}
]
```

`ultra-fast-wbpp comet-plan /path/to/lights --images` lists each session's frames with their content digests for that purpose. The origin is the centre of the first FITS array pixel, X the column and Y the row.

## Finding and tracking the comet

`comet-stellar-track-v1` works on the star-registered frames of a session.

1. **Find.** The frames are binned to 1600 px on the long edge, freed of a quadratic sky and put on one stellar flux scale. The mean of the first third (without each pixel's extremes) is subtracted from that of the last third: stars cancel, the comet leaves one negative and one positive blob. The pair must exceed 8σ, lie at least 10 px apart and be unique; otherwise the run stops with `COMET_NOT_FOUND` and asks for two marks.
2. **Measure.** In every frame the nucleus is measured near its predicted position, after the median of same-filter frames whose nucleus lies elsewhere has removed the field stars, by a Gaussian-weighted centroid whose width follows the core.
3. **Fit.** One velocity with a constant offset per filter (the nucleus's position inside a passband depends on atmospheric dispersion and the coma's colour); a quadratic term needs eight measurements and a 10 % better leave-one-out RMS. The frame with the worst held-out residual leaves the fit while that exceeds max(3 × robust RMS, 1.5 px) and its filter keeps three frames; it is still shifted along the track. The fit is refused for under two pixels of motion, a residual above three pixels or a held-out RMS above two.

Times are DATE-AVG, falling back to DATE-OBS plus half the exposure, in UTC. The fitted displacement composes with each frame's stellar transform before a single resampling of the calibrated input.

## Star and comet separation

After the aligned products, `comet-separation-v1` splits the full window of each session into a comet layer and a star layer. It works on the same normalised frames the integrator reads, each resampled once onto the stellar grid and once onto the comet grid. Per-pixel weight grids are not used; frame weights are the integration's.

1. A first comet model per filter is the weighted κ = 3 (MAD) clipped mean of the comet-grid frames, the median for five frames or fewer.
2. Three passes follow. The star stack of each filter is the clipped mean of every stellar-grid frame minus the comet model moved to that frame's head position, without the 25 px round the head. One source list serves every filter: the inverse-variance sum of the high-passed star stacks (≈ 44 px background), filtered with a Gaussian of the stellar PSF, gives seeds ≥ 4.5σ and footprints ≥ 1.5σ dilated by half a FWHM. Each star layer is its star stack minus a ring background (3–8 px outside the footprint), feathered over 4 px and exactly zero elsewhere. Within max(150 px, 10 FWHM) of the head's track a source stays only if it is point-like and, with two or more filters, peaks ≥ 4σ in the reddest filter; coma lumps have no red counterpart. Narrower-than-stellar sources (hot-pixel residue) are dropped. The comet model is then the clipped mean of the comet-grid frames minus the star layer, with the footprints (dilated 2 px) masked except within 30 px of the head. The mask is frozen after the second pass.
3. After the first pass every frame gets a scale from its comet aperture sum (r < 120 px including the core, sky from the 300–350 px annulus outside a ±25° tail wedge) and loses a robust plane fitted to its residual on 64 px block medians. A scale outside 0.8–1.25 sets the frame's weight to zero. Straight features above 3σ in the 8×-binned residual (a NumPy Hough transform; a line counts when its hits form a run of at least 200 px, so a trail that crosses only a corner is found) are masked ±10 px in that frame unless they lie along the tail through the head.

Four gates decide, per session: the last pass changes the comet model by less than 0.05σ; comet layer plus star layer stays within 1% of the plain star-aligned stack in ten 200 px boxes (round the head and on the brightest stars); the comet model's aperture flux at r = 30 and 100 px stays within 2% of the frames' median; the star layer keeps ≥ 98% of the plain stack's aperture flux on up to 50 bright isolated stars. The head must lie at least 360 px inside the frame.

| Product | Meaning |
| --- | --- |
| `Comet/CometOnly/<filter>.fits` | Comet layer on the comet grid, same crop as `Comet/<filter>.fits`, `OAFCSEP=comet-separation-v1`. |
| `Comet/StarsOnly/<filter>.fits` | Star layer on the stellar reference grid, the same crop rectangle. Zero outside the stars. |
| `Comet/separation.json` | Status, gate numbers, per-pass source counts and convergence, per-frame scales, planes and masked trails, stage timings. |
| `Comet/Picture.png`, `Picture16.png` | Colour rendering of both layers when the picture module is present. |

`track.json` lists these files under `additionalFiles`, relative to `Comet/`. When a gate fails, only `separation.json` is written and the aligned products remain; unseparated data are never labelled as separated.

## The picture

`render_comet_picture` builds `Picture.png` (8-bit) and `Picture16.png` from the two layers. Nothing is painted, and no star is removed or added.

1. **Sky.** Per filter, a plane plus a radial term fitted outside the comet (the region is found in the data, with its tail wedge), then a smooth surface of the masked 64 px block medians.
2. **Colour.** The median bright field star is neutral. Every star footprint takes one colour from its core sums, so a star's colour does not change with radius where the filters' seeing differs; colours are limited to the range of the well-measured stars, and a faint star's noisy colour is drawn towards the median.
3. **Composite.** The star layer goes onto the comet layer at the head's position for the reference epoch, so stars and comet are both sharp. In the sky the comet layer under each footprint is its local smooth, because the star layer carries the sky noise there; round a bright star the smooth part is taken from farther out, since a few tenths of an ADU there would show as a rim. Where the comet stands clear of the smoothed sky noise nothing is replaced: a smooth of a steep coma would show as a disc round the star.
4. **Noise.** The comet's luminance (a noise-weighted mean of the channels) is smoothed by its S/N: 0.32 σ of the stellar PSF where the signal is 24 times the pixel noise, 1.0 σ where it is four times or less; its colour differences are smoothed three times as far at low S/N and fade out where the comet does not stand clear of the noise at that scale, so the sky's noise is neutral. A star is the larger of its sharp and its smooth image, so its core stays sharp, its wings carry no more noise than the sky and its profile cannot dip: blending the two by a local weight draws a dark ring.
5. **Tail.** The star-free comet layer's structure between 8 and 40 px, relative to its smooth level, is multiplied by 2.5 where that level is at least 15 times the noise at the 8 px scale and more than 250 px from the head (full effect from 50 times and 600 px); the factor stays within 1/1.6–1.6. One global curve alone leaves a streamer of 1 ADU at about 0.01 display units. The head's steep profile and the tail's noisy edge are not touched.
6. **Curve.** One global asinh curve on the brightest channel of each pixel, so every pixel keeps its channel ratios and no channel reaches the ceiling before the nucleus: sky 0.10, nucleus 0.95, sky noise 0.016 in display units. A curve scaled on the mean pins the strongest channel across the inner coma and draws a flat disc with a white core.

The picture's own checks are stored in `separation.json` under `picture`: sky level and flatness per channel, the head's profile (monotonic, no flat run, no pixel above the nucleus), tail contrast at four distances, kept channel ratios, star colours from core to wing, and the noise round faint stars against the sky. The picture is a rendering for viewing; measure on the linear layers.

## Products and checks

For several sessions, each session gets its own `Session-01`, `Session-02` … directory, and the project succeeds only if every session does. A failed stellar solve still blocks publication. The comet products carry `OAFWCS=UNSOLVED`: a stellar WCS does not describe a moving grid.

| Product | Meaning |
| --- | --- |
| Ordinary masters at the session root | The stellar workflow and its verified WCS; RGB where the standard workflow makes it. |
| `Comet/Picture.png`, `Comet/Picture16.png` | The finished picture, 8 and 16 bit. Only when the separation passed. |
| `Comet/CometOnly/<filter>.fits` | Linear comet layer on the comet grid, `OAFCSEP=comet-separation-v1`. |
| `Comet/StarsOnly/<filter>.fits` | Linear star layer on the stellar reference grid, same crop. Zero outside the stars. |
| `Comet/separation.json` | Status, gate numbers, per-pass convergence, per-frame scales, masked trails, timings. |
| `Comet/<filter>.fits` | The plain comet-aligned stack (stars trailed), with `*.accepted.fits`, `*.rejected.fits`, `*.coverage.fits` and an inspection PNG. |
| `Comet/T01/`, `Comet/T02/` … | Chronological plain stacks on the same moving grid, when slices were asked for. |
| `Comet/track.json` | How the comet was found (`anchorSource`), every frame's measured and fitted position, residuals, frames left out of the fit, weights, window membership. Positions are zero-based stellar reference pixels; `CMTX0`/`CMTY0` in FITS are one-based on the cropped grid. |

When a separation gate fails, only `separation.json` and the plain comet-aligned stacks are published: unseparated data are never labelled as separated, and no picture is made.

## Scope of validation

Measured on two sessions of one comet (C/2025 R3, 26 and 32 mono Lights of 30 s through R, G and B, altitude 11–19° in dawn twilight, stellar FWHM 5″ and 7–8″), plus synthetic moving-source tests. See the [validation matrix](validation-matrix.md).

Known limits:

- Monochrome cameras with separate filters only. CFA Lights are refused.
- The automatic screening still judges frames by their stars: at low altitude in twilight it can leave out frames that would serve the comet (here 3 of 26 frames in one session, all B, and 9 of 32 in the other: 4 R, 3 G and 2 B).
- Separation needs the comet to move by several stellar FWHM during the session, and its head at least 360 px inside the frame. A star that sits on the inner coma in every frame cannot be told from the coma.
- Frames are resampled twice for the separation (stellar grid, then comet grid). The plain comet-aligned stack remains the single-resampling product.
- A tail that changes during the session is blurred by any stack; compare the time slices.
- Weak or saturated nuclei, crowded Milky Way fields and several comets in one field are not validated.
