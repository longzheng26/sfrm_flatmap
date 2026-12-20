# sfrm_flatmap — re-project swung-out Bruker frames onto a flat, beam-centred detector

**A standalone script.** One file, `sfrm_flatmap.py`, numpy only (scipy is used
for `--interp cubic` if it happens to be installed).  It does **not** import
DIALS, dxtbx or `sfrm2imosflm.py`, and nothing needs to be installed — run it
with any Python that has numpy.

```bash
python sfrm_flatmap.py selftest                 # prove it works (6/6)
python sfrm_flatmap.py mksynth --out demo       # make a synthetic swung run
python sfrm_flatmap.py info    'demo/*.sfrm'    # what the geometry says
python sfrm_flatmap.py transform 'demo/*.sfrm' -o demo/flat
python sfrm_flatmap.py verify  demo/flat/synth_0001_flat.sfrm
```

---

## The problem

On a Bruker D8 the detector arm can be swung out by an angle 2θ about an axis
parallel to ω.  Two consequences:

* the detector plane is **tilted** by 2θ, and
* the direct beam no longer lands where Bruker says it does.  The `CENTER`
  card holds the beam position **at 2θ = 0**, so the beam actually strikes the
  panel at

  ```
  col_beam = col₀ + D·tan(2θ)/pixel        row_beam = row₀
  ```

  where `D` is the *perpendicular* sample–detector distance (`DISTANC`), not
  the slant path `D/cos(2θ)`.

So the beam shadow sits off to one side, the resolution limit is asymmetric
across the frame, and every downstream program needs a workaround (MOSFLM wants
`+2θ`, a reversed spindle, `OMEGA=90`, `INVERT X=TRUE`).

## What the script does

It resamples each frame onto a **virtual flat detector** perpendicular to the
beam, with the beam at the centre of the image.

The mapping is the exact **central projection between the two planes**: every
ray leaving the sample crosses *both* panels, so

```
flat pixel  ⇄  tilted pixel
```

is a one-to-one (bijective) correspondence — no ray is created, destroyed or
approximated.  For each output pixel the script

1. takes the ray from the sample through that pixel of the flat panel,
2. intersects it with the tilted (“2θ”) panel,
3. converts the hit point to real pixel coordinates and interpolates.

Because the map is defined ray by ray, **scattering angles are preserved
exactly**: a reflection recorded at 2θ_scat on the tilted panel lands where a
flat detector would have put it.  The beam ray maps to the beam pixel, so the
**beam shadow ends up centred** — that is the acceptance test, and it is what
`verify` checks.

### What the transformation depends on — and nothing else

The panel is *defined* as the untilted panel **rotated about the omega axis by
2θ** (Rodrigues rotation, `rotation_about()` in the source).  That is the whole
geometry:

```python
R      = rotation_about(omega_axis, two_theta)
n      = R @ z_hat        # panel normal
e_u    = R @ x_hat        # fast / column axis
e_v    = R @ y_hat        # slow / row axis
origin = R @ origin_untilted
```

so the only inputs are

| input | where it comes from | kind |
|---|---|---|
| omega axis | `--omega-axis` (default: parallel to the rows, the Bruker D8 convention) | **geometry** |
| 2θ | `ANGLES[0]`, wrapped, × `--two-theta-sign`, + DETPAR yaw | **geometry** |
| D | `DISTANC[0]`, perpendicular distance | calibration |
| beam at 2θ = 0 | `CENTER` | calibration |
| pixel size, image size | `DETTYPE`, `NROWS`/`NCOLS` | calibration |

Nothing else enters.  In particular the swing *direction* is not a free
parameter: it follows from the omega axis.  With the omega axis parallel to the
rows the beam swings along the columns; with it parallel to the columns the beam
swings along the rows (`--omega-axis column`).  Flipping `--two-theta-sign`
flips the displacement and nothing else — there is a test for exactly that
(`test_omega_axis_selects_the_swing_direction`).

`test_rotation_matches_closed_form` checks the rotation against the analytic
result (`beam = col₀ + D·tan(2θ)/pixel`, slant path `D/cos 2θ`) to 1e-9.

### Properties worth knowing

| property | status |
|---|---|
| one-to-one mapping | yes — central projection, verified by a round-trip test to 1e-7 px |
| same image size, same pixel size | yes — no binning, no resolution loss |
| beam centred | yes — exact by construction; `verify` confirms the shadow lands within ~1 px |
| scattering angles preserved | yes — ray-based, so 2θ_scat is unchanged |
| **intensities need no rescaling** | yes — see below |
| resolution | unchanged in principle; bilinear interpolation smooths slightly (use `--interp nearest` for none, `--interp cubic` for sharper edges) |

**Why intensities are safe.**  The solid angle subtended by one pixel at the
sample is `dΩ = dA·cos α / r²`.  Both panels see the *same bundle of rays* for
each pixel, and `dΩ` depends only on the ray directions — not on which surface
you place them on.  So `Ω_tilted/Ω_flat ≡ 1` and the counts per pixel carry
over unchanged.  `sfrm_flatmap.py selftest` pins this identity down
(`test_solid_angle_is_preserved`, deviation < 1e-6); an earlier version of this
tool offered a Jacobian correction, which turned out to be provably a no-op.

## Output geometry

The written `.sfrm` header is rewritten to describe the new detector, so the
result behaves like an ordinary untilted run:

| card | before | after |
|---|---|---|
| `ANGLES`/`ENDING` (2θ) | e.g. `+12.0` | `0.0` |
| `CENTER` | beam at 2θ = 0 | the centred beam pixel |
| `DISTANC` | `D` | `D_v` (the virtual distance) |
| `DETPAR` | as recorded | zeroed (the swing is removed) |
| `MINIMUM`/`MAXIMUM`/`NCOUNTS` | as recorded | recomputed |

Everything else (pixel size, image size, ω/φ/χ, exposure, detector type,
`NPIXELB`, …) is carried over.  The output is plain 16-bit (or 32-bit if the
data does not fit) with no overflow tables and no baseline.

### Feeding it back into your pipelines

* **MOSFLM/iMosflm** — run your existing `sfrm2imosflm.py` on the *output*.
  Since the output has 2θ = 0 and a centred `CENTER`, the converter produces a
  `.img` with `TWOTHETA = 0` and a centred beam; no flags, no reversed spindle.
* **DIALS** — `dials.import` the output directory.  The detector is then a
  plain untilted panel, so none of the two-theta machinery is needed.

---

## Commands

### `signcheck` — decide the sign *before* transforming

**This is the step that matters.**  A beam centre that is a few pixels out is
harmless: every integration package refines it.  A 2θ with the wrong *sign* is
not — nothing downstream can recover it, because the software has no way to know
and will happily integrate a wrong geometry.  The one observable that pins the
sign down is the beam shadow: it sits where the beam actually lands, i.e. at
`col₀ ± D·tan(2θ)/pixel`.

```bash
$ python sfrm_flatmap.py signcheck run_0001.sfrm
  2theta (header)   : +12.0000 deg   D = 100.000 mm   pixel = 0.1000 mm
  beam at 2theta=0  : col 200.00, row 256.00
  swing displacement: +/-212.56 px
  beam shadow found  : col 412.55, row 256.00  (10.0 sigma below background)

  omega axis  2theta sign  predicted beam          dip/sigma  peak/sigma  dist to shadow
  row         +1          col  412.56 row  256.00        7.7       110.7         0.01 px
  row         -1          col  -12.56 row  256.00        0.0         0.0       425.11 px
  column      +1          col  200.00 row  468.56        0.0         0.0       300.60 px
  column      -1          col  200.00 row   43.44        0.0         0.0       300.60 px

  -> choose omega axis 'row' with 2theta sign +1  (closest to the observed beam shadow)
     implied 2theta from the shadow: +11.9997 deg  (header +12.0000, difference 0.0003 deg)

  use it like:
    python sfrm_flatmap.py transform 'run_0001.sfrm' -o flat/ --two-theta-sign +1
```

It searches the frame for the beamstop shadow (blind — no beam position
assumed), then scores all four candidates (omega axis × sign).  The winner is
the one whose predicted beam lands on the observed shadow; the runner-up is
hundreds of pixels away, so the choice is never marginal.

Two useful by-products:

* **the implied 2θ** — converting the observed shadow offset back through
  `atan(Δ·pixel/D)` gives an independent check on the *magnitude* of 2θ and on
  `DISTANC`/`CENTER`.  A difference over 0.5° raises a warning.
* **the local contrast** (`dip`/`peak` in noise sigma) at each candidate, which
  still ranks correctly when no beamstop shadow is visible.

Options: `--max-frames N` (test several frames), `--block` (shadow search
granularity), `--beamstop-mm` (expected shadow radius, sets the scoring window).

If you transform with the wrong sign anyway, `verify` will tell you: on the
synthetic demo the wrong sign leaves the shadow **32.5 px** off centre.

### `info` — what the geometry says

```
$ python sfrm_flatmap.py info run_0001.sfrm
  file              : run_0001.sfrm
  detector / model  : ADSC_S10 / D8 GONIOMETER
  image             : 1024 rows x 1024 cols, 0.1000 mm/px
  wavelength        : 0.97960 A
  distance (perp.)  : 100.000 mm
  2theta            : +12.0000 raw -> +12.0000 wrapped -> +12.0000 used
  beam at 2theta=0  : col 512.000, row 512.000
  swing shift       : +21.2557 mm (+212.557 px)
  beam on panel     : col 724.557, row 512.000
  slant beam path   : 102.2341 mm  (D/cos2theta)
  scan              : AXIS=2 (OMEGA) start +0.000 step +1.000
  beam on detector  : yes
  -> flat re-projection will move the beam to the image centre and set 2theta = 0
```

Add `--two-theta-sign -1` if your instrument's sign convention differs, and
leave out `--no-pixels` to also verify the Bruker `MINIMUM`/`MAXIMUM`/`NCOUNTS`
checksums (the acid test that the pixel decoding is right).

`--omega-axis row|column` selects which detector axis the omega (swing) axis is
parallel to — `row` is the Bruker D8 default (the beam swings along the
columns).  Run `signcheck` first; it tells you which one your data supports.

### `transform` — do the work

```bash
python sfrm_flatmap.py transform 'run_####.sfrm' -o flat/ --write-mask
```

| option | default | meaning |
|---|---|---|
| `-o/--out-dir` | *(required)* | output directory |
| `--suffix` | `_flat` | appended to the output stem |
| `--interp` | `linear` | `linear` (bilinear), `nearest` (no smoothing), `cubic` (needs scipy) |
| `--virtual-distance` | `perpendicular` | `perpendicular` (D_v = D) or `slant` (D_v = D/cos2θ) |
| `--vdist` | – | explicit virtual distance in mm (overrides the choice) |
| `--beam-col/--beam-row` | image centre | where the beam should land in the output |
| `--fill` | `0.0` | value for output pixels with no source data |
| `--two-theta-sign` | `1.0` | multiply the header 2θ by ±1 |
| `--omega-axis` | `row` | swing axis parallel to the rows (`row`, Bruker default) or the columns |
| `--no-detpar-yaw` | off | do not fold DETPAR yaw into 2θ |
| `--band` | `512` | row-band size (memory control for big frames) |
| `--format` | `img` | output format: ADSC SMV (`.img`, default) or Bruker SIMX (`.sfrm`) |
| `--jacobian` | `none` | see *Photometric neutrality and `--jacobian`* below |
| `--write-mask` | off | also save `<stem>_mask.npy` of pixels with real data |
| `--quiet` | off | print one line per frame |

The report tells you the coverage — the fraction of output pixels that actually
got data from the tilted panel:

```
  sim_0030.sfrm -> sim_0030_flat.sfrm
    2theta          : +12.0000 -> +0.0000 deg
    distance        : 100.000 -> 100.000 mm  (slant path was 102.234)
    beam            : col 724.56, row 512.00  ->  col 511.50, row 511.50  (centred)
    coverage        : 74.81% of output pixels have data from the tilted panel
    interpolation   : linear
    intensities     : unchanged (the map preserves solid angle per pixel)
```

A 1024² frame takes ~0.15 s.

#### Photometric neutrality and `--jacobian`

The reprojection is a **central projection from the sample**: every ray leaves
the sample once and is intercepted by exactly one pixel on *each* panel.  The
solid angle a pixel subtends is a property of its **ray bundle**, not of the
surface it lands on, so for any two surfaces viewing the same bundle

```
Omega_tilted(pixel) = dA_t cos(alpha_t) / r_t^2  =  dOmega  =  dA_f cos(alpha_f) / r_f^2 = Omega_flat(pixel)
```

The tilted-vs-flat pixel-area Jacobian is therefore **identically 1** — the
selftest pins it (`solid_angle_is_preserved`, to 1e-6), and the transform
report line `intensities : unchanged (the map preserves solid angle per pixel)`
is that identity, not a claim about convenience.  Resampled counts already
equal what a flat detector at D_v would have recorded; **no rescaling is
needed and `--jacobian` never multiplies by a tilted/flat ratio.**

What *does* vary across the image is the per-pixel solid angle itself:

```
Omega_flat(col, row) = px^2 * P_z / r^3        (P = sample->pixel vector, flat normal = z)
```

so a uniformly scattering crystal still shows a geometric brightness ramp
(large Omega near the beam axis, smaller at the field edges).  `--jacobian
apply` divides the resampled counts by that field —
`I = C / Omega_flat`, times one global constant so medians stay on the counts
scale — turning counts-per-pixel into **flux per solid angle**, which is what
radial profiles, intensity comparisons and structure-factor work want.  The
new selftest (`jacobian_apply_flag`) checks the applied output equals
`none / Omega_flat * K` exactly (to u2 rounding) and that the flag is not a
no-op.

### `verify` — did the beam really end up centred?

```
$ python sfrm_flatmap.py verify flat/synth_0001_flat.sfrm
  2theta in header : +0.0000 deg
  CENTER           : col 255.500, row 255.500
  DISTANC          : 100.000 mm
  dark pixels      : 10470 (saved mask)  centroid col 254.81, row 255.50
  shadow vs CENTER : 0.69 px
```

It looks for the beamstop shadow and compares its centroid with `CENTER`.  If
`--write-mask` was used the saved mask bounds the search; otherwise a window
around `CENTER` is used (the fill value is usually 0 as well, and a global
darkest-pixel search would be dragged towards the filled region).

### `mksynth` — try it without data

Writes a synthetic swung-out run (beamstop shadow + a few spots at known
scattering angles, ω advanced in the header) so you can exercise the whole
workflow.  The phantom is static — it is a geometry test, not a simulation of a
real rotation dataset.

### `selftest` — 12 checks

```
  PASS  identity_mapping             2theta = 0 with the beam left in place -> identity
  PASS  beam_is_centred              the beam ray maps to the requested pixel (0, 6, 12, -25, 40 deg)
  PASS  roundtrip_is_bijective       flat -> tilted -> flat returns the start (1e-7 px)
  PASS  solid_angle_is_preserved     Omega_tilted/Omega_flat == 1 (intensities safe)
  PASS  rotation_matches_closed_form omega-axis rotation == col0 + D*tan(2θ)/px, to 1e-9
  PASS  omega_axis_selects_the_swing_direction
                                     the swing direction follows from the omega axis alone
  PASS  beamstop_localization        the blind shadow search finds a shadow it was given (<5 px)
  PASS  sign_is_recovered_from_the_shadow
                                     all four (axis, sign) cases recovered, runner-up >5x further
  PASS  sfrm_roundtrip               header + pixels survive write/read, checksums agree
  PASS  end_to_end                   synthetic swung run -> transform -> centred shadow, spots on target
  PASS  jacobian_apply_flag          --jacobian apply == none / Omega_flat * K, and is not a no-op
  PASS  smv_output                   .img output: header populated (TYPE/BYTE_ORDER/SIZE/PIXEL_SIZE/DISTANCE/TWOTHETA/OSC/WAVELENGTH/BEAM_CENTER in mm), reads back, SIMX path still works
```

#### Output format and header population

`transform` writes **ADSC SMV (`.img`)** by default (`--format sfrm` keeps the
Bruker SIMX output).  The header is written in the brace/`KEY=value;` layout
with `HEADER_BYTES` giving the exact data offset, and is fully populated for
the *new* geometry:

| item | value written |
|---|---|
| `TYPE` / `BYTE_ORDER` | `unsigned_short` / `little_endian` |
| `SIZE1` / `SIZE2` | columns / rows (fast / slow) |
| `PIXEL_SIZE`, `DISTANCE` | unchanged pixel size; virtual distance D_v |
| `TWOTHETA` | `0.0000` (the swing is removed) |
| `OSC_START`, `OSC_RANGE`, `WAVELENGTH`, `TIME`, `PHI`, `AXIS` | per the reference `sfrm2imosflm.py`: the per-frame spindle/crystal angle is the **START card** (SIMX) / `OSC_START` (SMV) - never the `PHI` item, never `ANGLES[2]`, never a per-axis guess - and the writer emits the same value into **both `OSC_START` and `PHI`**; `OSC_RANGE` = the per-frame increment. Writers whose START does not advance per frame: `--recompute-angles` (`angle_N = angle_1 + (N-N1)*increment`, frame numbers from the filename as in the reference) or `--phi-start`; the script warns when START fails to advance between frames 1 and 2. **The detector omega (0/90/180/270) is not in the header at all** - it is MOSFLM's `DETECTOR OMEGA` mount setting. `angles` subcommand dumps the raw items next to the parsed per-frame angle for pinning a writer's convention |
| `BEAM_CENTER_X` / `BEAM_CENTER_Y` | **millimetres**, X along the slow axis and Y along the fast axis (ADSC convention): `X = row_px * pixel`, `Y = col_px * pixel` |
| `DENZO_XBEAM` / `DENZO_YBEAM` | **millimetres**, denzo/MOSFLM convention: X fast, Y slow (`X = col_px * pixel`, `Y = row_px * pixel`). MOSFLM/denzo read *these*, not `BEAM_CENTER_*`, so omitting them leaves MOSFLM without a beam |
| `BIN` / `ADC` | `none` / `fast` - present in every real ADSC header; some readers look for them |
| `DATE`, `DETECTOR_SN`, `BEAMLINE` | carried over when the input header has them |

Pixels are unsigned 16-bit little-endian, clipped with the clip reported.
The SIMX writer also **stamps `START`/`INCREME` from the parsed fields** on
every write (they used to be copied verbatim from the input header, so a
stale `INCREME` card leaked the wrong oscillation increment into outputs and
from there into the `.img` `OSC_RANGE`); the selftest `scan_increment`
pins write -> read -> transform for a non-default width.
The output was cross-checked against **dxtbx** and **dials.import**: identical
pixels (sum and min/max), distance, pixel size, beam centre (mm) and
wavelength.

> **Output naming:** the output keeps the input's own stem - `run_0001.sfrm`
> becomes `run_0001.img` in the output folder (`--suffix` is still available
> if you want a marker).  Note that MOSFLM and `dials.import` derive the image
> template from the *filename* and want the frame number as a run of digits
> **ending the stem, immediately before the extension**: `run_0001.img` is
> fine, while `run_0001_flat.img` or `run_flat.img` are rejected (MOSFLM:
> "invalid file name format / could not determine template from filename";
> dials: "Could not determine filename template").  When the resulting name
> does not end in digits the transform prints a warning but keeps your name -
> renaming is your call.


---

## Caveats

1. **Coverage can be poor, and that is physical.**  A beam-centred flat panel
   and a strongly tilted panel do not always overlap *in ray space*: at large
   |2θ| the swung beam can be far off the detector, and then almost no ray that
   reaches the flat panel also hits the real one.  The script warns below 2 %
   coverage; try `--virtual-distance slant`, or a smaller `--beam-col/--beam-row`
   offset, or accept that the run is too swung out for this treatment.
2. **Interpolation smooths.**  Bilinear resampling slightly broadens spots and
   moves a tiny amount of intensity between pixels.  For integration this is
   usually harmless, but it is not free: use `--interp nearest` if you would
   rather keep the raw values, or `--interp cubic` for a sharper result.
3. **DETPAR pitch/roll are not corrected.**  Only the 2θ swing (plus DETPAR
   yaw, folded into 2θ as `sfrm2imosflm.py` does) is removed; the output
   zeroes `DETPAR`.  Small detector tilts remain and should be refined
   downstream.
4. **`DISTANC` index 0** is used as the perpendicular distance (the convention
   validated in MOSFLM).  `info` prints what it read.
5. **FORMAT 86** (older SIMX) frames are read but lightly tested.
6. **The fill value** (`--fill`, default 0) is indistinguishable from a real
   beamstop shadow unless you use `--write-mask`.  Use the mask downstream if
   it matters.

---

## How it relates to the DIALS work

These are two independent answers to the same geometry:

* `dxtbx-theta/` teaches DIALS to *model* the swung detector (tilted panel,
  shifted beam) and integrate in that geometry.
* `sfrm_flatmap/` *rewrites the data* onto a flat detector so that everything
  downstream sees an ordinary untilted run.

They agree on the geometry — both use the same Bruker frame conventions and
the same `D·tan(2θ)` beam shift, and both were checked against the working
MOSFLM recipe in `sfrm2imosflm.py`.  Use the first if you want to keep the raw
pixels; use the second if you want the data to look normal to every tool.

## Files

```
sfrm_flatmap/
├── README.md          this file
└── sfrm_flatmap.py    the whole tool (info / mksynth / transform / verify / selftest)
```

MIT licence — do what you like with it, no warranty.
