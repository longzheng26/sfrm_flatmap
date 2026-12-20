#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""
sfrm_flatmap.py -- re-project Bruker .sfrm frames collected with the detector
swung out (non-zero 2theta) onto a *flat, beam-centred* virtual detector.

The problem
-----------
On a Bruker D8 the detector arm can be swung out by an angle 2theta about an
axis parallel to omega.  Two things follow:

* the detector plane is **tilted** by 2theta, and
* the direct beam no longer lands where Bruker says it does: the ``CENTER``
  card holds the beam position **at 2theta = 0**, so the beam actually strikes
  the panel at ``col0 + D*tan(2theta)`` (``D`` is the *perpendicular*
  sample-detector distance, not the slant path ``D/cos(2theta)``).

That is awkward for every downstream program: the beam shadow sits off to one
side, the resolution is asymmetric, and MOSFLM needs a pile of flags
(+2theta, reversed spindle, OMEGA=90, INVERT X=TRUE) to cope.

What this script does
---------------------
It resamples each frame onto a **virtual flat detector** perpendicular to the
beam, using the exact central projection between the two planes:

    every ray leaving the sample hits BOTH panels, so the map
    virtual pixel <-> real pixel is a one-to-one (bijective) correspondence.

For each output pixel we

1. take the ray from the sample through that pixel of the flat panel,
2. intersect it with the tilted ("2theta") panel,
3. convert the hit point to real pixel coordinates and interpolate.

Because the map is defined ray-by-ray, **scattering angles are preserved
exactly**: a reflection that was recorded at 2theta_scat on the tilted panel
lands at the place a flat detector at the virtual distance would have put it.
The beam ray maps to the beam pixel, so the **beam shadow ends up centred**.

The output frame keeps the same dimensions and the same pixel size (no binning,
no resolution loss), and its header is rewritten to describe the new geometry:
2theta -> 0, CENTER -> the centred beam, DISTANC -> the virtual distance.  So
the result behaves like an ordinary untilted run everywhere.

Only numpy is required (scipy is used for ``--interp cubic`` if present).

Usage
-----
    python sfrm_flatmap.py info      run_*.sfrm
    python sfrm_flatmap.py transform run_*.sfrm -o flat/     -> .img (ADSC SMV)
    python sfrm_flatmap.py transform run_*.sfrm -o flat/ --format sfrm
    python sfrm_flatmap.py transform run_*.sfrm -o flat/ --jacobian apply
    python sfrm_flatmap.py verify    flat/run_0001.img
    python sfrm_flatmap.py selftest

The transform writes **ADSC SMV (.img)** by default -- brace-delimited
HEADER_BYTES header, unsigned short little-endian pixels, beam centre in
millimetres (X slow / Y fast) -- so the result drops straight into DIALS,
MOSFLM/iMosflm, ADXV and anything else that speaks SMV.  ``--format sfrm``
keeps the Bruker SIMX output; the reader accepts either.

``--jacobian`` note: the reprojection itself is photometrically *neutral*.
For a central ray fan the solid angle subtended by one pixel is a property of
the ray bundle, not of the surface it lands on, so the tilted/flat pixel-area
Jacobian is identically 1 (pinned by ``test_solid_angle_is_preserved``) and
the resampled counts already equal what a flat detector would have recorded.
``--jacobian apply`` therefore does not undo a Jacobian (there is none); it
divides by the per-pixel solid angle Omega_flat(v) = px^2 * P_z / r^3 so the
output reads as flux per solid angle (median-normalised for display scale),
which is what intensity comparisons and radial profiles want.

See README.md for the geometry, the options and the caveats.

MIT License -- see the README.
"""

from __future__ import annotations

import argparse
import glob
import math
import os
import re
import sys
from dataclasses import dataclass, field

import numpy as np

__version__ = "1.0.0"

# ----------------------------------------------------------------------
# small helpers
# ----------------------------------------------------------------------


def wrap_angle_180(deg: float) -> float:
    """Wrap an angle into (-180, 180]; 342.87 -> -17.13."""
    val = ((deg + 180.0) % 360.0) - 180.0
    if val <= -180.0:
        val += 360.0
    return val


def pad16(n: int) -> int:
    """Round a byte count up to the next multiple of 16 (Bruker rule)."""
    return ((n + 15) // 16) * 16


def _floats(text: str, default):
    out = []
    for tok in str(text).split():
        try:
            out.append(float(tok))
        except ValueError:
            pass
    if len(out) < len(default):
        out.extend(default[len(out):])
    return out


def _ints(text: str, default):
    out = []
    for tok in str(text).split():
        try:
            out.append(int(float(tok)))
        except ValueError:
            pass
    if len(out) < len(default):
        out.extend(default[len(out):])
    return out


# ----------------------------------------------------------------------
# Bruker .sfrm (SIMX) reader / writer
# ----------------------------------------------------------------------


@dataclass
class SfrmFrame:
    """One .sfrm frame: header text plus everything the geometry needs."""

    path: str = ""
    header: dict = field(default_factory=dict)
    header_bytes: int = 0

    nrows: int = 0
    ncols: int = 0
    bpp: int = 2
    underflow_bpp: int = 1
    n_underflow: int = 0
    n_over_2b: int = 0
    n_over_4b: int = 0
    baseline: float = 0.0
    linear_scale: float = 1.0
    linear_offset: float = 0.0
    fmt: int = 100

    wavelength: float = 1.5418
    distance_mm: float = 0.0
    distance_cm_raw: float = 0.0
    distance_delta_cm: float = 0.0
    pixel_size_mm: float = 0.1
    beam_col_px: float = 0.0  # direct beam at 2theta = 0
    beam_row_px: float = 0.0
    two_theta_deg: float = 0.0
    two_theta_raw: float = 0.0
    omega_deg: float = 0.0
    phi_deg: float = 0.0
    chi_deg: float = 0.0
    detpar: tuple = (0.0,) * 6

    axis_id: int = 2
    scan_start: float = 0.0
    scan_increme: float = 0.0
    frame_angle: float = 0.0   # per-frame spindle/crystal angle (START card)
    exposure_time: float = 1.0

    dettype: str = ""
    det_name: str = ""
    gain: float | None = None
    full_scale: float | None = None
    model: str = ""
    number: int = 0
    run: int = 1

    header_min: int | None = None
    header_max: int | None = None
    header_ncounts: int | None = None

    @property
    def npixels(self) -> int:
        return self.nrows * self.ncols

    @property
    def axis_name(self) -> str:
        return {1: "2THETA", 2: "OMEGA", 3: "PHI", 4: "CHI"}.get(
            self.axis_id, f"AXIS_{self.axis_id}"
        )


_DTYPE = {1: "<u1", 2: "<u2", 4: "<u4"}


def _cards_to_dict(raw: str) -> dict:
    hdr: dict = {}
    for off in range(0, len(raw), 80):
        card = raw[off:off + 80]
        if not card or card.startswith("\x1a") or card.startswith("..."):
            break
        if ":" in card[:8]:
            key = card[:7].strip()
            val = card[8:].rstrip("\x1a\x04\x00 ")
            if key in hdr and key in ("TITLE", "CELL", "MATRIX", "DETPAR",
                                      "OCTMASK", "ESDCELL"):
                hdr[key] = f"{hdr[key]} {val}".strip()
            else:
                hdr[key] = val.strip()
    return hdr


def _find_hdrblks(text: str):
    """HDRBLKS wherever it sits (the reference script hardcodes offset 168)."""
    n_cards = min(len(text), 65536) // 80
    for i in range(n_cards):
        card = text[i * 80:i * 80 + 80]
        if card[:7].strip() == "HDRBLKS":
            try:
                return int(card[8:].replace("\x00", " ").split()[0])
            except (ValueError, IndexError):
                return None
    try:
        return int(text[168:240].replace("\x00", " ").strip().split()[0])
    except (ValueError, IndexError):
        return None


def read_header(path: str):
    """Parse the ASCII header; returns (header_dict, header_bytes)."""
    with open(path, "rb") as fh:
        head = fh.read(65536).decode("ascii", errors="replace")
    if not head.lstrip().startswith("FORMAT"):
        raise ValueError(f"{path}: not a Bruker .sfrm file (no 'FORMAT :' card)")
    hdrblks = _find_hdrblks(head)
    if hdrblks is None:
        raise ValueError(f"{path}: cannot find HDRBLKS")
    header_bytes = hdrblks * 512
    with open(path, "rb") as fh:
        raw = fh.read(header_bytes).decode("ascii", errors="replace")
    return _cards_to_dict(raw), header_bytes


def _pixel_size_from_dettype(dettype: str, ncols: int):
    """DETTYPE -> pixel size in mm.  Two spellings occur in the wild."""
    toks = dettype.split()
    if "PIXPERCM:" in toks:
        return 10.0 / float(toks[toks.index("PIXPERCM:") + 1])
    if len(toks) >= 2:
        try:
            pix512_per_cm = float(toks[1])
        except ValueError:
            return None
        if pix512_per_cm > 0:
            return (10.0 / pix512_per_cm) * (512.0 / ncols)
    return None


def parse_frame(path: str) -> SfrmFrame:
    """Read a .sfrm header into an :class:`SfrmFrame`."""
    hdr, header_bytes = read_header(path)
    f = SfrmFrame(path=path, header=hdr, header_bytes=header_bytes)

    f.fmt = int(hdr.get("FORMAT", "100").split()[0])
    f.nrows = int(hdr["NROWS"].split()[0])
    f.ncols = int(hdr["NCOLS"].split()[0])
    f.bpp, f.underflow_bpp = _ints(hdr.get("NPIXELB", "2 1"), [2, 1])

    noverfl = _ints(hdr.get("NOVERFL", "0 0 0"), [0, 0, 0])
    if f.fmt == 100:
        f.n_underflow, f.n_over_2b, f.n_over_4b = noverfl[0], noverfl[1], noverfl[2]
    else:
        f.n_underflow, f.n_over_2b, f.n_over_4b = -1, noverfl[0], 0

    f.baseline = float(_ints(hdr.get("NEXP", "1 0 0"), [1, 0, 0])[2])
    lin = _floats(hdr.get("LINEAR", "1.0 0.0"), [1.0, 0.0])
    f.linear_scale, f.linear_offset = lin[0], lin[1]

    wl = _floats(hdr.get("WAVELEN", "1.5418 0 0 0"), [1.5418, 0, 0, 0])
    f.wavelength = wl[0]

    dist = _floats(hdr.get("DISTANC", "0.0 0.0"), [0.0, 0.0])
    f.distance_cm_raw = dist[0]
    f.distance_delta_cm = dist[1]
    f.distance_mm = 10.0 * dist[0]

    # CENTER: (X_raw, Y_raw[, X_unwrapped, Y_unwrapped]) -- beam at 2theta = 0
    cen = _floats(hdr.get("CENTER", "0 0 0 0"), [0.0, 0.0, 0.0, 0.0])
    if len(cen) >= 4 and (cen[2] != 0.0 or cen[3] != 0.0):
        f.beam_col_px, f.beam_row_px = cen[2], cen[3]
    else:
        f.beam_col_px, f.beam_row_px = cen[0], cen[1]

    f.dettype = hdr.get("DETTYPE", "UNKNOWN")
    f.det_name = f.dettype.split()[0] if f.dettype else ""
    px = _pixel_size_from_dettype(f.dettype, f.ncols)
    f.pixel_size_mm = px if px else 0.1

    ang = _floats(hdr.get("ANGLES", "0 0 0 0"), [0, 0, 0, 0])[:4]
    f.two_theta_raw = ang[0]
    f.two_theta_deg = wrap_angle_180(ang[0])
    f.omega_deg, f.phi_deg, f.chi_deg = ang[1], ang[2], ang[3]

    f.axis_id = int(hdr.get("AXIS", "2").split()[0])
    f.scan_start = float(hdr.get("START", "0").split()[0])
    f.scan_increme = float(hdr.get("INCREME", "0").split()[0])
    f.exposure_time = float(hdr.get("CUMULAT", hdr.get("ELAPSDA", "1.0")).split()[0])

    # Per-frame spindle/crystal angle: the START card, exactly as the
    # reference sfrm2imosflm.py treats it (and recomputes it per frame when a
    # writer does not advance it).  ANGLES[1]/[2] are kept for information
    # only: Bruker's omega is not the spindle angle MOSFLM calls phi, and the
    # detector omega (0/90/180/270 mount) is not in the header at all.
    f.frame_angle = f.scan_start

    ccd = _floats(hdr.get("CCDPARM", ""), [0, 0, 0, 0, 0])[:5]
    if ccd[1] > 0 and ccd[2] > 0:
        f.gain = ccd[2] / ccd[1]
    f.full_scale = ccd[4] if ccd[4] > 0 else None

    f.detpar = tuple(_floats(hdr.get("DETPAR", "0 0 0 0 0 0"), [0.0] * 6)[:6])
    f.model = hdr.get("MODEL", "")
    f.number = int(float(hdr["NUMBER"].split()[0])) if hdr.get("NUMBER") else 0
    f.run = int(float(hdr["RUN"].split()[0])) if hdr.get("RUN") else 1
    f.header_min = int(float(hdr["MINIMUM"].split()[0])) if hdr.get("MINIMUM") else None
    f.header_max = int(float(hdr["MAXIMUM"].split()[0])) if hdr.get("MAXIMUM") else None
    f.header_ncounts = (
        int(float(hdr["NCOUNTS"].split()[0])) if hdr.get("NCOUNTS") else None
    )
    return f


def decode_pixels(path: str, f: SfrmFrame) -> np.ndarray:
    """Decode the pixel payload into an int64 array shaped (nrows, ncols).

    Handles the FORMAT 100 layout (underflow table, 2-byte and 4-byte overflow
    tables, baseline) and the FORMAT 86 ASCII overflow table, plus the LINEAR
    multiplier -- the same reconstruction the reference converter performs.
    """
    nrows, ncols, bpp = f.nrows, f.ncols, f.bpp
    npix = nrows * ncols
    with open(path, "rb") as fh:
        fh.seek(f.header_bytes)
        raw_img = fh.read(npix * bpp)
        if len(raw_img) != npix * bpp:
            raise IOError(f"{path}: truncated image block ({len(raw_img)} != {npix*bpp})")

        def take(nbytes):
            if nbytes <= 0:
                return b""
            return fh.read(pad16(nbytes))[:nbytes]

        if f.fmt == 100:
            raw_u = take(f.n_underflow * f.underflow_bpp)
            raw_o2 = take(f.n_over_2b * 2)
            raw_o4 = take(f.n_over_4b * 4)
        else:
            raw_o86 = take(((f.n_over_2b * 16 + 511) // 512) * 512)[:f.n_over_2b * 16]

    raw = np.frombuffer(raw_img, dtype=_DTYPE[bpp])
    img = raw.astype(np.int64)

    if f.fmt == 100:
        zero_mask = img == 0
        if bpp == 1 and f.n_over_2b > 0:
            over2 = np.frombuffer(raw_o2, dtype="<u2").astype(np.int64)
            marker = img == 255
            if int(marker.sum()) != len(over2):
                raise ValueError(f"{path}: 2-byte overflow mismatch")
            img[marker] = over2
        if bpp in (1, 2) and f.n_over_4b > 0:
            over4 = np.frombuffer(raw_o4, dtype="<u4").astype(np.int64)
            marker = img == 65535
            if int(marker.sum()) != len(over4):
                raise ValueError(f"{path}: 4-byte overflow mismatch")
            img[marker] = over4

        if f.n_underflow >= 0:
            baseline = int(round(f.baseline))
            over_mask = raw == (255 if bpp == 1 else 65535)
            plus_b = img + baseline
            if f.header_max is not None and over_mask.any():
                if int(plus_b.max()) != f.header_max and int(img[over_mask].max()) == f.header_max:
                    plus_b[over_mask] = img[over_mask]
            img = plus_b
            if f.n_underflow > 0 and f.underflow_bpp > 0:
                if int(zero_mask.sum()) != f.n_underflow:
                    raise ValueError(f"{path}: underflow mismatch")
                udt = {1: "<u1", 2: "<u2"}[f.underflow_bpp]
                sdt = {1: "<i1", 2: "<i2"}[f.underflow_bpp]
                u_unsigned = np.frombuffer(raw_u, dtype=udt).astype(np.int64)
                u_signed = np.frombuffer(raw_u, dtype=sdt).astype(np.int64) + baseline
                cand1, cand2 = img.copy(), img.copy()
                cand1[zero_mask] = u_unsigned
                cand2[zero_mask] = u_signed
                if (
                    f.header_ncounts is not None
                    and int(cand2.sum()) == f.header_ncounts
                    and int(cand1.sum()) != f.header_ncounts
                ) or (
                    f.header_min is not None
                    and int(cand2.min()) == f.header_min
                    and int(cand1.min()) != f.header_min
                ):
                    img = cand2
                else:
                    img = cand1
    else:
        if f.n_over_2b > 0:
            txt = raw_o86.decode("ascii", errors="replace")
            for i in range(0, len(txt), 16):
                img[int(txt[i + 9:i + 16])] = int(txt[i:i + 9])

    if f.linear_scale != 1.0 or f.linear_offset != 0.0:
        img = np.rint(img * f.linear_scale + f.linear_offset).astype(np.int64)
    return img.reshape(nrows, ncols)


# ----------------------------------------------------------------------
# ADSC SMV / .img  (output format, and input for verify/info)
# ----------------------------------------------------------------------
#
# Header layout (verified against a real 2002 Quantum file, the CCP4 wiki
# and the OpenReadout provenance doc):
#
#   {\nHEADER_BYTES=  512;\nKEY=value;\n...\n}
#
# padded with spaces to HEADER_BYTES, then raw pixels.  TYPE names use
# underscores (unsigned_short); BYTE_ORDER decides endianness.  The beam
# centre is stored in MILLIMETRES with X along the slow axis and Y along
# the fast axis (so col_px = BEAM_CENTER_Y / PIXEL_SIZE, row_px =
# BEAM_CENTER_X / PIXEL_SIZE) -- writing them as pixels is a classic bug.


def parse_smv_header(blob: bytes):
    """Parse a brace-delimited SMV header -> (items dict, HEADER_BYTES)."""
    items: dict = {}
    header_bytes = None
    for line in blob.decode("ascii", errors="replace").splitlines():
        s = line.strip()
        if not s or s in ("{", "}") or "=" not in s:
            continue
        k, v = s.split("=", 1)
        items[k.strip()] = v.strip().rstrip(";").strip()
        if k.strip() == "HEADER_BYTES":
            header_bytes = int(float(items["HEADER_BYTES"]))
    return items, header_bytes


def parse_smv(path: str):
    """Read an ADSC SMV/.img frame -> (SfrmFrame, ndarray)."""
    with open(path, "rb") as fh:
        raw = fh.read()
    items, header_bytes = parse_smv_header(raw[:min(len(raw), 65536)])
    if header_bytes is None:
        raise ValueError(f"{path}: SMV header without HEADER_BYTES")
    size1 = int(float(items["SIZE1"]))
    size2 = int(float(items["SIZE2"]))
    little = items.get("BYTE_ORDER", "little_endian").lower().startswith("little")
    dt = np.dtype("<u2" if little else ">u2")
    need = size1 * size2 * 2
    data = raw[header_bytes:header_bytes + need]
    if len(data) < need:
        raise ValueError(
            f"{path}: truncated SMV data ({len(data)} of {need} bytes)"
        )
    img = np.frombuffer(data, dtype=dt).astype(np.int64).reshape(size2, size1)

    f = SfrmFrame()
    f.path = path
    f.header = items
    f.header_bytes = header_bytes
    f.nrows, f.ncols = size2, size1
    f.bpp = 2
    f.pixel_size_mm = float(items.get("PIXEL_SIZE", 0.1))
    f.distance_mm = float(items.get("DISTANCE", 0.0))
    f.wavelength = float(items.get("WAVELENGTH", 1.5418))
    f.two_theta_deg = float(items.get("TWOTHETA", 0.0))
    f.omega_deg = float(items.get("OSC_START", 0.0))
    f.scan_increme = float(items.get("OSC_RANGE", 0.0))
    f.phi_deg = float(items.get("PHI", 0.0))   # information only
    # the per-frame spindle/crystal angle is OSC_START (the reference writes
    # the same value into OSC_START and PHI); the PHI item is not a source
    f.frame_angle = f.omega_deg
    f.exposure_time = float(items.get("TIME", 1.0))
    px = f.pixel_size_mm or 1.0
    f.beam_col_px = float(items.get("BEAM_CENTER_Y", 0.0)) / px   # fast axis
    f.beam_row_px = float(items.get("BEAM_CENTER_X", 0.0)) / px   # slow axis
    f.axis_id = {"2theta": 1, "omega": 2, "phi": 3, "chi": 4}.get(
        items.get("AXIS", "").lower(), 2)

    f.det_name = items.get("DETECTOR_SN", "")
    return f, img


def write_smv(path: str, pixels: np.ndarray, frame: SfrmFrame, *,
              two_theta_deg: float = 0.0, beam_col_px: float | None = None,
              beam_row_px: float | None = None, distance_mm: float | None = None,
              big_endian: bool = False) -> dict:
    """Write an ADSC SMV/.img frame with a fully populated header.

    The header describes the *new* (flat, centred) geometry; scan metadata
    (oscillation, wavelength, exposure, date, serial, beamline) is carried
    over from the input frame.  Pixels are unsigned 16-bit little-endian
    (clipped, with the clip reported).
    """
    img = np.rint(np.asarray(pixels, dtype=float))
    if img.ndim != 2:
        raise ValueError("pixels must be 2D")
    nrows, ncols = img.shape
    if beam_col_px is None:
        beam_col_px = frame.beam_col_px
    if beam_row_px is None:
        beam_row_px = frame.beam_row_px
    if distance_mm is None:
        distance_mm = frame.distance_mm

    clipped = bool(img.min() < 0 or img.max() > 65535)
    img = np.clip(img, 0, 65535)
    px = frame.pixel_size_mm

    # the per-frame spindle/crystal angle: the reference sfrm2imosflm.py
    # writes the same value into OSC_START and PHI (the MOSFLM spindle slot),
    # and never puts a detector omega in the header at all.
    frame_angle = frame.frame_angle or frame.scan_start
    items = [
        ("DIM", "2"),
        ("TYPE", "unsigned_short"),
        ("BYTE_ORDER", "big_endian" if big_endian else "little_endian"),
        # present in every real ADSC header; some readers look for them
        ("BIN", "none"),
        ("ADC", "fast"),
        ("SIZE1", str(ncols)),          # samples per row (fast axis)
        ("SIZE2", str(nrows)),          # rows (slow axis)
        ("PIXEL_SIZE", f"{px:.6f}"),
        ("DISTANCE", f"{distance_mm:.6f}"),
        ("TWOTHETA", f"{two_theta_deg:.4f}"),
        ("OSC_START", f"{frame_angle:.4f}"),
        ("OSC_RANGE", f"{frame.scan_increme:.4f}"),
        ("WAVELENGTH", f"{frame.wavelength:.6f}"),
        # ADSC convention: millimetres, X along the slow axis, Y along the
        # fast axis (col_px = Y/px, row_px = X/px)
        ("BEAM_CENTER_X", f"{beam_row_px * px:.4f}"),
        ("BEAM_CENTER_Y", f"{beam_col_px * px:.4f}"),
        # denzo/mosflm convention (CCP4 wiki: added at ALS "to specify the
        # beam position for denzo or mosflm", the same axes swapped and in mm):
        # DENZO_X = fast axis, DENZO_Y = slow axis.  MOSFLM looks for these,
        # not for BEAM_CENTER_*, so omitting them leaves it without a beam.
        ("DENZO_XBEAM", f"{beam_col_px * px:.4f}"),
        ("DENZO_YBEAM", f"{beam_row_px * px:.4f}"),
        ("TIME", f"{frame.exposure_time:.6f}"),
        ("PHI", f"{frame_angle:.4f}"),
        ("AXIS", frame.axis_name.lower()),
    ]
    for key in ("DATE", "DETECTOR_SN", "BEAMLINE", "ACC_TIME"):
        v = frame.header.get(key)
        if v:
            items.append((key, str(v)))

    item_text = "".join(f"{k}={v};\n" for k, v in items)
    hb = None
    for cand in (512, 1024, 2048, 4096, 8192):
        if len(f"{{\nHEADER_BYTES=  {cand};\n".encode()) + len(item_text.encode()) + 2 <= cand:
            hb = cand
            break
    if hb is None:
        hb = len(item_text.encode()) + 64
    header = ("{\nHEADER_BYTES=  " + str(hb) + ";\n" + item_text + "}").encode("ascii")
    header = header.ljust(hb, b" ")

    order = ">" if big_endian else "<"
    with open(path, "wb") as fh:
        fh.write(header)
        fh.write(np.ascontiguousarray(img.astype(order + "u2")).tobytes())
    return {
        "clipped": clipped,
        "bytes": os.path.getsize(path),
        "format": "smv",
        "header_bytes": hb,
        "min": int(img.min()),
        "max": int(img.max()),
        "shape": img.shape,
    }


def read_frame(path: str):
    """Parse and decode a frame (.sfrm or .img); returns (SfrmFrame, ndarray)."""
    with open(path, "rb") as fh:
        head = fh.read(16)
    if head.lstrip().startswith(b"{") and b"HEADER_BYTES" in head:
        return parse_smv(path)
    f = parse_frame(path)
    return f, decode_pixels(path, f)


def checksum_report(path: str):
    """Compare decoded pixels against the Bruker MINIMUM/MAXIMUM/NCOUNTS."""
    f, img = read_frame(path)
    warn = []
    if f.header_min is not None and int(img.min()) != f.header_min:
        warn.append(f"MIN mismatch: {img.min()} vs {f.header_min}")
    if f.header_max is not None and int(img.max()) != f.header_max:
        warn.append(f"MAX mismatch: {img.max()} vs {f.header_max}")
    if f.header_ncounts is not None and int(img.sum()) != f.header_ncounts:
        warn.append(f"NCOUNTS mismatch: {img.sum()} vs {f.header_ncounts}")
    return warn


def _card(key: str, value: str) -> bytes:
    return f"{key:<7s}:{value}".encode("ascii").ljust(80, b" ")[:80]


def write_frame(
    path: str,
    pixels: np.ndarray,
    frame: SfrmFrame,
    *,
    two_theta_deg: float = 0.0,
    beam_col_px: float | None = None,
    beam_row_px: float | None = None,
    distance_mm: float | None = None,
    bpp: int | str = "auto",
    hdrblks: int = 15,
    fmt: str | None = None,
) -> dict:
    """Write a frame whose header describes the *new* geometry.

    ``fmt`` is "sfrm" (Bruker SIMX) or "img" (ADSC SMV); None picks by
    file extension (.img/.smv -> SMV, otherwise SIMX).
    Returns a small dict with what was written (range, clipping, bytes).
    """
    if fmt is None:
        fmt = ("img" if os.path.splitext(path)[1].lower() in (".img", ".smv")
               else "sfrm")
    if fmt == "img":
        return write_smv(path, pixels, frame, two_theta_deg=two_theta_deg,
                         beam_col_px=beam_col_px, beam_row_px=beam_row_px,
                         distance_mm=distance_mm)
    img = np.asarray(pixels)
    if img.ndim != 2:
        raise ValueError("pixels must be 2D")
    nrows, ncols = img.shape

    if beam_col_px is None:
        beam_col_px = frame.beam_col_px
    if beam_row_px is None:
        beam_row_px = frame.beam_row_px
    if distance_mm is None:
        distance_mm = frame.distance_mm

    lo = float(img.min())
    hi = float(img.max())
    clipped = False
    if bpp == "auto":
        bpp = 2 if (lo >= 0 and hi <= 65535) else 4
    if bpp == 2 and (lo < 0 or hi > 65535):
        clipped = True
    if clipped:
        img = np.clip(np.rint(img), 0, 65535)
    else:
        img = np.rint(img)

    hdr = dict(frame.header)
    hdr["FORMAT"] = "100"
    hdr["NROWS"] = str(nrows)
    hdr["NCOLS"] = str(ncols)
    hdr["NPIXELB"] = f"{bpp} 1"
    hdr["NOVERFL"] = "0 0 0"          # no overflow tables in the output
    hdr["NEXP"] = "1 0 0"             # no baseline subtracted
    hdr["LINEAR"] = "1.0 0.0"
    hdr["DISTANC"] = f"{distance_mm / 10.0:.6f} 0.0"
    hdr["CENTER"] = (
        f"{beam_col_px:.4f} {beam_row_px:.4f} {beam_col_px:.4f} {beam_row_px:.4f}"
    )
    hdr["ANGLES"] = (
        f"{two_theta_deg:.6f} {frame.frame_angle or frame.scan_start:.6f} "
        f"{frame.phi_deg:.6f} {frame.chi_deg:.6f}"
    )
    hdr["ENDING"] = hdr["ANGLES"]
    # stamp the scan cards from the parsed FIELDS, not from the copied input
    # header: a stale INCREME card here is what made downstream tools read
    # the wrong oscillation increment (and then wrote it into OSC_RANGE).
    hdr["START"] = f"{frame.frame_angle or frame.scan_start:.6f}"
    hdr["INCREME"] = f"{frame.scan_increme:.6f}"
    hdr["DETPAR"] = "0.0 0.0 0.0 0.0 0.0 0.0"  # swing removed; see README
    hdr["MINIMUM"] = str(int(img.min()))
    hdr["MAXIMUM"] = str(int(img.max()))
    hdr["NCOUNTS"] = str(int(img.sum()))
    hdr["FILNAM"] = os.path.basename(path)
    if "PIXPERCM:" not in hdr.get("DETTYPE", ""):
        hdr["DETTYPE"] = (
            f"{frame.det_name} PIXPERCM:{10.0 / frame.pixel_size_mm:.6f}"
        )

    cards = [f"{k:<7s}:{v}" for k, v in hdr.items() if k]
    header = b"".join(_card(k, v) for k, v in
                      ((c.split(":", 1)[0], c.split(":", 1)[1]) for c in cards))
    header += b"\x1a" + b" " * 79
    header = header.ljust(hdrblks * 512, b" ")

    with open(path, "wb") as fh:
        fh.write(header)
        fh.write(np.ascontiguousarray(img.astype(_DTYPE[bpp])).tobytes())

    return {
        "path": path,
        "bpp": bpp,
        "min": int(img.min()),
        "max": int(img.max()),
        "sum": int(img.sum()),
        "clipped": clipped,
        "bytes": os.path.getsize(path),
    }


# ----------------------------------------------------------------------
# geometry: the tilted ("2theta") panel and the flat virtual panel
# ----------------------------------------------------------------------
#
# Bruker lab frame (the convention used by sfrm2imosflm.py and validated in
# MOSFLM):  beam s0 = (0,0,+1), detector plane at z = +D, columns along +X,
# rows along +Y, and omega/2theta rotate right-handed about (0,-1,0).
#
#   tilted panel normal   n    = (-sin a, 0, cos a)
#   fast (column) axis    e_u  = ( cos a, 0, sin a)
#   slow (row)    axis    e_v  = ( 0, 1, 0 )
#   plane                 {P : P.n = D}          (D = perpendicular distance)
#
# Bruker's CENTER is the beam position at 2theta = 0 *in pixels*, so the beam
# (which travels along z through the sample) strikes the panel at
#
#   B = (0, 0, D/cos a)      i.e.  pixel (col0 + D tan(a)/px, row0)
#
# and the panel origin (pixel 0,0) therefore sits at
#
#   O = B - (col0*px + D tan a) e_u - row0*px e_v


# The omega axis, in the Bruker lab frame (beam along +z, columns +x, rows +y).
# On a Bruker D8 the 2theta arc rotates about an axis *parallel to omega*, and
# omega is horizontal and perpendicular to the beam -- i.e. parallel to the
# detector rows.  Everything about the swing follows from this axis and the
# angle: the panel is simply the untilted panel rotated about it.
OMEGA_AXIS_DEFAULT = (0.0, -1.0, 0.0)
OMEGA_AXIS_CHOICES = {
    "row": (0.0, -1.0, 0.0),     # Bruker D8: swing moves the beam along columns
    "column": (1.0, 0.0, 0.0),   # swing moves the beam along rows
}


def rotation_about(axis, angle_deg: float) -> np.ndarray:
    """Right-handed rotation matrix about ``axis`` by ``angle_deg`` (Rodrigues)."""
    n = np.asarray(axis, dtype=float)
    n = n / np.linalg.norm(n)
    a = math.radians(angle_deg)
    K = np.array(
        [[0.0, -n[2], n[1]], [n[2], 0.0, -n[0]], [-n[1], n[0], 0.0]]
    )
    return np.eye(3) + math.sin(a) * K + (1.0 - math.cos(a)) * (K @ K)


@dataclass
class TiltedPanel:
    """The real, swung-out detector panel.

    The panel is *defined* as the untilted panel rotated about the omega axis
    by 2theta -- nothing else enters the geometry.  The remaining inputs are
    pure calibration: the perpendicular distance D, the beam position at
    2theta = 0, the pixel size and the image size.

    Parameters
    ----------
    omega_axis
        Direction of the rotation axis in the Bruker lab frame.  Default
        ``(0,-1,0)``: parallel to the detector rows, so the beam swings along
        the columns (the Bruker D8 convention used by sfrm2imosflm.py).
        ``(1,0,0)`` swings the beam along the rows instead.
    two_theta
        The swing angle in degrees; the *sign* selects which way the beam moves.
    """

    distance: float          # D, perpendicular sample-detector distance (mm)
    two_theta: float         # deg, sign-adjusted
    pixel: float             # mm
    ncols: int
    nrows: int
    beam_col: float          # beam column at 2theta = 0
    beam_row: float
    omega_axis: tuple = OMEGA_AXIS_DEFAULT

    # --- derived ---
    a: float = field(init=False, default=0.0)
    R: np.ndarray = field(init=False)
    n: np.ndarray = field(init=False)
    e_u: np.ndarray = field(init=False)
    e_v: np.ndarray = field(init=False)
    origin: np.ndarray = field(init=False)
    beam_hit: np.ndarray = field(init=False)
    beam_col_px: float = field(init=False, default=0.0)
    beam_row_px: float = field(init=False, default=0.0)
    slant: float = field(init=False, default=0.0)

    def __post_init__(self):
        self.a = math.radians(self.two_theta)
        ca = math.cos(self.a)
        self.slant = self.distance / ca if abs(ca) > 1e-12 else float("inf")

        # the untilted panel: normal +z, fast +x (columns), slow +y (rows), at
        # distance D, with the beam on pixel (beam_col, beam_row)
        x_hat = np.array([1.0, 0.0, 0.0])
        y_hat = np.array([0.0, 1.0, 0.0])
        z_hat = np.array([0.0, 0.0, 1.0])
        origin0 = (
            z_hat * self.distance
            - x_hat * self.beam_col * self.pixel
            - y_hat * self.beam_row * self.pixel
        )

        # ... now rotate the whole panel about the omega axis by 2theta
        self.R = rotation_about(self.omega_axis, self.two_theta)
        self.n = self.R @ z_hat
        self.e_u = self.R @ x_hat
        self.e_v = self.R @ y_hat
        self.origin = self.R @ origin0

        # where the beam (the +z ray through the sample) strikes the panel
        self.beam_hit = z_hat * self.slant

        # ... and which pixel that is
        rel = self.beam_hit - self.origin
        self.beam_col_px = float(rel @ self.e_u) / self.pixel
        self.beam_row_px = float(rel @ self.e_v) / self.pixel

    @property
    def beam_offset_px(self) -> tuple[float, float]:
        """(dcol, drow) of the beam relative to its 2theta = 0 position."""
        return (self.beam_col_px - self.beam_col, self.beam_row_px - self.beam_row)

    @classmethod
    def from_frame(cls, frame: SfrmFrame, two_theta_sign: float = 1.0,
                   detpar_yaw: bool = True,
                   omega_axis=OMEGA_AXIS_DEFAULT) -> "TiltedPanel":
        tt = float(frame.two_theta_deg) * float(two_theta_sign)
        if detpar_yaw:
            # sfrm2imosflm.py folds DETPAR yaw into 2theta; do the same
            tt += float(frame.detpar[5])
        return cls(
            distance=float(frame.distance_mm),
            two_theta=tt,
            pixel=float(frame.pixel_size_mm),
            ncols=int(frame.ncols),
            nrows=int(frame.nrows),
            beam_col=float(frame.beam_col_px),
            beam_row=float(frame.beam_row_px),
            omega_axis=tuple(omega_axis),
        )

    def to_bruker(self, col, row):
        """Pixel (col, row) -> point on the panel (vectorised)."""
        col = np.asarray(col, dtype=float)
        row = np.asarray(row, dtype=float)
        return (
            self.origin
            + col[..., None] * self.pixel * self.e_u
            + row[..., None] * self.pixel * self.e_v
        )


@dataclass
class FlatPanel:
    """The virtual flat detector: perpendicular to the beam, beam centred."""

    distance: float          # D_v, perpendicular distance (mm)
    pixel: float
    ncols: int
    nrows: int
    beam_col: float          # pixel the beam should land on
    beam_row: float

    origin: np.ndarray = field(init=False)
    beam_hit: np.ndarray = field(init=False)

    def __post_init__(self):
        self.beam_hit = np.array([0.0, 0.0, self.distance])
        self.origin = np.array(
            [
                -self.beam_col * self.pixel,
                -self.beam_row * self.pixel,
                self.distance,
            ]
        )

    def to_lab(self, col, row):
        col = np.asarray(col, dtype=float)
        row = np.asarray(row, dtype=float)
        return (
            self.origin
            + col[..., None] * self.pixel * np.array([1.0, 0.0, 0.0])
            + row[..., None] * self.pixel * np.array([0.0, 1.0, 0.0])
        )


def virtual_distance(tilted: TiltedPanel, mode: str = "perpendicular",
                     value: float | None = None) -> float:
    """Choose D_v.

    ``perpendicular``  D_v = D          -- DISTANC is left untouched (default)
    ``slant``          D_v = D/cos(2t)  -- the beam path length is preserved
    a number           explicit mm

    The beam ray maps to the beam pixel for *any* D_v (it is the z axis, which
    crosses both panels), so this choice only sets the scale / field of view.
    """
    if mode == "perpendicular":
        return tilted.distance
    if mode == "slant":
        return tilted.slant
    if value is not None:
        return float(value)
    raise ValueError(f"unknown virtual distance mode: {mode!r}")


# ----------------------------------------------------------------------
# the mapping
# ----------------------------------------------------------------------


def flat_to_tilted(flat: FlatPanel, tilted: TiltedPanel, col, row, margin: float = 0.0):
    """Inverse map: flat pixel -> tilted pixel (this is what we resample with).

    Returns ``(col_f, row_f, valid)``.  ``valid`` is False where the ray misses
    the tilted panel (it goes behind the sample, or lands off the detector).
    """
    col = np.asarray(col, dtype=float)
    row = np.asarray(row, dtype=float)
    P_v = flat.to_lab(col, row)

    denom = P_v @ tilted.n                       # s . n
    with np.errstate(divide="ignore", invalid="ignore"):
        t = np.where(np.abs(denom) > 1e-12, tilted.distance / denom, np.nan)
    P_r = P_v * t[..., None]

    rel = P_r - tilted.origin
    col_f = (rel @ tilted.e_u) / tilted.pixel
    row_f = (rel @ tilted.e_v) / tilted.pixel

    valid = np.isfinite(col_f) & np.isfinite(row_f) & (denom > 0) & (t > 0)
    valid &= (col_f >= -margin) & (col_f < tilted.ncols - 1 + margin)
    valid &= (row_f >= -margin) & (row_f < tilted.nrows - 1 + margin)
    return col_f, row_f, valid


def tilted_to_flat(flat: FlatPanel, tilted: TiltedPanel, col, row, margin: float = 0.0):
    """Forward map: tilted pixel -> flat pixel (for checks and reports)."""
    col = np.asarray(col, dtype=float)
    row = np.asarray(row, dtype=float)
    P_r = tilted.to_bruker(col, row)

    denom = P_r[..., 2]                          # s_z
    with np.errstate(divide="ignore", invalid="ignore"):
        t = np.where(np.abs(denom) > 1e-12, flat.distance / denom, np.nan)
    P_v = P_r * t[..., None]

    col_f = P_v[..., 0] / flat.pixel + flat.beam_col
    row_f = P_v[..., 1] / flat.pixel + flat.beam_row

    valid = np.isfinite(col_f) & np.isfinite(row_f) & (denom > 0) & (t > 0)
    valid &= (col_f >= -margin) & (col_f < flat.ncols - 1 + margin)
    valid &= (row_f >= -margin) & (row_f < flat.nrows - 1 + margin)
    return col_f, row_f, valid


def solid_angle_jacobian(flat: FlatPanel, tilted: TiltedPanel, col, row,
                         h: float = 0.5) -> np.ndarray:
    """Omega_tilted / Omega_flat at each flat pixel.

    Multiplying a resampled intensity by this makes the data read as though it
    had been recorded on the flat detector: the solid angle subtended by one
    pixel changes when you re-project.  Returns 1.0 where the mapping is
    invalid (so an unmasked region is left untouched).
    """
    col = np.asarray(col, dtype=float)
    row = np.asarray(row, dtype=float)

    c0, r0, valid = flat_to_tilted(flat, tilted, col, row)
    cp, rp_, _ = flat_to_tilted(flat, tilted, col + h, row)
    cm, rm_, _ = flat_to_tilted(flat, tilted, col - h, row)
    c_up, r_up, _ = flat_to_tilted(flat, tilted, col, row + h)
    c_dn, r_dn, _ = flat_to_tilted(flat, tilted, col, row - h)

    with np.errstate(invalid="ignore", divide="ignore"):
        # pixel-area ratio dA_tilted / dA_flat; both panels use the same pixel
        # size, so the ratio in pixel-index units is also the ratio in mm^2
        dcol_di = (cp - cm) / (2.0 * h)
        drow_di = (rp_ - rm_) / (2.0 * h)
        dcol_dj = (c_up - c_dn) / (2.0 * h)
        drow_dj = (r_up - r_dn) / (2.0 * h)
        det_j = np.abs(dcol_di * drow_dj - dcol_dj * drow_di)

        # solid angle element: dOmega = dA * cos(alpha) / r^2
        P_v = flat.to_lab(col, row)
        s_norm = np.linalg.norm(P_v, axis=-1)
        cos_r = np.abs(P_v @ tilted.n) / s_norm       # tilted panel normal
        cos_v = np.abs(P_v[..., 2]) / s_norm          # flat panel normal = z
        P_r = tilted.to_bruker(c0, r0)
        r_r = np.linalg.norm(P_r, axis=-1)
        r_v = s_norm

        ratio = det_j * (cos_r / cos_v) * (r_v**2 / r_r**2)

    out = np.where(np.isfinite(ratio) & valid, ratio, 1.0)
    return out


def flat_pixel_solid_angle(flat: FlatPanel, col=None, row=None) -> np.ndarray:
    """Solid angle (sr) subtended at the sample by one flat-panel pixel.

        Omega = a * cos(incidence) / r^2

    with the flat panel normal = z, so cos(incidence) = P_z / r and

        Omega = px^2 * P_z / r^3 .

    This is the *per-pixel* solid angle (the bundle each pixel sees), not a
    tilted-vs-flat ratio: the latter is identically 1 (see
    :func:`solid_angle_jacobian`).  Dividing resampled counts by this field
    converts counts-per-pixel into flux-per-solid-angle.
    """
    if col is None:
        jj, ii = np.meshgrid(np.arange(flat.nrows), np.arange(flat.ncols),
                             indexing="ij")
        col, row = ii.astype(float), jj.astype(float)
    P = flat.to_lab(np.asarray(col, float), np.asarray(row, float))
    r2 = np.sum(P * P, axis=-1)
    with np.errstate(divide="ignore", invalid="ignore"):
        omega = np.where(r2 > 0, flat.pixel * flat.pixel * P[..., 2] /
                         (r2 * np.sqrt(r2)), 0.0)
    return omega


# ----------------------------------------------------------------------
# resampling
# ----------------------------------------------------------------------


def resample(img: np.ndarray, col_f: np.ndarray, row_f: np.ndarray,
             valid: np.ndarray, interp: str = "linear", fill: float = 0.0):
    """Sample ``img`` at fractional positions (col_f, row_f).

    ``linear``  bilinear (default, numpy only)
    ``nearest`` nearest pixel (no smoothing at all)
    ``cubic``   spline order 3 (needs scipy)
    """
    nrows, ncols = img.shape
    # note: shape follows the *sample positions*, so this also works when the
    # caller resamples a row band of a larger image
    out = np.full(col_f.shape, fill, dtype=np.float64)

    if interp == "nearest":
        ci = np.rint(col_f).astype(np.int64)
        ri = np.rint(row_f).astype(np.int64)
        ok = valid & (ci >= 0) & (ci < ncols) & (ri >= 0) & (ri < nrows)
        out[ok] = img[ri[ok], ci[ok]]
        return out

    if interp == "cubic":
        try:
            from scipy.ndimage import map_coordinates
        except ImportError as exc:
            raise SystemExit(
                "--interp cubic needs scipy; use --interp linear or nearest"
            ) from exc
        coords = np.array([row_f.ravel(), col_f.ravel()])
        vals = map_coordinates(
            img.astype(np.float64), coords, order=3, mode="constant", cval=fill
        ).reshape(col_f.shape)
        return np.where(valid, vals, fill)

    # bilinear
    c0 = np.floor(col_f).astype(np.int64)
    r0 = np.floor(row_f).astype(np.int64)
    fc = col_f - c0
    fr = row_f - r0
    ok = (
        valid
        & (c0 >= 0)
        & (r0 >= 0)
        & (c0 + 1 < ncols)
        & (r0 + 1 < nrows)
    )
    if ok.any():
        c, r = c0[ok], r0[ok]
        w_c, w_r = fc[ok], fr[ok]
        out[ok] = (
            img[r, c] * (1 - w_c) * (1 - w_r)
            + img[r, c + 1] * w_c * (1 - w_r)
            + img[r + 1, c] * (1 - w_c) * w_r
            + img[r + 1, c + 1] * w_c * w_r
        )
    return out


def transform_frame(
    path: str,
    out_path: str,
    *,
    interp: str = "linear",
    vdist_mode: str = "perpendicular",
    vdist_value: float | None = None,
    beam_col: float | None = None,
    beam_row: float | None = None,
    fill: float = 0.0,
    two_theta_sign: float = 1.0,
    detpar_yaw: bool = True,
    omega_axis=OMEGA_AXIS_DEFAULT,
    band: int = 512,
    write_mask: bool = False,
    jacobian: str = "none",
    fmt: str = "img",
    angle_override: float | None = None,
) -> dict:
    """Re-project one frame onto the flat virtual detector."""
    frame, img = read_frame(path)
    if angle_override is not None:
        # series-level angle (--recompute-angles / --phi-start): the header
        # does not carry this frame's spindle angle, the caller supplies it
        frame.frame_angle = angle_override
    tilted = TiltedPanel.from_frame(frame, two_theta_sign, detpar_yaw, omega_axis)

    D_v = virtual_distance(tilted, vdist_mode, vdist_value)
    if beam_col is None:
        beam_col = (frame.ncols - 1) / 2.0
    if beam_row is None:
        beam_row = (frame.nrows - 1) / 2.0
    flat = FlatPanel(
        distance=D_v,
        pixel=tilted.pixel,
        ncols=frame.ncols,
        nrows=frame.nrows,
        beam_col=beam_col,
        beam_row=beam_row,
    )

    work = img.astype(np.float64)
    out = np.full(img.shape, fill, dtype=np.float64)
    mask = np.zeros(img.shape, dtype=bool)

    n_valid = 0
    for r_start in range(0, frame.nrows, band):
        r_stop = min(r_start + band, frame.nrows)
        nb = r_stop - r_start
        rows = np.broadcast_to(
            np.arange(r_start, r_stop, dtype=float)[:, None], (nb, frame.ncols)
        )
        cols = np.broadcast_to(
            np.arange(frame.ncols, dtype=float)[None, :], (nb, frame.ncols)
        )

        c_f, r_f, valid = flat_to_tilted(flat, tilted, cols, rows)
        band_out = resample(work, c_f, r_f, valid, interp=interp, fill=fill)

        out[r_start:r_stop] = band_out
        m = valid.copy()
        mask[r_start:r_stop] = m
        n_valid += int(m.sum())

    if jacobian == "apply":
        # flux per solid angle: divide by the per-pixel solid angle of the
        # flat panel.  (The tilted-vs-flat Jacobian is identically 1 -- see
        # flat_pixel_solid_angle -- so this is the only non-trivial
        # solid-angle operation there is.)
        omega = flat_pixel_solid_angle(flat)
        good = mask & (omega > 0)
        if good.any():
            flux = out / np.where(omega > 0, omega, 1.0)
            # one global constant so the median stays on the counts scale
            k = float(np.median(out[good])) / float(np.median(flux[good]))
            out = np.where(good, flux * k, out)

    total = frame.nrows * frame.ncols
    if n_valid < 0.02 * total:
        # physically possible: a strongly swung detector can have no ray-space
        # overlap with a beam-centred flat panel at all
        print(
            f"  WARNING: only {100*n_valid/total:.2f}% of the output frame has "
            "source data.  With a large 2theta the tilted panel and a "
            "beam-centred flat panel may not overlap in ray space; consider "
            "--virtual-distance slant or a smaller |2theta|.",
            file=sys.stderr,
        )
    info = write_frame(
        out_path,
        out,
        frame,
        two_theta_deg=0.0,
        beam_col_px=beam_col,
        beam_row_px=beam_row,
        distance_mm=D_v,
        fmt=fmt,
    )
    if write_mask:
        np.save(os.path.splitext(out_path)[0] + "_mask.npy", mask)

    return {
        "input": path,
        "output": out_path,
        "two_theta_in": tilted.two_theta,
        "two_theta_out": 0.0,
        "distance": tilted.distance,
        "virtual_distance": D_v,
        "slant_distance": tilted.slant,
        "beam_col_at_0": frame.beam_col_px,
        "beam_row_at_0": frame.beam_row_px,
        "beam_col_on_panel": tilted.beam_col_px,
        "beam_row_on_panel": tilted.beam_row_px,
        "beam_col_out": beam_col,
        "beam_row_out": beam_row,
        "coverage": n_valid / total,
        "interp": interp,
        "clipped": info["clipped"],
        "bytes": info["bytes"],
        "format": info.get("format", "sfrm"),
        "header_bytes": info.get("header_bytes"),
        "shape": img.shape,
    }


# ----------------------------------------------------------------------
# finding the beam shadow -- this is what decides the SIGN of the transform
# ----------------------------------------------------------------------
#
# Why this matters: a beam centre that is a few pixels out is harmless, every
# integration package refines it.  A 2theta with the wrong *sign* is not: the
# software has no way to know, and it will happily integrate a wrong geometry.
# The one observable that pins the sign down is the beam shadow itself -- it
# sits where the beam actually lands, i.e. at col0 +/- D*tan(2theta)/pixel.
#

def _block_smooth(img: np.ndarray, block: int) -> np.ndarray:
    """Block-mean downsampling: a cheap way to find broad features."""
    h, w = img.shape
    hh, ww = (h // block) * block, (w // block) * block
    if hh < block or ww < block:
        return img.copy()
    return img[:hh, :ww].reshape(hh // block, block, ww // block, block).mean(
        axis=(1, 3)
    )


def image_stats(img: np.ndarray):
    """Robust background level and noise.

    The noise is the MAD-based sigma, floored at the Poisson noise of the
    background: X-ray detectors count photons, so the noise can never be
    smaller than sqrt(background).  The floor also keeps sigma meaningful for
    (nearly) noiseless synthetic images, where the MAD collapses to zero.
    """
    bg = float(np.median(img))
    mad = float(np.median(np.abs(img - bg))) * 1.4826
    return bg, max(mad, math.sqrt(max(abs(bg), 1.0)))


def locate_beamstop(img: np.ndarray, *, block: int = 8,
                    radius_frac: float = 0.10, min_contrast: float = 0.15):
    """Blind search for the beamstop shadow.

    Returns ``(col, row, score)`` where ``score`` is how many noise sigma the
    shadow sits below the background, or ``None`` if nothing convincing is
    found.

    Two stages, because a naive ``argmax`` fails on a flat shadow: the coarse
    stage takes the *centroid of all maximally dark blocks* (a beamstop covers
    many equally dark blocks), then a darkness-weighted centroid refines it.
    Bright spots contribute no weight (their darkness is clipped at zero).
    """
    bg, mad = image_stats(img)
    dark = np.clip(bg - img, 0.0, None)
    sm = _block_smooth(dark, block)
    if sm.size == 0:
        return None

    # ignore blocks touching the border (partially visible features)
    b = block
    sm[:b, :] = -np.inf
    sm[-b:, :] = -np.inf
    sm[:, :b] = -np.inf
    sm[:, -b:] = -np.inf

    mx = float(sm.max())
    if not np.isfinite(mx) or mx <= 0:
        return None
    plateau = sm >= mx - max(1e-9, 1e-6 * mx)
    ii, jj = np.nonzero(plateau)
    if ii.size == 0:
        return None
    row = float((ii + 0.5).mean()) * block
    col = float((jj + 0.5).mean()) * block

    # Refine with the centroid of the pixels that are actually *in* the shadow
    # (darkness above a quarter of the peak).  A plain darkness-weighted
    # centroid only works if the window is larger than the shadow; thresholding
    # makes it independent of the window size.
    R = max(8 * block, int(0.30 * min(img.shape)))
    rr_grid, cc_grid = np.mgrid[0:img.shape[0], 0:img.shape[1]]
    thr = 0.25 * mx
    r0 = int(max(0, row - R))
    r1 = int(min(img.shape[0], row + R + 1))
    c0 = int(max(0, col - R))
    c1 = int(min(img.shape[1], col + R + 1))
    w = dark[r0:r1, c0:c1]
    sel = w >= thr
    if int(sel.sum()) >= 4:
        ww = w[sel]
        # rr_grid/cc_grid hold absolute indices: do not add r0/c0 again
        row = float((ww * rr_grid[r0:r1, c0:c1][sel]).sum()) / float(ww.sum())
        col = float((ww * cc_grid[r0:r1, c0:c1][sel]).sum()) / float(ww.sum())

    # score: how deep is the shadow, relative to the noise
    r = max(4.0, 2.0 * block)
    r0 = int(max(0, row - r))
    r1 = int(min(img.shape[0], row + r + 1))
    c0 = int(max(0, col - r))
    c1 = int(min(img.shape[1], col + r + 1))
    win = img[r0:r1, c0:c1]
    if win.size == 0:
        return None
    score = (bg - float(win.mean())) / mad
    contrast = (bg - float(win.mean())) / bg if bg > 0 else 0.0
    if score < 3.0 or contrast < min_contrast:
        return None
    return float(col), float(row), float(score)


def score_position(img: np.ndarray, col: float, row: float,
                   radius_px: float = 25.0):
    """How anomalous is the image at a candidate beam position?

    Returns ``(dip, peak, frac_dark)`` in units of noise sigma:

    ``dip``       how far the local mean sits *below* the background (a
                  beamstop shadow),
    ``peak``      how far the brightest pixel sits *above* it (an unblocked
                  direct beam),
    ``frac_dark`` fraction of the disc that is more than 3 sigma dark.
    """
    bg, mad = image_stats(img)
    r = int(max(2, radius_px))
    r0, r1 = max(0, int(round(row)) - r), min(img.shape[0], int(round(row)) + r + 1)
    c0, c1 = max(0, int(round(col)) - r), min(img.shape[1], int(round(col)) + r + 1)
    if r1 <= r0 or c1 <= c0:
        return 0.0, 0.0, 0.0
    win = img[r0:r1, c0:c1]
    dip = (bg - float(win.mean())) / mad
    peak = (float(win.max()) - bg) / mad
    frac_dark = float((win < bg - 3.0 * mad).mean())
    return dip, peak, frac_dark


def sign_candidates(frame: SfrmFrame, two_theta_signs=(1.0, -1.0),
                    omega_axes=("row", "column"), detpar_yaw: bool = True):
    """The candidate (omega axis, 2theta sign) combinations, with predictions."""
    out = []
    for axis_name in omega_axes:
        axis = OMEGA_AXIS_CHOICES[axis_name]
        for sign in two_theta_signs:
            panel = TiltedPanel.from_frame(
                frame, two_theta_sign=sign, detpar_yaw=detpar_yaw,
                omega_axis=axis,
            )
            out.append(
                {
                    "omega_axis": axis_name,
                    "sign": sign,
                    "two_theta": panel.two_theta,
                    "beam_col": panel.beam_col_px,
                    "beam_row": panel.beam_row_px,
                    "panel": panel,
                }
            )
    return out


def implied_two_theta(observed_offset_px: float, distance_mm: float,
                      pixel_mm: float) -> float:
    """2theta implied by an observed beam displacement, in degrees."""
    return math.degrees(math.atan(observed_offset_px * pixel_mm / distance_mm))


def rank_sign_candidates(frame: SfrmFrame, img: np.ndarray, *, block: int = 8,
                         beamstop_mm: float = 6.0, detpar_yaw: bool = True):
    """Score every (omega axis, 2theta sign) candidate against the frame.

    Returns ``(blind, scored)`` where ``blind`` is the blind beamstop estimate
    (or None) and ``scored`` is a list of
    ``(candidate, dip, peak, frac_dark, distance_to_shadow)``.
    """
    blind = locate_beamstop(img, block=block)
    radius_px = max(4.0, beamstop_mm / frame.pixel_size_mm)
    scored = []
    for c in sign_candidates(frame, detpar_yaw=detpar_yaw):
        dip, peak, frac = score_position(
            img, c["beam_col"], c["beam_row"], radius_px
        )
        dist = float("nan")
        if blind is not None:
            dist = math.hypot(blind[0] - c["beam_col"],
                              blind[1] - c["beam_row"])
        scored.append((c, dip, peak, frac, dist))
    return blind, scored


def pick_sign_candidate(scored, blind):
    """Choose the winner: closest to the observed shadow, else the deepest dip."""
    if blind is not None:
        return min(scored, key=lambda s: s[4]), "closest to the observed beam shadow"
    return max(scored, key=lambda s: s[1]), "largest local dip (no shadow found)"


# ----------------------------------------------------------------------
# reporting
# ----------------------------------------------------------------------


def geometry_report(frame: SfrmFrame, two_theta_sign: float = 1.0,
                    omega_axis=OMEGA_AXIS_DEFAULT) -> str:
    p = TiltedPanel.from_frame(frame, two_theta_sign, omega_axis=omega_axis)
    lines = [
        f"  file              : {os.path.basename(frame.path)}",
        f"  detector / model  : {frame.det_name} / {frame.model}",
        f"  image             : {frame.nrows} rows x {frame.ncols} cols,"
        f" {frame.pixel_size_mm:.4f} mm/px",
        f"  wavelength        : {frame.wavelength:.5f} A",
        f"  distance (perp.)  : {p.distance:.3f} mm",
        f"  2theta            : {frame.two_theta_raw:+.4f} raw ->"
        f" {frame.two_theta_deg:+.4f} wrapped -> {p.two_theta:+.4f} used",
        f"  beam at 2theta=0  : col {frame.beam_col_px:.3f}, row {frame.beam_row_px:.3f}",
        f"  swing shift       : {p.distance*math.tan(p.a):+.4f} mm"
        f" ({p.distance*math.tan(p.a)/frame.pixel_size_mm:+.3f} px)",
        f"  beam on panel     : col {p.beam_col_px:.3f}, row {p.beam_row_px:.3f}",
        f"  slant beam path   : {p.slant:.4f} mm  (D/cos2theta)",
        f"  scan              : AXIS={frame.axis_id} ({frame.axis_name})"
        f" start {frame.scan_start:+.3f} step {frame.scan_increme:+.3f}",
    ]
    on = 0 <= p.beam_col_px < frame.ncols and 0 <= p.beam_row_px < frame.nrows
    lines.append(f"  beam on detector  : {'yes' if on else 'NO (off the panel)'}")
    if abs(p.two_theta) > 1e-9:
        lines.append(
            f"  -> flat re-projection will move the beam to the image centre"
            f" and set 2theta = 0"
        )
    return "\n".join(lines)


def render_transform_report(rep: dict) -> str:
    lines = [
        f"  {os.path.basename(rep['input'])} -> {os.path.basename(rep['output'])}",
        f"    2theta          : {rep['two_theta_in']:+.4f} -> {rep['two_theta_out']:+.4f} deg",
        f"    distance        : {rep['distance']:.3f} -> {rep['virtual_distance']:.3f} mm"
        f"  (slant path was {rep['slant_distance']:.3f})",
        f"    beam            : col {rep['beam_col_on_panel']:.2f},"
        f" row {rep['beam_row_on_panel']:.2f}  ->  col {rep['beam_col_out']:.2f},"
        f" row {rep['beam_row_out']:.2f}  (centred)",
        f"    coverage        : {100*rep['coverage']:.2f}% of output pixels have"
        " data from the tilted panel",
        f"    interpolation   : {rep['interp']}",
        "    intensities     : unchanged (the map preserves solid angle per"
        " pixel)",
    ]
    if rep["clipped"]:
        lines.append("    WARNING: values were clipped to fit the output dtype")
    return "\n".join(lines)


# ----------------------------------------------------------------------
# command line
# ----------------------------------------------------------------------


def _expand(patterns):
    out = []
    for p in patterns:
        if any(ch in p for ch in "*?["):
            out.extend(sorted(glob.glob(p)))
        else:
            out.append(p)
    seen = set()
    return [p for p in out if not (p in seen or seen.add(p))]


def cmd_info(args) -> int:
    paths = _expand(args.files)
    if not paths:
        print("no files matched", file=sys.stderr)
        return 2
    for path in paths:
        try:
            frame = parse_frame(path)
        except Exception as exc:
            print(f"{path}: ERROR {exc}")
            continue
        print(geometry_report(
            frame, args.two_theta_sign,
            OMEGA_AXIS_CHOICES[args.omega_axis],
        ))
        warn = [] if args.no_pixels else checksum_report(path)
        if warn:
            print("  CHECKSUM WARNINGS:")
            for w in warn:
                print(f"    ! {w}")
        print()
    return 0


def cmd_signcheck(args) -> int:
    """Use the beam shadow to decide the sign (and axis) of the transform.

    The beam shadow sits where the beam actually lands.  Compare its observed
    position with the prediction col0 +/- D*tan(2theta)/pixel for each candidate
    (omega axis x 2theta sign) and report which one the data supports.
    """
    paths = _expand(args.files)
    if not paths:
        print("no files matched", file=sys.stderr)
        return 2
    paths = paths[: max(1, args.max_frames)]

    for path in paths:
        try:
            frame, img = read_frame(path)
        except Exception as exc:
            print(f"{path}: ERROR {exc}", file=sys.stderr)
            continue

        blind, scored = rank_sign_candidates(
            frame, img, block=args.block, beamstop_mm=args.beamstop_mm,
            detpar_yaw=not args.no_detpar_yaw,
        )

        print(f"{path}")
        print(f"  2theta (header)   : {frame.two_theta_deg:+.4f} deg"
              f"   D = {frame.distance_mm:.3f} mm"
              f"   pixel = {frame.pixel_size_mm:.4f} mm")
        if abs(frame.two_theta_deg) < 1e-6:
            print("  2theta is zero: every candidate predicts the same beam"
                  " position, so there is no sign to determine.")
            print()
            continue
        print(f"  beam at 2theta=0  : col {frame.beam_col_px:.2f},"
              f" row {frame.beam_row_px:.2f}")
        print(f"  swing displacement: +/-"
              f"{frame.distance_mm*math.tan(math.radians(abs(frame.two_theta_deg)))/frame.pixel_size_mm:.2f} px")
        if blind is not None:
            print(f"  beam shadow found  : col {blind[0]:.2f}, row {blind[1]:.2f}"
                  f"  ({blind[2]:.1f} sigma below background)")
        else:
            print("  beam shadow found  : none (beamstop not visible, or the"
                  " beam is off the panel) -- ranking by local contrast only")
        print()
        print(f"  {'omega axis':<11} {'2theta sign':<12} {'predicted beam':<22}"
              f" {'dip/sigma':>10} {'peak/sigma':>11} {'dist to shadow':>15}")
        for c, dip, peak, frac, dist in scored:
            dstr = f"{dist:9.2f} px" if np.isfinite(dist) else "          -"
            print(f"  {c['omega_axis']:<11} {c['sign']:+.0f}          "
                  f"col {c['beam_col']:7.2f} row {c['beam_row']:7.2f}"
                  f" {dip:10.1f} {peak:11.1f} {dstr:>15}")

        # --- choose ---
        winner, basis = pick_sign_candidate(scored, blind)
        c, dip, peak, frac, dist = winner
        print()
        print(f"  -> choose omega axis '{c['omega_axis']}' with 2theta sign"
              f" {c['sign']:+.0f}  ({basis})")
        print(f"     effective 2theta used by the transform:"
              f" {c['sign']:+.0f} x {frame.two_theta_deg:+.4f}"
              f" = {c['two_theta']:+.4f} deg")
        if dip < 3.0 and peak < 3.0:
            print("     WARNING: no significant beam feature at any candidate;"
                  " the sign could not be confirmed from this frame")

        # implied 2theta magnitude, as a calibration cross-check
        if blind is not None:
            if c["omega_axis"] == "row":
                offset = blind[0] - frame.beam_col_px
            else:
                offset = blind[1] - frame.beam_row_px
            tt_implied = implied_two_theta(
                offset, frame.distance_mm, frame.pixel_size_mm
            ) * c["sign"]
            delta = abs(tt_implied - frame.two_theta_deg)
            print(f"     implied 2theta from the shadow: {tt_implied:+.4f} deg"
                  f"  (header {frame.two_theta_deg:+.4f}, difference"
                  f" {delta:.4f} deg)")
            if delta > max(0.5, 0.05 * abs(frame.two_theta_deg)):
                print("     WARNING: the shadow implies a different 2theta --"
                      " check DISTANC (perpendicular distance) and CENTER")

        flag = f" --two-theta-sign {c['sign']:+.0f}"
        if c["omega_axis"] != "row":
            flag += " --omega-axis column"
        print(f"\n  use it like:\n    python {os.path.basename(sys.argv[0])}"
              f" transform '{os.path.basename(path)}' -o flat/{flag}")
        print()
    return 0


def cmd_angles(args) -> int:
    """Dump the angle-related header items and what the parser made of them.

    Diagnostic for pinning down a writer's angle convention: prints the raw
    items (SIMX and SMV spellings alike) next to the parsed per-frame angle.
    """
    for path in _expand(args.files):
        try:
            frame, _ = read_frame(path)
        except Exception as exc:  # noqa: BLE001
            print(f"{path}: ERROR {exc}")
            continue
        print(os.path.basename(path))
        for k in ("AXIS", "ANGLES", "START", "INCREME", "NUMBER",
                  "PHI", "OSC_START", "OSC_RANGE"):
            if k in frame.header:
                print(f"    {k:<10s}: {frame.header[k]}")
        print(f"    parsed axis : id={frame.axis_id} ({frame.axis_name})")
        print(f"    parsed angles: omega={frame.omega_deg:.4f} "
              f"phi={frame.phi_deg:.4f} chi={frame.chi_deg:.4f}")
        print(f"    parsed scan : start={frame.scan_start:.4f} "
              f"increme={frame.scan_increme:.4f} number={frame.number}")
        print(f"    frame angle : {frame.frame_angle:.4f} deg "
              "(written to OSC_START and PHI)")
    return 0


def _filename_number(path: str):
    """Trailing digits of the file stem (the reference script's frame number)."""
    m = re.search(r"(\d+)$", os.path.splitext(os.path.basename(path))[0])
    return int(m.group(1)) if m else None


def _peek_angle(path: str):
    """(frame_angle, frame_number, increment) from the header alone."""
    try:
        with open(path, "rb") as fh:
            head = fh.read(65536)
    except OSError:
        return 0.0, None, 0.0
    if head.lstrip().startswith(b"{"):
        items, _hb = parse_smv_header(head)
        return (float(items.get("OSC_START", 0.0) or 0.0), None,
                float(items.get("OSC_RANGE", 0.0) or 0.0))
    txt = head.decode("ascii", errors="replace")
    ang = rng = num = None
    for off in range(0, (len(txt) // 80) * 80, 80):
        card = txt[off:off + 80]
        key = card[:7].strip()
        if key == "START" and ang is None:
            try:
                ang = float(card[8:].split()[0])
            except (ValueError, IndexError):
                pass
        elif key == "INCREME" and rng is None:
            try:
                rng = float(card[8:].split()[0])
            except (ValueError, IndexError):
                pass
        elif key == "NUMBER" and num is None:
            try:
                num = int(float(card[8:].split()[0]))
            except (ValueError, IndexError):
                pass
    return (ang or 0.0), num, (rng or 0.0)


def cmd_transform(args) -> int:
    paths = _expand(args.files)
    if not paths:
        print("no files matched", file=sys.stderr)
        return 2
    os.makedirs(args.out_dir, exist_ok=True)
    # series-level angles: either recomputed from the first frame
    # (--recompute-angles) or from an explicit start (--phi-start)
    angle_overrides: list = [None] * len(paths)
    if args.recompute_angles or args.phi_start is not None:
        a0, n0, r0 = _peek_angle(paths[0])
        base = args.phi_start if args.phi_start is not None else a0
        fn0 = _filename_number(paths[0])
        for i, p in enumerate(paths):
            _a, n_card, r = _peek_angle(p)
            fn = _filename_number(p)
            if fn is not None and fn0 is not None:
                step = fn - fn0
            elif n_card is not None and n0 is not None:
                step = n_card - n0
            else:
                step = i
            angle_overrides[i] = base + step * (r if r is not None else 0.0)
    elif len(paths) >= 2:
        a1, _n1, r1 = _peek_angle(paths[0])
        a2, _n2, _r2 = _peek_angle(paths[1])
        if r1 and abs(a2 - a1) < 1e-9:
            print("  [!] WARNING: START angle did not advance between frames "
                  "1 and 2! Use --recompute-angles.", file=sys.stderr)

    rc = 0
    for idx, path in enumerate(paths):
        base = os.path.basename(path)
        stem = base.rsplit(".", 1)[0]
        ext = ".img" if args.format == "img" else ".sfrm"
        # keep the input's own name, only the extension changes
        out_stem = stem + args.suffix
        out_path = os.path.join(args.out_dir, f"{out_stem}{ext}")
        override = angle_overrides[idx] if angle_overrides else None
        if not re.search(r"\d+$", out_stem):
            # MOSFLM and dxtbx derive the image template from the filename and
            # want the frame number as digits ENDING the stem; warn rather
            # than rename, the name is the user's choice.
            print(
                f"  WARNING: {os.path.basename(out_path)} does not end in "
                "digits; MOSFLM ('invalid file name format') and dials.import "
                "('could not determine template') need a frame number right "
                "before the extension - rename it if a tool complains.",
                file=sys.stderr,
            )
        try:
            rep = transform_frame(
                path,
                out_path,
                interp=args.interp,
                vdist_mode=args.virtual_distance,
                vdist_value=args.vdist,
                beam_col=args.beam_col,
                beam_row=args.beam_row,
                fill=args.fill,
                angle_override=override,
                two_theta_sign=args.two_theta_sign,
                detpar_yaw=not args.no_detpar_yaw,
                omega_axis=OMEGA_AXIS_CHOICES[args.omega_axis],
                band=args.band,
                write_mask=args.write_mask,
                jacobian=args.jacobian,
            )
        except Exception as exc:
            print(f"{base}: ERROR {exc}", file=sys.stderr)
            rc = 1
            continue
        if args.quiet:
            print(f"  {out_path}")
        else:
            print(render_transform_report(rep))
    return rc


def cmd_mksynth(args) -> int:
    """Write a synthetic swung-out run so the tool can be tried without data.

    The phantom is static (beamstop shadow + a few spots) with omega advanced
    in the header, which is enough to exercise info/transform/verify.
    """
    os.makedirs(args.out, exist_ok=True)
    px = args.pixel_size
    for i in range(args.n_frames):
        f = _synth_frame(
            args.two_theta,
            D=args.distance,
            px=px,
            nrows=args.nrows,
            ncols=args.ncols,
            beam_col=args.beam_col,
            beam_row=args.beam_row,
            wavelength=args.wavelength,
        )
        f.scan_start = args.osc_start + i * args.osc_width
        f.frame_angle = f.scan_start
        f.omega_deg = f.scan_start
        f.scan_increme = args.osc_width
        f.number = i + 1
        f.header["ANGLES"] = (
            f"{args.two_theta:.6f} {f.omega_deg:.6f} 0 0"
        )
        f.header["ENDING"] = f.header["ANGLES"]
        f.header["NUMBER"] = str(i + 1)
        f.header["FILNAM"] = f"synth_{i+1:04d}.sfrm"

        tilted = TiltedPanel.from_frame(f)
        img, placed = _synth_image(
            tilted,
            beamstop_radius_mm=args.beamstop_mm,
            spots=((5.0, 0.0), (8.0, 90.0), (6.0, 200.0), (4.0, 300.0),
                   (11.0, 45.0), (7.0, 150.0)),
        )
        path = os.path.join(args.out, f"synth_{i+1:04d}.sfrm")
        write_frame(path, img, f, two_theta_deg=args.two_theta,
                    beam_col_px=args.beam_col, beam_row_px=args.beam_row,
                    distance_mm=args.distance)
        if i == 0:
            print(f"  {path}: beam at 2theta=0 -> col {tilted.beam_col_px:.2f},"
                  f" row {tilted.beam_row_px:.2f}; {len(placed)} spots on panel")
    print(f"wrote {args.n_frames} frames to {args.out}")
    return 0


def cmd_verify(args) -> int:
    paths = _expand(args.files)
    if not paths:
        print("no files matched", file=sys.stderr)
        return 2
    rc = 0
    for path in paths:
        frame, img = read_frame(path)
        print(f"{path}")
        print(f"  2theta in header : {frame.two_theta_deg:+.4f} deg"
              + ("" if abs(frame.two_theta_deg) < 1e-6 else "   <-- NOT flat"))
        print(f"  CENTER           : col {frame.beam_col_px:.3f},"
              f" row {frame.beam_row_px:.3f}")
        print(f"  DISTANC          : {frame.distance_mm:.3f} mm")

        # Locate the beamstop shadow.  The fill value used for pixels with no
        # source data is usually 0 as well, so a global "darkest pixels" search
        # would be pulled towards the filled region.  Prefer the mask written by
        # --write-mask; otherwise search a window around CENTER.
        mask_path = os.path.splitext(path)[0] + "_mask.npy"
        if os.path.exists(mask_path):
            search = np.load(mask_path)
            how = "saved mask"
        else:
            w = max(20.0, 0.15 * min(frame.nrows, frame.ncols))
            rr0 = np.arange(frame.nrows)
            cc0 = np.arange(frame.ncols)
            search = (
                np.abs(rr0[:, None] - frame.beam_row_px) <= w
            ) & (np.abs(cc0[None, :] - frame.beam_col_px) <= w)
            how = f"window +/-{w:.0f} px around CENTER"

        bg = float(np.median(img[search])) if search.any() else float(np.median(img))
        dark = (img < 0.25 * bg if bg > 0 else img <= 0) & search
        n_dark = int(dark.sum())
        if n_dark < 20:
            print(f"  dark pixels      : {n_dark} in the {how} -- no beamstop"
                  " shadow to check against")
        else:
            rr, cc = np.nonzero(dark)
            off = math.hypot(cc.mean() - frame.beam_col_px,
                             rr.mean() - frame.beam_row_px)
            print(f"  dark pixels      : {n_dark} ({how})"
                  f"  centroid col {cc.mean():.2f}, row {rr.mean():.2f}")
            print(f"  shadow vs CENTER : {off:.2f} px"
                  + ("" if off < 5 else "   <-- beam is NOT centred"))
            if off >= 5:
                rc = 1
        if abs(frame.two_theta_deg) > 1e-6:
            rc = 1
    return rc


# ----------------------------------------------------------------------
# self test
# ----------------------------------------------------------------------


def _synth_frame(two_theta, D=200.0, px=0.1, nrows=256, ncols=256,
                 beam_col=128.0, beam_row=128.0, wavelength=0.9796):
    """Build a SfrmFrame describing a synthetic swung-out run."""
    f = SfrmFrame()
    f.nrows, f.ncols = nrows, ncols
    f.pixel_size_mm = px
    f.distance_mm = D
    f.beam_col_px, f.beam_row_px = beam_col, beam_row
    f.two_theta_deg = two_theta
    f.two_theta_raw = two_theta
    f.wavelength = wavelength
    f.dettype = f"SYNTH PIXPERCM:{10.0/px:.6f}"
    f.det_name = "SYNTH"
    f.header = {
        "FORMAT": "100", "VERSION": "20", "HDRBLKS": "15", "TYPE": "SIMX",
        "MODEL": "TEST", "PROGRAM": "flatmap-selftest", "NROWS": str(nrows),
        "NCOLS": str(ncols), "NPIXELB": "2 1", "NOVERFL": "0 0 0",
        "NEXP": "1 0 0", "LINEAR": "1.0 0.0",
        "WAVELEN": f"{wavelength:.6f} 0 0 0",
        "DISTANC": f"{D/10.0:.6f} 0.0",
        "CENTER": f"{beam_col:.4f} {beam_row:.4f} {beam_col:.4f} {beam_row:.4f}",
        "DETTYPE": f"SYNTH PIXPERCM:{10.0/px:.6f}",
        "ANGLES": f"{two_theta:.6f} 0 0 0", "ENDING": f"{two_theta:.6f} 0 0 0",
        "AXIS": "2", "START": "0.0", "INCREME": "1.0", "CUMULAT": "1.0",
        "DETPAR": "0 0 0 0 0 0", "MINIMUM": "0", "MAXIMUM": "65535",
        "NCOUNTS": "0", "NUMBER": "1", "RUN": "1", "FILNAM": "synth.sfrm",
    }
    f.path = "<synth>"
    return f


def _place(img, col, row, sigma, value):
    r = int(math.ceil(4 * sigma))
    c0, c1 = max(0, int(col) - r), min(img.shape[1], int(col) + r + 1)
    r0, r1 = max(0, int(row) - r), min(img.shape[0], int(row) + r + 1)
    if c0 >= c1 or r0 >= r1:
        return
    rr, cc = np.mgrid[r0:r1, c0:c1]
    img[r0:r1, c0:c1] += value * np.exp(
        -(((cc - col) ** 2 + (rr - row) ** 2) / (2 * sigma**2))
    )


def _synth_image(tilted: TiltedPanel, *, beamstop_radius_mm=6.0,
                 background=100.0, spots=((10.0, 0.0), (20.0, 90.0),
                                          (5.0, 200.0))):
    """A tilted-panel image with a beamstop shadow and spots at known angles.

    ``spots`` is a list of (2theta_scat_deg, azimuth_deg).
    """
    img = np.full((tilted.nrows, tilted.ncols), background, dtype=np.float64)

    # beamstop shadow, centred on where the beam actually lands
    rr, cc = np.ogrid[:tilted.nrows, :tilted.ncols]
    rad = beamstop_radius_mm / tilted.pixel
    disc = ((cc - tilted.beam_col_px) ** 2 + (rr - tilted.beam_row_px) ** 2) <= rad**2
    img[disc] = 0.0

    s0 = np.array([0.0, 0.0, 1.0])
    placed = []
    for two_theta_scat, az in spots:
        b = math.radians(two_theta_scat)
        phi = math.radians(az)
        s = np.array([math.sin(b) * math.cos(phi),
                      math.sin(b) * math.sin(phi),
                      math.cos(b)])
        denom = float(s @ tilted.n)
        if denom <= 0:
            continue
        P = s * (tilted.distance / denom)
        rel = P - tilted.origin
        col = float(rel @ tilted.e_u) / tilted.pixel
        row = float(rel @ tilted.e_v) / tilted.pixel
        if 0 <= col < tilted.ncols and 0 <= row < tilted.nrows:
            _place(img, col, row, 1.5, 4000.0)
            placed.append((two_theta_scat, az, col, row, s))
    return img, placed


def test_identity_mapping():
    """With 2theta = 0 and the beam left where it is, the map is the identity."""
    f = _synth_frame(0.0)
    tilted = TiltedPanel.from_frame(f)
    # put the flat beam exactly where the (untilted) beam already is
    flat = FlatPanel(tilted.distance, tilted.pixel, tilted.ncols, tilted.nrows,
                     tilted.beam_col_px, tilted.beam_row_px)
    cols, rows = np.meshgrid(
        np.arange(0, tilted.ncols, 7.0), np.arange(0, tilted.nrows, 7.0)
    )
    c_f, r_f, valid = flat_to_tilted(flat, tilted, cols, rows)
    assert valid.all(), "identity mapping should cover the whole panel"
    assert np.allclose(c_f, cols, atol=1e-9)
    assert np.allclose(r_f, rows, atol=1e-9)


def test_beam_is_centred():
    """The beam ray must map to the requested (centred) beam pixel."""
    for tt in (0.0, 6.0, 12.0, -25.0, 40.0):
        f = _synth_frame(tt, beam_col=100.0, beam_row=140.0)
        tilted = TiltedPanel.from_frame(f)
        flat = FlatPanel(tilted.distance, tilted.pixel, tilted.ncols, tilted.nrows,
                         (tilted.ncols - 1) / 2, (tilted.nrows - 1) / 2)
        c, r, valid = flat_to_tilted(
            flat, tilted,
            np.array([(tilted.ncols - 1) / 2.0]),
            np.array([(tilted.nrows - 1) / 2.0]),
            margin=1e9,   # the beam may legitimately fall off the panel
        )
        assert valid[0], f"beam ray does not reach the panel at 2theta={tt}"
        assert abs(c[0] - tilted.beam_col_px) < 1e-9, (tt, c[0], tilted.beam_col_px)
        assert abs(r[0] - tilted.beam_row_px) < 1e-9, (tt, r[0], tilted.beam_row_px)


def test_roundtrip_is_bijective():
    """tilted -> flat -> tilted must return the starting pixel."""
    for tt in (0.0, 12.0, -12.0):
        # D = 25 mm keeps the swung beam on a 25.6 mm panel at +/-12 deg, so
        # the flat and tilted panels actually overlap in ray space.
        f = _synth_frame(tt, D=25.0, px=0.1, beam_col=128.0, beam_row=128.0)
        tilted = TiltedPanel.from_frame(f)
        flat = FlatPanel(tilted.distance, tilted.pixel, tilted.ncols, tilted.nrows,
                         (tilted.ncols - 1) / 2, (tilted.nrows - 1) / 2)
        cols, rows = np.meshgrid(
            np.arange(10, tilted.ncols - 10, 9.0),
            np.arange(10, tilted.nrows - 10, 9.0),
        )
        tc, tr, ok1 = flat_to_tilted(flat, tilted, cols, rows)
        bc, br, ok2 = tilted_to_flat(flat, tilted, tc, tr)
        sel = ok1 & ok2
        assert sel.sum() > 50, f"only {sel.sum()} round-trip points at 2theta={tt}"
        assert np.allclose(bc[sel], cols[sel], atol=1e-7), tt
        assert np.allclose(br[sel], rows[sel], atol=1e-7), tt


def test_solid_angle_is_preserved():
    """The map must be photometrically neutral.

    A central projection sends each ray to the same place on both panels, so
    the solid angle subtended by one pixel at the sample is unchanged: the
    ratio Omega_tilted / Omega_flat is identically 1 and intensities need no
    rescaling.  This test pins that identity down.
    """
    for tt in (0.0, 12.0, -25.0):
        f = _synth_frame(tt, D=25.0, px=0.1, beam_col=128.0, beam_row=128.0)
        tilted = TiltedPanel.from_frame(f)
        flat = FlatPanel(tilted.distance, tilted.pixel, tilted.ncols, tilted.nrows,
                         (tilted.ncols - 1) / 2, (tilted.nrows - 1) / 2)
        cols, rows = np.meshgrid(
            np.arange(10, tilted.ncols - 10, 13.0),
            np.arange(10, tilted.nrows - 10, 13.0),
        )
        _, _, valid = flat_to_tilted(flat, tilted, cols, rows)
        if valid.sum() < 20:
            continue
        jac = solid_angle_jacobian(flat, tilted, cols, rows)[valid]
        assert np.allclose(jac, 1.0, atol=1e-6), (tt, jac.min(), jac.max())


def test_end_to_end(tmpdir):
    """Write a synthetic swung run, transform it, check the result."""
    import tempfile

    with tempfile.TemporaryDirectory(dir=tmpdir) as td:
        src = os.path.join(td, "synth_0001.sfrm")
        for tt in (0.0, 12.0):
            # D = 50 mm with a 25.6 mm panel: at 12 deg the beam swings 10.6 mm,
            # which keeps the beamstop shadow well inside the detector.
            f = _synth_frame(tt, D=50.0, px=0.1, nrows=256, ncols=256,
                             beam_col=60.0, beam_row=128.0)
            tilted = TiltedPanel.from_frame(f)
            img, placed = _synth_image(
                tilted, spots=((5.0, 0.0), (8.0, 90.0), (6.0, 200.0), (4.0, 300.0))
            )
            assert placed, "no spots landed on the synthetic panel"
            write_frame(src, img, f, two_theta_deg=tt,
                        beam_col_px=f.beam_col_px, beam_row_px=f.beam_row_px,
                        distance_mm=f.distance_mm)

            # the beamstop shadow really is at the swung position
            assert abs(tilted.beam_col_px - (60.0 + 50.0 * math.tan(
                math.radians(tt)) / 0.1)) < 1e-9

            out = os.path.join(td, f"flat_{tt:g}.img")
            rep = transform_frame(src, out, interp="linear",
                                  beam_col=127.5, beam_row=127.5,
                                  write_mask=True)

            # 1. header rewritten
            of, oimg = read_frame(out)
            assert abs(of.two_theta_deg) < 1e-9
            assert abs(of.beam_col_px - 127.5) < 1e-6
            assert abs(of.beam_row_px - 127.5) < 1e-6
            assert abs(of.distance_mm - 50.0) < 1e-9
            assert oimg.shape == img.shape

            # 2. the beamstop shadow is now centred (only over pixels that
            #    actually have source data -- the fill value is also dark)
            mask = np.load(os.path.splitext(out)[0] + "_mask.npy")
            bg = float(np.median(oimg[mask]))
            dark = (oimg < 0.25 * bg) & mask
            rr, cc = np.nonzero(dark)
            assert len(rr) > 10, "beamstop shadow disappeared"
            off = math.hypot(cc.mean() - 127.5, rr.mean() - 127.5)
            assert off < 3.0, f"shadow centroid off by {off:.2f} px at 2theta={tt}"

            # 3. every spot lands where the flat detector would put it
            flat = FlatPanel(rep["virtual_distance"], 0.1, 256, 256, 127.5, 127.5)
            for two_theta_scat, az, col, row, s in placed:
                t_v = flat.distance / s[2]
                P_v = s * t_v
                expect_col = P_v[0] / 0.1 + 127.5
                expect_row = P_v[1] / 0.1 + 127.5
                if not (0 <= expect_col < 256 and 0 <= expect_row < 256):
                    continue
                win = oimg[max(0, int(expect_row) - 4):int(expect_row) + 5,
                           max(0, int(expect_col) - 4):int(expect_col) + 5]
                assert win.size and win.max() > 500, (
                    f"spot ({two_theta_scat}, {az}) not at "
                    f"({expect_col:.1f}, {expect_row:.1f}) after transform"
                )


def test_sfrm_roundtrip(tmpdir):
    import tempfile

    with tempfile.TemporaryDirectory(dir=tmpdir) as td:
        path = os.path.join(td, "rt_0001.sfrm")
        rng = np.random.default_rng(5)
        img = rng.integers(0, 5000, size=(48, 64)).astype(np.int64)
        f = _synth_frame(12.0, nrows=48, ncols=64)
        write_frame(path, img, f, two_theta_deg=12.0)
        f2, back = read_frame(path)
        assert np.array_equal(back, img)
        assert abs(f2.two_theta_deg - 12.0) < 1e-9
        assert abs(f2.pixel_size_mm - 0.1) < 1e-9
        assert not checksum_report(path)


def test_rotation_matches_closed_form():
    """The omega-axis rotation must reproduce the analytic swing formula."""
    for tt in (0.0, 7.5, -23.0, 41.0):
        for D, bc, br in ((100.0, 200.0, 256.0), (50.0, 128.0, 128.0)):
            f = _synth_frame(tt, D=D, px=0.1, beam_col=bc, beam_row=br)
            p = TiltedPanel.from_frame(f)
            a = math.radians(tt)
            assert abs(p.beam_col_px - (bc + D * math.tan(a) / 0.1)) < 1e-9
            assert abs(p.beam_row_px - br) < 1e-9
            assert abs(p.slant - D / math.cos(a)) < 1e-9
            assert np.allclose(p.n, [-math.sin(a), 0.0, math.cos(a)], atol=1e-12)
            assert np.allclose(p.e_u, [math.cos(a), 0.0, math.sin(a)], atol=1e-12)
            assert np.allclose(p.e_v, [0.0, 1.0, 0.0], atol=1e-12)


def test_omega_axis_selects_the_swing_direction():
    """The swing direction follows from the omega axis, nothing else."""
    f = _synth_frame(12.0, D=50.0, beam_col=128.0, beam_row=128.0)
    p_row = TiltedPanel.from_frame(f, omega_axis=OMEGA_AXIS_CHOICES["row"])
    p_col = TiltedPanel.from_frame(f, omega_axis=OMEGA_AXIS_CHOICES["column"])
    dcol_row, drow_row = p_row.beam_offset_px
    dcol_col, drow_col = p_col.beam_offset_px
    assert abs(drow_row) < 1e-9 and abs(dcol_row) > 1.0
    assert abs(dcol_col) < 1e-9 and abs(drow_col) > 1.0
    # flipping the sign flips the displacement, and nothing else
    p_neg = TiltedPanel.from_frame(f, two_theta_sign=-1.0,
                                   omega_axis=OMEGA_AXIS_CHOICES["row"])
    assert abs(p_neg.beam_offset_px[0] + dcol_row) < 1e-9
    assert abs(p_neg.beam_offset_px[1]) < 1e-9


def test_beamstop_localization():
    """The blind search must find a beamstop it was given.

    512x512 with D = 50 mm and a 6 mm beamstop, so the shadow stays fully
    inside the panel for every angle tested (a clipped shadow has no recoverable
    centre).
    """
    for tt in (0.0, 8.0, 12.0, -12.0):
        f = _synth_frame(tt, D=50.0, px=0.1, nrows=512, ncols=512,
                         beam_col=256.0, beam_row=256.0)
        tilted = TiltedPanel.from_frame(f)
        assert 60 <= tilted.beam_col_px < 452, "test geometry puts the shadow off panel"
        img, _ = _synth_image(tilted, beamstop_radius_mm=6.0, spots=())
        got = locate_beamstop(img)
        assert got is not None, f"no shadow found at 2theta={tt}"
        err = math.hypot(got[0] - tilted.beam_col_px,
                         got[1] - tilted.beam_row_px)
        assert err < 5.0, (tt, err, got, tilted.beam_col_px, tilted.beam_row_px)


def test_sign_is_recovered_from_the_shadow():
    """signcheck must pick the (omega axis, sign) that made the data."""
    cases = [
        ("row", +1.0, 12.0),
        ("row", -1.0, 12.0),
        ("column", +1.0, 15.0),
        ("column", -1.0, 15.0),
    ]
    for axis_name, sign, tt in cases:
        axis = OMEGA_AXIS_CHOICES[axis_name]
        # build the frame as if the instrument had swung it this way
        f = _synth_frame(sign * tt, D=50.0, px=0.1, nrows=512, ncols=512,
                         beam_col=256.0, beam_row=256.0)
        tilted = TiltedPanel.from_frame(f, two_theta_sign=sign, omega_axis=axis)
        img, _ = _synth_image(tilted, beamstop_radius_mm=5.0,
                              spots=((4.0, 0.0), (6.0, 180.0)))
        blind, scored = rank_sign_candidates(f, img)
        assert blind is not None, f"no shadow for {axis_name}/{sign:+.0f}"
        winner, _basis = pick_sign_candidate(scored, blind)
        assert winner[0]["omega_axis"] == axis_name, (axis_name, sign, winner[0])
        assert abs(winner[0]["sign"] - sign) < 1e-9, (axis_name, sign, winner[0])
        # and the runner-up must be far away, so the choice is unambiguous
        others = [s[4] for s in scored if s is not winner]
        assert min(others) > 5 * winner[4], (axis_name, sign, others, winner[4])


def test_jacobian_apply_flag(tmpdir):
    """--jacobian apply divides by the per-pixel solid angle, exactly.

    The tilted-vs-flat Jacobian is identically 1 (pinned elsewhere), so the
    only non-trivial solid-angle operation is the per-pixel Omega division:
    out_apply == out_none / Omega_flat * K with K the median ratio.
    """
    import tempfile

    with tempfile.TemporaryDirectory(dir=tmpdir) as td:
        src = os.path.join(td, "synth_0001.sfrm")
        f = _synth_frame(12.0, D=50.0, px=0.1, nrows=128, ncols=128,
                         beam_col=40.0, beam_row=64.0)
        tilted = TiltedPanel.from_frame(f)
        rng = np.random.default_rng(4)
        img = rng.integers(100, 40000, size=(128, 128)).astype(np.int64)
        write_frame(src, img, f, two_theta_deg=12.0,
                    beam_col_px=f.beam_col_px, beam_row_px=f.beam_row_px,
                    distance_mm=f.distance_mm)

        outs = {}
        for mode in ("none", "apply"):
            dst = os.path.join(td, f"flat_{mode}.sfrm")
            transform_frame(src, dst, jacobian=mode, write_mask=True)
            frame_out, arr = read_frame(dst)
            mask = np.load(os.path.join(td, f"flat_{mode}_mask.npy"))
            outs[mode] = (arr.astype(float), mask)
        none_arr, mask = outs["none"]
        app_arr, _ = outs["apply"]

        flat = FlatPanel(tilted.distance, tilted.pixel, tilted.ncols, tilted.nrows,
                         (tilted.ncols - 1) / 2.0, (tilted.nrows - 1) / 2.0)
        omega = flat_pixel_solid_angle(flat)
        good = mask & (omega > 0) & (none_arr > 0)
        assert good.sum() > 500, f"only {good.sum()} usable pixels"
        flux_none = none_arr / np.where(omega > 0, omega, 1.0)
        k = float(np.median(none_arr[good])) / float(np.median(flux_none[good]))
        expect = flux_none * k
        rel = np.abs(app_arr[good] - expect[good]) / np.maximum(expect[good], 1e-9)
        assert rel.max() < 2e-3, f"max rel dev {rel.max():.2e} (u2 rounding)"
        # the flag must actually change the output (not a no-op)
        assert not np.allclose(app_arr[good], none_arr[good], rtol=1e-6)






def test_smv_output(tmpdir):
    """transform writes ADSC SMV/.img with a fully populated header."""
    import tempfile

    with tempfile.TemporaryDirectory(dir=tmpdir) as td:
        src = os.path.join(td, "synth_0001.sfrm")
        f = _synth_frame(12.0, D=50.0, px=0.1, nrows=128, ncols=128,
                         beam_col=40.0, beam_row=64.0)
        tilted = TiltedPanel.from_frame(f)
        img, placed = _synth_image(tilted, spots=((5.0, 0.0), (6.0, 200.0)))
        assert placed
        write_frame(src, img, f, two_theta_deg=12.0,
                    beam_col_px=f.beam_col_px, beam_row_px=f.beam_row_px,
                    distance_mm=f.distance_mm)

        dst = os.path.join(td, "synth_flat.img")
        rep = transform_frame(src, dst, interp="linear",
                              beam_col=63.5, beam_row=63.5)
        assert rep["format"] == "smv"
        with open(dst, "rb") as fh:
            raw = fh.read()
        assert raw.startswith(b"{\nHEADER_BYTES=")
        items, hb = parse_smv_header(raw[:min(len(raw), 65536)])
        assert items["TYPE"] == "unsigned_short"
        assert items["BYTE_ORDER"] == "little_endian"
        assert int(items["SIZE1"]) == 128 and int(items["SIZE2"]) == 128
        assert abs(float(items["TWOTHETA"])) < 1e-9
        assert abs(float(items["DISTANCE"]) - rep["virtual_distance"]) < 1e-9
        assert abs(float(items["PIXEL_SIZE"]) - 0.1) < 1e-9
        assert float(items["WAVELENGTH"]) > 0
        assert abs(float(items["OSC_START"]) - f.omega_deg) < 1e-9
        # beam centre in MILLIMETRES (X slow / Y fast) and centred
        bcx = float(items["BEAM_CENTER_X"]) / 0.1
        bcy = float(items["BEAM_CENTER_Y"]) / 0.1
        assert abs(bcy - 63.5) < 0.5 and abs(bcx - 63.5) < 0.5, (bcx, bcy)
        # denzo/mosflm pair: X fast, Y slow, mm
        assert abs(float(items["DENZO_XBEAM"]) - 63.5 * 0.1) < 0.05
        assert abs(float(items["DENZO_YBEAM"]) - 63.5 * 0.1) < 0.05
        assert items.get("BIN") == "none" and items.get("ADC") == "fast"
        assert len(raw) == hb + 128 * 128 * 2

        # reads back through the same reader, geometry and pixels intact
        f2, arr2 = read_frame(dst)
        assert abs(f2.two_theta_deg) < 1e-9
        assert abs(f2.beam_col_px - bcy) < 1e-6
        assert abs(f2.beam_row_px - bcx) < 1e-6
        assert abs(f2.distance_mm - rep["virtual_distance"]) < 1e-9
        assert arr2.shape == (128, 128)
        assert arr2.min() >= 0 and arr2.max() <= 65535
        assert arr2.sum() > 0
        # and the SIMX path still works via --format sfrm / .sfrm names
        dst2 = os.path.join(td, "synth_flat.sfrm")
        transform_frame(src, dst2, interp="linear", fmt="sfrm",
                        beam_col=63.5, beam_row=63.5)
        with open(dst2, "rb") as fh:
            assert fh.read(6).startswith(b"FORMAT")
        f3, arr3 = read_frame(dst2)
        assert abs(f3.two_theta_deg) < 1e-9
        assert np.array_equal(arr3.astype(np.int64),
                              np.rint(arr2).astype(np.int64)) or \
            np.abs(arr3 - arr2).max() <= 1






def test_output_naming(tmpdir):
    """Output names end in digits so MOSFLM/dials can build a template."""
    import tempfile

    with tempfile.TemporaryDirectory(dir=tmpdir) as td:
        src = os.path.join(td, "run.sfrm")          # no trailing digits
        f = _synth_frame(12.0, D=50.0, px=0.1, nrows=64, ncols=64,
                         beam_col=20.0, beam_row=32.0)
        tilted = TiltedPanel.from_frame(f)
        img, _ = _synth_image(tilted, spots=((4.0, 0.0),))
        write_frame(src, img, f, two_theta_deg=12.0,
                    beam_col_px=f.beam_col_px, beam_row_px=f.beam_row_px,
                    distance_mm=f.distance_mm)
        out_dir = os.path.join(td, "out")
        args = build_parser().parse_args(["transform", src, "-o", out_dir])
        assert cmd_transform(args) == 0
        names = sorted(os.listdir(out_dir))
        # same name as the input, only the extension changes
        assert names == ["run.img"], names
        assert re.search(r"\d+\.img$", names[0]) is None  # warn-only case

        # digits anywhere in the stem are not enough: the SUFFIX breaks the
        # trailing-digit run, so the frame number is appended here too
        src2 = os.path.join(td, "run_0003.sfrm")
        write_frame(src2, img, f, two_theta_deg=12.0,
                    beam_col_px=f.beam_col_px, beam_row_px=f.beam_row_px,
                    distance_mm=f.distance_mm)
        out_dir2 = os.path.join(td, "out2")
        args2 = build_parser().parse_args(["transform", src2, "-o", out_dir2])
        assert cmd_transform(args2) == 0
        names2 = sorted(os.listdir(out_dir2))
        assert names2 == ["run_0003.img"], names2
        assert re.search(r"\d+\.img$", names2[0])





def test_scan_increment(tmpdir):
    """The oscillation increment survives write -> read -> transform.

    write_frame stamps START/INCREME from the parsed fields (a stale copied
    INCREME card used to leak the wrong increment into .sfrm outputs and
    from there into the .img OSC_RANGE); the .img header must carry the
    per-frame angle and the increment.
    """
    import tempfile

    with tempfile.TemporaryDirectory(dir=tmpdir) as td:
        src = os.path.join(td, "inc_0001.sfrm")
        f = _synth_frame(0.0, D=50.0, px=0.1, nrows=64, ncols=64,
                         beam_col=20.0, beam_row=32.0)
        f.scan_start = 5.25
        f.frame_angle = 5.25
        f.scan_increme = 0.25
        img, _ = _synth_image(TiltedPanel.from_frame(f), spots=((4.0, 0.0),))
        write_frame(src, img, f, two_theta_deg=0.0,
                    beam_col_px=f.beam_col_px, beam_row_px=f.beam_row_px,
                    distance_mm=f.distance_mm)

        # 1. SIMX round trip: START/INCREME cards agree with the fields and
        #    the per-frame angle is the START card (reference convention)
        f2, _ = read_frame(src)
        assert abs(f2.scan_start - 5.25) < 1e-9, f2.scan_start
        assert abs(f2.scan_increme - 0.25) < 1e-9, f2.scan_increme
        assert abs(f2.frame_angle - 5.25) < 1e-9, f2.frame_angle

        # 2. .img output: OSC_START = per-frame angle, OSC_RANGE = increment
        dst = os.path.join(td, "inc_0001_flat.img")
        transform_frame(src, dst, interp="nearest", fmt="img",
                        beam_col=31.5, beam_row=31.5)
        with open(dst, "rb") as fh:
            items, _hb = parse_smv_header(fh.read(65536))
        assert abs(float(items["OSC_START"]) - 5.25) < 1e-4, items["OSC_START"]
        assert abs(float(items["OSC_RANGE"]) - 0.25) < 1e-4, items["OSC_RANGE"]

        # 3. mksynth-style: a non-default oscillation width round trips
        src3 = os.path.join(td, "inc2_0001.sfrm")
        f3 = _synth_frame(0.0, D=50.0, px=0.1, nrows=64, ncols=64,
                          beam_col=20.0, beam_row=32.0)
        f3.scan_start = 0.0
        f3.scan_increme = 0.5
        f3.omega_deg = 0.5
        write_frame(src3, img, f3, two_theta_deg=0.0,
                    beam_col_px=f3.beam_col_px, beam_row_px=f3.beam_row_px,
                    distance_mm=f3.distance_mm)
        f4, _ = read_frame(src3)
        assert abs(f4.scan_increme - 0.5) < 1e-9, f4.scan_increme


def test_phi_scan(tmpdir):
    """Per-frame crystal angle: START/OSC_START in, OSC_START+PHI out.

    Following the reference sfrm2imosflm.py: the per-frame spindle/crystal
    angle comes from the START card (SIMX) or OSC_START (SMV) - never from
    the PHI item or a per-axis guess - and the .img writer puts the same
    value into OSC_START and PHI.  --phi-start / --recompute-angles supply
    the angle for writers whose header does not advance it.
    """
    import tempfile

    with tempfile.TemporaryDirectory(dir=tmpdir) as td:
        f = _synth_frame(0.0, D=50.0, px=0.1, nrows=64, ncols=64,
                         beam_col=20.0, beam_row=32.0)
        f.scan_increme = 0.5
        img, _ = _synth_image(TiltedPanel.from_frame(f), spots=((4.0, 0.0),))

        # SIMX: per-frame angle from the START card
        paths = []
        for i, ang in enumerate((10.0, 10.5)):
            f.scan_start = ang
            f.frame_angle = ang
            p = os.path.join(td, f"phi_{i+1:04d}.sfrm")
            write_frame(p, img, f, two_theta_deg=0.0,
                        beam_col_px=f.beam_col_px, beam_row_px=f.beam_row_px,
                        distance_mm=f.distance_mm)
            paths.append(p)
        got = [fr.frame_angle for fr, _ in map(read_frame, paths)]
        assert got == [10.0, 10.5], got
        for i, p in enumerate(paths):
            dst = os.path.join(td, f"phi_{i+1:04d}_flat.img")
            transform_frame(p, dst, interp="nearest", fmt="img",
                            beam_col=31.5, beam_row=31.5)
            with open(dst, "rb") as fh:
                items, _hb = parse_smv_header(fh.read(65536))
            expect = 10.0 + 0.5 * i
            assert abs(float(items["PHI"]) - expect) < 1e-4, items["PHI"]
            assert abs(float(items["OSC_START"]) - expect) < 1e-4, items["OSC_START"]

        # SMV: per-frame angle from OSC_START; the PHI item is not a source
        f.scan_start = 20.25
        f.frame_angle = 20.25
        smv = os.path.join(td, "phi_smv_0001.img")
        write_frame(smv, img, f, two_theta_deg=0.0,
                    beam_col_px=f.beam_col_px, beam_row_px=f.beam_row_px,
                    distance_mm=f.distance_mm, fmt="img")
        fr2, _ = read_frame(smv)
        assert abs(fr2.frame_angle - 20.25) < 1e-4, fr2.frame_angle
        raw = open(smv, "rb").read()
        patched = raw.replace(b"PHI=20.2500;", b"PHI= 0.0000;", 1)
        assert patched != raw
        smv2 = os.path.join(td, "phi_smv_nophi_0001.img")
        open(smv2, "wb").write(patched)
        fr3, _ = read_frame(smv2)
        assert abs(fr3.frame_angle - 20.25) < 1e-4, fr3.frame_angle

        # header carries no angle at all: the series override supplies it
        f.scan_start = 0.0
        f.frame_angle = 0.0
        bare = os.path.join(td, "bare_0001.img")
        write_frame(bare, img, f, two_theta_deg=0.0,
                    beam_col_px=f.beam_col_px, beam_row_px=f.beam_row_px,
                    distance_mm=f.distance_mm, fmt="img")
        fr4, _ = read_frame(bare)
        assert fr4.frame_angle == 0.0
        for i in (0, 1):
            dst7 = os.path.join(td, f"bare_{i}_flat.img")
            transform_frame(bare, dst7, interp="nearest", fmt="img",
                            beam_col=31.5, beam_row=31.5,
                            angle_override=10.0 + 0.5 * i)
            with open(dst7, "rb") as fh:
                it7, _h7 = parse_smv_header(fh.read(65536))
            assert abs(float(it7["PHI"]) - (10.0 + 0.5 * i)) < 1e-4, it7["PHI"]

TESTS = [
    test_identity_mapping,
    test_beam_is_centred,
    test_roundtrip_is_bijective,
    test_solid_angle_is_preserved,
    test_rotation_matches_closed_form,
    test_omega_axis_selects_the_swing_direction,
    test_beamstop_localization,
    test_sign_is_recovered_from_the_shadow,
    test_sfrm_roundtrip,
    test_end_to_end,
    test_jacobian_apply_flag,
    test_smv_output,
    test_output_naming,
    test_scan_increment,
    test_phi_scan,
]


def cmd_selftest(args) -> int:
    import tempfile

    with tempfile.TemporaryDirectory() as td:
        failed = 0
        for t in TESTS:
            name = t.__name__[5:]
            if args.tests and not any(n in name for n in args.tests):
                continue
            try:
                if t in (test_end_to_end, test_sfrm_roundtrip,
                         test_jacobian_apply_flag, test_smv_output,
                         test_output_naming, test_scan_increment,
                         test_phi_scan):
                    t(td)
                else:
                    t()
                print(f"  PASS  {name}")
            except Exception as exc:
                failed += 1
                print(f"  FAIL  {name}: {exc}")
                import traceback

                traceback.print_exc(limit=4)
        n = len([t for t in TESTS if not args.tests or
                 any(n in t.__name__[5:] for n in args.tests)])
        print(f"\n{n - failed}/{n} tests passed")
        return 1 if failed else 0


def build_parser():
    p = argparse.ArgumentParser(
        prog="sfrm_flatmap",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    sub = p.add_subparsers(dest="command", required=True)

    sp = sub.add_parser("info", help="report the swung-out geometry of a run")
    sp.add_argument("files", nargs="+")
    sp.add_argument("--two-theta-sign", type=float, default=1.0)
    sp.add_argument("--omega-axis", choices=tuple(OMEGA_AXIS_CHOICES),
                    default="row",
                    help="which detector axis the omega (swing) axis is parallel"
                         " to: 'row' = Bruker D8 default (beam swings along the"
                         " columns), 'column' = beam swings along the rows")
    sp.add_argument("--no-pixels", action="store_true")
    sp.set_defaults(func=cmd_info)

    sp = sub.add_parser(
        "signcheck",
        help="use the beam shadow to decide the 2theta sign / swing axis",
    )
    sp.add_argument("files", nargs="+")
    sp.add_argument("--max-frames", type=int, default=1,
                    help="how many frames to test (default 1)")
    sp.add_argument("--block", type=int, default=8,
                    help="block size for the shadow search")
    sp.add_argument("--beamstop-mm", type=float, default=6.0,
                    help="expected beamstop radius, sets the scoring window")
    sp.add_argument("--no-detpar-yaw", action="store_true")
    sp.set_defaults(func=cmd_signcheck)

    sp = sub.add_parser("transform", help="re-project frames onto a flat detector")
    sp.add_argument("files", nargs="+")
    sp.add_argument("-o", "--out-dir", required=True)
    sp.add_argument("--suffix", default="",
                    help="appended to the input stem; default keeps the "
                         "input's own name (only the extension changes)")
    sp.add_argument("--recompute-angles", action="store_true",
                    help="recompute the per-frame angle as "
                         "first_frame_angle + (frame - first_frame)*increment, "
                         "for writers whose START card does not advance")
    sp.add_argument("--phi-start", type=float, default=None,
                    help="initial phi of the series, for runs whose headers "
                         "carry no per-frame angle: phi(frame i) = "
                         "--phi-start + i * OSC_RANGE/INCREME over the "
                         "sorted file list")
    sp.add_argument("--format", choices=("img", "sfrm"), default="img",
                    help="output format: ADSC SMV (.img, default) or "
                         "Bruker SIMX (.sfrm)")
    sp.add_argument("--interp", choices=("linear", "nearest", "cubic"),
                    default="linear")
    sp.add_argument("--virtual-distance", default="perpendicular",
                    choices=("perpendicular", "slant"))
    sp.add_argument("--vdist", type=float, default=None,
                    help="explicit virtual distance in mm (overrides the choice)")
    sp.add_argument("--beam-col", type=float, default=None,
                    help="beam column in the output (default: image centre)")
    sp.add_argument("--beam-row", type=float, default=None)
    sp.add_argument("--fill", type=float, default=0.0,
                    help="value for output pixels with no source data")
    sp.add_argument("--two-theta-sign", type=float, default=1.0)
    sp.add_argument("--omega-axis", choices=tuple(OMEGA_AXIS_CHOICES),
                    default="row",
                    help="swing axis: 'row' (Bruker default) or 'column'")
    sp.add_argument("--no-detpar-yaw", action="store_true")
    sp.add_argument("--band", type=int, default=512,
                    help="row band size for the resampling (memory control)")
    sp.add_argument("--jacobian", choices=("none", "apply"), default="none",
                    help="none: counts as recorded (the reprojection is "
                         "photometrically neutral, Jacobian identically 1); "
                         "apply: divide by the per-pixel solid angle so "
                         "intensities read as flux per solid angle "
                         "(median-normalised for display scale)")
    sp.add_argument("--write-mask", action="store_true",
                    help="also save a *_mask.npy of valid pixels")
    sp.add_argument("--quiet", action="store_true")
    sp.set_defaults(func=cmd_transform)

    sp = sub.add_parser(
        "mksynth", help="write a synthetic swung-out run (for trying it out)"
    )
    sp.add_argument("--out", required=True)
    sp.add_argument("--two-theta", type=float, default=12.0)
    sp.add_argument("--distance", type=float, default=100.0)
    sp.add_argument("--pixel-size", type=float, default=0.1)
    sp.add_argument("--nrows", type=int, default=512)
    sp.add_argument("--ncols", type=int, default=512)
    sp.add_argument("--beam-col", type=float, default=200.0)
    sp.add_argument("--beam-row", type=float, default=256.0)
    sp.add_argument("--wavelength", type=float, default=0.9796)
    sp.add_argument("--n-frames", type=int, default=3)
    sp.add_argument("--osc-start", type=float, default=0.0)
    sp.add_argument("--osc-width", type=float, default=1.0)
    sp.add_argument("--beamstop-mm", type=float, default=6.0)
    sp.set_defaults(func=cmd_mksynth)

    sp = sub.add_parser("verify", help="check that a frame is flat and centred")
    sp.add_argument("files", nargs="+")
    sp.set_defaults(func=cmd_verify)

    sp = sub.add_parser("selftest", help="run the internal test suite")
    sp.add_argument("tests", nargs="*")
    sp.set_defaults(func=cmd_selftest)

    sp = sub.add_parser(
        "angles",
        help="dump angle-related header items and the parsed per-frame angle",
    )
    sp.add_argument("files", nargs="+")
    sp.set_defaults(func=cmd_angles)

    return p


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
