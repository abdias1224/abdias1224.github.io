#!/usr/bin/env python3
"""
sticker_processor_v5.py  --  PNG/JPG/SVG in, pen G-code + knife-cut G-code out.

v5 adds --gray-fill: solid shapes are hatched with a density that
follows the image brightness (darker = denser hatch) instead of one
solid density everywhere. Off by default; without it v5 behaves
exactly like the previous version. Everything from the earlier fixes
is in: whole-shape fill, true-edge outline rings, MultiPolygon safety,
--corner-round corner control, Windows-safe output names, non-fatal
preview, --no-pause. --flip-x / --flip-y mirror the whole job (pen and
cut together) for machines whose axes run opposite to the file's
frame, which otherwise prints text mirrored.

Pipeline
--------
1. Load the image (PNG, JPG, BMP, TIFF, WebP, or SVG), flatten any
   transparency onto white, threshold to a black/white "ink" mask, and crop
   to the artwork so sizes refer to the drawing itself. SVGs are rendered to
   a bitmap first (needs cairosvg or Inkscape 1.x, see below).
2. PEN LAYER: turn the ink into drawable paths.
      - Large solid shapes are hatched solid. A shape counts as solid when
        any part of it is at least --fill-width thick; the WHOLE connected
        shape is then hatched from its full outline (see
        split_fill_regions / fill_polygons), including thinner parts of
        the same shape such as the arms of a serif "E". This is the fix
        for high-contrast fonts, where the old code hatched only the parts
        that survived a morphological opening and skeletonized the rest
        of each letter into single lines with forked ends. Small solid
        shapes too small to seed (dots, small squares, stars) are also
        treated as solid, and every solid shape gets one outline ring
        drawn on its true edge, so no solid shape is left unoutlined.
      - Everything else is drawn either
          "centerline": skeletonize the strokes so the pen draws each
                        line once
          "contour":    trace the edges of every ink shape
3. CUT LAYER: build the sticker outline from the ink silhouette
      - union everything into filled shapes
      - grow outward by --offset mm
      - smooth: close narrow gaps/concavities, round sharp corners, then
        run Chaikin corner-cutting so a drag knife can follow the path
      - or, with --cut-shape oval / rounded-rect, replace that outline
        with ONE smooth closed loop around the whole design. Smooth
        loops start at the bottom centre every time, which gives the
        knife a predictable place to begin and return to.
4. Scale the artwork to --width/--height, shrinking it if needed so the drawing,
   the cut outline, margins and knife offset all fit on the bed
   (--bed-x / --bed-y).
5. Write three files: <name>_draw.gcode, <name>_cut.gcode,
   <name>_combined.gcode (with a Repetier-Host @pause between tools),
   plus <name>_preview.svg so you can check the result before running it.

Requires:  pip install opencv-python numpy shapely scikit-image
           (shapely >= 2.0)
SVG input: pip install cairosvg   (or have Inkscape 1.x installed; the script
           falls back to its command line if cairosvg is unavailable)

Two-step workflow (add --knife-dx 0): _draw.gcode and _cut.gcode use the SAME X0 Y0.
    1. Put the pen tip over the zero spot, zero X and Y (G92 X0 Y0; leave Z
       alone), run _draw.gcode.
    2. Without moving the material, put the knife tip over the SAME spot,
       zero X and Y again, run _cut.gcode.

Examples:
    python sticker_processor_v5.py drawing.png --width 80 --offset 3 --smooth 2
    python sticker_processor_v5.py logo.svg --bed-x 200 --bed-y 150 --center
    python sticker_processor_v5.py ME360.png --fill-width 2 --pen-width 0.5
        (serif text: each letter is hatched as one whole shape, thin arms
        and serifs included, at the default --fill-width)
    python sticker_processor_v5.py photo.png --gray-fill --gray-levels 5
        (shaded fill: hatch spacing follows the brightness, widest in
        the lightest areas; --threshold may need raising so the light
        areas count as artwork at all)
    python sticker_processor_v5.py logo.png --cut-shape oval
        (one smooth oval sticker outline around the whole design,
        instead of an outline that follows every bump of the artwork;
        --cut-shape rounded-rect does the same with a rounded
        rectangle, handy for square-ish designs)
"""

import argparse
import math
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np
from shapely import affinity
from shapely.geometry import LineString, Polygon
from shapely.ops import substring, unary_union
from skimage.morphology import skeletonize


# --------------------------------------------------------------------------
# 1. Image loading
# --------------------------------------------------------------------------
def rasterize_svg(path, width_px, inkscape_path=None):
    """
    Render an SVG to a bitmap (BGR or BGRA numpy array) width_px pixels wide.
    Tries cairosvg first; if that is not usable, falls back to the Inkscape
    1.x command line.
    """
    # cairosvg raises OSError on import when the Cairo system library is
    # missing, so treat that the same as "not installed".
    try:
        import cairosvg
    except (ImportError, OSError):
        cairosvg = None

    if cairosvg is not None:
        try:
            png = cairosvg.svg2png(url=str(path), output_width=width_px)
        except Exception as exc:
            sys.exit(f"cairosvg could not render {path}: {exc}")
        return cv2.imdecode(np.frombuffer(png, np.uint8), cv2.IMREAD_UNCHANGED)

    # Fallback: Inkscape. Look on PATH, then at the usual Windows location.
    exe = inkscape_path or shutil.which("inkscape")
    win_default = Path(r"C:\Program Files\Inkscape\bin\inkscape.exe")
    if not exe and win_default.exists():
        exe = str(win_default)
    if exe:
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "render.png"
            cmd = [exe, str(path), "--export-type=png", f"--export-filename={out}",
                   f"--export-width={width_px}", "--export-background=white",
                   "--export-background-opacity=1"]
            try:
                subprocess.run(cmd, check=True, capture_output=True)
            except (subprocess.CalledProcessError, OSError) as exc:
                sys.exit(f"Inkscape could not render {path}: {exc}")
            return cv2.imread(str(out), cv2.IMREAD_UNCHANGED)

    sys.exit("Reading SVG files needs either the cairosvg package "
             "(pip install cairosvg) or Inkscape 1.x. You can also pass "
             "--inkscape \"C:\\path\\to\\inkscape.exe\", or export the SVG to PNG yourself.")


def crop_to_ink(mask):
    """Crop the mask to the bounding box of the ink so sizes mean the artwork."""
    ys, xs = np.nonzero(mask)
    if len(xs) == 0:
        sys.exit("No ink found. Check --threshold / --invert.")
    return mask[ys.min():ys.max() + 1, xs.min():xs.max() + 1]


def _read_gray(path, svg_px=2000, inkscape_path=None):
    """Load an image as a grayscale array (transparency flattened on white)."""
    if Path(path).suffix.lower() == ".svg":
        img = rasterize_svg(path, svg_px, inkscape_path)
    else:
        img = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if img is None:
        sys.exit(f"Could not read image: {path}")

    # Flatten transparency onto a white background so transparent areas
    # are not mistaken for black ink.
    if img.ndim == 3 and img.shape[2] == 4:
        alpha = img[:, :, 3:4].astype(float) / 255.0
        rgb = img[:, :, :3].astype(float)
        img = (rgb * alpha + 255.0 * (1.0 - alpha)).astype(np.uint8)

    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img


def load_darkness(path, svg_px=2000, inkscape_path=None):
    """
    Return the image as "darkness": a float array, same shape as the one
    load_ink_mask works on, where 0.0 = white and 1.0 = black. This is
    the brightness signal --gray-fill turns into hatch density.
    """
    return 1.0 - _read_gray(path, svg_px, inkscape_path).astype(float) / 255.0


def load_ink_mask(path, threshold, invert, min_speck_px, svg_px=2000, inkscape_path=None):
    """Return a boolean array where True = ink (the thing to draw/cut around)."""
    gray = _read_gray(path, svg_px, inkscape_path)

    # THRESH_BINARY_INV makes dark pixels (ink) white (255) in the result.
    if threshold is None:
        # Otsu picks the threshold automatically from the histogram.
        _, bw = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    else:
        _, bw = cv2.threshold(gray, threshold, 255, cv2.THRESH_BINARY_INV)

    # For light-on-dark drawings.
    if invert:
        bw = 255 - bw

    # Remove tiny specks (scanner dust, compression noise) by dropping
    # connected components smaller than min_speck_px pixels.
    n, labels, stats, _ = cv2.connectedComponentsWithStats(bw, connectivity=8)
    keep = np.zeros_like(bw)
    for i in range(1, n):
        if stats[i, cv2.CC_STAT_AREA] >= min_speck_px:
            keep[labels == i] = 255
    return keep > 0


# --------------------------------------------------------------------------
# 2. Pen paths (in pixel coordinates, y pointing down)
# --------------------------------------------------------------------------
def contour_paths(mask):
    """Trace the outline of every ink region. Returns closed polylines."""
    contours, _ = cv2.findContours(
        mask.astype(np.uint8), cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE
    )
    paths = []
    for c in contours:
        pts = c[:, 0, :].astype(float)
        if len(pts) < 3:
            continue
        paths.append(np.vstack([pts, pts[0]]))  # close the loop explicitly
    return paths


def skeleton_paths(mask):
    """
    Skeletonize the ink to 1-pixel-wide lines, then walk the skeleton pixels
    and turn them into polylines. A new polyline starts at every endpoint and
    junction, so branches become separate strokes.
    """
    skel = skeletonize(mask)
    ys, xs = np.nonzero(skel)
    pixels = set(zip(xs.tolist(), ys.tolist()))

    def neighbours(p):
        x, y = p
        return [
            (x + dx, y + dy)
            for dx in (-1, 0, 1)
            for dy in (-1, 0, 1)
            if (dx or dy) and (x + dx, y + dy) in pixels
        ]

    nbrs = {p: neighbours(p) for p in pixels}
    degree = {p: len(n) for p, n in nbrs.items()}
    visited = set()  # set of frozenset({pixelA, pixelB}) edges already walked
    paths = []

    def walk(start, nxt):
        """Follow the skeleton from start through nxt until a junction/end."""
        path = [start]
        prev, cur = start, nxt
        visited.add(frozenset((start, nxt)))
        while True:
            path.append(cur)
            # Stop at endpoints, junctions, or when a loop closes on itself.
            if degree[cur] != 2 or cur == start:
                break
            options = [
                n for n in nbrs[cur]
                if n != prev and frozenset((cur, n)) not in visited
            ]
            if not options:
                break
            nxt_pixel = options[0]
            visited.add(frozenset((cur, nxt_pixel)))
            prev, cur = cur, nxt_pixel
        return np.array(path, dtype=float)

    # Pass 1: start from endpoints and junctions.
    for p in pixels:
        if degree[p] != 2:
            for n in nbrs[p]:
                if frozenset((p, n)) not in visited:
                    paths.append(walk(p, n))
    # Pass 2: anything left over is a pure loop (e.g. a drawn circle).
    for p in pixels:
        for n in nbrs[p]:
            if frozenset((p, n)) not in visited:
                paths.append(walk(p, n))
    return paths


# --------------------------------------------------------------------------
# Geometry helpers
# --------------------------------------------------------------------------
def px_to_mm(pts, scale, height_px):
    """Pixel coords (y down) -> millimetres (y up, like the machine bed)."""
    out = np.empty_like(pts, dtype=float)
    out[:, 0] = pts[:, 0] * scale
    out[:, 1] = (height_px - pts[:, 1]) * scale
    return out


def is_closed(pts):
    return len(pts) > 3 and np.allclose(pts[0], pts[-1])


def densify(pts, max_segment_mm):
    """
    Split every segment longer than max_segment_mm into equal pieces no
    longer than that. Points are only added along existing segments, so
    the shape does not change, it just gains vertices. Open paths keep
    their endpoints; closed paths stay closed.
    """
    pts = np.asarray(pts, dtype=float)
    if len(pts) < 2 or not max_segment_mm or max_segment_mm <= 0:
        return pts
    if is_closed(pts):
        core = pts[:-1]
        pairs = [(core[i], core[(i + 1) % len(core)]) for i in range(len(core))]
    else:
        pairs = [(pts[i], pts[i + 1]) for i in range(len(pts) - 1)]
    out = [pts[0]]
    for a, b in pairs:
        seg_len = math.hypot(*(b - a))
        n_sub = max(1, int(math.ceil(seg_len / max_segment_mm)))
        for j in range(1, n_sub):
            out.append(a + (b - a) * (j / n_sub))
        out.append(b)
    return np.array(out)


def chaikin(pts, iterations, max_segment_mm=2.0):
    """
    Chaikin corner cutting: replace every corner with two points at 1/4 and
    3/4 along each segment. Repeating this converges to a smooth curve.
    Open paths keep their endpoints; closed paths stay closed.

    The cut at a corner is 1/4 of the ADJACENT SEGMENT length, so before
    every pass the path is densified to segments of at most
    max_segment_mm. Without that, a path that simplify() has collapsed
    to a few points (a rectangle becomes its 4 corners) gets 1/4 of an
    entire side cut off at every corner and comes out an octagon. With
    the default cap the corner cut is at most 0.5 mm, however long the
    side is. Callers turn a desired corner rounding R into a cap of
    4 * R (see smooth_path).
    """
    pts = np.asarray(pts, dtype=float)
    for _ in range(iterations):
        if len(pts) < 3:
            break
        pts = densify(pts, max_segment_mm)
        if is_closed(pts):
            p = pts[:-1]
            q = np.roll(p, -1, axis=0)
            new = np.empty((2 * len(p), 2))
            new[0::2] = 0.75 * p + 0.25 * q
            new[1::2] = 0.25 * p + 0.75 * q
            pts = np.vstack([new, new[0]])
        else:
            a, b = pts[:-1], pts[1:]
            new = np.empty((2 * len(a), 2))
            new[0::2] = 0.75 * a + 0.25 * b
            new[1::2] = 0.25 * a + 0.75 * b
            pts = np.vstack([pts[0], new, pts[-1]])
    return pts


def smooth_path(pts, simplify_mm, chaikin_iters, corner_round_mm=0.5):
    """
    Simplify away pixel staircase noise, then round the corners.

    corner_round_mm is how far along each edge a corner may be cut,
    in mm: the visible rounding of the corner. 0 keeps corners as sharp
    as simplify() leaves them (no Chaikin at all). Larger values give
    rounder corners, on shapes of any size, because the Chaikin segment
    cap is set to 4x this value (a corner is cut at 1/4 of its segment).
    """
    if len(pts) < 2:
        return pts
    simplified = np.array(LineString(pts).simplify(simplify_mm).coords)
    if chaikin_iters <= 0 or corner_round_mm <= 0:
        return simplified
    return chaikin(simplified, chaikin_iters, max_segment_mm=4.0 * corner_round_mm)


def order_paths(paths, start=(0.0, 0.0)):
    """
    Greedy nearest-neighbour ordering to cut down on travel moves. Paths may be
    reversed if their far end is closer to the current position.
    """
    paths = [np.asarray(p) for p in paths]
    if not paths:
        return []
    # Precompute every path's start and end point so each step is one
    # vectorized distance calculation (fast even with thousands of hatch lines).
    starts = np.array([p[0] for p in paths])
    ends = np.array([p[-1] for p in paths])
    alive = np.ones(len(paths), dtype=bool)
    ordered = []
    cur = np.array(start, dtype=float)
    for _ in range(len(paths)):
        d_start = np.hypot(*(starts - cur).T)
        d_end = np.hypot(*(ends - cur).T)
        d_start[~alive] = np.inf
        d_end[~alive] = np.inf
        i_s, i_e = int(np.argmin(d_start)), int(np.argmin(d_end))
        if d_start[i_s] <= d_end[i_e]:
            i, p = i_s, paths[i_s]
        else:
            i, p = i_e, paths[i_e][::-1]  # reversed: its far end is closer
        alive[i] = False
        ordered.append(p)
        cur = p[-1]
    return ordered


# --------------------------------------------------------------------------
# 2b. Filling large dark areas with hatching
# --------------------------------------------------------------------------
def split_fill_regions(mask, scale, fill_width_mm, pen_width_mm=0.5):
    """
    Separate "solid shapes" from thin strokes, per connected component.

    FIX (was: hatch only what a morphological opening leaves behind):
    the opening is now used only as a SEED detector. A disk of diameter
    fill_width_mm is opened over the ink; any connected component of the
    original mask that the opening touches is a solid shape, and the
    ENTIRE component is returned as fill, at its original outline.
    Components the opening never touches start out as thin strokes.

    Second pass, for solid shapes too small to seed: a component in the
    thin mask whose skeleton is not much longer than the component is
    thick cannot be a stroke, because a stroke's skeleton runs the whole
    length of it. A small solid square, disc, dot or star has a skeleton
    that is just a point or a short cross, so skeletonizing it draws
    almost nothing and it never gets an outline. Such components
    (skeleton length <= 3x their thickest point, and thicker than a pen
    stroke) are promoted to fill as well, so they are outlined and
    hatched like any other solid shape.

    The old code hatched the opened mask itself, so a shape whose
    thickness varies across fill_width_mm (a serif letter is the classic
    case: thick stems, thin arms, serifs and pinched curves) was split
    three ways: its thick cores became disconnected hatched islands,
    everything thinner was skeletonized into single lines, and the
    skeleton forked wherever a thin part flared into a thick one.
    Promoting the whole component is what makes a letter hatch as one
    shape again.

    Trade-off, on purpose: treatment is per component, so a thin stroke
    that TOUCHES a solid shape is part of that shape and gets hatched
    with it instead of being centerlined. Keep line art you want drawn
    as a single stroke from touching a filled shape.

    Returns (fill_mask, thin_mask):
      fill_mask : whole connected shapes that are solid (see above)
      thin_mask : every other ink component, untouched
    """
    r_px = max(1, int(round(fill_width_mm / scale / 2.0)))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r_px + 1, 2 * r_px + 1))
    seed = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_OPEN, kernel) > 0

    # Which original components does the seed touch? Those, in full.
    fill = np.zeros_like(mask)
    if seed.any():
        n, labels = cv2.connectedComponents(mask.astype(np.uint8), connectivity=8)
        if n > 1:
            seeded = np.unique(labels[seed])
            seeded = seeded[seeded != 0]  # 0 is background
            if len(seeded):
                fill = np.isin(labels, seeded)
    thin = mask & ~fill

    # Second pass: promote solid blobs hiding in the thin mask. Each
    # component is examined inside its own bounding box only.
    n, labels, stats, _ = cv2.connectedComponentsWithStats(
        thin.astype(np.uint8), connectivity=8)
    for i in range(1, n):
        x, y, w, h, area = (int(v) for v in stats[i])
        if area == 0:
            continue
        comp = labels[y:y + h, x:x + w] == i
        # Thickest point of the component, from the distance transform.
        # The crop is padded with background first: a shape that fills
        # its own bounding box (any rectangle) has no zero pixel inside
        # the crop, and distanceTransform then returns ~3.4e38 instead
        # of a distance, which would promote plain lines as blobs.
        padded = np.pad(comp, 1, constant_values=False)
        dist = cv2.distanceTransform(padded.astype(np.uint8), cv2.DIST_L2, 5)
        thickest_mm = 2.0 * float(dist.max()) * scale
        if thickest_mm <= 1.2 * pen_width_mm:
            continue  # no thicker than a pen stroke: it is a stroke
        skel_len_mm = float(skeletonize(comp).sum()) * scale
        if skel_len_mm <= 3.0 * thickest_mm:
            fill[y:y + h, x:x + w] |= comp
            thin[y:y + h, x:x + w] &= ~comp
    return fill, thin


def fill_polygons(fill_mask, scale, height_px):
    """Convert the fill mask to shapely polygons (in mm), keeping holes."""
    contours, hier = cv2.findContours(
        fill_mask.astype(np.uint8), cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE
    )
    if hier is None:
        return []
    hier = hier[0]  # each row: [next, previous, first_child, parent]
    polys = []
    for i, c in enumerate(contours):
        if hier[i][3] != -1 or len(c) < 3:
            continue  # skip holes here; they are picked up as children below
        outer = px_to_mm(c[:, 0, :].astype(float), scale, height_px)
        holes = []
        child = hier[i][2]
        while child != -1:
            if len(contours[child]) >= 3:
                holes.append(px_to_mm(contours[child][:, 0, :].astype(float), scale, height_px))
            child = hier[child][0]
        fixed = Polygon(outer, holes).buffer(0)
        # buffer(0) can split a self-touching outline (two lobes joined
        # at a single point, so the contour passes through that point
        # twice) into a MultiPolygon. This function promises polygons,
        # so store the pieces as separate polygons.
        pieces = [fixed] if fixed.geom_type == "Polygon" else list(getattr(fixed, "geoms", []))
        for piece in pieces:
            if piece.geom_type == "Polygon" and not piece.is_empty:
                polys.append(piece)
    return polys


def hatch_polygon(poly, spacing, angle_deg):
    """
    Fill a polygon with parallel lines. The polygon is rotated so the hatch
    lines are horizontal, scanned top to bottom, clipped to the polygon, and
    rotated back. Holes are respected automatically by the clipping.
    """
    rot = affinity.rotate(poly, -angle_deg, origin=(0, 0))
    minx, miny, maxx, maxy = rot.bounds
    lines = []
    y = miny + spacing / 2.0
    while y < maxy:
        hit = LineString([(minx - 1.0, y), (maxx + 1.0, y)]).intersection(rot)
        for seg in getattr(hit, "geoms", [hit]):
            if seg.geom_type == "LineString" and seg.length > 0:
                back = affinity.rotate(seg, angle_deg, origin=(0, 0))
                lines.append(np.array(back.coords))
        y += spacing
    return lines


def build_fill_paths(polygons, pen_width, angle_deg, simplify_mm, chaikin_iters,
                     corner_round_mm=0.5, spacing=None, draw_rings=True,
                     draw_hatch=True):
    """
    Hatch whole filled polygons (from fill_polygons, so: full shapes,
    holes included), not the eroded cores of them.

    The HATCH is clipped to the shape inset by half a pen width, so the
    hatch lines themselves do not bleed past the original edge; hatch
    spacing is a little under one pen width so the lines overlap and
    leave no white gaps. A part thinner than one pen width insets to
    nothing, so fall back to hatching the uninset polygon for that part.

    The OUTLINE ring is always drawn from the ORIGINAL polygon, never
    from the inset one. Insetting can split one shape into several parts
    (a pinched neck narrower than a pen width is the usual case) or drop
    a thin lobe entirely, and rings drawn from the inset parts then
    surround the pieces instead of the shape, or miss a piece outright.
    A ring on the true edge is also what --pen-mode contour already
    draws. It puts half a pen width of ink outside the silhouette; the
    inset hatch keeps the rest of the ink inside it.

    spacing    : override the hatch spacing (default 0.8 * pen_width).
                 Used by the brightness fill, one spacing per tone band.
    draw_rings : set False to hatch without outline rings (the
                 brightness fill draws the rings once, from the full
                 shapes, not once per tone band).
    draw_hatch : set False to draw only the outline rings.
    """
    paths = []
    if spacing is None:
        spacing = 0.8 * pen_width
    for shape in polygons:
        # Work piece by piece: a MultiPolygon has no single .exterior
        # ring. fill_polygons() already splits these, but accept one
        # here too rather than crash on it.
        pieces = [shape] if shape.geom_type == "Polygon" else list(getattr(shape, "geoms", []))
        for poly in pieces:
            if poly.geom_type != "Polygon" or poly.is_empty:
                continue
            if draw_hatch:
                inner = poly.buffer(-pen_width / 2.0)
                parts = [p for p in getattr(inner, "geoms", [inner])
                         if p.geom_type == "Polygon" and not p.is_empty]
                if not parts:
                    parts = [poly]  # too thin to inset: hatch it as it is
                for part in parts:
                    paths.extend(hatch_polygon(part, spacing, angle_deg))
            if not draw_rings:
                continue
            # One outline ring per exterior / hole of the whole shape.
            rings = [poly.exterior] + list(poly.interiors)
            for ring in rings:
                paths.append(smooth_path(np.array(ring.coords), simplify_mm, chaikin_iters,
                                         corner_round_mm=corner_round_mm))
    return paths


def build_gray_fill_paths(fill_mask, darkness, scale, height_px, pen_width,
                          angle_deg, simplify_mm, chaikin_iters,
                          corner_round_mm=0.5, levels=4):
    """
    Brightness fill (--gray-fill): hatch density follows image darkness.

    The fill area is sliced into `levels` tone bands by the darkness
    map (0 = white, 1 = black). Each band is hatched at its own
    spacing, spacing = solid_spacing / band_darkness, so line density
    is proportional to darkness: solid black keeps the normal solid
    spacing (0.8 * pen_width), a mid grey gets roughly double spacing,
    a light grey four times, and so on. A band's darkness is the top
    of its range, so pure black art lands entirely in the top band at
    exactly the normal spacing and comes out identical to the solid
    fill. Outline rings are drawn once, from the full shapes, exactly
    as in the solid fill; only the hatch is banded.

    Thin strokes are not affected: a single centerline cannot express
    tone, so strokes are drawn once whatever their brightness.
    """
    paths = []
    if levels < 1:
        levels = 1
    base_spacing = 0.8 * pen_width
    for k in range(levels):
        lo = k / levels
        hi = (k + 1) / levels
        if k == levels - 1:
            band = fill_mask & (darkness >= lo) & (darkness <= hi)
        else:
            band = fill_mask & (darkness >= lo) & (darkness < hi)
        if not band.any():
            continue
        polys = fill_polygons(band, scale, height_px)
        if not polys:
            continue
        paths.extend(build_fill_paths(
            polys, pen_width, angle_deg, simplify_mm, chaikin_iters,
            corner_round_mm=corner_round_mm,
            spacing=base_spacing / hi, draw_rings=False))
    # Rings once, from the full shapes, with the hatch switched off.
    paths.extend(build_fill_paths(
        fill_polygons(fill_mask, scale, height_px),
        pen_width, angle_deg, simplify_mm, chaikin_iters,
        corner_round_mm=corner_round_mm, draw_hatch=False))
    return paths


# --------------------------------------------------------------------------
# 3. Cut outline
# --------------------------------------------------------------------------
def _ellipse_cut_ring(shape):
    """
    Smallest axis-aligned ellipse, centred on the shape's bounds and
    keeping the bounds' aspect ratio, that still contains the whole
    (already offset) shape. Scaling is solved from the shape's own
    outline points: an ellipse through the bounds' edge midpoints
    would leave the bounds' corners outside it, so it is grown by
    sqrt(max((dx/a)^2 + (dy/b)^2)) over those points until every one
    of them is inside. The ring starts at the bottom centre and runs
    counter-clockwise, so the knife always starts and returns to the
    same predictable point.
    """
    minx, miny, maxx, maxy = shape.bounds
    cx, cy = (minx + maxx) / 2.0, (miny + maxy) / 2.0
    a0 = max((maxx - minx) / 2.0, 0.25)
    b0 = max((maxy - miny) / 2.0, 0.25)
    polys = [shape] if shape.geom_type == "Polygon" else list(getattr(shape, "geoms", []))
    pts = np.vstack([np.array(p.exterior.coords) for p in polys
                     if p.geom_type == "Polygon" and not p.is_empty])
    q = ((pts[:, 0] - cx) / a0) ** 2 + ((pts[:, 1] - cy) / b0) ** 2
    grow = math.sqrt(max(float(q.max()), 1.0))
    a, b = a0 * grow, b0 * grow
    # Enough points that no chord sags more than ~0.05 mm inside the
    # true ellipse, and never fewer than 96.
    n = int(min(360, max(96, math.ceil(2.0 * math.pi * max(a, b) / 1.0))))
    t = np.linspace(0.0, 2.0 * math.pi, n + 1) - math.pi / 2.0
    return np.column_stack([cx + a * np.cos(t), cy + b * np.sin(t)])


def _rounded_rect_cut_ring(shape, smooth):
    """
    Rounded rectangle around the shape's bounds, expanded just enough
    that the whole (already offset) shape stays inside it: rounding a
    corner cuts across where the bounds' corner was, so the rectangle
    is grown uniformly until every outline point of the shape fits.
    The corner radius follows --smooth (3x it, at least 5 mm, capped
    by the shape's size). Like the oval, the ring starts at the bottom
    centre and runs counter-clockwise.
    """
    minx, miny, maxx, maxy = shape.bounds
    cx, cy = (minx + maxx) / 2.0, (miny + maxy) / 2.0
    a0, b0 = (maxx - minx) / 2.0, (maxy - miny) / 2.0
    radius = min(0.9 * min(a0, b0), max(5.0, 3.0 * smooth))
    polys = [shape] if shape.geom_type == "Polygon" else list(getattr(shape, "geoms", []))
    pts = np.vstack([np.array(p.exterior.coords) for p in polys
                     if p.geom_type == "Polygon" and not p.is_empty])
    rel = np.abs(pts - np.array([cx, cy]))

    def fits(extra):
        a, b = a0 + extra, b0 + extra
        dx = np.maximum(rel[:, 0] - (a - radius), 0.0)
        dy = np.maximum(rel[:, 1] - (b - radius), 0.0)
        return bool(np.all(rel[:, 0] <= a + 1e-9) and np.all(rel[:, 1] <= b + 1e-9)
                    and np.all(dx * dx + dy * dy <= radius * radius + 1e-9))

    extra = 0.0
    if not fits(0.0):
        hi = 1.0
        while not fits(hi) and hi < 4.0 * max(a0, b0) + 10.0:
            hi *= 2.0
        lo = 0.0
        for _ in range(40):
            mid = (lo + hi) / 2.0
            if fits(mid):
                hi = mid
            else:
                lo = mid
        extra = hi
    a, b = a0 + extra, b0 + extra

    # Arc points every ~4 degrees, at least 6 per corner.
    steps = max(6, int(math.ceil(radius / 0.35)))
    corners = [  # (centre, start angle) counter-clockwise from bottom-right
        ((cx + a - radius, cy - b + radius), -90.0),
        ((cx + a - radius, cy + b - radius), 0.0),
        ((cx - a + radius, cy + b - radius), 90.0),
        ((cx - a + radius, cy - b + radius), 180.0),
    ]
    path = [(cx, cy - b)]  # bottom centre: the start/return point
    # Bottom edge to the right corner, then up and around.
    path.append((cx + a - radius, cy - b))
    for (ccx, ccy), start_deg in corners:
        for i in range(1, steps + 1):
            ang = math.radians(start_deg + 90.0 * i / steps)
            path.append((ccx + radius * math.cos(ang), ccy + radius * math.sin(ang)))
        # Straight edge following this corner, except after the last
        # corner, whose edge is the bottom edge back to the start.
        if start_deg == -90.0:
            path.append((cx + a, cy + b - radius))
        elif start_deg == 0.0:
            path.append((cx - a + radius, cy + b))
        elif start_deg == 90.0:
            path.append((cx - a, cy - b + radius))
    path.append((cx, cy - b))
    return np.array(path, dtype=float)


def build_cut_rings(mask, scale, height_px, offset, smooth, simplify_mm,
                    chaikin_iters, min_area_mm2, corner_round_mm=0.5,
                    cut_shape="outline"):
    """
    Build the sticker outline(s) as closed polylines in millimetres.

    offset : how far outside the ink the cut line sits
    smooth : radius used to fill narrow gaps and round corners; bigger values
             merge nearby shapes into one blob and give gentler curves
    cut_shape : "outline" follows the ink silhouette (the behaviour
             above). "oval" / "rounded-rect" instead return ONE smooth
             loop around the whole offset silhouette, for knives that
             struggle with the outline's many direction changes. The
             loop is grown until it contains the normal offset outline
             everywhere, so the --offset clearance is kept; it starts
             at the bottom centre every run.
    """
    # External contours only: each connected ink blob becomes one filled shape,
    # so enclosed holes (the inside of a drawn circle) get ignored. That is
    # what we want, since the sticker is cut around the outside.
    contours, _ = cv2.findContours(
        mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE
    )
    parts = []
    for c in contours:
        pts = px_to_mm(c[:, 0, :].astype(float), scale, height_px)
        if len(pts) < 2:
            continue
        # A 1-pixel-wide stroke produces a degenerate (zero-area) polygon, so
        # also add the contour as a line thickened by half a pixel. This keeps
        # thin features alive through the union.
        line = LineString(np.vstack([pts, pts[0]])).buffer(0.5 * scale)
        if len(pts) >= 3:
            line = unary_union([line, Polygon(pts).buffer(0)])
        parts.append(line)
    if not parts:
        return []

    shape = unary_union(parts)
    quad = 16  # segments per quarter circle for round joins

    # CLOSING: grow by (offset + smooth) then shrink by smooth. Net growth is
    # exactly `offset`, but gaps narrower than 2*smooth are bridged and sharp
    # inside corners are filled.
    shape = shape.buffer(offset + smooth, quad_segs=quad).buffer(-smooth, quad_segs=quad)
    # OPENING: shrink then grow by smooth to round off sharp outside corners
    # and drop any thin spikes.
    if smooth > 0:
        shape = shape.buffer(-smooth, quad_segs=quad).buffer(smooth, quad_segs=quad)

    polys = [shape] if shape.geom_type == "Polygon" else list(getattr(shape, "geoms", []))

    # Smooth modes: ONE loop around the whole offset silhouette
    # instead of a ring per blob following the silhouette's bumps.
    if cut_shape in ("oval", "rounded-rect", "rounded-square"):
        if cut_shape == "oval":
            ring = _ellipse_cut_ring(shape)
        else:
            ring = _rounded_rect_cut_ring(shape, smooth)
        if Polygon(ring).area >= min_area_mm2:
            return [ring]
        return []

    rings = []
    for poly in polys:
        if poly.geom_type != "Polygon" or poly.area < min_area_mm2:
            continue
        # Use only the exterior ring (interior holes are not cut out).
        ring = np.array(Polygon(poly.exterior).simplify(simplify_mm).exterior.coords)
        if chaikin_iters > 0 and corner_round_mm > 0:
            ring = chaikin(ring, chaikin_iters, max_segment_mm=4.0 * corner_round_mm)
        rings.append(ring)
    return rings


def add_overlap(ring, overlap_mm):
    """
    Continue a closed ring past its start point by overlap_mm so the blade
    fully severs the start/end junction (the blade lifts out slightly late).
    """
    if overlap_mm <= 0:
        return ring
    line = LineString(ring)
    extra = np.array(substring(line, 0, min(overlap_mm, line.length)).coords)
    return np.vstack([ring, extra[1:]])


# --------------------------------------------------------------------------
# 4. G-code output
# --------------------------------------------------------------------------
def gcode_lines(title, paths, z_up, z_down, feed_xy, feed_travel, feed_z,
                join_tol, shift=(0.0, 0.0), set_absolute=False, steps=None):
    """
    Build G-code lines for a list of polylines.

    shift     : subtracted from every coordinate (used for the knife/pen offset)
    join_tol  : if the next path starts within this distance of where the last
                one ended, keep the tool down instead of lifting. This stitches
                together the tiny breaks left by skeleton tracing.
    set_absolute : if True, emit G90 at the top. Off by default, so the file
                never changes the machine's positioning mode. All coordinates
                written here are absolute, so the machine must already be in
                absolute mode (G90) when the file runs.
    steps     : optional (x, y, z) steps per mm. If given, an M92 line is written
                right after the units line, before any move, so every move in the
                file runs with these values.
    """
    sx, sy = shift
    out = [f"; {title}", "G21 ; millimetres"]
    if steps is not None:
        out.append(f"M92 X{steps[0]:g} Y{steps[1]:g} Z{steps[2]:g} ; steps per mm")
    if set_absolute:
        out.append("G90 ; absolute positioning")
    out.append(f"G0 Z{z_up:.3f} F{feed_z:.0f}")
    tool_down = False
    last = None
    for p in paths:
        x0, y0 = p[0]
        near_last = last is not None and math.hypot(x0 - last[0], y0 - last[1]) <= join_tol
        if tool_down and near_last:
            out.append(f"G1 X{x0 - sx:.3f} Y{y0 - sy:.3f} F{feed_xy:.0f}")
        else:
            if tool_down:
                out.append(f"G0 Z{z_up:.3f} F{feed_z:.0f}")
            out.append(f"G0 X{x0 - sx:.3f} Y{y0 - sy:.3f} F{feed_travel:.0f}")
            out.append(f"G1 Z{z_down:.3f} F{feed_z:.0f}")
            tool_down = True
        for x, y in p[1:]:
            out.append(f"G1 X{x - sx:.3f} Y{y - sy:.3f} F{feed_xy:.0f}")
        last = p[-1]
    out.append(f"G0 Z{z_up:.3f} F{feed_z:.0f}")
    out.append(f"G0 X0 Y0 F{feed_travel:.0f} ; park")
    return out


_WINDOWS_RESERVED = ({"CON", "PRN", "AUX", "NUL"}
                     | {f"COM{i}" for i in range(1, 10)}
                     | {f"LPT{i}" for i in range(1, 10)})


def safe_output_name(raw):
    """
    Turn an input file name into an output prefix Windows accepts.

    Output names are built straight from the input file's stem, so a
    name containing a character Windows forbids in file names
    (< > : " / \\ | ? * or control characters), a trailing dot or space,
    or a reserved device name (CON, PRN, AUX, NUL, COM1, ...) makes the
    OS refuse the file with OSError [Errno 22] Invalid argument. Such
    characters are replaced with underscores here, once, so every
    output file of the run uses the same cleaned-up prefix.
    """
    name = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", str(raw)).strip()
    name = name.rstrip(". ")
    if not name:
        name = "sticker"
    if name.split(".")[0].upper() in _WINDOWS_RESERVED:
        name = "_" + name
    return name[:80].rstrip(". ") or "sticker"


def write_preview_svg(path, pen_paths, cut_rings, margin):
    """Tiny SVG preview in mm: pen in black, cut line in red."""
    allpts = np.vstack(list(pen_paths) + list(cut_rings))
    w = allpts[:, 0].max() + margin
    h = allpts[:, 1].max() + margin

    def d(p):
        # Flip Y so the SVG matches the machine's orientation (y up).
        return "M " + " L ".join(f"{x:.2f},{h - y:.2f}" for x, y in p)

    body = [f'<path d="{d(p)}" fill="none" stroke="black" stroke-width="0.3"/>'
            for p in pen_paths]
    body += [f'<path d="{d(r)}" fill="none" stroke="red" stroke-width="0.3"/>'
             for r in cut_rings]
    svg = (f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}mm" height="{h}mm" '
           f'viewBox="0 0 {w:.2f} {h:.2f}"><rect width="100%" height="100%" '
           f'fill="white"/>{"".join(body)}</svg>')
    Path(path).write_text(svg, encoding="utf-8")


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("image", help="input image: PNG, JPG, BMP, TIFF, WebP or SVG")
    ap.add_argument("--out-dir", default=".", help="where to write the output files")
    ap.add_argument("--name", default=None, help="output file prefix (default: image name)")

    g = ap.add_argument_group("image / scale")
    g.add_argument("--width", type=float, default=None,
                   help="drawing width in mm (the artwork itself, not counting the cut offset)")
    g.add_argument("--height", type=float, default=None,
                   help="drawing height in mm; with --width the art fits inside both, "
                        "keeping its proportions. With neither: fills the bed, or 80 mm wide "
                        "if no bed size is given")
    g.add_argument("--svg-px", type=int, default=2000,
                   help="pixel width an SVG is rendered at before processing (default 2000)")
    g.add_argument("--inkscape", default=None, help="path to inkscape executable (SVG fallback)")
    g.add_argument("--threshold", type=int, default=None, help="0-255 cutoff (default: Otsu auto)")
    g.add_argument("--invert", action="store_true", help="use for light drawings on dark background")
    g.add_argument("--speck", type=int, default=8, help="drop ink blobs under this many pixels")
    g.add_argument("--flip-x", action="store_true",
                   help="mirror the whole job left-right, pen and cut together; "
                        "use when prints come out mirrored horizontally (mirror writing)")
    g.add_argument("--flip-y", action="store_true",
                   help="mirror the whole job front-to-back, pen and cut together; "
                        "use when prints come out mirrored vertically")

    g = ap.add_argument_group("build plate")
    g.add_argument("--bed-x", type=float, default=110, help="usable bed size in X (mm)")
    g.add_argument("--bed-y", type=float, default=210, help="usable bed size in Y (mm)")
    g.add_argument("--margin", type=float, default=5.0,
                   help="clearance from the bed edges / origin (mm, default 5)")
    g.add_argument("--center", action="store_true",
                   help="center the job on the bed (needs --bed-x / --bed-y) "
                        "instead of placing it at the origin corner")

    g = ap.add_argument_group("pen")
    g.add_argument("--pen-mode", choices=["centerline", "contour"], default="centerline",
                   help="centerline = draw each stroke once; contour = trace shape edges")
    g.add_argument("--min-stroke", type=float, default=0.8, help="drop pen strokes shorter than this (mm)")
    g.add_argument("--no-fill", action="store_true",
                   help="do not hatch large dark areas (they are filled by default)")
    g.add_argument("--fill-width", type=float, default=2.0,
                   help="a connected shape with any part thicker than this (mm) is "
                        "hatched whole, as one solid shape, thinner parts of the "
                        "same shape included (default 2)")
    g.add_argument("--pen-width", type=float, default=0.5,
                   help="line width your pen actually draws (mm); sets hatch spacing")
    g.add_argument("--fill-angle", type=float, default=45.0, help="hatch line angle in degrees")
    g.add_argument("--gray-fill", "--brightness-hatch", dest="gray_fill", action="store_true",
                   help="hatch filled shapes with a density that follows the image "
                        "brightness: darker areas get denser hatch, lighter areas "
                        "sparser (default off: solid hatch everywhere)")
    g.add_argument("--gray-levels", type=int, default=4,
                   help="number of brightness bands used by --gray-fill (default 4); "
                        "1 makes --gray-fill behave like the solid fill")

    g = ap.add_argument_group("cut outline")
    g.add_argument("--cut-shape", choices=["outline", "oval", "rounded-rect", "rounded-square"],
                   default="outline",
                   help="outline = the cut follows the artwork's silhouette (default). "
                        "oval / rounded-rect = one smooth closed loop around the whole "
                        "design instead, keeping the --offset clearance; easier on the "
                        "knife and it starts/returns at the bottom centre every time. "
                        "rounded-square is the same as rounded-rect (the design's own "
                        "proportions decide how square it is)")
    g.add_argument("--offset", type=float, default=4, help="cut distance outside the drawing (mm)")
    g.add_argument("--smooth", type=float, default=2,
                   help="smoothing radius (mm); raise to merge nearby shapes and soften curves")
    g.add_argument("--min-area", type=float, default=4.0, help="drop cut shapes smaller than this (mm^2)")
    g.add_argument("--overlap", type=float, default=6, help="extra cut past the start point (mm)")

    g = ap.add_argument_group("path quality")
    g.add_argument("--simplify", type=float, default=0.05, help="simplification tolerance (mm)")
    g.add_argument("--chaikin", type=int, default=1, help="corner-cutting passes (0 = off)")
    g.add_argument("--corner-round", type=float, default=0.0,
                   help="corner rounding in mm: how far along each edge a corner may "
                        "be cut (default 0.5). Larger = rounder corners, on shapes of "
                        "any size; 0 = keep corners sharp. Applies to pen paths and "
                        "to the cut outline")

    g = ap.add_argument_group("machine")
    g.add_argument("--pen-up", type=float, default=0.5)
    g.add_argument("--pen-down", type=float, default=0.0,
                   help="Z where the pen touches the paper (default 0.0)")
    g.add_argument("--knife-up", type=float, default=3.0)
    g.add_argument("--knife-down", type=float, default=11.2,
                   help="Z where the knife cuts (default 8.10); tune on scrap so it "
                        "cuts the vinyl but not the backing")
    g.add_argument("--draw-feed", type=float, default=1200)
    g.add_argument("--cut-feed", type=float, default=300)
    g.add_argument("--travel-feed", type=float, default=5000)
    g.add_argument("--z-feed", type=float, default=600)
    g.add_argument("--join-tol", type=float, default=0.3,
                   help="keep pen down across gaps smaller than this (mm)")
    g.add_argument("--knife-dx", type=float, default=0,
                   help="knife tip X position minus pen tip X position (mm). Use 0 if you "
                        "re-zero the knife on the pen's reference point before cutting")
    g.add_argument("--knife-dy", type=float, default=-47.14,
                   help="knife tip Y position minus pen tip Y position (mm)")
    g.add_argument("--steps-x", type=float, default=80, help="X steps per mm written as M92 (default 80)")
    g.add_argument("--steps-y", type=float, default=80, help="Y steps per mm written as M92 (default 80)")
    g.add_argument("--steps-z", type=float, default=400, help="Z steps per mm written as M92 (default 400)")
    g.add_argument("--no-m92", action="store_true",
                   help="do not write an M92 line (use the steps per mm already in the firmware)")
    g.add_argument("--set-absolute", action="store_true",
                   help="write G90 at the top of each G-code file (off by default so the "
                        "file does not change the machine's positioning mode)")
    g.add_argument("--pause-cmd", default="@pause Swap pen for knife, then resume",
                   help="host command inserted between draw and cut in the combined file")
    g.add_argument("--no-pause", action="store_true",
                   help="put no pause between draw and cut in the combined file, so "
                        "it runs straight through (same as --pause-cmd \"\")")
    args = ap.parse_args()

    # ---- load and scale ---------------------------------------------------
    mask = load_ink_mask(args.image, args.threshold, args.invert, args.speck,
                         args.svg_px, args.inkscape)
    # Brightness map for --gray-fill, cropped with the mask below. With
    # --invert the artwork is the light part, so flip the signal too.
    darkness = None
    if args.gray_fill:
        darkness = load_darkness(args.image, args.svg_px, args.inkscape)
        if args.invert:
            darkness = 1.0 - darkness
        ys0, xs0 = np.nonzero(mask)
        if len(xs0):
            darkness = darkness[ys0.min():ys0.max() + 1, xs0.min():xs0.max() + 1]
    mask = crop_to_ink(mask)  # from here on, "width" means the artwork's width
    height_px, width_px = mask.shape

    # How much bigger than the artwork the job gets: the cut line sits
    # `offset` outside on every side, and the knife/pen position difference
    # needs extra travel on the bed.
    kd = np.array([args.knife_dx, args.knife_dy])
    extra = 2 * args.offset + np.abs(kd)           # per axis: [x, y]
    if args.cut_shape in ("rounded-rect", "rounded-square"):
        # A rounded rectangle may grow a little past the offset
        # outline's bounds so its rounded corners still contain the
        # design; budget for that growth when sizing the job.
        extra = extra + 0.9 * max(5.0, 3.0 * args.smooth)
    art_px = np.array([width_px, height_px], dtype=float)

    # Largest scale that keeps everything on the bed.
    limit = None
    for axis, bed in enumerate((args.bed_x, args.bed_y)):
        if bed:
            if args.cut_shape == "oval":
                # The smallest oval containing a shape can be up to
                # sqrt(2)x the shape's size, so budget for the worst
                # case; otherwise an oval around wide, flat artwork
                # would size for the outline and land off the bed.
                room = ((bed - 2 * args.margin - abs(kd[axis])) / math.sqrt(2.0)
                        - 2 * args.offset)
            else:
                room = bed - 2 * args.margin - extra[axis]
            if room <= 0:
                sys.exit(f"The {'XY'[axis]} bed size ({bed} mm) is too small for the margin, "
                         f"cut offset and knife offset.")
            axis_limit = room / art_px[axis]
            limit = axis_limit if limit is None else min(limit, axis_limit)

    # Size the user asked for (the smaller scale wins if both are given).
    wanted = [v / art_px[i] for i, v in enumerate((args.width, args.height)) if v]
    requested = min(wanted) if wanted else None

    if requested is None:
        scale = limit if limit is not None else 80.0 / width_px
    elif limit is not None and requested > limit:
        scale = limit
        print(f"Note: requested size does not fit the bed; shrunk to "
              f"{width_px * scale:.1f} x {height_px * scale:.1f} mm.")
    else:
        scale = requested
    print(f"Drawing {width_px}x{height_px}px -> {width_px * scale:.1f} x {height_px * scale:.1f} mm")

    # ---- pen paths --------------------------------------------------------
    # Solid shapes are hatched whole; everything thinner is traced as strokes.
    # (The cut outline below always uses the full mask, fills included.)
    thin_mask = mask
    fill_paths = []
    if not args.no_fill:
        fill_mask, thin_mask = split_fill_regions(mask, scale, args.fill_width,
                                                  pen_width_mm=args.pen_width)
        if fill_mask.any():
            # FIX: fill_polygons() is fed the FULL mask of each seeded
            # shape (full outline, holes kept), not the opened/eroded
            # core split_fill_regions used to hand it. build_fill_paths
            # therefore hatches one whole letter per polygon.
            fill_polys = fill_polygons(fill_mask, scale, height_px)
            if darkness is not None:
                fill_paths = build_gray_fill_paths(
                    fill_mask, darkness, scale, height_px, args.pen_width,
                    args.fill_angle, args.simplify, args.chaikin,
                    corner_round_mm=args.corner_round, levels=args.gray_levels)
                dvals = darkness[fill_mask]
                print(f"Gray fill: {args.gray_levels} brightness band(s), "
                      f"darkness inside solid shapes "
                      f"{dvals.min():.2f}..{dvals.max():.2f} (1 = black)")
            else:
                fill_paths = build_fill_paths(fill_polys, args.pen_width,
                                              args.fill_angle, args.simplify, args.chaikin,
                                              corner_round_mm=args.corner_round)
            print(f"Fill: {len(fill_polys)} solid shape(s) hatched whole "
                  f"({100.0 * fill_mask.sum() / mask.sum():.0f}% of the ink); "
                  f"{100.0 * thin_mask.sum() / mask.sum():.0f}% left as strokes")

    raw = contour_paths(thin_mask) if args.pen_mode == "contour" else skeleton_paths(thin_mask)
    pen_paths = []
    for p in raw:
        mm = px_to_mm(p, scale, height_px)
        mm = smooth_path(mm, args.simplify, args.chaikin,
                         corner_round_mm=args.corner_round)
        if len(mm) >= 2 and LineString(mm).length >= args.min_stroke:
            pen_paths.append(mm)
    pen_paths.extend(fill_paths)

    # ---- cut rings --------------------------------------------------------
    cut_rings = build_cut_rings(mask, scale, height_px, args.offset, args.smooth,
                                args.simplify, args.chaikin, args.min_area,
                                corner_round_mm=args.corner_round,
                                cut_shape=args.cut_shape)
    if not cut_rings:
        sys.exit("No cut outline produced. Check --threshold / --invert / --min-area.")
    if args.cut_shape != "outline":
        print(f"Cut shape: {args.cut_shape} (one smooth loop around the whole "
              f"design, starting at its bottom centre)")

    # ---- optional whole-job mirror ----------------------------------------
    # For a machine whose X or Y axis runs opposite to the file's frame:
    # without this, everything prints mirrored (text most obviously).
    # Pen and cut paths are mirrored together, in artwork coordinates,
    # before bed placement, so the two stay registered and the preview
    # (drawn from these same paths) shows what will actually print.
    if args.flip_x or args.flip_y:
        art_w, art_h = width_px * scale, height_px * scale

        def _mirrored(p):
            q = np.array(p, dtype=float)
            if args.flip_x:
                q[:, 0] = art_w - q[:, 0]
            if args.flip_y:
                q[:, 1] = art_h - q[:, 1]
            return q

        pen_paths = [_mirrored(p) for p in pen_paths]
        cut_rings = [_mirrored(r) for r in cut_rings]
        print(f"Job mirrored: flip_x={args.flip_x}, flip_y={args.flip_y}")

    # ---- place the job on the bed -----------------------------------------
    # The cut outline reaches `offset` beyond the drawing, so the raw
    # coordinates would go negative. The knife also sits at a different spot on
    # the carriage (gcode = point - kd), so take the extent covering both the
    # pen frame and the knife frame, then shift that into the bed.
    allcut = np.vstack(cut_rings)
    cmin, cmax = allcut.min(axis=0), allcut.max(axis=0)
    lo = np.minimum(cmin, cmin - kd)
    hi = np.maximum(cmax, cmax - kd)
    shift = args.margin - lo                        # default: corner at (margin, margin)
    if args.center:
        for axis, bed in enumerate((args.bed_x, args.bed_y)):
            if bed:
                shift[axis] = (bed - (hi[axis] - lo[axis])) / 2.0 - lo[axis]
    pen_paths = [p + shift for p in pen_paths]
    cut_rings = [r + shift for r in cut_rings]

    # Sanity check: report if anything still lands outside the bed.
    def check_bed(label, pts):
        for axis, bed in enumerate((args.bed_x, args.bed_y)):
            if bed and (pts[:, axis].min() < -1e-6 or pts[:, axis].max() > bed + 1e-6):
                print(f"WARNING: {label} goes outside the {'XY'[axis]} bed range "
                      f"(0 to {bed} mm): {pts[:, axis].min():.1f} to {pts[:, axis].max():.1f}")
    if pen_paths:
        check_bed("pen job", np.vstack(pen_paths))
    check_bed("knife job", np.vstack(cut_rings) - kd)
    sticker = np.vstack(cut_rings)
    print(f"Sticker outline: {np.ptp(sticker[:, 0]):.1f} x {np.ptp(sticker[:, 1]):.1f} mm, "
          f"placed from ({sticker[:, 0].min():.1f}, {sticker[:, 1].min():.1f}) mm")
    if not kd.any():
        print(f"Draw and cut files share one origin: X0 Y0 is {sticker[:, 0].min():.1f} mm left "
              f"of and {sticker[:, 1].min():.1f} mm below the sticker outline's lower-left "
              f"corner. Zero the pen there, draw; then zero the knife on the same spot, cut.")

    # ---- order paths, add knife overlap -----------------------------------
    pen_paths = order_paths(pen_paths)
    if args.cut_shape == "outline":
        cut_rings = [add_overlap(r, args.overlap) for r in order_paths(cut_rings)]
    else:
        # Smooth loops keep their built-in start point and direction:
        # the generic path ordering is allowed to reverse a path to
        # save travel, which would move where the knife begins and
        # ends. Keeping the start fixed at the bottom centre is the
        # point of these modes.
        cut_rings = [add_overlap(r, args.overlap) for r in cut_rings]

    # ---- write G-code -----------------------------------------------------
    raw_name = args.name or Path(args.image).stem
    name = safe_output_name(raw_name)
    if name != raw_name:
        print(f"Note: output name {raw_name!r} is not usable as a Windows file "
              f"name; writing outputs as {name!r} instead")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Steps per mm written at the top of each file (None = leave firmware as is).
    steps = None if args.no_m92 else (args.steps_x, args.steps_y, args.steps_z)

    draw = gcode_lines("PEN: drawing", pen_paths, args.pen_up, args.pen_down,
                       args.draw_feed, args.travel_feed, args.z_feed, args.join_tol,
                       set_absolute=args.set_absolute, steps=steps)
    # The knife is physically somewhere else on the carriage, so to put the
    # knife tip at point P the gantry must move to P - (knife - pen).
    cut = gcode_lines("KNIFE: sticker outline", cut_rings, args.knife_up, args.knife_down,
                      args.cut_feed, args.travel_feed, args.z_feed, 0.0,
                      shift=(args.knife_dx, args.knife_dy), set_absolute=args.set_absolute,
                      steps=steps)

    (out_dir / f"{name}_draw.gcode").write_text("\n".join(draw) + "\n")
    (out_dir / f"{name}_cut.gcode").write_text("\n".join(cut) + "\n")
    # The pause is just this one line between the two blocks; --no-pause
    # (or an empty --pause-cmd) leaves it out and the file runs through.
    between = [] if (args.no_pause or not args.pause_cmd) else [args.pause_cmd]
    (out_dir / f"{name}_combined.gcode").write_text(
        "\n".join(draw + between + cut) + "\n")

    # The preview is written last and is the only non-essential output:
    # if Windows refuses that file (locked by the app viewing the
    # previous preview, a folder with that name, an invalid character
    # the sanitizer missed), never lose the finished run over it. Fall
    # back to an _alt name, then to no preview, with a loud warning.
    preview_name = f"{name}_preview.svg"
    try:
        write_preview_svg(out_dir / preview_name, pen_paths, cut_rings, args.margin)
    except OSError as exc:
        try:
            alt_name = f"{name}_preview_alt.svg"
            write_preview_svg(out_dir / alt_name, pen_paths, cut_rings, args.margin)
            print(f"WARNING: could not write {preview_name} ({exc}); "
                  f"preview saved as {alt_name} instead")
            preview_name = alt_name
        except OSError:
            preview_name = None
            print(f"WARNING: could not write the preview SVG ({exc}); "
                  f"the G-code files are still complete")

    print(f"{len(pen_paths)} pen strokes, {len(cut_rings)} cut outline(s)")
    written = [f"{name}_draw.gcode", f"{name}_cut.gcode", f"{name}_combined.gcode"]
    if preview_name:
        written.append(preview_name)
    print(f"Wrote {', '.join(written)}")


if __name__ == "__main__":
    main()
