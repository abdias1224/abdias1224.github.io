Sticker Cutter - ENG360 Cutter Robot software
=============================================

sticker_processor_v5.py turns an image (PNG, JPG, SVG ...) into G-code for
our two-tool cutter robot:

  <name>_draw.gcode      pen layer (outlines, centerlines and hatch fill)
  <name>_cut.gcode       knife layer (sticker outline, offset outside the art)
  <name>_combined.gcode  both, with a Repetier-Host @pause to swap tools
  <name>_preview.svg     black = pen paths, red = knife cut

Versions
  sticker_processor.py     v1: image -> pen + cut G-code, SVG preview
  sticker_processor_v2.py  v2: solid shapes hatched as one whole shape
  sticker_processor_v3.py  v3: small solid shapes filled, outline ring on every solid shape
  sticker_processor_v4.py  v4: finer path tolerance, sharp corners by default
  sticker_processor_v5.py  v5: brightness-based hatching, oval/rounded-rect cut shapes,
                               mirror flips, --no-pause

Requires: pip install opencv-python numpy shapely scikit-image   (shapely >= 2.0)
SVG input also needs cairosvg or Inkscape 1.x.

Example:
  python sticker_processor_v5.py gear.png --width 60 --offset 4
