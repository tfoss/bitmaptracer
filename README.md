# bitmaptracer

Tools for converting bitmap images into multi-color vector graphics and embedding them into 3MF files for multi-color 3D printing.

> **Status:** Work in progress — the generated 3MF files are not yet fully correct but getting close.

## Scripts

### `trace.py`

Converts a bitmap image into a multi-color SVG using [potrace](https://potrace.sourceforge.net/).

1. Quantizes the image to N colors via median-cut
2. Creates a binary mask (PBM) for each color
3. Traces each mask with potrace
4. Combines the traced paths into a single layered SVG

**Usage:**

```python
from trace import bitmap_to_multicolor_svg

bitmap_to_multicolor_svg("input.jpg", "output.svg", n_colors=5, tolerance=10)
```

### `apply_logo.py`

Applies a logo image onto the lid of a 3MF card box model for multi-color printing. Designed for use with Bambu Studio and AMS multi-filament setups.

1. Removes existing logo objects from the source 3MF
2. Segments the logo into color regions using spatial-weighted nearest-color matching
3. Generates an extruded pixel-grid mesh for each color
4. Adds a fill slab to cover any existing embossed text on the lid
5. Injects the new mesh objects, assembly components, and slicer config into the 3MF

**Usage:**

Edit the configuration constants at the top of the file (`INPUT_3MF`, `OUTPUT_3MF`, `LOGO_IMAGE`, `LOGO_COLORS`, etc.), then run:

```bash
python apply_logo.py
```

Open the output 3MF in Bambu Studio and assign AMS filaments to each color part.

## Dependencies

- Python 3.10+
- [NumPy](https://numpy.org/)
- [Pillow](https://python-pillow.org/)
- [potrace](https://potrace.sourceforge.net/) (CLI, required by `trace.py`)

```bash
pip install numpy pillow
brew install potrace  # macOS
```
