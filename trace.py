import subprocess
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
from PIL import Image

SVG_NS = "http://www.w3.org/2000/svg"
ET.register_namespace("", SVG_NS)


def rgb_to_hex(rgb):
    return "#{:02x}{:02x}{:02x}".format(*rgb)


def quantize_image(im: Image.Image, n_colors: int) -> Image.Image:
    rgba = im.convert("RGBA")
    rgb = rgba.convert("RGB")
    pal = rgb.quantize(colors=n_colors, method=Image.MEDIANCUT)
    return pal.convert("RGB")


def unique_colors(arr_rgb: np.ndarray):
    flat = arr_rgb.reshape(-1, 3)
    uniq = np.unique(flat, axis=0)
    lum = 0.2126 * uniq[:, 0] + 0.7152 * uniq[:, 1] + 0.0722 * uniq[:, 2]
    order = np.argsort(lum)
    return uniq[order]


def make_mask_pbm(arr_rgb: np.ndarray, color: np.ndarray, pbm_path: Path, tol: int = 0):
    if tol <= 0:
        mask = np.all(arr_rgb == color, axis=2)
    else:
        diff = np.abs(arr_rgb.astype(int) - color.astype(int))
        mask = np.all(diff <= tol, axis=2)

    h, w = mask.shape
    with pbm_path.open("w") as f:
        f.write("P1\n")
        f.write(f"{w} {h}\n")
        for y in range(h):
            row = " ".join("1" if v else "0" for v in mask[y])
            f.write(row + "\n")


def potrace_to_svg_fragment(pbm_path: Path) -> ET.Element:
    tmp_svg = pbm_path.with_suffix(".tmp.svg")
    subprocess.run(
        ["potrace", str(pbm_path), "--svg", "--output", str(tmp_svg)], check=True
    )
    tree = ET.parse(tmp_svg)
    root = tree.getroot()
    tmp_svg.unlink(missing_ok=True)
    return root


def extract_paths_and_transform(svg_root: ET.Element):
    """
    Extract path elements and the group transform from potrace svg.
    potrace outputs: <svg><g transform="translate(...) scale(...)"><path d="..."/></g></svg>
    """
    transform = None
    paths = []
    for el in svg_root.iter():
        tag = el.tag.split("}")[-1]
        if tag == "g" and el.get("transform") and transform is None:
            transform = el.get("transform")
        if tag == "path" and el.get("d"):
            paths.append(el.get("d"))
    return transform, paths


def bitmap_to_multicolor_svg(
    input_path: str,
    output_path: str = "output.svg",
    n_colors: int = 5,
    tolerance: int = 0,
    simplify: bool = False,
):
    in_path = Path(input_path)
    out_path = Path(output_path)

    im = Image.open(in_path)
    q = quantize_image(im, n_colors=n_colors)
    arr = np.array(q)
    h, w, _ = arr.shape

    colors = unique_colors(arr)

    svg = ET.Element(
        f"{{{SVG_NS}}}svg",
        {
            "width": str(w),
            "height": str(h),
            "viewBox": f"0 0 {w} {h}",
            "version": "1.1",
        },
    )

    tmp_dir = out_path.parent / (out_path.stem + "_tmp_masks")
    tmp_dir.mkdir(parents=True, exist_ok=True)

    for i, c in enumerate(colors):
        pbm = tmp_dir / f"mask_{i}.pbm"
        make_mask_pbm(arr, c, pbm, tol=tolerance)

        traced_svg_root = potrace_to_svg_fragment(pbm)
        pbm.unlink(missing_ok=True)

        transform, d_list = extract_paths_and_transform(traced_svg_root)
        if not d_list:
            continue

        group_attrs = {
            "fill": rgb_to_hex(tuple(map(int, c))),
            "stroke": "none",
            "fill-rule": "evenodd",
        }
        if transform:
            group_attrs["transform"] = transform

        group = ET.SubElement(svg, f"{{{SVG_NS}}}g", group_attrs)

        for d in d_list:
            ET.SubElement(group, f"{{{SVG_NS}}}path", {"d": d})

    try:
        tmp_dir.rmdir()
    except OSError:
        pass

    ET.ElementTree(svg).write(out_path, encoding="utf-8", xml_declaration=True)
    return str(out_path)


if __name__ == "__main__":
    print(
        "Wrote:",
        bitmap_to_multicolor_svg("input.jpg", "output.svg", n_colors=5, tolerance=10),
    )
