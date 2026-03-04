"""
Apply the Fluxx logo onto the top of a 3MF card box model.

Each logo color becomes a thin mesh embedded into the lid top surface,
centered at Z=0 and positioned via transform so the top face is flush
with the lid surface. The slicer handles color changes where parts overlap.
This matches how the original Monopoly Deal logo was built.
"""

import re
import shutil
import subprocess
import tempfile
import uuid
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image

# ── Configuration ──────────────────────────────────────────────────────────

INPUT_3MF = "lock box top.3mf"
OUTPUT_3MF = "fluxx_box_top_v14.3mf"
LOGO_IMAGE = "fluxxlogo.jpg"

PART_HEIGHT = 0.4  # mm total height, centered at Z=0 → [-0.2, +0.2]
PIXEL_SIZE_MM = 0.2
BG_LUMINANCE_THRESHOLD = 40

LOGO_COLORS = [
    ("F Magenta", (160, 45, 120), 0.10, 0.20),
    ("L Green", (130, 165, 45), 0.25, 0.15),
    ("U Blue", (10, 125, 185), 0.40, 0.20),
    ("X Orange", (180, 105, 45), 0.60, 0.20),
    ("X Yellow", (195, 190, 55), 0.85, 0.25),
]

SPATIAL_WEIGHT = 5000

# Transform Z for logo parts — same as original objects 2,3,4
# Top of part = 8.5498 + 0.2 = 8.7498 = lid top surface
LOGO_TRANSFORM_Z = 8.54981136

LID_SURFACE_X_RANGE = (-45.0, 45.0)
LID_SURFACE_Y_RANGE = (-38.0, 33.0)

LOGO_EXTRUDER_START = 5

OLD_LOGO_OBJECT_IDS = [2, 3, 4]
NEW_OBJECT_ID_START = 2  # reuse IDs since we removed old ones


# ── Mesh Generation ───────────────────────────────────────────────────────


def mask_to_mesh(mask, pixel_size, half_h, origin_x, origin_y):
    """
    Convert a 2D boolean mask to a watertight extruded pixel-grid mesh,
    centered at Z=0, spanning [-half_h, +half_h].
    """
    ys, xs = np.where(mask)
    if len(xs) == 0:
        return np.zeros((0, 3)), np.zeros((0, 3), dtype=int)

    verts = []
    tris = []
    vert_map = {}

    def get_vert(x, y, z):
        key = (round(x, 5), round(y, 5), round(z, 5))
        if key not in vert_map:
            vert_map[key] = len(verts)
            verts.append(key)
        return vert_map[key]

    mask_set = set(zip(ys.tolist(), xs.tolist()))

    for py, px in zip(ys, xs):
        x0 = origin_x + px * pixel_size
        x1 = x0 + pixel_size
        y0 = origin_y - py * pixel_size
        y1 = y0 - pixel_size
        z0, z1 = -half_h, half_h

        v000 = get_vert(x0, y0, z0)
        v100 = get_vert(x1, y0, z0)
        v010 = get_vert(x0, y1, z0)
        v110 = get_vert(x1, y1, z0)
        v001 = get_vert(x0, y0, z1)
        v101 = get_vert(x1, y0, z1)
        v011 = get_vert(x0, y1, z1)
        v111 = get_vert(x1, y1, z1)

        tris.append((v001, v101, v111))
        tris.append((v001, v111, v011))
        tris.append((v000, v110, v100))
        tris.append((v000, v010, v110))
        if (py, px - 1) not in mask_set:
            tris.append((v000, v001, v011))
            tris.append((v000, v011, v010))
        if (py, px + 1) not in mask_set:
            tris.append((v100, v111, v101))
            tris.append((v100, v110, v111))
        if (py - 1, px) not in mask_set:
            tris.append((v000, v101, v001))
            tris.append((v000, v100, v101))
        if (py + 1, px) not in mask_set:
            tris.append((v010, v011, v111))
            tris.append((v010, v111, v110))

    return np.array(verts), np.array(tris, dtype=int)


def make_rect_slab(w, h, half_z):
    """Create a simple rectangular box mesh centered at origin, spanning [-half_z, +half_z]."""
    hw, hh = w / 2, h / 2
    verts = np.array(
        [
            [-hw, -hh, -half_z],
            [hw, -hh, -half_z],
            [hw, hh, -half_z],
            [-hw, hh, -half_z],
            [-hw, -hh, half_z],
            [hw, -hh, half_z],
            [hw, hh, half_z],
            [-hw, hh, half_z],
        ]
    )
    tris = np.array(
        [
            [4, 5, 6],
            [4, 6, 7],  # top
            [0, 2, 1],
            [0, 3, 2],  # bottom
            [0, 1, 5],
            [0, 5, 4],  # front
            [2, 3, 7],
            [2, 7, 6],  # back
            [0, 4, 7],
            [0, 7, 3],  # left
            [1, 2, 6],
            [1, 6, 5],  # right
        ],
        dtype=int,
    )
    return verts, tris


# ── Logo Processing ───────────────────────────────────────────────────────


def extract_color_masks(logo_path, pixel_size_mm, target_w_mm, target_h_mm):
    im = Image.open(logo_path).convert("RGB")

    logo_aspect = im.width / im.height
    if logo_aspect > target_w_mm / target_h_mm:
        fit_w_mm = target_w_mm
        fit_h_mm = target_w_mm / logo_aspect
    else:
        fit_h_mm = target_h_mm
        fit_w_mm = target_h_mm * logo_aspect

    grid_w = int(fit_w_mm / pixel_size_mm)
    grid_h = int(fit_h_mm / pixel_size_mm)

    im_resized = im.resize((grid_w, grid_h), Image.LANCZOS)
    arr = np.array(im_resized).astype(float)

    lum = 0.2126 * arr[:, :, 0] + 0.7152 * arr[:, :, 1] + 0.0722 * arr[:, :, 2]
    is_bg = lum <= BG_LUMINANCE_THRESHOLD

    x_pos = np.tile(np.linspace(0, 1, grid_w), (grid_h, 1))

    scores = []
    for name, rgb, zone_center, zone_width in LOGO_COLORS:
        c = np.array(rgb, dtype=float)
        color_dist = np.sum((arr - c) ** 2, axis=2)
        spatial_dist = ((x_pos - zone_center) / zone_width) ** 2
        scores.append(color_dist + spatial_dist * SPATIAL_WEIGHT)

    score_stack = np.stack(scores, axis=0)
    nearest_idx = np.argmin(score_stack, axis=0)

    results = []
    for i, (name, rgb, _, _) in enumerate(LOGO_COLORS):
        mask = (nearest_idx == i) & ~is_bg
        pixel_count = mask.sum()
        if pixel_count < 50:
            continue
        print(f"  {name} RGB{rgb}: {pixel_count} pixels")
        results.append((name, rgb, mask))

    return results, fit_w_mm, fit_h_mm


# ── 3MF XML Manipulation ─────────────────────────────────────────────────


def mesh_to_xml(verts, tris, object_id):
    uid = str(uuid.uuid4())
    lines = [f'  <object id="{object_id}" p:UUID="{uid}" type="model">']
    lines.append("   <mesh>")
    lines.append("    <vertices>")
    for v in verts:
        lines.append(f'     <vertex x="{v[0]}" y="{v[1]}" z="{v[2]}"/>')
    lines.append("    </vertices>")
    lines.append("    <triangles>")
    for t in tris:
        lines.append(f'     <triangle v1="{t[0]}" v2="{t[1]}" v3="{t[2]}"/>')
    lines.append("    </triangles>")
    lines.append("   </mesh>")
    lines.append("  </object>")
    return "\n".join(lines), uid


def add_objects_to_model(model_path, object_xmls):
    with open(model_path, "r", encoding="utf-8") as f:
        content = f.read()
    insert_point = content.rfind("</resources>")
    new_content = content[:insert_point]
    for xml in object_xmls:
        new_content += xml + "\n"
    new_content += content[insert_point:]
    with open(model_path, "w", encoding="utf-8") as f:
        f.write(new_content)


def add_components_to_assembly(assembly_path, components):
    with open(assembly_path, "r", encoding="utf-8") as f:
        content = f.read()
    insert_point = content.rfind("</components>")
    new_lines = ""
    for obj_id, uid, transform in components:
        comp_uuid = str(uuid.uuid4())
        new_lines += f'    <component p:path="/3D/Objects/object_7.model" objectid="{obj_id}" p:UUID="{comp_uuid}" transform="{transform}"/>\n'
    content = content[:insert_point] + new_lines + content[insert_point:]
    with open(assembly_path, "w", encoding="utf-8") as f:
        f.write(content)


def add_parts_to_config(config_path, parts):
    with open(config_path, "r", encoding="utf-8") as f:
        content = f.read()
    insert_point = content.find("</object>")
    new_lines = ""
    for part_id, name, extruder, face_count in parts:
        new_lines += f"""    <part id="{part_id}" subtype="normal_part">
      <metadata key="name" value="{name}"/>
      <metadata key="matrix" value="1 0 0 0 0 1 0 0 0 0 1 0 0 0 0 1"/>
      <metadata key="source_file" value=""/>
      <metadata key="source_object_id" value="0"/>
      <metadata key="source_volume_id" value="0"/>
      <metadata key="source_offset_x" value="0"/>
      <metadata key="source_offset_y" value="0"/>
      <metadata key="source_offset_z" value="0"/>
      <metadata key="extruder" value="{extruder}"/>
      <mesh_stat face_count="{face_count}" edges_fixed="0" degenerate_facets="0" facets_removed="0" facets_reversed="0" backwards_edges="0"/>
    </part>
"""
    content = content[:insert_point] + new_lines + content[insert_point:]
    total = 0
    for m in re.finditer(r'<mesh_stat\s+face_count="(\d+)"', content):
        total += int(m.group(1))
    content = re.sub(r'(<metadata\s+face_count=")(\d+)(")', rf"\g<1>{total}\3", content)
    with open(config_path, "w", encoding="utf-8") as f:
        f.write(content)


def remove_old_object_definitions(model_path, remove_object_ids):
    """Remove <object id="N"> ... </object> definitions from the model file."""
    with open(model_path, "r", encoding="utf-8") as f:
        content = f.read()
    for oid in remove_object_ids:
        content = re.sub(
            r'\s*<object\s+id="' + str(oid) + r'"[^>]*>.*?</object>\s*',
            "\n",
            content,
            flags=re.DOTALL,
        )
    with open(model_path, "w", encoding="utf-8") as f:
        f.write(content)


def remove_old_logo_components(assembly_path, config_path, remove_object_ids):
    with open(assembly_path, "r", encoding="utf-8") as f:
        content = f.read()
    for oid in remove_object_ids:
        content = re.sub(
            r'\s*<component[^>]*objectid="' + str(oid) + r'"[^>]*/>\s*',
            "\n",
            content,
        )
    with open(assembly_path, "w", encoding="utf-8") as f:
        f.write(content)

    with open(config_path, "r", encoding="utf-8") as f:
        content = f.read()
    for oid in remove_object_ids:
        content = re.sub(
            r'\s*<part\s+id="' + str(oid) + r'"[^>]*>.*?</part>\s*',
            "\n",
            content,
            flags=re.DOTALL,
        )
    total = 0
    for m in re.finditer(r'<mesh_stat\s+face_count="(\d+)"', content):
        total += int(m.group(1))
    content = re.sub(r'(<metadata\s+face_count=")(\d+)(")', rf"\g<1>{total}\3", content)
    with open(config_path, "w", encoding="utf-8") as f:
        f.write(content)


# ── Main ──────────────────────────────────────────────────────────────────


def main():
    base_dir = Path(__file__).parent
    input_3mf = base_dir / INPUT_3MF
    output_3mf = base_dir / OUTPUT_3MF
    logo_path = base_dir / LOGO_IMAGE

    sx_min, sx_max = LID_SURFACE_X_RANGE
    sy_min, sy_max = LID_SURFACE_Y_RANGE
    target_w = sx_max - sx_min
    target_h = sy_max - sy_min

    tmp_dir = Path(tempfile.mkdtemp(prefix="3mf_logo_"))
    print(f"Working in {tmp_dir}")
    with zipfile.ZipFile(input_3mf, "r") as zf:
        zf.extractall(tmp_dir)

    model_path = tmp_dir / "3D" / "Objects" / "object_7.model"
    assembly_path = tmp_dir / "3D" / "3dmodel.model"
    config_path = tmp_dir / "Metadata" / "model_settings.config"

    print("Removing old logo components...")
    remove_old_logo_components(assembly_path, config_path, OLD_LOGO_OBJECT_IDS)
    remove_old_object_definitions(model_path, OLD_LOGO_OBJECT_IDS)

    # Strip old paint_color attributes
    with open(model_path, "r", encoding="utf-8") as f:
        content = f.read()
    content = re.sub(r' paint_color="[^"]*"', "", content)
    with open(model_path, "w", encoding="utf-8") as f:
        f.write(content)

    print(f"Processing logo ({target_w:.0f}x{target_h:.0f}mm surface)...")
    color_masks, fit_w_mm, fit_h_mm = extract_color_masks(
        logo_path, PIXEL_SIZE_MM, target_w, target_h
    )
    print(f"  Logo fits: {fit_w_mm:.1f}x{fit_h_mm:.1f}mm, {len(color_masks)} colors")

    cx = (sx_min + sx_max) / 2
    cy = (sy_min + sy_max) / 2
    half_h = PART_HEIGHT / 2
    origin_x = -fit_w_mm / 2
    origin_y = fit_h_mm / 2

    object_xmls = []
    components = []
    parts = []

    # Fill slab: covers entire lid surface in lid body color to obliterate embossed "DEAL"
    fill_id = NEW_OBJECT_ID_START
    print(f"  Generating fill slab (object {fill_id})...")
    fill_verts, fill_tris = make_rect_slab(target_w, target_h, half_h)
    fill_xml, fill_uuid = mesh_to_xml(fill_verts, fill_tris, fill_id)
    object_xmls.append(fill_xml)
    fill_transform = f"1 0 0 0 1 0 0 0 1 {cx} {cy} {LOGO_TRANSFORM_Z}"
    components.append((fill_id, fill_uuid, fill_transform))
    parts.append((fill_id, "Fill", 4, len(fill_tris)))  # extruder 4 = lid body color
    print(f"    {len(fill_verts)} vertices, {len(fill_tris)} triangles")

    for i, (name, color_rgb, mask) in enumerate(color_masks):
        obj_id = NEW_OBJECT_ID_START + 1 + i  # +1 because fill slab takes first slot
        extruder = LOGO_EXTRUDER_START + i

        print(f"  Generating mesh for {name} (object {obj_id})...")
        verts, tris = mask_to_mesh(mask, PIXEL_SIZE_MM, half_h, origin_x, origin_y)

        if len(tris) == 0:
            print("    Skipped (empty mesh)")
            continue

        print(f"    {len(verts)} vertices, {len(tris)} triangles")

        obj_xml, obj_uuid = mesh_to_xml(verts, tris, obj_id)
        object_xmls.append(obj_xml)

        # Position: centered on lid, Z so top face is flush with lid surface
        transform = f"1 0 0 0 1 0 0 0 1 {cx} {cy} {LOGO_TRANSFORM_Z}"
        components.append((obj_id, obj_uuid, transform))
        parts.append((obj_id, name, extruder, len(tris)))

    print("Adding new objects to 3MF...")
    add_objects_to_model(model_path, object_xmls)
    add_components_to_assembly(assembly_path, components)
    add_parts_to_config(config_path, parts)

    print(f"Packaging {output_3mf}...")
    repack_dir = Path(tempfile.mkdtemp(prefix="3mf_repack_"))
    with zipfile.ZipFile(input_3mf, "r") as zf:
        zf.extractall(repack_dir)

    for rel_path in [
        "3D/Objects/object_7.model",
        "3D/3dmodel.model",
        "Metadata/model_settings.config",
    ]:
        shutil.copy2(tmp_dir / rel_path, repack_dir / rel_path)

    abs_output = str(output_3mf.resolve())
    output_3mf.unlink(missing_ok=True)
    subprocess.run(
        ["zip", "-r", abs_output, "."],
        cwd=str(repack_dir),
        check=True,
        capture_output=True,
    )

    shutil.rmtree(repack_dir)
    shutil.rmtree(tmp_dir)
    print(f"\nDone! Output: {output_3mf}")
    print("Open in Bambu Studio and assign AMS filaments to each color part.")


if __name__ == "__main__":
    main()
