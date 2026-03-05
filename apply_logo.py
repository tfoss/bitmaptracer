"""
Apply an arbitrary logo onto the top of a 3MF card box lid.

Each logo color is vector-traced with potrace, triangulated, extruded into a
thin 3D mesh, and injected as a separate component in the 3MF. The slicer
resolves overlapping parts to produce clean multi-color output.

Usage:
    python apply_logo.py <logo_image> [options]
"""

import argparse
import datetime
import re
import shutil
import subprocess
import tempfile
import uuid
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image

# ── Configuration (defaults — overridden by CLI args) ─────────────────────

PART_HEIGHT = 0.4  # mm total height, centered at Z=0 → [-0.2, +0.2]

# Logo placement area on lid (in lid object local coords)
LID_SURFACE_X_RANGE = (-43.0, 43.0)
LID_SURFACE_Y_RANGE = (-33.0, 32.0)

# LOGO_TRANSFORM_Z is auto-detected from the base 3MF at runtime.
# Logo must be COPLANAR with lid top — bottom face at lid surface, extruding
# INTO the lid body only. Logo parts span [-0.2, +0.2] locally, so
# transform_z = lid_surface_z + PART_HEIGHT/2 places bottom face at surface.

LOGO_EXTRUDER_START = 2
NEW_OBJECT_ID_START = 2


# ── SVG Path Parsing ──────────────────────────────────────────────────────


def _cubic_bezier(p0, p1, p2, p3, n_segments=8):
    """Sample a cubic bezier curve into line segments."""
    pts = []
    for i in range(1, n_segments + 1):
        t = i / n_segments
        u = 1 - t
        x = u**3 * p0[0] + 3 * u**2 * t * p1[0] + 3 * u * t**2 * p2[0] + t**3 * p3[0]
        y = u**3 * p0[1] + 3 * u**2 * t * p1[1] + 3 * u * t**2 * p2[1] + t**3 * p3[1]
        pts.append((x, y))
    return pts


def _tokenize_svg_path(d):
    """Split SVG path d-attribute into tokens (commands and numbers)."""
    return re.findall(r'[MmLlCcHhVvZz]|[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?', d)


def parse_svg_paths(svg_text):
    """
    Parse SVG from potrace output into a list of polygons.

    Returns list of (outer_ring, [hole_rings]) where each ring is [(x,y), ...].
    Potrace uses the even-odd fill rule, so we just return all closed subpaths.
    """
    import xml.etree.ElementTree as ET
    root = ET.fromstring(svg_text)
    ns = {"svg": "http://www.w3.org/2000/svg"}

    # Get the group transform (potrace outputs: translate(0,H) scale(s,-s))
    g = root.find(".//svg:g", ns) or root.find(".//{http://www.w3.org/2000/svg}g")
    if g is None:
        # Try without namespace
        for el in root.iter():
            if el.tag.endswith("}g") or el.tag == "g":
                g = el
                break

    transform_str = g.get("transform", "") if g is not None else ""
    tx, ty, sx, sy = 0, 0, 1, 1
    t_match = re.search(r'translate\(([-\d.]+)[,\s]+([-\d.]+)\)', transform_str)
    s_match = re.search(r'scale\(([-\d.]+)[,\s]+([-\d.]+)\)', transform_str)
    if t_match:
        tx, ty = float(t_match.group(1)), float(t_match.group(2))
    if s_match:
        sx, sy = float(s_match.group(1)), float(s_match.group(2))

    all_rings = []
    for el in root.iter():
        tag = el.tag.split("}")[-1]
        if tag != "path":
            continue
        d = el.get("d", "")
        tokens = _tokenize_svg_path(d)

        rings = []
        current_ring = []
        cx, cy = 0.0, 0.0
        start_x, start_y = 0.0, 0.0
        i = 0

        while i < len(tokens):
            cmd = tokens[i]
            i += 1

            def next_num():
                nonlocal i
                v = float(tokens[i])
                i += 1
                return v

            if cmd in ("M", "m"):
                if current_ring:
                    rings.append(current_ring)
                    current_ring = []
                dx, dy = next_num(), next_num()
                if cmd == "m":
                    cx += dx
                    cy += dy
                else:
                    cx, cy = dx, dy
                start_x, start_y = cx, cy
                current_ring.append((tx + cx * sx, ty + cy * sy))
                # Implicit lineto after moveto
                while i < len(tokens) and tokens[i] not in "MmLlCcHhVvZz":
                    dx, dy = next_num(), next_num()
                    if cmd == "m":
                        cx += dx
                        cy += dy
                    else:
                        cx, cy = dx, dy
                    current_ring.append((tx + cx * sx, ty + cy * sy))

            elif cmd in ("L", "l"):
                while i < len(tokens) and tokens[i] not in "MmLlCcHhVvZz":
                    dx, dy = next_num(), next_num()
                    if cmd == "l":
                        cx += dx
                        cy += dy
                    else:
                        cx, cy = dx, dy
                    current_ring.append((tx + cx * sx, ty + cy * sy))

            elif cmd in ("H", "h"):
                while i < len(tokens) and tokens[i] not in "MmLlCcHhVvZz":
                    dx = next_num()
                    if cmd == "h":
                        cx += dx
                    else:
                        cx = dx
                    current_ring.append((tx + cx * sx, ty + cy * sy))

            elif cmd in ("V", "v"):
                while i < len(tokens) and tokens[i] not in "MmLlCcHhVvZz":
                    dy = next_num()
                    if cmd == "v":
                        cy += dy
                    else:
                        cy = dy
                    current_ring.append((tx + cx * sx, ty + cy * sy))

            elif cmd in ("C", "c"):
                while i < len(tokens) and tokens[i] not in "MmLlCcHhVvZz":
                    x1, y1, x2, y2, x3, y3 = (next_num() for _ in range(6))
                    if cmd == "c":
                        p0 = (cx, cy)
                        p1 = (cx + x1, cy + y1)
                        p2 = (cx + x2, cy + y2)
                        p3 = (cx + x3, cy + y3)
                        cx, cy = p3
                    else:
                        p0 = (cx, cy)
                        p1 = (x1, y1)
                        p2 = (x2, y2)
                        p3 = (x3, y3)
                        cx, cy = p3
                    for pt in _cubic_bezier(p0, p1, p2, p3):
                        current_ring.append((tx + pt[0] * sx, ty + pt[1] * sy))

            elif cmd in ("Z", "z"):
                cx, cy = start_x, start_y
                if current_ring:
                    rings.append(current_ring)
                    current_ring = []

        if current_ring:
            rings.append(current_ring)

        all_rings.extend(rings)

    return all_rings


# ── Polygon Triangulation (Ear Clipping) ──────────────────────────────────


def _signed_area(ring):
    """Signed area of a polygon ring. Positive = CCW, negative = CW."""
    n = len(ring)
    area = 0.0
    for i in range(n):
        x0, y0 = ring[i]
        x1, y1 = ring[(i + 1) % n]
        area += x0 * y1 - x1 * y0
    return area / 2


def _point_in_triangle(px, py, ax, ay, bx, by, cx, cy):
    d1 = (px - bx) * (ay - by) - (ax - bx) * (py - by)
    d2 = (px - cx) * (by - cy) - (bx - cx) * (py - cy)
    d3 = (px - ax) * (cy - ay) - (cx - ax) * (py - ay)
    has_neg = (d1 < 0) or (d2 < 0) or (d3 < 0)
    has_pos = (d1 > 0) or (d2 > 0) or (d3 > 0)
    return not (has_neg and has_pos)


def triangulate_polygon(ring_in):
    """
    Ear-clipping triangulation of a simple polygon.

    Returns list of (i, j, k) index triples into the vertex list.
    """
    ring = list(ring_in)

    # Ensure CCW
    if _signed_area(ring) < 0:
        ring = ring[::-1]

    # Ear clipping — rotate start position to avoid fan pattern
    indices = list(range(len(ring)))
    tris = []
    start = 0

    while len(indices) > 2:
        n = len(indices)
        ear_found = False
        for offset in range(n):
            i = (start + offset) % n
            prev_i = indices[(i - 1) % n]
            curr_i = indices[i]
            next_i = indices[(i + 1) % n]

            ax, ay = ring[prev_i]
            bx, by = ring[curr_i]
            cx, cy = ring[next_i]

            # Check if this is a convex vertex (ear tip)
            cross = (bx - ax) * (cy - ay) - (by - ay) * (cx - ax)
            if cross <= 1e-10:
                continue

            # Check no other vertex is inside this triangle
            is_ear = True
            for j in range(n):
                if j in (i, (i - 1) % n, (i + 1) % n):
                    continue
                vi = indices[j]
                px, py = ring[vi]
                if _point_in_triangle(px, py, ax, ay, bx, by, cx, cy):
                    is_ear = False
                    break

            if is_ear:
                tris.append((prev_i, curr_i, next_i))
                indices.pop(i)
                start = i % max(len(indices), 1)
                ear_found = True
                break

        if not ear_found:
            break

    return tris, ring


def triangulate_rings_evenodd(rings):
    """
    Triangulate a set of rings using even-odd fill rule.

    Each ring (outer or hole) is triangulated independently. Overlapping meshes
    from different colors are resolved by the slicer — higher extruder IDs win.
    """
    if not rings:
        return [], []

    # Clean rings: remove degenerate and near-duplicate points
    cleaned = []
    for ring in rings:
        if len(ring) < 3:
            continue
        clean = [ring[0]]
        for p in ring[1:]:
            if abs(p[0] - clean[-1][0]) > 1e-6 or abs(p[1] - clean[-1][1]) > 1e-6:
                clean.append(p)
        if len(clean) >= 3:
            cleaned.append(clean)

    if not cleaned:
        return [], []

    all_verts = []
    all_tris = []

    for ring in cleaned:
        tris, ring_pts = triangulate_polygon(ring)
        offset = len(all_verts)
        all_verts.extend(ring_pts)
        for a, b, c in tris:
            all_tris.append((a + offset, b + offset, c + offset))

    return all_verts, all_tris


# ── Mesh Extrusion ────────────────────────────────────────────────────────


def extrude_polygon_mesh(verts_2d, tris_2d, half_h):
    """
    Extrude a triangulated 2D polygon into a watertight 3D mesh.

    verts_2d: list of (x, y)
    tris_2d: list of (i, j, k)
    half_h: extrusion from -half_h to +half_h in Z

    Returns (verts_3d, tris_3d) as numpy arrays.
    """
    n = len(verts_2d)
    if n == 0 or len(tris_2d) == 0:
        return np.zeros((0, 3)), np.zeros((0, 3), dtype=int)

    # Create top and bottom vertices
    verts = []
    for x, y in verts_2d:
        verts.append((x, y, -half_h))  # bottom: indices 0..n-1
    for x, y in verts_2d:
        verts.append((x, y, half_h))  # top: indices n..2n-1

    tris = []

    # Top face (same winding)
    for a, b, c in tris_2d:
        tris.append((a + n, b + n, c + n))

    # Bottom face (reversed winding)
    for a, b, c in tris_2d:
        tris.append((a, c, b))

    # Side walls: find boundary edges
    edge_count = {}
    for a, b, c in tris_2d:
        for e in [(a, b), (b, c), (c, a)]:
            fwd = e
            rev = (e[1], e[0])
            if rev in edge_count:
                edge_count[rev] += 1
            else:
                edge_count[fwd] = edge_count.get(fwd, 0) + 1

    for (a, b), count in edge_count.items():
        if count == 1:
            # Boundary edge: create side wall quad (2 triangles)
            # Bottom: a, b; Top: a+n, b+n
            tris.append((a, b, b + n))
            tris.append((a, b + n, a + n))

    return np.array(verts), np.array(tris, dtype=int)


# ── Logo Processing ───────────────────────────────────────────────────────


def _kmeans(pixels, k, max_iter=20):
    """Simple k-means on Nx3 array of RGB pixels."""
    rng = np.random.default_rng(42)
    idx = rng.choice(len(pixels), k, replace=False)
    centers = pixels[idx].astype(float)
    for _ in range(max_iter):
        dists = np.sum((pixels[:, None] - centers[None]) ** 2, axis=2)
        labels = np.argmin(dists, axis=1)
        for i in range(k):
            mask = labels == i
            if mask.any():
                centers[i] = pixels[mask].mean(axis=0)
    return centers, labels


def _parse_bg_color(bg_color_str):
    """Parse background color string into RGB tuple or keyword."""
    s = bg_color_str.strip().lower()
    if s == "black":
        return "black"
    if s == "white":
        return "white"
    if s.startswith("#") and len(s) == 7:
        return (int(s[1:3], 16), int(s[3:5], 16), int(s[5:7], 16))
    raise ValueError(f"Unsupported --bg-color: {bg_color_str!r} (use 'black', 'white', or '#RRGGBB')")


def _flood_fill_bg(matches_bg, grid_h, grid_w):
    """Flood-fill from image edges to find background pixels.

    Only pixels connected to the border that match the bg color are background.
    Interior pixels of the same color are kept as foreground.
    """
    from collections import deque

    is_bg = np.zeros((grid_h, grid_w), dtype=bool)
    queue = deque()

    # Seed with all border pixels that match bg color
    for y in range(grid_h):
        for x in (0, grid_w - 1):
            if matches_bg[y, x] and not is_bg[y, x]:
                is_bg[y, x] = True
                queue.append((y, x))
    for x in range(grid_w):
        for y in (0, grid_h - 1):
            if matches_bg[y, x] and not is_bg[y, x]:
                is_bg[y, x] = True
                queue.append((y, x))

    # BFS flood fill
    while queue:
        cy, cx = queue.popleft()
        for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            ny, nx = cy + dy, cx + dx
            if 0 <= ny < grid_h and 0 <= nx < grid_w and not is_bg[ny, nx] and matches_bg[ny, nx]:
                is_bg[ny, nx] = True
                queue.append((ny, nx))

    return is_bg


def extract_color_masks(logo_path, target_w_mm, target_h_mm, resolution,
                        max_colors, bg_color, bg_threshold):
    """Segment logo into per-color binary masks using automatic color detection."""
    im_orig = Image.open(logo_path)
    # Check if image actually uses transparency (not just has an alpha channel)
    has_alpha = False
    if im_orig.mode in ("RGBA", "LA", "PA"):
        alpha_arr = np.array(im_orig.split()[-1])
        if (alpha_arr < 255).any():
            has_alpha = True
    im = im_orig.convert("RGB")

    logo_aspect = im.width / im.height
    if logo_aspect > target_w_mm / target_h_mm:
        fit_w_mm = target_w_mm
        fit_h_mm = target_w_mm / logo_aspect
    else:
        fit_h_mm = target_h_mm
        fit_w_mm = target_h_mm * logo_aspect

    grid_w = int(fit_w_mm * resolution)
    grid_h = int(fit_h_mm * resolution)

    im_resized = im.resize((grid_w, grid_h), Image.LANCZOS)
    arr = np.array(im_resized).astype(float)

    if has_alpha:
        # Use alpha channel for background detection
        alpha = np.array(im_orig.convert("RGBA").resize((grid_w, grid_h), Image.LANCZOS))[:, :, 3]
        is_bg = alpha < 128
        print(f"  Using alpha channel for background ({int(is_bg.sum())} transparent pixels)")
    else:
        # Flood-fill from edges: only border-connected bg-color pixels are background
        parsed_bg = _parse_bg_color(bg_color)
        if parsed_bg == "black":
            lum = 0.2126 * arr[:, :, 0] + 0.7152 * arr[:, :, 1] + 0.0722 * arr[:, :, 2]
            matches_bg = lum <= bg_threshold
        elif parsed_bg == "white":
            lum = 0.2126 * arr[:, :, 0] + 0.7152 * arr[:, :, 1] + 0.0722 * arr[:, :, 2]
            matches_bg = lum >= (255 - bg_threshold)
        else:
            bg_rgb = np.array(parsed_bg, dtype=float)
            dist = np.sqrt(np.sum((arr - bg_rgb) ** 2, axis=2))
            matches_bg = dist <= bg_threshold
        is_bg = _flood_fill_bg(matches_bg, grid_h, grid_w)
        print(f"  Flood-fill background: {int(is_bg.sum())} pixels removed")

    # Extract non-background pixels for clustering
    fg_mask = ~is_bg
    fg_pixels = arr[fg_mask].reshape(-1, 3)

    if len(fg_pixels) < 50:
        print("  Warning: very few foreground pixels found")
        return [], fit_w_mm, fit_h_mm, grid_w, grid_h

    k = min(max_colors, len(fg_pixels))
    print(f"  Clustering {len(fg_pixels)} foreground pixels into up to {k} colors...")
    centers, _ = _kmeans(fg_pixels, k)

    # Assign every foreground pixel to nearest cluster center
    dists = np.sum((arr[:, :, None, :] - centers[None, None, :, :]) ** 2, axis=3)
    nearest_idx = np.argmin(dists, axis=2)

    # Count pixels per cluster and filter small ones
    results = []
    for i in range(k):
        cluster_mask = (nearest_idx == i) & fg_mask
        pixel_count = int(cluster_mask.sum())
        if pixel_count < 50:
            continue
        rgb = tuple(int(c) for c in centers[i])
        name = f"Color {len(results) + 1}"
        print(f"  {name} RGB{rgb}: {pixel_count} pixels")
        results.append((name, rgb, cluster_mask))

    return results, fit_w_mm, fit_h_mm, grid_w, grid_h


def mask_to_grid_mesh(mask, grid_w, grid_h, fit_w_mm, fit_h_mm, half_h):
    """
    Convert a boolean mask to a grid-based extruded mesh.

    Each mask pixel becomes a quad (2 triangles). Adjacent pixels share
    vertices and edges. The extrusion creates top/bottom faces and side
    walls along the mask boundary. Robust for any mask shape.
    """
    px_w = fit_w_mm / grid_w
    px_h = fit_h_mm / grid_h

    vert_map = {}
    verts_2d = []
    tris_2d = []

    def get_vert(gx, gy):
        key = (gy, gx)
        if key not in vert_map:
            vert_map[key] = len(verts_2d)
            verts_2d.append((gx * px_w - fit_w_mm / 2, gy * px_h - fit_h_mm / 2))
        return vert_map[key]

    for y in range(grid_h):
        for x in range(grid_w):
            if not mask[y, x]:
                continue
            v0 = get_vert(x, y)
            v1 = get_vert(x + 1, y)
            v2 = get_vert(x + 1, y + 1)
            v3 = get_vert(x, y + 1)
            tris_2d.append((v0, v1, v2))
            tris_2d.append((v0, v2, v3))

    if not tris_2d:
        return np.zeros((0, 3)), np.zeros((0, 3), dtype=int)

    return extrude_polygon_mesh(verts_2d, tris_2d, half_h)


# ── 3MF XML Manipulation ─────────────────────────────────────────────────


def _detect_lid_surface_z(assembly_path, model_path):
    """
    Auto-detect the logo transform Z so logo is coplanar with lid top.

    The logo bottom face (local Z = -PART_HEIGHT/2) must sit exactly at the
    lid surface. Logo extrudes INTO the lid, never below it.

    Returns transform_z such that: local(-0.2) + transform_z = lid_surface_z
    i.e. transform_z = lid_surface_z + PART_HEIGHT/2
    """
    import xml.etree.ElementTree as ET

    # Parse assembly to get lid component transform Z offset
    tree = ET.parse(assembly_path)
    root = tree.getroot()
    comp_z = 0.0
    for comp in root.iter():
        tag = comp.tag.split("}")[-1] if "}" in comp.tag else comp.tag
        if tag == "component":
            t = comp.get("transform", "")
            if t:
                parts = t.split()
                if len(parts) == 12:
                    comp_z = float(parts[11])
            break  # first component is the lid

    # Parse object mesh to find min Z (flat bottom surface = lid top when printed)
    tree2 = ET.parse(model_path)
    root2 = tree2.getroot()
    ns2 = {"m": "http://schemas.microsoft.com/3dmanufacturing/core/2015/02"}
    min_z = float("inf")
    for v in root2.findall(".//m:vertex", ns2):
        z = float(v.get("z"))
        if z < min_z:
            min_z = z

    surface_z = min_z + comp_z
    half_h = PART_HEIGHT / 2
    # Nudge logo 0.01mm outside lid surface so logo face wins z-buffer.
    # 0.01mm is below print resolution — effectively coplanar.
    z_nudge = 0.01
    transform_z = surface_z + half_h - z_nudge
    print(f"  Lid mesh min Z: {min_z:.4f}, component offset Z: {comp_z:.4f}")
    print(f"  Lid surface assembly Z: {surface_z:.4f}")
    print(f"  Logo transform Z: {transform_z:.4f} (bottom face {z_nudge}mm outside lid)")
    return transform_z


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


def find_model_file(base_dir):
    """Find the object model file in the 3MF (could be object_7.model, object_17.model, etc.)."""
    objects_dir = base_dir / "3D" / "Objects"
    models = list(objects_dir.glob("*.model"))
    if len(models) == 1:
        return models[0]
    raise FileNotFoundError(f"Expected 1 model file in {objects_dir}, found {len(models)}: {models}")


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


def add_components_to_assembly(assembly_path, components, model_rel_path):
    with open(assembly_path, "r", encoding="utf-8") as f:
        content = f.read()
    insert_point = content.rfind("</components>")
    new_lines = ""
    for obj_id, uid, transform in components:
        comp_uuid = str(uuid.uuid4())
        new_lines += f'    <component p:path="{model_rel_path}" objectid="{obj_id}" p:UUID="{comp_uuid}" transform="{transform}"/>\n'
    content = content[:insert_point] + new_lines + content[insert_point:]
    with open(assembly_path, "w", encoding="utf-8") as f:
        f.write(content)


def add_parts_to_config(config_path, parts):
    with open(config_path, "r", encoding="utf-8") as f:
        content = f.read()
    insert_point = content.find("</object>")
    new_lines = ""
    for part_id, name, extruder, face_count, tx, ty, tz in parts:
        # 4x4 row-major matrix matching the component transform
        matrix = f"1 0 0 {tx} 0 1 0 {ty} 0 0 1 {tz} 0 0 0 1"
        new_lines += f"""    <part id="{part_id}" subtype="normal_part">
      <metadata key="name" value="{name}"/>
      <metadata key="matrix" value="{matrix}"/>
      <metadata key="source_file" value=""/>
      <metadata key="source_object_id" value="0"/>
      <metadata key="source_volume_id" value="0"/>
      <metadata key="source_offset_x" value="{tx}"/>
      <metadata key="source_offset_y" value="{ty}"/>
      <metadata key="source_offset_z" value="{tz}"/>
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


def update_filament_maps(config_path, n_colors):
    """Ensure filament_maps has enough entries for all extruders."""
    with open(config_path, "r", encoding="utf-8") as f:
        content = f.read()
    total_extruders = LOGO_EXTRUDER_START + n_colors
    maps = " ".join(["1"] * total_extruders)
    content = re.sub(
        r'(filament_maps"\s+value=")[^"]*(")',
        rf"\g<1>{maps}\2",
        content,
    )
    with open(config_path, "w", encoding="utf-8") as f:
        f.write(content)


# ── Main ──────────────────────────────────────────────────────────────────


def parse_args():
    parser = argparse.ArgumentParser(
        description="Apply a multi-color logo onto a 3MF card box lid."
    )
    parser.add_argument("logo_image", help="Path to logo image (PNG, JPG, etc.)")
    parser.add_argument(
        "--base-3mf", default="base lid nologo.3mf",
        help="Base 3MF file (default: 'base lid nologo.3mf')"
    )
    parser.add_argument(
        "--output", default=None,
        help="Output 3MF path (default: <logo_stem>_box_top_<timestamp>.3mf)"
    )
    parser.add_argument(
        "--colors", type=int, default=8,
        help="Max number of colors to extract (default: 8)"
    )
    parser.add_argument(
        "--resolution", type=int, default=8,
        help="Pixels per mm for mesh grid (default: 8)"
    )
    parser.add_argument(
        "--bg-color", default="black",
        help="Background color to remove: 'black', 'white', or hex '#RRGGBB' (default: black)"
    )
    parser.add_argument(
        "--bg-threshold", type=int, default=40,
        help="Background detection threshold (default: 40)"
    )
    return parser.parse_args()


def main():
    args = parse_args()
    base_dir = Path(__file__).parent

    logo_path = Path(args.logo_image)
    if not logo_path.is_absolute():
        logo_path = base_dir / logo_path

    input_3mf = Path(args.base_3mf)
    if not input_3mf.is_absolute():
        input_3mf = base_dir / input_3mf

    if args.output:
        output_3mf = Path(args.output)
        if not output_3mf.is_absolute():
            output_3mf = base_dir / output_3mf
    else:
        timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        stem = logo_path.stem
        output_3mf = base_dir / f"{stem}_box_top_{timestamp}.3mf"

    sx_min, sx_max = LID_SURFACE_X_RANGE
    sy_min, sy_max = LID_SURFACE_Y_RANGE
    target_w = sx_max - sx_min
    target_h = sy_max - sy_min

    tmp_dir = Path(tempfile.mkdtemp(prefix="3mf_logo_"))
    print(f"Working in {tmp_dir}")
    with zipfile.ZipFile(input_3mf, "r") as zf:
        zf.extractall(tmp_dir)

    model_path = find_model_file(tmp_dir)
    model_rel_path = "/3D/Objects/" + model_path.name
    assembly_path = tmp_dir / "3D" / "3dmodel.model"
    config_path = tmp_dir / "Metadata" / "model_settings.config"

    # Auto-detect lid surface Z from assembly + object mesh
    logo_transform_z = _detect_lid_surface_z(assembly_path, model_path)
    print(f"Auto-detected lid surface → logo transform Z = {logo_transform_z:.4f}")

    print(f"Processing logo ({target_w:.0f}x{target_h:.0f}mm surface)...")
    color_masks, fit_w_mm, fit_h_mm, grid_w, grid_h = extract_color_masks(
        logo_path, target_w, target_h, args.resolution, args.colors,
        args.bg_color, args.bg_threshold
    )
    print(f"  Logo fits: {fit_w_mm:.1f}x{fit_h_mm:.1f}mm, {len(color_masks)} colors")
    print(f"  Grid: {grid_w}x{grid_h} pixels")

    # Sort colors by pixel count descending: base/largest color gets lowest
    # extruder number. In Bambu Studio, higher extruder IDs win in overlap
    # regions, so detail colors (smaller areas) get higher extruders.
    color_masks.sort(key=lambda c: c[2].sum(), reverse=True)
    print("  Extruder order (base → detail):")
    for i, (name, rgb, mask) in enumerate(color_masks):
        print(f"    Extruder {LOGO_EXTRUDER_START + i}: {name} RGB{rgb} ({int(mask.sum())} px)")

    # Save color-reduced preview image
    preview = np.zeros((grid_h, grid_w, 3), dtype=np.uint8)
    for name, rgb, mask in color_masks:
        preview[mask] = rgb
    preview_path = output_3mf.with_suffix(".png")
    Image.fromarray(preview).save(preview_path)
    print(f"  Color preview: {preview_path}")

    cx = (sx_min + sx_max) / 2
    cy = (sy_min + sy_max) / 2
    half_h = PART_HEIGHT / 2

    object_xmls = []
    components = []
    parts = []

    for i, (name, color_rgb, mask) in enumerate(color_masks):
        obj_id = NEW_OBJECT_ID_START + i
        extruder = LOGO_EXTRUDER_START + i

        print(f"  Meshing {name} (object {obj_id})...")
        verts, tris = mask_to_grid_mesh(
            mask, grid_w, grid_h, fit_w_mm, fit_h_mm, half_h
        )

        if len(tris) == 0:
            print("    Skipped (empty mesh)")
            continue

        print(f"    {len(verts)} vertices, {len(tris)} triangles")

        obj_xml, obj_uuid = mesh_to_xml(verts, tris, obj_id)
        object_xmls.append(obj_xml)

        transform = f"1 0 0 0 1 0 0 0 1 {cx} {cy} {logo_transform_z}"
        components.append((obj_id, obj_uuid, transform))
        parts.append((obj_id, name, extruder, len(tris), cx, cy, logo_transform_z))

    print("Adding new objects to 3MF...")
    add_objects_to_model(model_path, object_xmls)
    add_components_to_assembly(assembly_path, components, model_rel_path)
    add_parts_to_config(config_path, parts)
    update_filament_maps(config_path, len(color_masks))

    print(f"Packaging {output_3mf}...")
    repack_dir = Path(tempfile.mkdtemp(prefix="3mf_repack_"))
    with zipfile.ZipFile(input_3mf, "r") as zf:
        zf.extractall(repack_dir)

    for rel_path in [
        "3D/Objects/" + model_path.name,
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
