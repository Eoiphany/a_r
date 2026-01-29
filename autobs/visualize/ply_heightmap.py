import argparse
import os
import struct

import numpy as np
from PIL import Image


_TYPE_MAP = {
    "char": ("b", np.int8),
    "int8": ("b", np.int8),
    "uchar": ("B", np.uint8),
    "uint8": ("B", np.uint8),
    "short": ("h", np.int16),
    "int16": ("h", np.int16),
    "ushort": ("H", np.uint16),
    "uint16": ("H", np.uint16),
    "int": ("i", np.int32),
    "int32": ("i", np.int32),
    "uint": ("I", np.uint32),
    "uint32": ("I", np.uint32),
    "float": ("f", np.float32),
    "float32": ("f", np.float32),
    "double": ("d", np.float64),
    "float64": ("d", np.float64),
}


def _parse_header(f):
    fmt = None
    elements = []
    curr = None
    while True:
        line = f.readline()
        if not line:
            raise ValueError("PLY header missing end_header")
        text = line.decode("ascii", errors="ignore").strip()
        if text.startswith("format "):
            fmt = text.split()[1]
        elif text.startswith("element "):
            parts = text.split()
            curr = {"name": parts[1], "count": int(parts[2]), "props": []}
            elements.append(curr)
        elif text.startswith("property ") and curr is not None:
            parts = text.split()
            if parts[1] == "list":
                curr["props"].append(
                    {
                        "name": parts[4],
                        "is_list": True,
                        "count_type": parts[2],
                        "item_type": parts[3],
                    }
                )
            else:
                curr["props"].append({"name": parts[2], "is_list": False, "type": parts[1]})
        elif text == "end_header":
            break
    if fmt is None:
        raise ValueError("PLY missing format")
    return fmt, elements


def _read_vertices_faces(path):
    with open(path, "rb") as f:
        fmt, elements = _parse_header(f)
        endian = "<" if fmt == "binary_little_endian" else ">"
        if fmt not in ("ascii", "binary_little_endian", "binary_big_endian"):
            raise ValueError(f"Unsupported PLY format: {fmt}")

        vertices = None
        faces = []
        for elem in elements:
            name = elem["name"]
            count = elem["count"]
            props = elem["props"]
            if name == "vertex":
                if fmt == "ascii":
                    prop_names = [p["name"] for p in props]
                    ix = prop_names.index("x")
                    iy = prop_names.index("y")
                    iz = prop_names.index("z")
                    verts = []
                    for _ in range(count):
                        parts = f.readline().decode("ascii", errors="ignore").strip().split()
                        if len(parts) <= max(ix, iy, iz):
                            continue
                        verts.append([float(parts[ix]), float(parts[iy]), float(parts[iz])])
                    vertices = np.asarray(verts, dtype=np.float32)
                else:
                    dtype_fields = []
                    prop_names = []
                    for p in props:
                        if p["is_list"]:
                            raise ValueError(f"List property in vertex not supported: {path}")
                        if p["type"] not in _TYPE_MAP:
                            raise ValueError(f"Unsupported vertex type {p['type']}: {path}")
                        fmt_code, np_type = _TYPE_MAP[p["type"]]
                        dtype_fields.append((p["name"], endian + fmt_code))
                        prop_names.append(p["name"])
                    data = np.fromfile(f, dtype=np.dtype(dtype_fields), count=count)
                    if data.size == 0:
                        vertices = np.empty((0, 3), dtype=np.float32)
                    else:
                        vertices = np.vstack([data["x"], data["y"], data["z"]]).T.astype(np.float32)
            elif name == "face":
                list_prop = None
                for p in props:
                    if p["is_list"]:
                        list_prop = p
                        break
                if list_prop is None:
                    # Skip faces with no list property
                    if fmt == "ascii":
                        for _ in range(count):
                            f.readline()
                    else:
                        # Not supported, but skip naive
                        raise ValueError(f"No list property in face: {path}")
                    continue
                if fmt == "ascii":
                    for _ in range(count):
                        parts = f.readline().decode("ascii", errors="ignore").strip().split()
                        if not parts:
                            continue
                        n = int(parts[0])
                        if n < 3:
                            continue
                        idx = [int(v) for v in parts[1 : 1 + n]]
                        faces.append(idx)
                else:
                    if list_prop["count_type"] not in _TYPE_MAP or list_prop["item_type"] not in _TYPE_MAP:
                        raise ValueError(f"Unsupported face list types: {path}")
                    count_code, _ = _TYPE_MAP[list_prop["count_type"]]
                    item_code, _ = _TYPE_MAP[list_prop["item_type"]]
                    for _ in range(count):
                        raw = f.read(struct.calcsize(endian + count_code))
                        if not raw:
                            break
                        n = struct.unpack(endian + count_code, raw)[0]
                        if n < 3:
                            f.read(struct.calcsize(endian + item_code) * n)
                            continue
                        idx = struct.unpack(endian + item_code * n, f.read(struct.calcsize(endian + item_code) * n))
                        faces.append(list(idx))
            else:
                # Skip other elements
                if fmt == "ascii":
                    for _ in range(count):
                        f.readline()
                else:
                    # Skip binary by reading and discarding based on props
                    size = 0
                    for p in props:
                        if p["is_list"]:
                            raise ValueError(f"Unsupported list property in element {name}: {path}")
                        if p["type"] not in _TYPE_MAP:
                            raise ValueError(f"Unsupported type {p['type']} in {name}: {path}")
                        fmt_code, _ = _TYPE_MAP[p["type"]]
                        size += struct.calcsize(endian + fmt_code)
                    f.read(size * count)
        if vertices is None:
            vertices = np.empty((0, 3), dtype=np.float32)
        return vertices, faces


def _triangles_from_faces(faces):
    for face in faces:
        if len(face) < 3:
            continue
        v0 = face[0]
        for i in range(1, len(face) - 1):
            yield (v0, face[i], face[i + 1])


def _rasterize_triangles(vertices, faces, height_map, min_x, max_x, min_y, max_y):
    size = height_map.shape[0]
    if max_x == min_x or max_y == min_y:
        return
    scale_x = (size - 1) / (max_x - min_x)
    scale_y = (size - 1) / (max_y - min_y)

    for i0, i1, i2 in _triangles_from_faces(faces):
        try:
            v0 = vertices[i0]
            v1 = vertices[i1]
            v2 = vertices[i2]
        except IndexError:
            continue

        x0, y0, z0 = v0
        x1, y1, z1 = v1
        x2, y2, z2 = v2

        px0 = (x0 - min_x) * scale_x
        py0 = (y0 - min_y) * scale_y
        px1 = (x1 - min_x) * scale_x
        py1 = (y1 - min_y) * scale_y
        px2 = (x2 - min_x) * scale_x
        py2 = (y2 - min_y) * scale_y

        min_px = int(max(0, np.floor(min(px0, px1, px2))))
        max_px = int(min(size - 1, np.ceil(max(px0, px1, px2))))
        min_py = int(max(0, np.floor(min(py0, py1, py2))))
        max_py = int(min(size - 1, np.ceil(max(py0, py1, py2))))

        denom = (py1 - py2) * (px0 - px2) + (px2 - px1) * (py0 - py2)
        if denom == 0:
            continue

        for r in range(min_py, max_py + 1):
            for c in range(min_px, max_px + 1):
                px = c
                py = r
                w0 = ((py1 - py2) * (px - px2) + (px2 - px1) * (py - py2)) / denom
                w1 = ((py2 - py0) * (px - px2) + (px0 - px2) * (py - py2)) / denom
                w2 = 1.0 - w0 - w1
                if w0 < 0 or w1 < 0 or w2 < 0:
                    continue
                z = w0 * z0 + w1 * z1 + w2 * z2
                if z > height_map[r, c]:
                    height_map[r, c] = z


def build_height_map(meshes_dir, size):
    verts_all = []
    ply_files = [f for f in os.listdir(meshes_dir) if f.lower().endswith(".ply")]
    for name in ply_files:
        path = os.path.join(meshes_dir, name)
        try:
            verts, _faces = _read_vertices_faces(path)
        except Exception as exc:
            print(f"skip {name}: {exc}")
            continue
        if verts.size:
            verts_all.append(verts)

    if not verts_all:
        raise RuntimeError("No vertices loaded from PLY files.")

    verts = np.vstack(verts_all)
    xs = verts[:, 0]
    ys = verts[:, 1]
    min_x, max_x = float(xs.min()), float(xs.max())
    min_y, max_y = float(ys.min()), float(ys.max())

    height_map = np.zeros((size, size), dtype=np.float32)
    for name in ply_files:
        path = os.path.join(meshes_dir, name)
        try:
            verts, faces = _read_vertices_faces(path)
        except Exception as exc:
            print(f"skip {name}: {exc}")
            continue
        if verts.size == 0 or not faces:
            continue
        _rasterize_triangles(verts, faces, height_map, min_x, max_x, min_y, max_y)

    return height_map


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--meshes_dir", required=True)
    parser.add_argument("--out_path", required=True)
    parser.add_argument("--size", type=int, default=256)
    parser.add_argument("--normalize", action="store_true")
    args = parser.parse_args()

    height = build_height_map(args.meshes_dir, args.size)
    max_h = float(height.max())
    if max_h > 0:
        height = height / max_h
    img = (height * 255).astype(np.uint8)
    Image.fromarray(img).save(args.out_path)
    print(f"saved: {args.out_path}")


if __name__ == "__main__":
    main()
