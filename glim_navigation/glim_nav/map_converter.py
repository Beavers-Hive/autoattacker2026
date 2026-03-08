"""Convert GLIM point cloud maps to 2D occupancy grids."""

import re
import struct
import numpy as np
from PIL import Image
from pathlib import Path


def read_glim_dump(dump_dir: str) -> np.ndarray:
    """Read a GLIM dump directory and return all submap points in world frame as (N, 3)."""
    dump_dir = Path(dump_dir)
    all_points = []

    submap_dirs = sorted(d for d in dump_dir.iterdir() if d.is_dir() and d.name.isdigit())
    if not submap_dirs:
        raise ValueError(f"No submap directories found in {dump_dir}")

    for sdir in submap_dirs:
        pts_path = sdir / "points_compact.bin"
        data_path = sdir / "data.txt"
        if not pts_path.exists():
            continue

        with open(pts_path, "rb") as f:
            raw = f.read()
        if len(raw) == 0:
            continue
        local_pts = np.frombuffer(raw, dtype=np.float32).reshape(-1, 3)
        print(f"    Submap {sdir.name}: {len(local_pts)} points")

        T = np.eye(4)
        if data_path.exists():
            T = _parse_transform(data_path)

        ones = np.ones((local_pts.shape[0], 1), dtype=np.float64)
        pts_h = np.hstack([local_pts.astype(np.float64), ones])
        world_pts = (T @ pts_h.T).T[:, :3]
        all_points.append(world_pts)

    if not all_points:
        raise ValueError(f"No point data found in {dump_dir}")

    combined = np.vstack(all_points)
    print(f"  Loaded {len(submap_dirs)} submaps, {len(combined)} total points")
    return combined


def _parse_transform(data_path: Path) -> np.ndarray:
    """Parse T_world_origin 4x4 matrix from a GLIM data.txt file."""
    T = np.eye(4)
    with open(data_path) as f:
        lines = f.readlines()

    reading = False
    row = 0
    for line in lines:
        stripped = line.strip()
        if stripped.startswith("T_world_origin"):
            reading = True
            row = 0
            continue
        if reading:
            vals = stripped.split()
            if len(vals) >= 4:
                T[row] = [float(v) for v in vals[:4]]
                row += 1
                if row >= 4:
                    break
            else:
                break
    return T


def read_pcd(path: str) -> np.ndarray:
    """Read a PCD file (ascii or binary) and return xyz points as (N, 3) array."""
    with open(path, "rb") as f:
        header_lines = []
        while True:
            line = f.readline()
            header_lines.append(line.decode("ascii", errors="replace").strip())
            if line.startswith(b"DATA"):
                break

    meta = {}
    for line in header_lines:
        parts = line.split()
        if len(parts) >= 2:
            meta[parts[0]] = parts[1:]

    fields = meta.get("FIELDS", [])
    sizes = list(map(int, meta.get("SIZE", [])))
    types = meta.get("TYPE", [])
    counts = list(map(int, meta.get("COUNT", [1] * len(fields))))
    n_points = int(meta.get("POINTS", ["0"])[0])
    data_type = meta.get("DATA", ["ascii"])[0].lower()

    xi = fields.index("x") if "x" in fields else 0
    yi = fields.index("y") if "y" in fields else 1
    zi = fields.index("z") if "z" in fields else 2

    if data_type == "ascii":
        with open(path, "r") as f:
            for line in f:
                if line.strip().startswith("DATA"):
                    break
            points = []
            for line in f:
                vals = line.strip().split()
                if len(vals) > max(xi, yi, zi):
                    points.append([float(vals[xi]), float(vals[yi]), float(vals[zi])])
        return np.array(points, dtype=np.float64)

    # binary / binary_compressed
    fmt_map = {"F": "f", "U": "I", "I": "i"}
    size_fmt = {1: "b", 2: "h", 4: "", 8: "d"}

    offsets = []
    point_size = 0
    for i, field in enumerate(fields):
        offsets.append(point_size)
        point_size += sizes[i] * counts[i]

    header_size = sum(len(l) + 1 for l in header_lines)
    with open(path, "rb") as f:
        f.seek(0)
        raw = f.read()

    data_start = raw.find(b"DATA binary_compressed")
    if data_start >= 0:
        data_start = raw.index(b"\n", data_start) + 1
        compressed_size = struct.unpack_from("<I", raw, data_start)[0]
        decompressed_size = struct.unpack_from("<I", raw, data_start + 4)[0]
        try:
            import lzf
            blob = lzf.decompress(raw[data_start + 8: data_start + 8 + compressed_size], decompressed_size)
        except ImportError:
            raise ImportError("pip install python-lzf for binary_compressed PCD")
    else:
        data_start = raw.find(b"DATA binary")
        if data_start < 0:
            raise ValueError("Cannot find DATA section in PCD")
        data_start = raw.index(b"\n", data_start) + 1
        blob = raw[data_start:]

    def _read_field(blob, offset, size, type_char, n_points, point_size):
        fmt_c = fmt_map.get(type_char, "f")
        if size == 8 and type_char == "F":
            fmt_c = "d"
        elif size == 1:
            fmt_c = "B" if type_char == "U" else "b"
        elif size == 2:
            fmt_c = "H" if type_char == "U" else "h"
        vals = np.empty(n_points, dtype=np.float64)
        for j in range(n_points):
            start = j * point_size + offset
            vals[j] = struct.unpack_from(f"<{fmt_c}", blob, start)[0]
        return vals

    x = _read_field(blob, offsets[xi], sizes[xi], types[xi], n_points, point_size)
    y = _read_field(blob, offsets[yi], sizes[yi], types[yi], n_points, point_size)
    z = _read_field(blob, offsets[zi], sizes[zi], types[zi], n_points, point_size)

    return np.column_stack([x, y, z])


def points_to_occupancy_grid(
    points: np.ndarray,
    output_dir: str,
    resolution: float = 0.05,
    z_min: float = 0.05,
    z_max: float = 1.5,
    occupancy_thresh: int = 1,
) -> dict:
    """
    Convert a (N,3) point array to a 2D occupancy grid image.
    Designed for 3D LiDAR (e.g. Livox MID-360). Uses morphological closing
    with fixed physical radii so walls stay solid at fine resolution.

    Returns dict with map metadata (origin, resolution, image path).
    """
    from scipy.ndimage import binary_dilation, binary_closing

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    total_points = len(points)
    mask = (points[:, 2] >= z_min) & (points[:, 2] <= z_max)
    pts2d = points[mask, :2]

    print(f"  Total 3D points: {total_points}")
    print(f"  Points in z=[{z_min}, {z_max}]: {len(pts2d)} ({100*len(pts2d)/max(total_points,1):.1f}%)")

    if len(pts2d) == 0:
        raise ValueError(f"No points found between z=[{z_min}, {z_max}]. "
                         f"Try adjusting --z-min and --z-max. "
                         f"Point z-range: [{points[:,2].min():.2f}, {points[:,2].max():.2f}]")

    margin = resolution * 5
    x_min, y_min = pts2d.min(axis=0) - margin
    x_max, y_max = pts2d.max(axis=0) + margin

    width = int(np.ceil((x_max - x_min) / resolution))
    height = int(np.ceil((y_max - y_min) / resolution))

    # Rasterize points onto grid
    grid = np.zeros((height, width), dtype=np.int32)
    ix = ((pts2d[:, 0] - x_min) / resolution).astype(int)
    iy = ((pts2d[:, 1] - y_min) / resolution).astype(int)
    ix = np.clip(ix, 0, width - 1)
    iy = np.clip(iy, 0, height - 1)
    np.add.at(grid, (iy, ix), 1)

    raw_obstacle = grid >= occupancy_thresh
    cells_hit = int(raw_obstacle.sum())

    # 3D LiDAR: points are sparse. Give each point a physical "footprint" so
    # that walls become visible instead of isolated pixels.
    footprint_radius_m = 0.20   # each point → ~20cm disk (larger for sparse 3D LiDAR)
    footprint_radius = max(1, int(footprint_radius_m / resolution))
    footprint_struct = _disk_kernel(footprint_radius)
    blobbed = binary_dilation(raw_obstacle, structure=footprint_struct, iterations=1)
    cells_after_footprint = int(blobbed.sum())

    # Connect nearby blobs into walls (closing = dilate then erode with same kernel)
    close_radius_m = 0.8   # connect gaps up to ~0.8m (increased for sparse point clouds)
    close_radius = max(1, int(close_radius_m / resolution))
    close_struct = _disk_kernel(close_radius)
    closed = binary_closing(blobbed, structure=close_struct, iterations=1)
    cells_after_closing = int(closed.sum())

    # Safety margin around obstacles (reduced to let tight paths exist)
    dilate_radius_m = 0.15
    dilate_radius = max(1, int(dilate_radius_m / resolution))
    dilate_struct = _disk_kernel(dilate_radius)
    dilated = binary_dilation(closed, structure=dilate_struct, iterations=1)

    # Build image: free=254(white), obstacle=0(black), safety=100(gray)
    occ_img = np.full((height, width), 254, dtype=np.uint8)
    occ_img[closed] = 0
    occ_img[dilated & ~closed] = 100

    # Flip Y so image top = +y
    occ_img = np.flipud(occ_img)

    img_path = output_dir / "map.png"
    Image.fromarray(occ_img).save(str(img_path))

    # Nav-grid for path planning (0=free, 1=obstacle)
    nav_grid = np.zeros((height, width), dtype=np.uint8)
    nav_grid_data = np.flipud(dilated)
    nav_grid[nav_grid_data] = 1
    nav_path = output_dir / "nav_grid.npy"
    np.save(str(nav_path), nav_grid)

    # Compute Cost Grid (Distance Transform) to penalize moving too close to walls
    from scipy.ndimage import distance_transform_edt
    # distance to nearest obstacle (1 means obstacle, so we measure distance from 0 in an inverted map)
    # distance_transform_edt computes distances to 0. So we want obstacle=0, free=1.
    free_cells_mask = (nav_grid == 0)
    dist_map_pixels = distance_transform_edt(free_cells_mask)
    dist_map_m = dist_map_pixels * resolution

    # We want cost=0 in wide open spaces, and high cost near walls.
    # e.g., anything further than 0.6m from wall has 0 cost penalty.
    # closer than 0.6m gets exponentially/linearly higher cost up to max near the wall.
    max_cost_dist_m = 0.6
    cost_grid = np.zeros((height, width), dtype=np.float32)
    
    # Linear penalty fade
    penalty_mask = (dist_map_m < max_cost_dist_m) & free_cells_mask
    # if dist = 0 -> cost is max (e.g., 50.0). dist = 0.6 -> cost = 0.
    cost_grid[penalty_mask] = (max_cost_dist_m - dist_map_m[penalty_mask]) / max_cost_dist_m * 10.0

    cost_path = output_dir / "cost_grid.npy"
    np.save(str(cost_path), cost_grid)

    occupied_cells = int(closed.sum())
    free_cells = width * height - int(dilated.sum())

    # Diagnostics
    print(f"  Raster: {cells_hit} cells with points → {cells_after_footprint} after footprint → {occupied_cells} after closing")
    if total_points < 500 or cells_hit < 100:
        print(f"  *** 点が少なすぎます。地図をまともにするには、録画をもっと長く（1〜2分以上）")
        print(f"      壁に沿ってゆっくり1周以上走行してください。 ***")

    metadata = {
        "image": str(img_path),
        "nav_grid": str(nav_path),
        "cost_grid": str(cost_path),
        "resolution": resolution,
        "origin_x": float(x_min),
        "origin_y": float(y_min),
        "width": width,
        "height": height,
        "z_min": z_min,
        "z_max": z_max,
    }

    import json
    meta_path = output_dir / "map_meta.json"
    with open(meta_path, "w") as f:
        json.dump(metadata, f, indent=2)

    print(f"  Map: {width}x{height} pixels, resolution={resolution}m")
    print(f"  Origin: ({x_min:.2f}, {y_min:.2f})")
    print(f"  Bounds: x=[{x_min:.2f}, {x_max:.2f}] y=[{y_min:.2f}, {y_max:.2f}]")
    print(f"  Obstacle cells: {occupied_cells}, Free cells: {free_cells}")
    return metadata


def _disk_kernel(radius):
    """Create a circular structuring element for morphological operations."""
    size = 2 * radius + 1
    y, x = np.ogrid[-radius:radius+1, -radius:radius+1]
    return (x*x + y*y <= radius*radius).astype(np.uint8)


def pcd_to_occupancy_grid(
    pcd_path: str,
    output_dir: str,
    resolution: float = 0.05,
    z_min: float = -0.3,
    z_max: float = 2.0,
    occupancy_thresh: int = 1,
) -> dict:
    """Convert a PCD file to occupancy grid (convenience wrapper)."""
    points = read_pcd(pcd_path)
    return points_to_occupancy_grid(points, output_dir, resolution, z_min, z_max, occupancy_thresh)


def glim_dump_to_occupancy_grid(
    dump_dir: str,
    output_dir: str,
    resolution: float = 0.05,
    z_min: float = -0.3,
    z_max: float = 2.0,
    occupancy_thresh: int = 1,
) -> dict:
    """Convert a GLIM dump directory to occupancy grid."""
    points = read_glim_dump(dump_dir)
    return points_to_occupancy_grid(points, output_dir, resolution, z_min, z_max, occupancy_thresh)


if __name__ == "__main__":
    import sys
    if len(sys.argv) < 2:
        print("Usage: python map_converter.py <pcd_or_dump_dir> [output_dir] [resolution]")
        sys.exit(1)
    src = sys.argv[1]
    out = sys.argv[2] if len(sys.argv) > 2 else "./maps"
    res = float(sys.argv[3]) if len(sys.argv) > 3 else 0.05
    if Path(src).is_dir():
        glim_dump_to_occupancy_grid(src, out, resolution=res)
    else:
        pcd_to_occupancy_grid(src, out, resolution=res)
