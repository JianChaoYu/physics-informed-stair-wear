import csv
import math
import os


BASE_DIR = os.path.dirname(__file__)
INPUT_PLY = os.path.join(BASE_DIR, "inputs", "surface_case", "Vertices.ply")
OUT_DIR = os.path.join(BASE_DIR, "public_surface_outputs")


def ensure_dir(path):
    if not os.path.exists(path):
        os.makedirs(path)


def read_ascii_ply_vertices(path):
    if not os.path.exists(path):
        raise FileNotFoundError(
            "Missing input PLY. Place the extracted step-surface vertex mesh at "
            f"'{path}' before running this script."
        )
    with open(path, "r", encoding="utf-8") as f:
        lines = f.readlines()

    vertex_count = None
    header_end = None
    for i, line in enumerate(lines):
        s = line.strip()
        if s.startswith("element vertex"):
            vertex_count = int(s.split()[-1])
        if s == "end_header":
            header_end = i
            break

    if vertex_count is None or header_end is None:
        raise ValueError("Invalid ASCII PLY")

    vertices = []
    for line in lines[header_end + 1: header_end + 1 + vertex_count]:
        parts = line.strip().split()
        if len(parts) >= 3:
            vertices.append(tuple(map(float, parts[:3])))
    return vertices


def mean(values):
    return sum(values) / len(values) if values else 0.0


def percentile(values, q):
    if not values:
        return 0.0
    vals = sorted(values)
    if len(vals) == 1:
        return vals[0]
    pos = q * (len(vals) - 1)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return vals[lo]
    t = pos - lo
    return vals[lo] * (1 - t) + vals[hi] * t


def pca_2d(points_xy):
    mx = mean([p[0] for p in points_xy])
    my = mean([p[1] for p in points_xy])
    sxx = mean([(x - mx) ** 2 for x, y in points_xy])
    syy = mean([(y - my) ** 2 for x, y in points_xy])
    sxy = mean([(x - mx) * (y - my) for x, y in points_xy])

    trace = sxx + syy
    det = sxx * syy - sxy * sxy
    lam = trace / 2 + math.sqrt(max(0.0, trace * trace / 4 - det))

    if abs(sxy) > 1e-12:
        vx, vy = lam - syy, sxy
    elif sxx >= syy:
        vx, vy = 1.0, 0.0
    else:
        vx, vy = 0.0, 1.0

    norm = math.sqrt(vx * vx + vy * vy)
    vx, vy = vx / norm, vy / norm
    ux, uy = -vy, vx
    return (mx, my), (vx, vy), (ux, uy)


def project_vertices(vertices):
    xy = [(x, y) for x, y, z in vertices]
    center, v1, v2 = pca_2d(xy)
    projected = []
    for x, y, z in vertices:
        dx = x - center[0]
        dy = y - center[1]
        u = dx * v1[0] + dy * v1[1]
        v = dx * v2[0] + dy * v2[1]
        projected.append((u, v, z))
    return projected, center, v1, v2


def build_height_grid(projected, nx=80, ny=40):
    us = [p[0] for p in projected]
    vs = [p[1] for p in projected]
    zs = [p[2] for p in projected]

    umin, umax = percentile(us, 0.02), percentile(us, 0.98)
    vmin, vmax = percentile(vs, 0.02), percentile(vs, 0.98)
    base_z = percentile(zs, 0.98)

    du = (umax - umin) / (nx - 1)
    dv = (vmax - vmin) / (ny - 1)
    du = max(du, 1e-9)
    dv = max(dv, 1e-9)

    buckets = [[[] for _ in range(nx)] for _ in range(ny)]
    for u, v, z in projected:
        if not (umin <= u <= umax and vmin <= v <= vmax):
            continue
        j = min(nx - 1, max(0, int((u - umin) / du)))
        i = min(ny - 1, max(0, int((v - vmin) / dv)))
        buckets[i][j].append(z)

    grid = []
    for i in range(ny):
        row = []
        for j in range(nx):
            cell = buckets[i][j]
            if cell:
                z_val = mean(cell)
            else:
                z_val = None
            row.append(z_val)
        grid.append(row)

    # Fill gaps with nearest-row/column average to make plotting stable.
    overall = mean([z for row in grid for z in row if z is not None])
    for i in range(ny):
        for j in range(nx):
            if grid[i][j] is None:
                neighbors = []
                for di in (-1, 0, 1):
                    for dj in (-1, 0, 1):
                        ii, jj = i + di, j + dj
                        if 0 <= ii < ny and 0 <= jj < nx and grid[ii][jj] is not None:
                            neighbors.append(grid[ii][jj])
                grid[i][j] = mean(neighbors) if neighbors else overall

    # Convert to relative height/depth with respect to high reference level.
    rel_grid = [[z - base_z for z in row] for row in grid]
    xs = [umin + j * du - umin for j in range(nx)]
    ys = [vmin + i * dv - vmin for i in range(ny)]
    meta = {
        "vertex_count": len(projected),
        "nx": nx,
        "ny": ny,
        "base_z_ref": base_z,
        "u_span": umax - umin,
        "v_span": vmax - vmin,
    }
    return xs, ys, rel_grid, meta


def save_grid_csv(xs, ys, grid, path):
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["y/x"] + [f"{x:.6f}" for x in xs])
        for y, row in zip(ys, grid):
            writer.writerow([f"{y:.6f}"] + [f"{v:.8f}" for v in row])


def save_meta_csv(meta, path):
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["item", "value"])
        for k, v in meta.items():
            writer.writerow([k, v])


def save_svg_heatmap(grid, path, title):
    rows = len(grid)
    cols = len(grid[0])
    cell = 10
    margin = 40
    width = margin * 2 + cols * cell
    height = margin * 2 + rows * cell + 30
    vmin = min(min(row) for row in grid)
    vmax = max(max(row) for row in grid)
    if abs(vmax - vmin) < 1e-12:
        vmax = vmin + 1.0

    def color(v):
        t = (v - vmin) / (vmax - vmin)
        c1 = (229, 238, 255)
        c2 = (73, 43, 170)
        r = int(c1[0] + (c2[0] - c1[0]) * t)
        g = int(c1[1] + (c2[1] - c1[1]) * t)
        b = int(c1[2] + (c2[2] - c1[2]) * t)
        return f"rgb({r},{g},{b})"

    with open(path, "w", encoding="utf-8") as f:
        f.write(f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}">')
        f.write('<rect width="100%" height="100%" fill="white"/>')
        f.write(f'<text x="{margin}" y="24" font-size="18" font-family="Arial">{title}</text>')
        for i, row in enumerate(grid):
            for j, v in enumerate(row):
                x = margin + j * cell
                y = margin + i * cell
                f.write(f'<rect x="{x}" y="{y}" width="{cell}" height="{cell}" fill="{color(v)}" stroke="none"/>')
        f.write("</svg>")


def save_svg_surface(grid, path, title):
    rows = len(grid)
    cols = len(grid[0])
    cell_x = 12
    cell_y = 8
    z_scale = 2200
    margin = 60
    width = margin * 2 + cols * cell_x + rows * cell_y
    height = margin * 2 + rows * cell_y + 220

    vmin = min(min(row) for row in grid)
    vmax = max(max(row) for row in grid)
    span = vmax - vmin if vmax > vmin else 1.0

    def project(i, j, z):
        x = margin + j * cell_x + i * cell_y
        y = margin + (rows - i) * cell_y - ((z - vmin) / span) * z_scale
        return x, y

    def color(v):
        t = (v - vmin) / span
        c1 = (219, 232, 255)
        c2 = (66, 39, 160)
        r = int(c1[0] + (c2[0] - c1[0]) * t)
        g = int(c1[1] + (c2[1] - c1[1]) * t)
        b = int(c1[2] + (c2[2] - c1[2]) * t)
        return f"rgb({r},{g},{b})"

    polys = []
    for i in range(rows - 1):
        for j in range(cols - 1):
            z00 = grid[i][j]
            z01 = grid[i][j + 1]
            z11 = grid[i + 1][j + 1]
            z10 = grid[i + 1][j]
            pts = [
                project(i, j, z00),
                project(i, j + 1, z01),
                project(i + 1, j + 1, z11),
                project(i + 1, j, z10),
            ]
            avg = (z00 + z01 + z11 + z10) / 4
            polys.append((avg, pts))
    polys.sort(key=lambda item: item[0])

    with open(path, "w", encoding="utf-8") as f:
        f.write(f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}">')
        f.write('<rect width="100%" height="100%" fill="white"/>')
        f.write(f'<text x="{margin}" y="28" font-size="18" font-family="Arial">{title}</text>')
        for avg, pts in polys:
            pts_str = " ".join(f"{x:.2f},{y:.2f}" for x, y in pts)
            f.write(f'<polygon points="{pts_str}" fill="{color(avg)}" stroke="rgba(60,50,120,0.25)" stroke-width="0.35"/>')
        f.write("</svg>")


def main():
    ensure_dir(OUT_DIR)
    vertices = read_ascii_ply_vertices(INPUT_PLY)
    projected, center, v1, v2 = project_vertices(vertices)
    xs, ys, grid, meta = build_height_grid(projected, nx=80, ny=40)

    grid_csv = os.path.join(OUT_DIR, "paestum_step_surface_grid.csv")
    meta_csv = os.path.join(OUT_DIR, "paestum_step_surface_meta.csv")
    heatmap_svg = os.path.join(OUT_DIR, "paestum_step_surface_heatmap.svg")
    surface_svg = os.path.join(OUT_DIR, "paestum_step_surface_3d.svg")

    save_grid_csv(xs, ys, grid, grid_csv)
    save_meta_csv(meta, meta_csv)
    save_svg_heatmap(grid, heatmap_svg, "Paestum Step Surface Heatmap")
    save_svg_surface(grid, surface_svg, "Paestum Step Surface 3D")

    print("Public step surface built successfully.")
    print("Vertices:", len(vertices))
    print("Grid:", f"{len(ys)} x {len(xs)}")
    print("Outputs:", OUT_DIR)


if __name__ == "__main__":
    main()
