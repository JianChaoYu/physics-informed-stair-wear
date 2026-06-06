import csv
import math
import os


BASE_DIR = os.path.dirname(__file__)
INPUT_PLY = os.path.join(BASE_DIR, "inputs", "public_case", "paestum_profile_band_01.ply")
OUT_DIR = os.path.join(BASE_DIR, "public_case_outputs")


def ensure_dir(path):
    if not os.path.exists(path):
        os.makedirs(path)


def read_ascii_ply_vertices(path):
    if not os.path.exists(path):
        raise FileNotFoundError(
            "Missing input PLY. Place the extracted profile-band mesh at "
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
        raise ValueError("Invalid ASCII PLY: missing header information")

    vertices = []
    for line in lines[header_end + 1: header_end + 1 + vertex_count]:
        parts = line.strip().split()
        if len(parts) >= 3:
            x, y, z = map(float, parts[:3])
            vertices.append((x, y, z))

    return vertices


def build_profile(vertices, bins=120):
    xs = [p[0] for p in vertices]
    ys = [p[1] for p in vertices]
    zs = [p[2] for p in vertices]

    span_x = max(xs) - min(xs)
    span_y = max(ys) - min(ys)

    # Choose the major horizontal direction as profile distance axis.
    # The remaining horizontal direction is treated as strip thickness.
    if span_x >= span_y:
        axis_index = 0
        thickness_index = 1
    else:
        axis_index = 1
        thickness_index = 0

    coords = [p[axis_index] for p in vertices]
    cmin = min(coords)
    cmax = max(coords)
    width = (cmax - cmin) / bins if bins > 0 else 0.0
    width = max(width, 1e-9)

    buckets = [[] for _ in range(bins)]
    for p in vertices:
        c = p[axis_index]
        idx = int((c - cmin) / width)
        if idx == bins:
            idx -= 1
        buckets[idx].append(p)

    profile = []
    for i, bucket in enumerate(buckets):
        if not bucket:
            continue
        distance = mean([p[axis_index] for p in bucket]) - cmin
        height = mean([p[2] for p in bucket])
        thickness_center = mean([p[thickness_index] for p in bucket])
        profile.append((distance, height, thickness_center, len(bucket)))

    # Normalize height relative to the first valid point for easier plotting.
    if profile:
        h0 = profile[0][1]
        profile = [(d, h - h0, t, n) for d, h, t, n in profile]

    meta = {
        "axis_index": axis_index,
        "thickness_index": thickness_index,
        "span_x": span_x,
        "span_y": span_y,
        "vertex_count": len(vertices),
        "bins": bins,
    }
    return profile, meta


def mean(values):
    return sum(values) / len(values) if values else 0.0


def save_profile_csv(profile, path):
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["distance", "height_rel", "strip_center", "point_count"])
        for row in profile:
            writer.writerow([f"{row[0]:.8f}", f"{row[1]:.8f}", f"{row[2]:.8f}", row[3]])


def save_meta_csv(meta, path):
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["item", "value"])
        for k, v in meta.items():
            writer.writerow([k, v])


def save_svg_profile(profile, path, title):
    width = 900
    height = 420
    margin = 60
    plot_w = width - 2 * margin
    plot_h = height - 2 * margin

    ds = [row[0] for row in profile]
    hs = [row[1] for row in profile]
    dmin, dmax = min(ds), max(ds)
    hmin, hmax = min(hs), max(hs)
    if abs(dmax - dmin) < 1e-12:
        dmax = dmin + 1.0
    if abs(hmax - hmin) < 1e-12:
        hmax = hmin + 1.0

    def px(d):
        return margin + (d - dmin) / (dmax - dmin) * plot_w

    def py(h):
        return margin + plot_h - (h - hmin) / (hmax - hmin) * plot_h

    points = " ".join(f"{px(d):.2f},{py(h):.2f}" for d, h, _, _ in profile)

    with open(path, "w", encoding="utf-8") as f:
        f.write(f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}">')
        f.write('<rect width="100%" height="100%" fill="white"/>')
        f.write(f'<text x="{margin}" y="28" font-size="20" font-family="Arial">{title}</text>')
        f.write(
            f'<line x1="{margin}" y1="{margin + plot_h}" x2="{margin + plot_w}" y2="{margin + plot_h}" '
            'stroke="rgb(90,90,110)" stroke-width="1.5"/>'
        )
        f.write(
            f'<line x1="{margin}" y1="{margin}" x2="{margin}" y2="{margin + plot_h}" '
            'stroke="rgb(90,90,110)" stroke-width="1.5"/>'
        )
        f.write(
            f'<polyline points="{points}" fill="none" stroke="rgb(82,56,174)" stroke-width="2.5"/>'
        )
        f.write(f'<text x="{margin + plot_w - 110}" y="{height - 18}" font-size="14">distance</text>')
        f.write(f'<text x="12" y="{margin - 12}" font-size="14">height</text>')
        f.write("</svg>")


def main():
    ensure_dir(OUT_DIR)
    vertices = read_ascii_ply_vertices(INPUT_PLY)
    profile, meta = build_profile(vertices, bins=120)

    csv_path = os.path.join(OUT_DIR, "paestum_profile_curve.csv")
    meta_path = os.path.join(OUT_DIR, "paestum_profile_meta.csv")
    svg_path = os.path.join(OUT_DIR, "paestum_profile_curve.svg")

    save_profile_csv(profile, csv_path)
    save_meta_csv(meta, meta_path)
    save_svg_profile(profile, svg_path, "Paestum Profile Curve")

    print("Profile extraction completed.")
    print("Input vertices:", len(vertices))
    print("Profile samples:", len(profile))
    print("Output CSV:", csv_path)
    print("Output SVG:", svg_path)


if __name__ == "__main__":
    main()
