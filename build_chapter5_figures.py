import csv
import math
import os


ROOT = os.path.dirname(__file__)
OUT_DIR = os.path.join(ROOT, "paper_figures")


def ensure_dir(path):
    if not os.path.exists(path):
        os.makedirs(path)


def read_csv(path):
    with open(path, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def parse_percent(text):
    return float(text.replace("%", ""))


def nice_num(value):
    if value == 0:
        return "0"
    if abs(value) < 0.01:
        return f"{value:.4f}"
    if abs(value) < 1:
        return f"{value:.3f}"
    return f"{value:.2f}"


def scale(v, vmin, vmax, a, b):
    if vmax == vmin:
        return (a + b) / 2.0
    return a + (v - vmin) * (b - a) / (vmax - vmin)


def draw_axes(parts, x0, y0, w, h, xlabel, ylabel, xmin, xmax, ymin, ymax, xticks, yticks):
    parts.append(f'<line x1="{x0}" y1="{y0+h}" x2="{x0+w}" y2="{y0+h}" stroke="#444" stroke-width="1.2"/>')
    parts.append(f'<line x1="{x0}" y1="{y0}" x2="{x0}" y2="{y0+h}" stroke="#444" stroke-width="1.2"/>')

    for xt in xticks:
        x = scale(xt, xmin, xmax, x0, x0 + w)
        parts.append(f'<line x1="{x:.1f}" y1="{y0}" x2="{x:.1f}" y2="{y0+h}" stroke="#e6e6e6" stroke-width="1"/>')
        parts.append(f'<text x="{x:.1f}" y="{y0+h+18}" text-anchor="middle" font-size="11" font-family="Arial">{nice_num(xt)}</text>')

    for yt in yticks:
        y = scale(yt, ymin, ymax, y0 + h, y0)
        parts.append(f'<line x1="{x0}" y1="{y:.1f}" x2="{x0+w}" y2="{y:.1f}" stroke="#e6e6e6" stroke-width="1"/>')
        parts.append(f'<text x="{x0-8}" y="{y+4:.1f}" text-anchor="end" font-size="11" font-family="Arial">{nice_num(yt)}</text>')

    parts.append(f'<text x="{x0+w/2:.1f}" y="{y0+h+40}" text-anchor="middle" font-size="12" font-family="Arial">{xlabel}</text>')
    parts.append(
        f'<text x="{x0-44}" y="{y0+h/2:.1f}" text-anchor="middle" font-size="12" font-family="Arial" transform="rotate(-90 {x0-44},{y0+h/2:.1f})">{ylabel}</text>'
    )


def draw_line(parts, points, color, xmin, xmax, ymin, ymax, x0, y0, w, h, dash=None):
    coords = []
    for x, y in points:
        px = scale(x, xmin, xmax, x0, x0 + w)
        py = scale(y, ymin, ymax, y0 + h, y0)
        coords.append(f"{px:.1f},{py:.1f}")
    dash_attr = f' stroke-dasharray="{dash}"' if dash else ""
    parts.append(
        f'<polyline fill="none" stroke="{color}" stroke-width="2"{dash_attr} points="{" ".join(coords)}"/>'
    )


def draw_legend(parts, items, x, y):
    for idx, (label, color, dash) in enumerate(items):
        yy = y + idx * 18
        dash_attr = f' stroke-dasharray="{dash}"' if dash else ""
        parts.append(f'<line x1="{x}" y1="{yy}" x2="{x+18}" y2="{yy}" stroke="{color}" stroke-width="2"{dash_attr}/>')
        parts.append(f'<text x="{x+24}" y="{yy+4}" font-size="11" font-family="Arial">{label}</text>')


def build_figure8():
    rows = read_csv(os.path.join(ROOT, "sensitivity_outputs", "sensitivity_table.csv"))
    targets = ["H", "k", "p_up", "env"]
    title_map = {
        "H": "(a) Hardness H response",
        "k": "(b) Wear coefficient k response",
        "p_up": "(c) Directional preference p_up response",
        "env": "(d) Background degradation env response",
    }
    color_rmse = "#4e79a7"
    color_depth = "#e15759"

    width = 1180
    height = 820
    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}">']
    parts.append('<rect width="100%" height="100%" fill="white"/>')
    parts.append('<text x="590" y="28" text-anchor="middle" font-size="18" font-family="Arial">Figure 8. Sensitivity analysis under parameter perturbations</text>')

    positions = {
        "H": (80, 70),
        "k": (620, 70),
        "p_up": (80, 420),
        "env": (620, 420),
    }
    panel_w = 420
    panel_h = 250

    for key in targets:
        data = []
        for row in rows:
            if row["Parameter"] == key:
                x = parse_percent(row["Perturbation"])
                y1 = float(row["RMSE_vs_baseline"])
                y2 = float(row["Max_depth"])
                data.append((x, y1, y2))
        data.sort(key=lambda item: item[0])
        x0, y0 = positions[key]
        xmin, xmax = -20, 20
        rmse_vals = [d[1] for d in data]
        depth_vals = [d[2] for d in data]
        ymin = min(min(rmse_vals), min(depth_vals))
        ymax = max(max(rmse_vals), max(depth_vals))
        pad = (ymax - ymin) * 0.10 or 0.001
        ymin -= pad
        ymax += pad
        xticks = [-20, -10, 10, 20]
        yticks = [ymin + (ymax - ymin) * i / 4 for i in range(5)]

        parts.append(f'<text x="{x0 + panel_w/2:.1f}" y="{y0-14}" text-anchor="middle" font-size="13" font-family="Arial">{title_map[key]}</text>')
        draw_axes(parts, x0, y0, panel_w, panel_h, "Perturbation (%)", "Response value", xmin, xmax, ymin, ymax, xticks, yticks)
        draw_line(parts, [(d[0], d[1]) for d in data], color_rmse, xmin, xmax, ymin, ymax, x0, y0, panel_w, panel_h)
        draw_line(parts, [(d[0], d[2]) for d in data], color_depth, xmin, xmax, ymin, ymax, x0, y0, panel_w, panel_h, dash="6 4")
        draw_legend(parts, [("RMSE vs baseline", color_rmse, None), ("Maximum depth", color_depth, "6 4")], x0 + 225, y0 + 28)

    parts.append("</svg>")
    out = os.path.join(OUT_DIR, "figure8_sensitivity_analysis.svg")
    with open(out, "w", encoding="utf-8") as f:
        f.write("".join(parts))
    return out


def read_field_csv(path):
    rows = []
    with open(path, encoding="utf-8") as f:
        reader = csv.reader(f)
        header = next(reader)
        xs = [float(v) for v in header[1:]]
        ys = []
        for row in reader:
            ys.append(float(row[0]))
            rows.append([float(v) for v in row[1:]])
    return xs, ys, rows


def build_figure6():
    xs, ys, obs_field = read_field_csv(os.path.join(ROOT, "5.2", "primary_case", "observed_field_case_b_3pct.csv"))
    _, _, fit_field = read_field_csv(os.path.join(ROOT, "5.2", "primary_case", "best_fit_field_case_b_3pct.csv"))
    mid_idx = len(ys) // 2
    obs_profile = [(xs[i], obs_field[mid_idx][i]) for i in range(len(xs))]
    fit_profile = [(xs[i], fit_field[mid_idx][i]) for i in range(len(xs))]

    width = 1480
    height = 670
    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}">']
    parts.append('<rect width="100%" height="100%" fill="white"/>')
    parts.append('<text x="740" y="28" text-anchor="middle" font-size="18" font-family="Arial">Figure 6. Synthetic profile and surface fitting for Case B</text>')

    # left: 2-field heatmaps side by side
    x0 = 60
    y0 = 95
    panel_w = 600
    panel_h = 420
    gap = 26
    cell_w = (panel_w - gap) / 2 / len(xs)
    cell_h = panel_h / len(ys)
    vmin = min(min(min(r) for r in obs_field), min(min(r) for r in fit_field))
    vmax = max(max(max(r) for r in obs_field), max(max(r) for r in fit_field))

    def heat_color(v):
        t = 0.0 if vmax == vmin else (v - vmin) / (vmax - vmin)
        c1 = (236, 242, 255)
        c2 = (90, 67, 201)
        r = int(c1[0] + (c2[0] - c1[0]) * t)
        g = int(c1[1] + (c2[1] - c1[1]) * t)
        b = int(c1[2] + (c2[2] - c1[2]) * t)
        return f"rgb({r},{g},{b})"

    parts.append(f'<text x="{x0 + panel_w/2:.1f}" y="{y0-14}" text-anchor="middle" font-size="13" font-family="Arial">(a) Observed and fitted 2D wear fields</text>')
    for block_idx, (label, field) in enumerate([("Observed", obs_field), ("Fitted", fit_field)]):
        ox = x0 + block_idx * ((panel_w - gap) / 2 + gap)
        block_w = (panel_w - gap) / 2
        parts.append(f'<text x="{ox + block_w/2:.1f}" y="{y0-4}" text-anchor="middle" font-size="12" font-family="Arial">{label}</text>')
        for i, row in enumerate(field):
            for j, v in enumerate(row):
                x = ox + j * cell_w
                y = y0 + i * cell_h
                parts.append(f'<rect x="{x:.2f}" y="{y:.2f}" width="{cell_w+0.1:.2f}" height="{cell_h+0.1:.2f}" fill="{heat_color(v)}" stroke="none"/>')
        parts.append(f'<rect x="{ox}" y="{y0}" width="{block_w}" height="{panel_h}" fill="none" stroke="#444" stroke-width="1.2"/>')
    parts.append(f'<text x="{x0 + panel_w/2:.1f}" y="{y0 + panel_h + 34:.1f}" text-anchor="middle" font-size="12" font-family="Arial">Normalized tread width (x)</text>')
    parts.append(f'<text x="{x0-38}" y="{y0 + panel_h/2:.1f}" text-anchor="middle" font-size="12" font-family="Arial" transform="rotate(-90 {x0-38},{y0 + panel_h/2:.1f})">Normalized tread depth (y)</text>')

    # right: center profile
    x1 = 760
    y1 = 95
    pw = 630
    ph = 420
    ymin = min(min(y for _, y in obs_profile), min(y for _, y in fit_profile))
    ymax = max(max(y for _, y in obs_profile), max(y for _, y in fit_profile))
    pad = (ymax - ymin) * 0.10 or 0.001
    ymin -= pad
    ymax += pad
    yticks = [ymin + (ymax - ymin) * i / 4 for i in range(5)]
    draw_axes(parts, x1, y1, pw, ph, "Normalized tread width (x)", "Wear depth", 0.0, 1.0, ymin, ymax, [0.0, 0.25, 0.5, 0.75, 1.0], yticks)
    parts.append(f'<text x="{x1 + pw/2:.1f}" y="{y1-14}" text-anchor="middle" font-size="13" font-family="Arial">(b) Central profile comparison</text>')
    draw_line(parts, obs_profile, "#4e79a7", 0.0, 1.0, ymin, ymax, x1, y1, pw, ph)
    draw_line(parts, fit_profile, "#e15759", 0.0, 1.0, ymin, ymax, x1, y1, pw, ph, dash="7 4")
    draw_legend(parts, [("Observed profile", "#4e79a7", None), ("Fitted profile", "#e15759", "7 4")], x1 + 376, y1 + 28)
    parts.append("</svg>")

    out = os.path.join(OUT_DIR, "figure6_synthetic_profile_surface_fit.svg")
    with open(out, "w", encoding="utf-8") as f:
        f.write("".join(parts))
    return out


def build_figure7():
    rows = read_csv(os.path.join(ROOT, "5.2", "primary_case", "primary_case_grid_search_results.csv"))
    filtered = [
        r for r in rows
        if abs(float(r["p_up"]) - 0.7) < 1e-9
        and abs(float(r["H"]) - 180.0) < 1e-9
        and abs(float(r["env"]) - 0.00015) < 1e-12
        and abs(float(r["alpha"]) - 0.012) < 1e-12
    ]
    n_vals = sorted({float(r["N"]) for r in filtered})
    k_vals = sorted({float(r["k"]) for r in filtered})
    rmse_map = {(float(r["N"]), float(r["k"])): float(r["rmse"]) for r in filtered}
    best_rmse = min(rmse_map.values())
    threshold = best_rmse * 1.35

    width = 980
    height = 720
    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}">']
    parts.append('<rect width="100%" height="100%" fill="white"/>')
    parts.append('<text x="490" y="28" text-anchor="middle" font-size="18" font-family="Arial">Figure 7. N-k coupling surface for the primary synthetic case</text>')

    x0 = 110
    y0 = 90
    w = 700
    h = 500
    vmin = min(rmse_map.values())
    vmax = max(rmse_map.values())
    xticks = n_vals
    yticks = k_vals
    draw_axes(parts, x0, y0, w, h, "Annual traffic N", "Wear coefficient k", min(n_vals), max(n_vals), min(k_vals), max(k_vals), xticks, yticks)

    def color(v):
        t = 0.0 if vmax == vmin else (v - vmin) / (vmax - vmin)
        c1 = (235, 242, 255)
        c2 = (75, 96, 196)
        r = int(c1[0] + (c2[0] - c1[0]) * t)
        g = int(c1[1] + (c2[1] - c1[1]) * t)
        b = int(c1[2] + (c2[2] - c1[2]) * t)
        return f"rgb({r},{g},{b})"

    # heatmap cells
    for i, n in enumerate(n_vals):
        for j, kval in enumerate(k_vals):
            rmse = rmse_map[(n, kval)]
            px = scale(n, min(n_vals), max(n_vals), x0, x0 + w)
            py = scale(kval, min(k_vals), max(k_vals), y0 + h, y0)
            # derive local cell size from neighboring grid
            if i < len(n_vals) - 1:
                px2 = scale(n_vals[i + 1], min(n_vals), max(n_vals), x0, x0 + w)
                cw = px2 - px
            else:
                cw = px - scale(n_vals[i - 1], min(n_vals), max(n_vals), x0, x0 + w)
            if j < len(k_vals) - 1:
                py2 = scale(k_vals[j + 1], min(k_vals), max(k_vals), y0 + h, y0)
                ch = py2 - py
            else:
                ch = py - scale(k_vals[j - 1], min(k_vals), max(k_vals), y0 + h, y0)
            rect_x = px - cw / 2
            rect_y = py - ch / 2
            parts.append(f'<rect x="{rect_x:.1f}" y="{rect_y:.1f}" width="{cw:.1f}" height="{ch:.1f}" fill="{color(rmse)}" stroke="white" stroke-width="1"/>')
            if rmse <= threshold:
                parts.append(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="5" fill="none" stroke="#e15759" stroke-width="2"/>')

    # best point and low-error trend
    low_band = sorted([(n, k) for (n, k), rmse in rmse_map.items() if rmse <= threshold], key=lambda t: t[0])
    if low_band:
        draw_line(parts, low_band, "#e15759", min(n_vals), max(n_vals), min(k_vals), max(k_vals), x0, y0, w, h, dash="8 5")
    best_point = min(rmse_map.items(), key=lambda item: item[1])[0]
    bx = scale(best_point[0], min(n_vals), max(n_vals), x0, x0 + w)
    by = scale(best_point[1], min(k_vals), max(k_vals), y0 + h, y0)
    parts.append(f'<circle cx="{bx:.1f}" cy="{by:.1f}" r="7" fill="#e15759"/>')
    parts.append(f'<text x="{bx+12:.1f}" y="{by+8:.1f}" font-size="12" font-family="Arial">Best fit</text>')
    draw_legend(parts, [("Low-error band", "#e15759", "8 5")], 690, 118)
    parts.append(f'<text x="{x0 + w/2:.1f}" y="{y0-16}" text-anchor="middle" font-size="13" font-family="Arial">RMSE surface with low-error coupling band (p_up=0.7, H=180, env=1.5×10^-4, alpha=0.012)</text>')
    parts.append("</svg>")

    out = os.path.join(OUT_DIR, "figure7_nk_coupling.svg")
    with open(out, "w", encoding="utf-8") as f:
        f.write("".join(parts))
    return out


def build_figure9():
    rows = read_csv(os.path.join(ROOT, "experiment_outputs", "noise_robustness_summary.csv"))
    case_map = {
        "case_a_low_neutral": ("Low / neutral", "#4e79a7"),
        "case_b_medium_upward": ("Medium / upward", "#f28e2b"),
        "case_c_high_weak": ("High / weak", "#59a14f"),
    }
    metrics = [
        ("rmse", "(a) RMSE under noise perturbation"),
        ("mae", "(b) MAE under noise perturbation"),
        ("corr", "(c) Correlation under noise perturbation"),
    ]

    width = 1600
    height = 520
    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}">']
    parts.append('<rect width="100%" height="100%" fill="white"/>')
    parts.append('<text x="800" y="28" text-anchor="middle" font-size="18" font-family="Arial">Figure 9. Noise robustness across three synthetic truth groups</text>')

    panel_w = 410
    panel_h = 290
    y0 = 90
    x_positions = [80, 595, 1110]
    xvals = [1, 3, 5]

    for idx, (metric, title) in enumerate(metrics):
        x0 = x_positions[idx]
        vals = [float(r[metric]) for r in rows]
        ymin = min(vals)
        ymax = max(vals)
        pad = (ymax - ymin) * 0.12 or 0.001
        ymin -= pad
        ymax += pad
        yticks = [ymin + (ymax - ymin) * i / 4 for i in range(5)]
        draw_axes(parts, x0, y0, panel_w, panel_h, "Noise level (%)", metric.upper() if metric != "corr" else "Correlation", 1, 5, ymin, ymax, [1, 3, 5], yticks)
        parts.append(f'<text x="{x0 + panel_w/2:.1f}" y="{y0-14}" text-anchor="middle" font-size="13" font-family="Arial">{title}</text>')

        for case_id, (label, color) in case_map.items():
            series = []
            for row in rows:
                if row["case_id"] == case_id:
                    series.append((parse_percent(row["noise_level"]), float(row[metric])))
            series.sort(key=lambda item: item[0])
            draw_line(parts, series, color, 1, 5, ymin, ymax, x0, y0, panel_w, panel_h)
            for x, y in series:
                px = scale(x, 1, 5, x0, x0 + panel_w)
                py = scale(y, ymin, ymax, y0 + panel_h, y0)
                parts.append(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="3.2" fill="{color}"/>')

        draw_legend(parts, [(v[0], v[1], None) for v in case_map.values()], x0 + 225, y0 + 32)

    parts.append("</svg>")
    out = os.path.join(OUT_DIR, "figure9_noise_robustness.svg")
    with open(out, "w", encoding="utf-8") as f:
        f.write("".join(parts))
    return out


def build_figure10():
    grid_rows = read_csv(os.path.join(ROOT, "public_surface_outputs", "paestum_step_surface_grid.csv"))
    fit_rows = read_csv(os.path.join(ROOT, "public_case_fit_outputs", "paestum_profile_fit_compare.csv"))

    header_key = "v/u" if "v/u" in grid_rows[0] else "y/x"
    x_keys = [k for k in grid_rows[0].keys() if k != header_key]
    xs = [float(k) for k in x_keys]
    ys = [float(row[header_key]) for row in grid_rows]
    field = []
    for row in grid_rows:
        values = []
        for key in x_keys:
            values.append(float(row[key]))
        field.append(values)

    obs = [(float(r["distance_norm"]), float(r["obs_height"])) for r in fit_rows]
    fit = [(float(r["distance_norm"]), float(r["fit_height"])) for r in fit_rows]
    all_y = [y for _, y in obs] + [y for _, y in fit]

    width = 1480
    height = 640
    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}">']
    parts.append('<rect width="100%" height="100%" fill="white"/>')
    parts.append('<text x="740" y="28" text-anchor="middle" font-size="18" font-family="Arial">Figure 10. Public-case geometry field and profile fitting</text>')

    # Left heatmap
    x0 = 70
    y0 = 90
    panel_w = 560
    panel_h = 430
    cols = len(field[0])
    rows = len(field)
    cell_w = panel_w / cols
    cell_h = panel_h / rows
    vmax = max(max(row) for row in field)
    vmin = min(min(row) for row in field)

    def color(v):
        t = 0.0 if vmax == vmin else (v - vmin) / (vmax - vmin)
        c1 = (233, 241, 255)
        c2 = (64, 95, 205)
        r = int(c1[0] + (c2[0] - c1[0]) * t)
        g = int(c1[1] + (c2[1] - c1[1]) * t)
        b = int(c1[2] + (c2[2] - c1[2]) * t)
        return f"rgb({r},{g},{b})"

    parts.append(f'<text x="{x0 + panel_w/2:.1f}" y="{y0-14}" text-anchor="middle" font-size="13" font-family="Arial">(a) Regularized Paestum step-surface heatmap</text>')
    for i, row in enumerate(field):
        for j, v in enumerate(row):
            x = x0 + j * cell_w
            y = y0 + i * cell_h
            parts.append(f'<rect x="{x:.2f}" y="{y:.2f}" width="{cell_w+0.1:.2f}" height="{cell_h+0.1:.2f}" fill="{color(v)}" stroke="none"/>')
    parts.append(f'<rect x="{x0}" y="{y0}" width="{panel_w}" height="{panel_h}" fill="none" stroke="#444" stroke-width="1.2"/>')
    parts.append(f'<text x="{x0 + panel_w/2:.1f}" y="{y0 + panel_h + 34:.1f}" text-anchor="middle" font-size="12" font-family="Arial">u-axis (normalized local surface coordinate)</text>')
    parts.append(f'<text x="{x0-42}" y="{y0 + panel_h/2:.1f}" text-anchor="middle" font-size="12" font-family="Arial" transform="rotate(-90 {x0-42},{y0 + panel_h/2:.1f})">v-axis</text>')

    # Right profile fit
    x1 = 770
    y1 = 90
    pw = 610
    ph = 430
    xmin, xmax = 0.0, 1.0
    ymin = min(all_y)
    ymax = max(all_y)
    pad = (ymax - ymin) * 0.10 or 0.001
    ymin -= pad
    ymax += pad
    yticks = [ymin + (ymax - ymin) * i / 4 for i in range(5)]
    draw_axes(parts, x1, y1, pw, ph, "Normalized profile distance", "Relative height", xmin, xmax, ymin, ymax, [0.0, 0.25, 0.5, 0.75, 1.0], yticks)
    parts.append(f'<text x="{x1 + pw/2:.1f}" y="{y1-14}" text-anchor="middle" font-size="13" font-family="Arial">(b) Observed versus fitted profile</text>')
    draw_line(parts, obs, "#4e79a7", xmin, xmax, ymin, ymax, x1, y1, pw, ph)
    draw_line(parts, fit, "#e15759", xmin, xmax, ymin, ymax, x1, y1, pw, ph, dash="7 4")
    draw_legend(parts, [("Observed profile", "#4e79a7", None), ("Fitted profile", "#e15759", "7 4")], x1 + 350, y1 + 28)

    parts.append("</svg>")
    out = os.path.join(OUT_DIR, "figure10_public_case_results.svg")
    with open(out, "w", encoding="utf-8") as f:
        f.write("".join(parts))
    return out


def main():
    ensure_dir(OUT_DIR)
    paths = [build_figure6(), build_figure7(), build_figure8(), build_figure9(), build_figure10()]
    for p in paths:
        print(p)


if __name__ == "__main__":
    main()
