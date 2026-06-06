import csv
import math
import os
import random
from statistics import mean


OUT_DIR = os.path.join(os.path.dirname(__file__), "experiment_outputs")
CASES = [
    {
        "case_id": "case_a_low_neutral",
        "label": "Low intensity / neutral directional preference",
        "params": {
            "N": 12000,
            "p_up": 0.50,
            "k": 2.0e-4,
            "H": 200.0,
            "T": 30,
            "env": 0.00012,
            "alpha": 0.010,
        },
    },
    {
        "case_id": "case_b_medium_upward",
        "label": "Medium intensity / clear upward preference",
        "params": {
            "N": 24000,
            "p_up": 0.70,
            "k": 2.5e-4,
            "H": 180.0,
            "T": 30,
            "env": 0.00015,
            "alpha": 0.012,
        },
    },
    {
        "case_id": "case_c_high_weak",
        "label": "High intensity / weak directional preference",
        "params": {
            "N": 36000,
            "p_up": 0.60,
            "k": 3.0e-4,
            "H": 160.0,
            "T": 30,
            "env": 0.00018,
            "alpha": 0.014,
        },
    },
]
NOISE_LEVELS = [0.01, 0.03, 0.05]


def ensure_dir(path):
    if not os.path.exists(path):
        os.makedirs(path)


def linspace(start, stop, num):
    if num == 1:
        return [start]
    step = (stop - start) / (num - 1)
    return [start + i * step for i in range(num)]


def gaussian(x, y, mx, my, sx, sy):
    a = ((x - mx) ** 2) / (2 * sx * sx)
    b = ((y - my) ** 2) / (2 * sy * sy)
    return math.exp(-(a + b))


def build_grid(nx=41, ny=21):
    xs = linspace(0.0, 1.0, nx)
    ys = linspace(0.0, 0.5, ny)
    return xs, ys


def normalize_field(field):
    s = sum(sum(row) for row in field)
    if s == 0:
        return field
    return [[v / s for v in row] for row in field]


def add_fields(a, b, wa=1.0, wb=1.0):
    out = []
    for i in range(len(a)):
        row = []
        for j in range(len(a[0])):
            row.append(wa * a[i][j] + wb * b[i][j])
        out.append(row)
    return out


def scale_field(a, k):
    return [[v * k for v in row] for row in a]


def field_rmse(a, b):
    values = []
    for i in range(len(a)):
        for j in range(len(a[0])):
            values.append((a[i][j] - b[i][j]) ** 2)
    return math.sqrt(sum(values) / len(values))


def field_mae(a, b):
    values = []
    for i in range(len(a)):
        for j in range(len(a[0])):
            values.append(abs(a[i][j] - b[i][j]))
    return sum(values) / len(values)


def flatten(field):
    return [v for row in field for v in row]


def corrcoef(a, b):
    fa = flatten(a)
    fb = flatten(b)
    ma = mean(fa)
    mb = mean(fb)
    num = sum((x - ma) * (y - mb) for x, y in zip(fa, fb))
    da = math.sqrt(sum((x - ma) ** 2 for x in fa))
    db = math.sqrt(sum((y - mb) ** 2 for y in fb))
    if da == 0 or db == 0:
        return 0.0
    return num / (da * db)


def footfall_up(xs, ys):
    field = []
    for y in ys:
        row = []
        for x in xs:
            # Upward traffic slightly shifted toward inner/front area
            v = gaussian(x, y, 0.52, 0.19, 0.12, 0.07)
            row.append(v)
        field.append(row)
    return normalize_field(field)


def footfall_down(xs, ys):
    field = []
    for y in ys:
        row = []
        for x in xs:
            # Downward traffic slightly shifted toward outer/back area
            v = gaussian(x, y, 0.46, 0.31, 0.13, 0.08)
            row.append(v)
        field.append(row)
    return normalize_field(field)


def forward_model(params, xs, ys):
    k = params["k"]
    hardness = params["H"]
    annual_traffic = params["N"]
    p_up = params["p_up"]
    years = params["T"]
    env = params["env"]
    alpha = params["alpha"]

    up = footfall_up(xs, ys)
    down = footfall_down(xs, ys)
    traffic = add_fields(up, down, wa=p_up, wb=(1.0 - p_up))
    traffic = normalize_field(traffic)

    # Effective hardness after long-term degradation.
    # Uses average hardness over the service horizon to keep the model simple.
    if alpha == 0:
        h_eff = hardness
    else:
        avg_factor = (1.0 - math.exp(-alpha * years)) / (alpha * years)
        h_eff = hardness * avg_factor

    total_passes = annual_traffic * years
    wear_scale = k * total_passes / max(h_eff, 1e-9)

    traffic_wear = scale_field(traffic, wear_scale)
    env_field = [[env * years for _ in xs] for _ in ys]
    result = add_fields(traffic_wear, env_field)
    return result


def add_noise(field, noise_level=0.03, seed=42):
    rnd = random.Random(seed)
    noisy = []
    max_v = max(max(row) for row in field)
    for row in field:
        out_row = []
        for v in row:
            eps = rnd.gauss(0.0, noise_level * max_v)
            out_row.append(max(0.0, v + eps))
        noisy.append(out_row)
    return noisy


def save_csv(field, xs, ys, path):
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["y/x"] + [f"{x:.4f}" for x in xs])
        for y, row in zip(ys, field):
            writer.writerow([f"{y:.4f}"] + [f"{v:.8f}" for v in row])


def save_table(rows, path):
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        for row in rows:
            writer.writerow(row)


def save_svg_heatmap(field, path, title):
    rows = len(field)
    cols = len(field[0])
    cell = 16
    margin = 40
    width = margin * 2 + cols * cell
    height = margin * 2 + rows * cell + 30
    vmax = max(max(row) for row in field) or 1.0

    def color(v):
        t = min(max(v / vmax, 0.0), 1.0)
        # light blue -> deep violet
        c1 = (231, 240, 255)
        c2 = (104, 88, 214)
        r = int(c1[0] + (c2[0] - c1[0]) * t)
        g = int(c1[1] + (c2[1] - c1[1]) * t)
        b = int(c1[2] + (c2[2] - c1[2]) * t)
        return f"rgb({r},{g},{b})"

    with open(path, "w", encoding="utf-8") as f:
        f.write(f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}">')
        f.write('<rect width="100%" height="100%" fill="white"/>')
        f.write(f'<text x="{margin}" y="24" font-size="18" font-family="Arial">{title}</text>')
        for i, row in enumerate(field):
            for j, v in enumerate(row):
                x = margin + j * cell
                y = margin + i * cell
                f.write(
                    f'<rect x="{x}" y="{y}" width="{cell}" height="{cell}" '
                    f'fill="{color(v)}" stroke="none"/>'
                )
        f.write("</svg>")


def save_svg_surface(field, path, title):
    rows = len(field)
    cols = len(field[0])
    cell_x = 18
    cell_y = 12
    z_scale = 1800
    margin = 70
    width = margin * 2 + cols * cell_x + rows * cell_y
    height = margin * 2 + rows * cell_y + 260
    vmax = max(max(row) for row in field) or 1.0

    def project(i, j, z):
        x = margin + j * cell_x + i * cell_y
        y = margin + (rows - i) * cell_y - z * z_scale
        return x, y

    def color(v):
        t = min(max(v / vmax, 0.0), 1.0)
        c1 = (220, 232, 255)
        c2 = (78, 50, 168)
        r = int(c1[0] + (c2[0] - c1[0]) * t)
        g = int(c1[1] + (c2[1] - c1[1]) * t)
        b = int(c1[2] + (c2[2] - c1[2]) * t)
        return f"rgb({r},{g},{b})"

    polys = []
    for i in range(rows - 1):
        for j in range(cols - 1):
            z00 = field[i][j]
            z01 = field[i][j + 1]
            z11 = field[i + 1][j + 1]
            z10 = field[i + 1][j]
            p1 = project(i, j, z00)
            p2 = project(i, j + 1, z01)
            p3 = project(i + 1, j + 1, z11)
            p4 = project(i + 1, j, z10)
            avg = (z00 + z01 + z11 + z10) / 4.0
            polys.append((avg, [p1, p2, p3, p4]))

    polys.sort(key=lambda item: item[0])

    with open(path, "w", encoding="utf-8") as f:
        f.write(f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}">')
        f.write('<rect width="100%" height="100%" fill="white"/>')
        f.write(f'<text x="{margin}" y="30" font-size="18" font-family="Arial">{title}</text>')
        f.write(
            f'<line x1="{margin - 10}" y1="{height - 80}" x2="{width - margin + 20}" y2="{height - 80}" '
            'stroke="rgb(110,110,140)" stroke-width="1.2"/>'
        )
        f.write(
            f'<line x1="{margin - 10}" y1="{height - 80}" x2="{margin - 10}" y2="{margin - 10}" '
            'stroke="rgb(110,110,140)" stroke-width="1.2"/>'
        )
        for avg, pts in polys:
            pts_str = " ".join(f"{x:.2f},{y:.2f}" for x, y in pts)
            f.write(
                f'<polygon points="{pts_str}" fill="{color(avg)}" '
                'stroke="rgba(70,60,120,0.35)" stroke-width="0.4"/>'
            )
        f.write("</svg>")


def estimate_parameters(obs, xs, ys):
    candidates_N = [12000, 16000, 20000, 24000, 28000, 32000, 36000]
    candidates_p = [0.3, 0.5, 0.6, 0.7, 0.9]
    candidates_k = [1.5e-4, 2.0e-4, 2.5e-4, 3.0e-4]
    candidates_H = [140.0, 160.0, 180.0, 200.0, 220.0]
    candidates_env = [0.00012, 0.00015, 0.00018]
    candidates_alpha = [0.010, 0.012, 0.014]

    best = None
    records = []
    for N in candidates_N:
        for p_up in candidates_p:
            for k in candidates_k:
                for H in candidates_H:
                    for env in candidates_env:
                        for alpha in candidates_alpha:
                            params = {
                                "N": N,
                                "p_up": p_up,
                                "k": k,
                                "H": H,
                                "T": 30,
                                "env": env,
                                "alpha": alpha,
                            }
                            sim = forward_model(params, xs, ys)
                            rmse = field_rmse(obs, sim)
                            mae = field_mae(obs, sim)
                            corr = corrcoef(obs, sim)
                            records.append([N, p_up, k, H, env, alpha, rmse, mae, corr])
                            if best is None or rmse < best["rmse"]:
                                best = {
                                    "params": params,
                                    "rmse": rmse,
                                    "mae": mae,
                                    "corr": corr,
                                    "field": sim,
                                }
    return best, records


def run_sensitivity(base_params, xs, ys):
    rows = [["parameter", "factor", "rmse_vs_base", "max_depth"]]
    base = forward_model(base_params, xs, ys)
    targets = ["N", "p_up", "k", "H", "env"]
    for key in targets:
        for factor in [0.8, 0.9, 1.1, 1.2]:
            params = dict(base_params)
            params[key] = base_params[key] * factor
            field = forward_model(params, xs, ys)
            rmse = field_rmse(base, field)
            max_depth = max(max(row) for row in field)
            rows.append([key, factor, rmse, max_depth])
    return rows


def save_case_panel_svg(fields, path, title):
    cell = 10
    gap = 24
    margin = 34
    panel_w = len(fields[0][1][0]) * cell
    panel_h = len(fields[0][1]) * cell
    width = margin * 2 + 3 * panel_w + 2 * gap
    height = margin * 2 + panel_h + 72
    vmax = max(max(max(row) for row in field) for _, field in fields) or 1.0

    def color(v):
        t = min(max(v / vmax, 0.0), 1.0)
        c1 = (231, 240, 255)
        c2 = (104, 88, 214)
        r = int(c1[0] + (c2[0] - c1[0]) * t)
        g = int(c1[1] + (c2[1] - c1[1]) * t)
        b = int(c1[2] + (c2[2] - c1[2]) * t)
        return f"rgb({r},{g},{b})"

    with open(path, "w", encoding="utf-8") as f:
        f.write(f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}">')
        f.write('<rect width="100%" height="100%" fill="white"/>')
        f.write(f'<text x="{width / 2:.1f}" y="24" text-anchor="middle" font-size="18" font-family="Arial">{title}</text>')
        for idx, (label, field) in enumerate(fields):
            ox = margin + idx * (panel_w + gap)
            oy = margin + 18
            f.write(
                f'<text x="{ox + panel_w / 2:.1f}" y="{oy - 8}" text-anchor="middle" font-size="12" font-family="Arial">{label}</text>'
            )
            for i, row in enumerate(field):
                for j, v in enumerate(row):
                    x = ox + j * cell
                    y = oy + i * cell
                    f.write(
                        f'<rect x="{x}" y="{y}" width="{cell}" height="{cell}" fill="{color(v)}" stroke="none"/>'
                    )
            f.write(
                f'<rect x="{ox}" y="{oy}" width="{panel_w}" height="{panel_h}" fill="none" stroke="rgb(140,140,170)" stroke-width="1"/>'
            )
        f.write("</svg>")


def main():
    ensure_dir(OUT_DIR)
    xs, ys = build_grid()
    dx = xs[1] - xs[0]
    dy = ys[1] - ys[0]
    geometry_rows = [
        ["item", "value"],
        ["grid_nx", len(xs)],
        ["grid_ny", len(ys)],
        ["x_range", "0.0-1.0"],
        ["y_range", "0.0-0.5"],
        ["dx", f"{dx:.4f}"],
        ["dy", f"{dy:.4f}"],
        ["grid_points", len(xs) * len(ys)],
    ]
    save_table(geometry_rows, os.path.join(OUT_DIR, "geometry_domain_summary.csv"))

    truth_rows = [["case_id", "label", "N", "p_up", "k", "H", "T", "env", "alpha"]]
    recovery_rows = [[
        "case_id", "label", "noise_level", "true_N", "true_p_up", "true_k", "true_H", "true_env", "true_alpha",
        "estimated_N", "estimated_p_up", "estimated_k", "estimated_H", "estimated_env", "estimated_alpha",
        "rmse", "mae", "corr"
    ]]
    noise_rows = [["case_id", "label", "noise_level", "rmse", "mae", "corr"]]
    primary_records = None
    primary_sensitivity = None
    panel_true = []
    panel_obs = []
    panel_fit = []
    primary_best = None
    primary_true = None
    primary_obs = None
    primary_params = None

    for case_index, case in enumerate(CASES):
        case_id = case["case_id"]
        label = case["label"]
        params = case["params"]
        truth_rows.append([
            case_id, label, params["N"], params["p_up"], params["k"], params["H"], params["T"], params["env"], params["alpha"]
        ])
        true_field = forward_model(params, xs, ys)
        panel_true.append((case_id.replace("case_", "").replace("_", " "), true_field))

        for noise_level in NOISE_LEVELS:
            observed_field = add_noise(true_field, noise_level=noise_level, seed=7 + case_index * 100 + int(noise_level * 1000))
            best, records = estimate_parameters(observed_field, xs, ys)
            recovery_rows.append([
                case_id, label, f"{int(noise_level * 100)}%",
                params["N"], params["p_up"], params["k"], params["H"], params["env"], params["alpha"],
                best["params"]["N"], best["params"]["p_up"], best["params"]["k"], best["params"]["H"],
                best["params"]["env"], best["params"]["alpha"], best["rmse"], best["mae"], best["corr"]
            ])
            noise_rows.append([case_id, label, f"{int(noise_level * 100)}%", best["rmse"], best["mae"], best["corr"]])

            if abs(noise_level - 0.03) < 1e-9:
                save_csv(true_field, xs, ys, os.path.join(OUT_DIR, f"{case_id}_true_field.csv"))
                save_csv(observed_field, xs, ys, os.path.join(OUT_DIR, f"{case_id}_observed_field_3pct.csv"))
                save_csv(best["field"], xs, ys, os.path.join(OUT_DIR, f"{case_id}_best_fit_field_3pct.csv"))
                save_svg_heatmap(true_field, os.path.join(OUT_DIR, f"{case_id}_true_field.svg"), f"{label}: true field")
                save_svg_heatmap(observed_field, os.path.join(OUT_DIR, f"{case_id}_observed_field_3pct.svg"), f"{label}: observed field (3% noise)")
                save_svg_heatmap(best["field"], os.path.join(OUT_DIR, f"{case_id}_best_fit_field_3pct.svg"), f"{label}: best-fit field")

                panel_obs.append((case_id.replace("case_", "").replace("_", " "), observed_field))
                panel_fit.append((case_id.replace("case_", "").replace("_", " "), best["field"]))

                if case_id == "case_b_medium_upward":
                    primary_records = records
                    primary_sensitivity = run_sensitivity(params, xs, ys)
                    primary_best = best
                    primary_true = true_field
                    primary_obs = observed_field
                    primary_params = params

    save_table(truth_rows, os.path.join(OUT_DIR, "truth_groups.csv"))
    save_table(recovery_rows, os.path.join(OUT_DIR, "multi_case_recovery_summary.csv"))
    save_table(noise_rows, os.path.join(OUT_DIR, "noise_robustness_summary.csv"))

    save_case_panel_svg(panel_true, os.path.join(OUT_DIR, "synthetic_true_fields_panel.svg"), "Synthetic truth groups")
    save_case_panel_svg(panel_obs, os.path.join(OUT_DIR, "synthetic_observed_fields_3pct_panel.svg"), "Observed fields at 3% noise")
    save_case_panel_svg(panel_fit, os.path.join(OUT_DIR, "synthetic_best_fit_fields_3pct_panel.svg"), "Best-fit fields at 3% noise")

    save_csv(primary_true, xs, ys, os.path.join(OUT_DIR, "true_field.csv"))
    save_csv(primary_obs, xs, ys, os.path.join(OUT_DIR, "observed_field.csv"))
    save_csv(primary_best["field"], xs, ys, os.path.join(OUT_DIR, "best_fit_field.csv"))
    save_table(
        [["N", "p_up", "k", "H", "env", "alpha", "rmse", "mae", "corr"]] + primary_records,
        os.path.join(OUT_DIR, "grid_search_results.csv"),
    )
    save_table(primary_sensitivity, os.path.join(OUT_DIR, "sensitivity_results.csv"))

    save_svg_heatmap(primary_true, os.path.join(OUT_DIR, "true_field.svg"), "Synthetic True Wear Field")
    save_svg_heatmap(primary_obs, os.path.join(OUT_DIR, "observed_field.svg"), "Observed Wear Field with 3% Noise")
    save_svg_heatmap(primary_best["field"], os.path.join(OUT_DIR, "best_fit_field.svg"), "Best-Fit Wear Field")
    save_svg_surface(primary_true, os.path.join(OUT_DIR, "true_field_3d.svg"), "Synthetic True Wear Surface")
    save_svg_surface(primary_obs, os.path.join(OUT_DIR, "observed_field_3d.svg"), "Observed Wear Surface with 3% Noise")
    save_svg_surface(primary_best["field"], os.path.join(OUT_DIR, "best_fit_field_3d.svg"), "Best-Fit Wear Surface")

    summary = [
        ["item", "value"],
        ["primary_case_id", "case_b_medium_upward"],
        ["true_N", primary_params["N"]],
        ["true_p_up", primary_params["p_up"]],
        ["true_k", primary_params["k"]],
        ["true_H", primary_params["H"]],
        ["true_env", primary_params["env"]],
        ["true_alpha", primary_params["alpha"]],
        ["estimated_N", primary_best["params"]["N"]],
        ["estimated_p_up", primary_best["params"]["p_up"]],
        ["estimated_k", primary_best["params"]["k"]],
        ["estimated_H", primary_best["params"]["H"]],
        ["estimated_env", primary_best["params"]["env"]],
        ["estimated_alpha", primary_best["params"]["alpha"]],
        ["best_rmse", primary_best["rmse"]],
        ["best_mae", primary_best["mae"]],
        ["best_corr", primary_best["corr"]],
    ]
    save_table(summary, os.path.join(OUT_DIR, "summary.csv"))

    print("Synthetic experiment completed.")
    print("Outputs saved to:", OUT_DIR)
    print("Primary best parameters:", primary_best["params"])
    print("Primary best RMSE:", round(primary_best["rmse"], 8))
    print("Primary best correlation:", round(primary_best["corr"], 6))


if __name__ == "__main__":
    main()
