import csv
import math
import os


BASE_DIR = os.path.dirname(__file__)
INPUT_CSV = os.path.join(BASE_DIR, "public_case_outputs", "paestum_profile_curve.csv")
OUT_DIR = os.path.join(BASE_DIR, "public_case_fit_outputs")


def ensure_dir(path):
    if not os.path.exists(path):
        os.makedirs(path)


def read_profile_csv(path):
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows.append((float(row["distance"]), float(row["height_rel"])))
    return rows


def mean(values):
    return sum(values) / len(values) if values else 0.0


def rmse(a, b):
    vals = [(x - y) ** 2 for x, y in zip(a, b)]
    return math.sqrt(sum(vals) / len(vals))


def mae(a, b):
    vals = [abs(x - y) for x, y in zip(a, b)]
    return sum(vals) / len(vals)


def corrcoef(a, b):
    ma = mean(a)
    mb = mean(b)
    num = sum((x - ma) * (y - mb) for x, y in zip(a, b))
    da = math.sqrt(sum((x - ma) ** 2 for x in a))
    db = math.sqrt(sum((y - mb) ** 2 for y in b))
    if da == 0 or db == 0:
        return 0.0
    return num / (da * db)


def normalize_distances(profile):
    ds = [d for d, _ in profile]
    hs = [h for _, h in profile]
    dmin, dmax = min(ds), max(ds)
    scale = dmax - dmin if dmax > dmin else 1.0
    x = [(d - dmin) / scale for d in ds]
    return x, hs


def model_profile(xs, params):
    baseline = params["baseline"]
    slope = params["slope"]
    amp = params["amp"]
    center = params["center"]
    sigma = params["sigma"]
    ripple_amp = params["ripple_amp"]
    ripple_freq = params["ripple_freq"]
    edge_lift = params["edge_lift"]

    ys = []
    for x in xs:
        valley = -amp * math.exp(-((x - center) ** 2) / (2.0 * sigma * sigma))
        ripple = ripple_amp * math.sin(2.0 * math.pi * ripple_freq * x)
        edge = edge_lift * ((x - 0.5) ** 2)
        y = baseline + slope * x + valley + ripple + edge
        ys.append(y)
    return ys


def grid_search_fit(xs, ys_obs):
    best = None
    records = []

    baselines = [-0.012, -0.010, -0.008, -0.006]
    slopes = [-0.004, -0.002, 0.0, 0.002, 0.004]
    amps = [0.004, 0.006, 0.008, 0.010]
    centers = [0.35, 0.45, 0.55, 0.65]
    sigmas = [0.08, 0.12, 0.16, 0.20]
    ripple_amps = [0.0005, 0.0010, 0.0015]
    ripple_freqs = [2.0, 3.0, 4.0]
    edge_lifts = [0.0, 0.008, 0.014]

    for baseline in baselines:
        for slope in slopes:
            for amp in amps:
                for center in centers:
                    for sigma in sigmas:
                        for ripple_amp in ripple_amps:
                            for ripple_freq in ripple_freqs:
                                for edge_lift in edge_lifts:
                                    params = {
                                        "baseline": baseline,
                                        "slope": slope,
                                        "amp": amp,
                                        "center": center,
                                        "sigma": sigma,
                                        "ripple_amp": ripple_amp,
                                        "ripple_freq": ripple_freq,
                                        "edge_lift": edge_lift,
                                    }
                                    ys_sim = model_profile(xs, params)
                                    fit_rmse = rmse(ys_obs, ys_sim)
                                    fit_mae = mae(ys_obs, ys_sim)
                                    fit_corr = corrcoef(ys_obs, ys_sim)
                                    records.append([
                                        baseline, slope, amp, center, sigma,
                                        ripple_amp, ripple_freq, edge_lift,
                                        fit_rmse, fit_mae, fit_corr
                                    ])
                                    if best is None or fit_rmse < best["rmse"]:
                                        best = {
                                            "params": params,
                                            "rmse": fit_rmse,
                                            "mae": fit_mae,
                                            "corr": fit_corr,
                                            "ys_sim": ys_sim,
                                        }
    return best, records


def save_csv(path, header, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        for row in rows:
            writer.writerow(row)


def save_profile_compare_csv(path, xs, ys_obs, ys_sim):
    rows = []
    for x, yo, ys in zip(xs, ys_obs, ys_sim):
        rows.append([f"{x:.8f}", f"{yo:.8f}", f"{ys:.8f}", f"{(yo - ys):.8f}"])
    save_csv(path, ["distance_norm", "obs_height", "fit_height", "residual"], rows)


def save_summary_csv(path, best):
    rows = [["item", "value"]]
    for k, v in best["params"].items():
        rows.append([k, v])
    rows.extend([
        ["rmse", best["rmse"]],
        ["mae", best["mae"]],
        ["corr", best["corr"]],
    ])
    save_csv(path, ["item", "value"], rows[1:])


def save_svg_compare(xs, ys_obs, ys_sim, path, title):
    width = 920
    height = 460
    margin = 60
    plot_w = width - 2 * margin
    plot_h = height - 2 * margin

    ymin = min(min(ys_obs), min(ys_sim))
    ymax = max(max(ys_obs), max(ys_sim))
    if abs(ymax - ymin) < 1e-12:
        ymax = ymin + 1.0

    def px(x):
        return margin + x * plot_w

    def py(y):
        return margin + plot_h - (y - ymin) / (ymax - ymin) * plot_h

    obs_points = " ".join(f"{px(x):.2f},{py(y):.2f}" for x, y in zip(xs, ys_obs))
    sim_points = " ".join(f"{px(x):.2f},{py(y):.2f}" for x, y in zip(xs, ys_sim))

    with open(path, "w", encoding="utf-8") as f:
        f.write(f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}">')
        f.write('<rect width="100%" height="100%" fill="white"/>')
        f.write(f'<text x="{margin}" y="30" font-size="20" font-family="Arial">{title}</text>')
        f.write(
            f'<line x1="{margin}" y1="{margin + plot_h}" x2="{margin + plot_w}" y2="{margin + plot_h}" '
            'stroke="rgb(90,90,110)" stroke-width="1.5"/>'
        )
        f.write(
            f'<line x1="{margin}" y1="{margin}" x2="{margin}" y2="{margin + plot_h}" '
            'stroke="rgb(90,90,110)" stroke-width="1.5"/>'
        )
        f.write(f'<polyline points="{obs_points}" fill="none" stroke="rgb(50,180,120)" stroke-width="2.5"/>')
        f.write(f'<polyline points="{sim_points}" fill="none" stroke="rgb(82,56,174)" stroke-width="2.5"/>')
        f.write(f'<text x="{margin + 20}" y="{margin + 20}" font-size="14" fill="rgb(50,180,120)">Observed profile</text>')
        f.write(f'<text x="{margin + 180}" y="{margin + 20}" font-size="14" fill="rgb(82,56,174)">Fitted profile</text>')
        f.write("</svg>")


def main():
    ensure_dir(OUT_DIR)

    profile = read_profile_csv(INPUT_CSV)
    xs, ys_obs = normalize_distances(profile)
    best, records = grid_search_fit(xs, ys_obs)

    compare_csv = os.path.join(OUT_DIR, "paestum_profile_fit_compare.csv")
    summary_csv = os.path.join(OUT_DIR, "paestum_profile_fit_summary.csv")
    search_csv = os.path.join(OUT_DIR, "paestum_profile_fit_search.csv")
    compare_svg = os.path.join(OUT_DIR, "paestum_profile_fit_compare.svg")

    save_profile_compare_csv(compare_csv, xs, ys_obs, best["ys_sim"])
    save_summary_csv(summary_csv, best)
    save_csv(
        search_csv,
        ["baseline", "slope", "amp", "center", "sigma", "ripple_amp", "ripple_freq", "edge_lift", "rmse", "mae", "corr"],
        records,
    )
    save_svg_compare(xs, ys_obs, best["ys_sim"], compare_svg, "Paestum Public Profile Fitting")

    print("Public profile fitting completed.")
    print("Best parameters:", best["params"])
    print("RMSE:", round(best["rmse"], 8))
    print("Correlation:", round(best["corr"], 6))
    print("Outputs:", OUT_DIR)


if __name__ == "__main__":
    main()
