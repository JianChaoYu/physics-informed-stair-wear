import csv
import math
import os
import random


BASE_DIR = os.path.dirname(__file__)
EXPERIMENT_DIR = os.path.join(BASE_DIR, "experiment_outputs")
OUT_DIR = os.path.join(BASE_DIR, "mcmc_outputs")

PARAMS = ["N", "p_up", "k", "H", "env", "alpha"]
PRIORS = {
    "N": (8000.0, 40000.0),
    "p_up": (0.20, 0.90),
    "k": (1.0e-4, 4.0e-4),
    "H": (120.0, 240.0),
    "env": (8.0e-5, 2.2e-4),
    "alpha": (0.006, 0.018),
}
PROPOSAL_STEPS = {
    "N": 0.008,
    "p_up": 0.008,
    "k": 0.006,
    "H": 0.008,
    "env": 0.006,
    "alpha": 0.008,
}

MCMC_ITERATIONS = 100000
BURN_IN = 20000
THIN = 20
N_CHAINS = 4
RIDGE_MOVE_PROBABILITY = 0.35


def ensure_dir(path):
    if not os.path.exists(path):
        os.makedirs(path)


def linspace(start, stop, num):
    if num == 1:
        return [start]
    step = (stop - start) / (num - 1)
    return [start + i * step for i in range(num)]


def build_grid(nx=41, ny=21):
    return linspace(0.0, 1.0, nx), linspace(0.0, 0.5, ny)


def gaussian(x, y, mx, my, sx, sy):
    return math.exp(-(((x - mx) ** 2) / (2.0 * sx * sx) + ((y - my) ** 2) / (2.0 * sy * sy)))


def normalize(values):
    total = sum(values)
    if total == 0.0:
        return values
    return [v / total for v in values]


def footfall_up(xs, ys):
    values = []
    for y in ys:
        for x in xs:
            values.append(gaussian(x, y, 0.52, 0.19, 0.12, 0.07))
    return normalize(values)


def footfall_down(xs, ys):
    values = []
    for y in ys:
        for x in xs:
            values.append(gaussian(x, y, 0.46, 0.31, 0.13, 0.08))
    return normalize(values)


def effective_hardness(params):
    alpha = params["alpha"]
    years = 30.0
    if abs(alpha) < 1.0e-15:
        return params["H"]
    avg_factor = (1.0 - math.exp(-alpha * years)) / (alpha * years)
    return params["H"] * avg_factor


def traffic_scale(params):
    years = 30.0
    return params["k"] * params["N"] * years / max(effective_hardness(params), 1.0e-12)


def forward_field(params, up, down):
    p_up = params["p_up"]
    scale = traffic_scale(params)
    env_offset = params["env"] * 30.0
    return [env_offset + scale * (p_up * u + (1.0 - p_up) * d) for u, d in zip(up, down)]


def build_likelihood_stats(observed, up, down):
    diff = [u - d for u, d in zip(up, down)]
    return {
        "n": len(observed),
        "sum_obs": sum(observed),
        "sum_obs2": sum(v * v for v in observed),
        "sum_down": sum(down),
        "sum_diff": sum(diff),
        "sum_down2": sum(v * v for v in down),
        "sum_down_diff": sum(d * r for d, r in zip(down, diff)),
        "sum_diff2": sum(r * r for r in diff),
        "sum_obs_down": sum(o * d for o, d in zip(observed, down)),
        "sum_obs_diff": sum(o * r for o, r in zip(observed, diff)),
        "sigma": 0.03 * max(observed),
    }


def fast_sse(params, stats):
    p = params["p_up"]
    scale = traffic_scale(params)
    env_offset = params["env"] * 30.0

    sum_q = stats["sum_down"] + p * stats["sum_diff"]
    sum_q2 = (
        stats["sum_down2"]
        + 2.0 * p * stats["sum_down_diff"]
        + p * p * stats["sum_diff2"]
    )
    sum_obs_q = stats["sum_obs_down"] + p * stats["sum_obs_diff"]
    sum_obs_minus_env_sq = (
        stats["sum_obs2"]
        - 2.0 * env_offset * stats["sum_obs"]
        + stats["n"] * env_offset * env_offset
    )
    sum_obs_minus_env_q = sum_obs_q - env_offset * sum_q
    sse = sum_obs_minus_env_sq - 2.0 * scale * sum_obs_minus_env_q + scale * scale * sum_q2
    return max(0.0, sse)


def inside_priors(params):
    for key, (low, high) in PRIORS.items():
        value = params[key]
        if value < low or value > high:
            return False
    return True


def log_posterior(params, stats):
    if not inside_priors(params):
        return float("-inf")
    sigma = max(stats["sigma"], 1.0e-12)
    return -0.5 * fast_sse(params, stats) / (sigma * sigma)


def to_unit(params):
    unit = {}
    for key, (low, high) in PRIORS.items():
        unit[key] = (params[key] - low) / (high - low)
    return unit


def from_unit(unit):
    params = {}
    for key, (low, high) in PRIORS.items():
        params[key] = low + unit[key] * (high - low)
    return params


def jitter_initial(params, rnd, scale=0.015):
    unit = to_unit(params)
    out = {}
    for key, value in unit.items():
        out[key] = min(0.995, max(0.005, value + rnd.gauss(0.0, scale)))
    return from_unit(out)


def propose(unit_params, rnd):
    proposed = {}
    for key, value in unit_params.items():
        proposed[key] = value + rnd.gauss(0.0, PROPOSAL_STEPS[key])
        if proposed[key] < 0.0 or proposed[key] > 1.0:
            return None
    return proposed


def propose_ridge_move(current, rnd):
    current_scale = traffic_scale(current)
    proposed = dict(current)
    proposed["N"] = rnd.uniform(*PRIORS["N"])
    proposed["H"] = rnd.uniform(*PRIORS["H"])
    proposed["alpha"] = rnd.uniform(*PRIORS["alpha"])
    h_eff = effective_hardness(proposed)
    proposed["k"] = current_scale * h_eff / (proposed["N"] * 30.0)
    if not inside_priors(proposed):
        return None
    return proposed


def run_chain(initial_params, stats, seed):
    rnd = random.Random(seed)
    current_unit = to_unit(initial_params)
    current = from_unit(current_unit)
    current_logp = log_posterior(current, stats)
    retained = []
    accepted = 0
    best = {"params": dict(current), "logp": current_logp}

    for iteration in range(MCMC_ITERATIONS):
        if rnd.random() < RIDGE_MOVE_PROBABILITY:
            proposed = propose_ridge_move(current, rnd)
            proposed_unit = to_unit(proposed) if proposed is not None else None
        else:
            proposed_unit = propose(current_unit, rnd)
            proposed = from_unit(proposed_unit) if proposed_unit is not None else None

        if proposed is not None:
            proposed_logp = log_posterior(proposed, stats)
            log_accept = proposed_logp - current_logp
            if math.log(rnd.random()) < log_accept:
                current_unit = proposed_unit
                current = proposed
                current_logp = proposed_logp
                accepted += 1
                if current_logp > best["logp"]:
                    best = {"params": dict(current), "logp": current_logp}

        if iteration >= BURN_IN and (iteration - BURN_IN) % THIN == 0:
            retained.append(dict(current))

    return {
        "samples": retained,
        "accepted": accepted,
        "acceptance_rate": accepted / float(MCMC_ITERATIONS),
        "best": best,
        "final_logp": current_logp,
    }


def mean(values):
    return sum(values) / len(values) if values else 0.0


def sample_variance(values):
    if len(values) < 2:
        return 0.0
    m = mean(values)
    return sum((v - m) ** 2 for v in values) / (len(values) - 1)


def percentile(values, pct):
    if not values:
        return 0.0
    ordered = sorted(values)
    pos = (len(ordered) - 1) * pct / 100.0
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return ordered[lo]
    weight = pos - lo
    return ordered[lo] * (1.0 - weight) + ordered[hi] * weight


def compute_rhat(chains, params):
    rhats = {}
    m = len(chains)
    if m < 2:
        return {p: 1.0 for p in params}
    n = min(len(chain) for chain in chains)
    for param in params:
        values_by_chain = [[sample[param] for sample in chain[:n]] for chain in chains]
        chain_means = [mean(values) for values in values_by_chain]
        chain_vars = [sample_variance(values) for values in values_by_chain]
        w = mean(chain_vars)
        b = n * sample_variance(chain_means)
        if w == 0.0:
            rhats[param] = 1.0 if b == 0.0 else float("inf")
        else:
            var_hat = ((n - 1.0) / n) * w + (b / n)
            rhats[param] = max(1.0, math.sqrt(max(var_hat / w, 0.0)))
    return rhats


def correlation_matrix(samples, params):
    columns = {p: [sample[p] for sample in samples] for p in params}
    means = {p: mean(columns[p]) for p in params}
    sds = {p: math.sqrt(sample_variance(columns[p])) for p in params}
    matrix = []
    for p1 in params:
        row = []
        for p2 in params:
            if sds[p1] == 0.0 or sds[p2] == 0.0:
                row.append(0.0)
            else:
                cov = sum((a - means[p1]) * (b - means[p2]) for a, b in zip(columns[p1], columns[p2]))
                cov /= max(len(samples) - 1, 1)
                row.append(cov / (sds[p1] * sds[p2]))
        matrix.append(row)
    return matrix


def read_field_csv(path):
    values = []
    with open(path, "r", encoding="utf-8") as f:
        reader = csv.reader(f)
        next(reader)
        for row in reader:
            values.extend(float(v) for v in row[1:])
    return values


def read_recovery_rows(path):
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row["noise_level"] == "3%":
                rows.append(row)
    return rows


def row_to_params(row, prefix):
    return {
        "N": float(row[f"{prefix}_N"]),
        "p_up": float(row[f"{prefix}_p_up"]),
        "k": float(row[f"{prefix}_k"]),
        "H": float(row[f"{prefix}_H"]),
        "env": float(row[f"{prefix}_env"]),
        "alpha": float(row[f"{prefix}_alpha"]),
    }


def write_csv(path, header, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(rows)


def fmt_float(value):
    if isinstance(value, str):
        return value
    if abs(value) >= 1000.0:
        return f"{value:.6g}"
    if abs(value) >= 1.0:
        return f"{value:.6f}"
    return f"{value:.8g}"


def summarize_case(row, up, down):
    case_id = row["case_id"]
    observed_path = os.path.join(EXPERIMENT_DIR, f"{case_id}_observed_field_3pct.csv")
    observed = read_field_csv(observed_path)
    stats = build_likelihood_stats(observed, up, down)
    initial = row_to_params(row, "estimated")
    truth = row_to_params(row, "true")

    chain_results = []
    for chain_index in range(N_CHAINS):
        rnd = random.Random(1000 + 97 * chain_index + len(case_id))
        initial_jittered = jitter_initial(initial, rnd)
        chain_results.append(run_chain(initial_jittered, stats, seed=2000 + 131 * chain_index + len(case_id)))

    retained_chains = [result["samples"] for result in chain_results]
    pooled = [sample for chain in retained_chains for sample in chain]
    rhats = compute_rhat(retained_chains, PARAMS)
    best = max((result["best"] for result in chain_results), key=lambda item: item["logp"])

    summary_rows = []
    for param in PARAMS:
        values = [sample[param] for sample in pooled]
        sd = math.sqrt(sample_variance(values))
        summary_rows.append([
            case_id,
            row["label"],
            param,
            truth[param],
            best["params"][param],
            mean(values),
            sd,
            percentile(values, 2.5),
            percentile(values, 97.5),
            rhats[param],
        ])

    diag_rows = []
    for chain_index, result in enumerate(chain_results, start=1):
        diag_rows.append([
            case_id,
            chain_index,
            MCMC_ITERATIONS,
            BURN_IN,
            THIN,
            len(result["samples"]),
            result["accepted"],
            result["acceptance_rate"],
            result["final_logp"],
        ])

    corr = correlation_matrix(pooled, PARAMS)
    return summary_rows, diag_rows, corr, pooled


def main():
    ensure_dir(OUT_DIR)
    xs, ys = build_grid()
    up = footfall_up(xs, ys)
    down = footfall_down(xs, ys)
    recovery_rows = read_recovery_rows(os.path.join(EXPERIMENT_DIR, "multi_case_recovery_summary.csv"))

    all_summary = []
    all_diag = []
    for row in recovery_rows:
        case_id = row["case_id"]
        summary_rows, diag_rows, corr, pooled = summarize_case(row, up, down)
        all_summary.extend(summary_rows)
        all_diag.extend(diag_rows)

        corr_rows = [["parameter"] + PARAMS]
        for param, values in zip(PARAMS, corr):
            corr_rows.append([param] + values)
        write_csv(
            os.path.join(OUT_DIR, f"{case_id}_posterior_correlation.csv"),
            corr_rows[0],
            corr_rows[1:],
        )

        sample_rows = []
        for idx, sample in enumerate(pooled):
            sample_rows.append([idx] + [sample[p] for p in PARAMS])
        write_csv(
            os.path.join(OUT_DIR, f"{case_id}_posterior_samples.csv"),
            ["sample_index"] + PARAMS,
            sample_rows,
        )

    write_csv(
        os.path.join(OUT_DIR, "mcmc_posterior_summary.csv"),
        ["case_id", "label", "parameter", "true_value", "map", "posterior_mean", "posterior_sd", "ci_2.5", "ci_97.5", "r_hat"],
        all_summary,
    )
    write_csv(
        os.path.join(OUT_DIR, "mcmc_trace_diagnostics.csv"),
        ["case_id", "chain", "iterations", "burn_in", "thin", "retained_samples", "accepted", "acceptance_rate", "final_log_posterior"],
        all_diag,
    )

    print("MCMC inversion completed.")
    print("Outputs saved to:", OUT_DIR)
    for row in all_diag:
        print(f"{row[0]} chain {row[1]} acceptance={row[7]:.3f} retained={row[5]}")


if __name__ == "__main__":
    main()
