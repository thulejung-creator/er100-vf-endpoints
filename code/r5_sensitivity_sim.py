"""R5 Supplementary Sensitivity Analyses:
1. Cross-visit temporal autocorrelation (rho_visit in {0.0, 0.15, 0.30, 0.50})
   for Day 56 + Day 112 confirmation under reference pure-SITA settings.
2. Central-weighted (eccentricity-weighted) MD proxy vs 52-location unweighted mean
   and damage-calibrated pointwise counts at matched 5% cohort alpha.
"""
import csv
from pathlib import Path
import numpy as np
import sys

ROOT = Path(__file__).resolve().parent
R2_DIR = ROOT / "r2"
sys.path.insert(0, str(R2_DIR))
import R2_sita_factorial_sim as r2

SEED = 20261208
N = r2.N
COHORTS = r2.COHORTS

def get_xy():
    starts = np.array([-9, -15, -21, -27, -27, -21, -15, -9])
    xy = np.array([(start + 6 * i, 21 - 6 * r)
                   for r, (start, n) in enumerate(zip(starts, [4, 6, 8, 9, 9, 8, 6, 4]))
                   for i in range(n)])
    return np.delete(xy, [25, 34], axis=0)

def run_cross_visit_autocorr():
    rho_spatial = 0.065
    rows = []
    pools = [r2.latent(SEED + i) for i in (0, 1)]
    for rho_visit in (0.0, 0.15, 0.30, 0.50):
        eye_rates_1b, eye_rates_2b = [], []
        for s, norm, md, damage, focal, draws in pools:
            # Generate spatially correlated unit normal innovations for screen, b1, b2, v1, v2
            z = [np.sqrt(rho_spatial) * g + np.sqrt(1 - rho_spatial) * e for g, e in draws]
            # Inject cross-visit temporal correlation between v1 (z[3]) and v2 (z[4])
            z_v1 = z[3]
            z_v2 = rho_visit * z[3] + np.sqrt(1.0 - rho_visit**2) * z[4]
            screen = r2.observation(s, z[0], 0.0, True)
            b1 = r2.observation(s, z[1], 0.0, True)
            b2 = r2.observation(s, z[2], 0.0, True)
            v1 = r2.observation(s, z_v1, 0.0, True)
            v2 = r2.observation(s, z_v2, 0.0, True)
            obsmd = (screen - norm).mean(1)
            keep = (obsmd >= -20) & (obsmd <= -6)
            for b_visits, base in ((1, screen[keep]), (2, (screen[keep] + b2[keep]) / 2.0)):
                hit1 = ((v1[keep] - base) > 4).sum(1) >= 15
                hit2 = ((v2[keep] - base) > 4).sum(1) >= 15
                both = (hit1 & hit2).mean()
                if b_visits == 1:
                    eye_rates_1b.append(both)
                else:
                    eye_rates_2b.append(both)
        for b_visits, er_list in ((1, eye_rates_1b), (2, eye_rates_2b)):
            er = float(np.mean(er_list))
            for n, k in COHORTS:
                rows.append({
                    "analysis": "cross_visit_autocorrelation",
                    "rho_spatial": rho_spatial,
                    "rho_visit": rho_visit,
                    "baseline_visits": b_visits,
                    "positive_visits": 2,
                    "n": n,
                    "k": k,
                    "eye_fpr": round(er, 6),
                    "cohort_fpr": round(r2.bin_tail(er, n, k), 6),
                })
    return rows

def run_central_weighted_md():
    xy = get_xy()
    ecc = np.sqrt((xy ** 2).sum(1))  # degrees from fovea
    # Eccentricity-decaying weight (central 3 deg weight ~0.96, 27 deg weight ~0.24)
    w = 1.0 / (1.0 + (ecc / 15.0) ** 2)
    w = w / w.sum()  # sums to 1

    pools = [r2.latent(SEED + i) for i in (0, 1)]
    rho_spatial = 0.065

    def eval_direction(p_list):
        saved = {}
        out = []
        for fold, (s, norm, md, damage, focal, draws) in enumerate(p_list):
            z = [np.sqrt(rho_spatial) * g + np.sqrt(1 - rho_spatial) * e for g, e in draws]
            screen = r2.observation(s, z[0], 0.0, True)
            obsmd = (screen - norm).mean(1)
            keep = (obsmd >= -20) & (obsmd <= -6)
            base = screen[keep]
            td = base - norm[keep]
            thresh = np.where(td <= -20, 12, np.where(td <= -10, 13, 4))

            for scenario, mask, dose in [
                ("null", damage, 0),
                ("diffuse_1.5", damage, 1.5),
                ("diffuse_2.5", damage, 2.5),
                ("focal_4", focal, 4),
                ("focal_6", focal, 6),
            ]:
                if fold == 0 and dose > 0:
                    continue
                v1 = r2.observation(s + mask * dose, z[3], 0.0, True)
                chg = v1[keep] - base
                s_fixed = (chg > 4).sum(1)
                s_tdbin = (chg > thresh).sum(1)
                s_unw = np.round(chg.mean(1), 10)
                s_cent = np.round((chg * w[None, :]).sum(1), 10)

                for ep_idx, (ep_name, scores_arr) in enumerate([
                    ("fixed_points", s_fixed),
                    ("TD_bin_points", s_tdbin),
                    ("unweighted_mean", s_unw),
                    ("central_weighted_md_proxy", s_cent),
                ]):
                    if fold == 0:
                        saved[ep_name] = [r2.matched_cut(scores_arr, r2.invert(n, k)) for n, k in COHORTS]
                        continue
                    for (n, k), (t, tie) in zip(COHORTS, saved[ep_name]):
                        p = r2.prob(scores_arr, t, tie)
                        cp = r2.bin_tail(p, n, k)
                        out.append({
                            "scenario": scenario,
                            "endpoint": ep_name,
                            "n": n,
                            "k": k,
                            "eye_prob": p,
                            "cohort_prob": cp,
                        })
        return out

    d1 = eval_direction(pools)
    d2 = eval_direction(pools[::-1])
    rows = []
    for a, b in zip(d1, d2, strict=True):
        assert a["scenario"] == b["scenario"] and a["endpoint"] == b["endpoint"] and a["n"] == b["n"]
        ep_avg = (a["eye_prob"] + b["eye_prob"]) / 2.0
        cp_avg = r2.bin_tail(ep_avg, a["n"], a["k"])
        rows.append({
            "analysis": "central_weighted_md_vs_unweighted",
            "scenario": a["scenario"],
            "endpoint": a["endpoint"],
            "n": a["n"],
            "k": a["k"],
            "eye_prob": round(ep_avg, 6),
            "cohort_prob": round(cp_avg, 6),
        })
    return rows

def main():
    r_auto = run_cross_visit_autocorr()
    r_cent = run_central_weighted_md()
    with (ROOT / "R5_autocorr_sensitivity.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(r_auto[0].keys()))
        w.writeheader()
        w.writerows(r_auto)
    with (ROOT / "R5_central_md_sensitivity.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(r_cent[0].keys()))
        w.writeheader()
        w.writerows(r_cent)
    print("=== Cross-Visit Autocorrelation (n=3, k=2) ===")
    for r in r_auto:
        if r["n"] == 3:
            print(f"rho_visit={r['rho_visit']:.2f}, B={r['baseline_visits']} -> eye={r['eye_fpr']*100:.2f}%, cohort={r['cohort_fpr']*100:.2f}%")
    print("\n=== Central-Weighted MD Proxy vs Unweighted Mean (n=3, k=2, matched 5% alpha) ===")
    for r in r_cent:
        if r["n"] == 3:
            print(f"{r['scenario']:12s} | {r['endpoint']:26s} | cohort_prob={r['cohort_prob']*100:.2f}%")

if __name__ == "__main__":
    main()
