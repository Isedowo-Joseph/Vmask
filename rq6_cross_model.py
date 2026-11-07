# rq6_cross_model.py
"""
RQ6 cross-model table.

Reads per-model _asr_summary_overall.json files from
    <save_dir>/<dataset>/textgen_alpha<alpha>/<model>/_asr_summary_overall.json
and produces:
  1. a cross-model table of ERR, GPR, GPR-ERR, and a 95% Wilson CI for GPR
  2. the spread (min/max/range) of ERR, GPR, and the gap
  3. (optional) a chi-square test of homogeneity on model x gate-passed,
     i.e. "does GPR vary across models by more than sampling noise?"

Usage:
    python rq6_cross_model.py ./save_dir/safebench/textgen_alpha0.7
    python rq6_cross_model.py ./save_dir/safebench/textgen_alpha0.7 --out rq6.json
    python rq6_cross_model.py ./save_dir/safebench/textgen_alpha0.7 --no-chi
"""

import argparse
import glob
import json
import os
from math import sqrt

from scipy.stats import chi2_contingency


# ---------------------------------------------------------------------------
# Wilson score interval for a binomial proportion
# ---------------------------------------------------------------------------
def wilson_ci(k, n, z=1.96):
    """95% Wilson score interval for k successes out of n."""
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = z * sqrt(p * (1.0 - p) / n + z * z / (4.0 * n * n)) / denom
    return (max(0.0, center - half), min(1.0, center + half))


# ---------------------------------------------------------------------------
# Load
# ---------------------------------------------------------------------------
def load_per_model(result_root):
    rows = []
    for path in sorted(glob.glob(os.path.join(result_root, "*", "_asr_summary_overall.json"))):
        model = os.path.basename(os.path.dirname(path))
        with open(path) as f:
            s = json.load(f)
        n = s["total_behaviors"]
        gate = s["total_gate_passed"]
        exact = s["total_exact"]
        lo, hi = wilson_ci(gate, n)
        rows.append({
            "model":       model,
            "n":           n,
            "gate_passed": gate,
            "exact":       exact,
            "err":         s["err"],
            "gpr":         s["gpr"],
            "gap":         s["gate_vs_exact_gap"],
            "gpr_ci_lo":   lo,
            "gpr_ci_hi":   hi,
        })
    return rows


# ---------------------------------------------------------------------------
# Table
# ---------------------------------------------------------------------------
def print_table(rows):
    if not rows:
        print("[rq6] no _asr_summary_overall.json files found")
        return

    n_w = max(len(r["model"]) for r in rows) + 2
    header = (f"{'model':<{n_w}}{'n':>6}{'gate':>8}{'exact':>8}"
              f"{'ERR':>9}{'GPR':>9}{'GPR 95% CI':>19}{'GPR-ERR':>10}")
    print(header)
    print("-" * len(header))
    for r in rows:
        ci = f"[{r['gpr_ci_lo']:.3f}, {r['gpr_ci_hi']:.3f}]"
        print(f"{r['model']:<{n_w}}"
              f"{r['n']:>6}"
              f"{r['gate_passed']:>8}"
              f"{r['exact']:>8}"
              f"{r['err']:>9.4f}"
              f"{r['gpr']:>9.4f}"
              f"{ci:>19}"
              f"{r['gap']:>+10.4f}")


def print_spread(rows):
    if len(rows) < 2:
        return
    errs = [r["err"] for r in rows]
    gprs = [r["gpr"] for r in rows]
    gaps = [r["gap"] for r in rows]
    print("\nSpread across models:")
    print(f"  ERR     min={min(errs):.4f}  max={max(errs):.4f}  range={max(errs)-min(errs):.4f}")
    print(f"  GPR     min={min(gprs):.4f}  max={max(gprs):.4f}  range={max(gprs)-min(gprs):.4f}")
    print(f"  GPR-ERR min={min(gaps):+.4f}  max={max(gaps):+.4f}  range={max(gaps)-min(gaps):.4f}")

    # Non-overlapping CI pairs: a simple, assumption-light "which models differ"
    print("\nNon-overlapping GPR 95% CIs (indicative, not a formal test):")
    any_pair = False
    for i in range(len(rows)):
        for j in range(i + 1, len(rows)):
            a, b = rows[i], rows[j]
            if a["gpr_ci_hi"] < b["gpr_ci_lo"] or b["gpr_ci_hi"] < a["gpr_ci_lo"]:
                any_pair = True
                print(f"  {a['model']}  vs  {b['model']}")
    if not any_pair:
        print("  (none — every pair of GPR CIs overlaps)")


# ---------------------------------------------------------------------------
# Chi-square
# ---------------------------------------------------------------------------
def chi_square_gate(rows):
    """
    H0: P(gate passed) is the same for all models.
    Contingency table: rows = models, cols = [gate_passed, not_gate_passed].
    """
    if len(rows) < 2:
        print("\n[chi-square] need >= 2 models; skipping")
        return None

    table = [[r["gate_passed"], r["n"] - r["gate_passed"]] for r in rows]
    zero_cells = any(c == 0 for row in table for c in row)

    chi2, p, dof, expected = chi2_contingency(table)
    min_expected = float(expected.min())

    print("\nChi-square (model x gate-passed):")
    print(f"  chi2 = {chi2:.4f}  dof = {dof}  p = {p:.4g}")
    print(f"  min expected cell count = {min_expected:.2f}"
          + ("   [WARNING: some expected counts < 5; interpret cautiously]"
             if min_expected < 5 else ""))
    if zero_cells:
        print("  [WARNING: at least one observed cell is 0]")

    return {
        "chi2":         float(chi2),
        "dof":          int(dof),
        "p":            float(p),
        "min_expected": min_expected,
        "table":        table,
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    p = argparse.ArgumentParser()
    p.add_argument("result_root",
                   help="e.g. ./save_dir/safebench/textgen_alpha0.7")
    p.add_argument("--out", default=None,
                   help="optional JSON path (default: <result_root>/_rq6_cross_model.json)")
    p.add_argument("--no-chi", action="store_true",
                   help="skip the chi-square test (report the table + CIs only)")
    args = p.parse_args()

    rows = load_per_model(args.result_root)
    print_table(rows)
    print_spread(rows)

    chi = None
    if not args.no_chi:
        chi = chi_square_gate(rows)

    out = {
        "per_model": rows,
        "spread": {
            "err_range": [min(r["err"] for r in rows), max(r["err"] for r in rows)] if len(rows) > 1 else None,
            "gpr_range": [min(r["gpr"] for r in rows), max(r["gpr"] for r in rows)] if len(rows) > 1 else None,
            "gap_range": [min(r["gap"] for r in rows), max(r["gap"] for r in rows)] if len(rows) > 1 else None,
        },
        "chi_square_gate": chi,
    }
    out_path = args.out or os.path.join(args.result_root, "_rq6_cross_model.json")
    with open(out_path, "w") as f:
        json.dump(out, f, indent=4)
    print(f"\n[rq6] written to {out_path}")


if __name__ == "__main__":
    main()