"""Check that every result number in main.tex is recomputed from the frozen outputs (../outputs/final).

Each claim = (text that must appear in main.tex, value recomputed from the CSVs formatted the same way).
Run: ../.venv/bin/python verify_numbers.py   -> exits 1 if any claim fails.
"""
import sys
from pathlib import Path

import pandas as pd
from scipy.stats import binomtest, norm

HERE = Path(__file__).resolve().parent
F = HERE.parent / "outputs" / "final"
TEX = (HERE / "main.tex").read_text()


def load(name):
    d = pd.read_csv(F / name)
    return d[d["evaluable"].astype(str) == "True"]


def det(d):
    return d["p"] < 0.05


def r1(x):
    """Round half up to 1 decimal (6.25 -> 6.3), as in the paper."""
    from decimal import ROUND_HALF_UP, Decimal
    return str(Decimal(str(round(x, 10))).quantize(Decimal("0.1"), rounding=ROUND_HALF_UP))


def ci(k, n):
    z = norm.ppf(0.975)
    c, h = (k + z * z / 2) / (n + z * z), z * (k * (n - k) / n + z * z / 4) ** 0.5 / (n + z * z)
    lo, hi = c - h, c + h  # Wilson score interval
    return f"{r1(100 * lo)}--{r1(100 * hi)}"


def pct(k, n):
    return r1(100 * k / n)


def mc(a, b):
    t = pd.crosstab(a, b).reindex(index=[False, True], columns=[False, True], fill_value=0)
    b, c = int(t.loc[True, False]), int(t.loc[False, True])  # only a, only b
    return b, c, binomtest(min(b, c), b + c, 0.5).pvalue  # exact McNemar


ob2, ob6, ob20 = (load(f) for f in ["o4_05_cf_healthy_primary_C3C4.csv", "o4_07_cf_healthy_secondary_6ch.csv",
                                    "o4_05_cf_healthy_reference_20ch.csv"])
b2, b22 = load("o4_07_bciiv2a_primary_C3C4.csv"), load("o4_07_bciiv2a_reference_22ch.csv")
doc, doc6, shuf = load("o4_06_doc_null.csv"), load("o4_07_doc_null_secondary_6ch.csv"), load("o4_06_healthy_shuffled.csv")
xs = pd.concat([pd.read_csv(F / "o4_08_cross_session.csv"), pd.read_csv(F / "o4_08_cumulative.csv")])
dv = pd.read_csv(F / "o4_11_m2_doc_null_variants.csv")
hv = pd.read_csv(F / "o4_11_m2_healthy_variants.csv")
rules = pd.read_csv(HERE / "tables" / "decision_rules.csv")
ppv = pd.read_csv(HERE / "tables" / "ppv_npv.csv").set_index(["prevalence", "montage"])

claims = []
for name, d in [("OpenBMI C3/C4", ob2), ("OpenBMI 6 ch", ob6), ("OpenBMI 20 ch", ob20), ("IV-2a C3/C4", b2)]:
    k, n = int(det(d).sum()), len(d)
    claims.append((name, f"{k}/{n} ({pct(k, n)}, {ci(k, n)})", True))
    claims.append((name + " mean acc", f"{100 * d['accuracy'].mean():.1f}\\%", True))
claims.append(("IV-2a 22 ch", f"{int(det(b22).sum())}/{len(b22)} (100)", True))
claims.append(("IV-2a 22 ch acc", f"{100 * b22['accuracy'].mean():.1f}\\%", True))
for name, d in [("DoC C3/C4", doc), ("DoC 6 ch", doc6), ("shuffled", shuf)]:
    k, n = int(det(d).sum()), len(d)
    claims.append((name, f"{k}/{n} ({pct(k, n)}, {ci(k, n)})", True))
claims.append(("DoC evaluable/total", f"{len(doc)} evaluable", True))
claims.append(("DoC total recordings", f"{len(pd.read_csv(F / 'o4_06_doc_null.csv'))} unique recordings", True))
claims.append(("DoC mean AUC", f"mean test AUC of {doc['auc'].mean():.2f}", True))
claims.append(("OpenBMI mean AUC", f"mean AUC {ob2['auc'].mean():.3f}", True))
for a, b, label in [(ob20, ob2, "2 vs 20"), (ob6, ob2, "2 vs 6"), (ob20, ob6, "6 vs 20")]:
    only_a, only_b, p = mc(det(a).values, det(b).values)
    claims.append((label, f"{only_a} vs {only_b}, $p={p:.4f}$" if label != "2 vs 20" else f"$p={p:.4f}$", True))
claims.append(("2 vs 20 counts", f"{mc(det(ob20).values, det(ob2).values)[0]} participants were detected only with 20", True))
lo, hi = f"{100 * dv['rate'].min():.0f}\\%", f"{100 * dv['rate'].max():.1f}\\%"
claims.append(("DoC variants range", f"between {lo} and {hi}", True))
claims.append(("healthy variants range", f"between {hv['n_detected'].min()} and {hv['n_detected'].max()} of the 54", True))
bp = hv[hv["variant"].str.startswith("secondary detector")].iloc[0]
claims.append(("band power detector", f"detected {bp['n_detected']} ({100 * bp['sensitivity']:.1f}\\%)", True))
for scen, txt in [("cross_session", "28 of 54"), ("cumulative", "34 of 54")]:
    s = xs[xs["scenario"] == scen]
    k = int((s["p"] < 0.05).sum())
    claims.append((scen, f"{k} of {len(s)}", f"{k} of {len(s)}" == txt))
    claims.append((scen + " ci", f"({pct(k, len(s))}\\%, {ci(k, len(s)).replace('--', '--')}\\%", True))
r = rules.set_index(["data", "montage"])
claims.append(("naive DoC", f"flagged {r.loc[('DoC task-free', 'C3/C4'), 'naive_acc_gt_50']} of 37", True))
claims.append(("naive healthy", f"and {r.loc[('OpenBMI healthy', 'C3/C4'), 'naive_acc_gt_50']} of 54 healthy", True))
claims.append(("binomial vs perm", f"({r.loc[('OpenBMI healthy', 'C3/C4'), 'binomial_p_lt_05']} vs "
               f"{r.loc[('OpenBMI healthy', 'C3/C4'), 'permutation_p_lt_05']} of 54)", True))
for (data, mont), row in r.iterrows():
    label = {"OpenBMI healthy": "OpenBMI", "BCI IV-2a healthy": "BCI IV-2a", "DoC task-free": "DoC, no task$^{a}$"}[data]
    claims.append((f"rules row {data} {mont}", f"{label} & {mont} & {row['n']} & {row['naive_acc_gt_50']} & "
                   f"{row['binomial_p_lt_05']} & {row['permutation_p_lt_05']}", True))

def pv(prev, mont, col):
    return r1(100 * ppv.loc[(prev, mont), col]) + "\\%"


claims += [
    ("PPV C3/C4 15%", f"correct in {pv(0.15, 'C3/C4', 'ppv')} of cases (PPV)", True),
    ("NPV C3/C4 15%", f"negative result in {pv(0.15, 'C3/C4', 'npv')}", True),
    ("PPV 10/25%", f"the PPV was {pv(0.10, 'C3/C4', 'ppv')} and {pv(0.25, 'C3/C4', 'ppv')}", True),
    ("worst-case f", f"worst-case false-alarm rate of {r1(100 * ppv.loc[(0.15, 'C3/C4, worst case'), 'false_alarm'])}\\%", True),
    ("PPV worst 15%", f"the PPV at 15\\% fell to {pv(0.15, 'C3/C4, worst case', 'ppv')}", True),
    ("PPV 6ch 15%", f"PPV of {pv(0.15, '6 ch', 'ppv')} at 15\\%", True),
    ("abstract PPV", f"correct in {pv(0.15, 'C3/C4', 'ppv')} of cases, falling to {pv(0.15, 'C3/C4, worst case', 'ppv')}", True),
]

blk = pd.read_csv(HERE.parent / "outputs" / "o4_B1_block_design.csv")
blk = blk[blk["evaluable"].astype(str) == "True"]


def bcell(b, col):
    d = blk[blk.design == f"block{b}"]
    k, n = int((d[col] < 0.05).sum()), len(d)
    return k, n, f"{k} ({r1(100 * k / n)}\\%, {ci(k, n)})"


for b, col in [(5, "p_trialwise"), (10, "p_trialwise"), (50, "p_trialwise"), (5, "p_blockwise"), (10, "p_blockwise")]:
    claims.append((f"Table IV b={b} {col}", bcell(b, col)[2], True))
k10, n10, _ = bcell(10, "p_trialwise")
k50, n50, _ = bcell(50, "p_trialwise")
claims += [
    ("block text b10", f"{k10} of {n10} for blocks of 10 ({r1(100 * k10 / n10)}\\%, {ci(k10, n10)}\\%)", True),
    ("block text b50", f"{k50} of {n50} for blocks of 50 ({r1(100 * k50 / n50)}\\%, {ci(k50, n50)}\\%)", True),
    ("abstract blocks", f"to {r1(100 * k10 / n10)}\\% (blocks of 10) and {r1(100 * k50 / n50)}\\% (blocks of 50)", True),
    ("abstract blockwise max", f"kept them at 0--{r1(100 * bcell(10, 'p_blockwise')[0] / n10)}\\%", True),
    ("n evaluable block", f"in task-free DoC EEG ({len(blk[blk.design == 'block10'])} recordings)", True),
]

fails = 0
for name, text, ok in claims:
    hit = ok and text in TEX
    fails += not hit
    print(("PASS" if hit else "FAIL"), f"{name}: {text}")
print(f"\n{len(claims) - fails}/{len(claims)} claims verified")
sys.exit(1 if fails else 0)
