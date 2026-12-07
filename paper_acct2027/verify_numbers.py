"""Check that every result number in main.tex and supplement.tex is recomputed from the frozen outputs (../outputs/final).

Each claim = (text that must appear in main.tex or supplement.tex, value recomputed from the CSVs formatted the same way).
Run: ../.venv/bin/python verify_numbers.py   -> exits 1 if any claim fails.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest, norm

HERE = Path(__file__).resolve().parent
F = HERE.parent / "outputs" / "final"
TEX = (HERE / "main.tex").read_text() + "\n" + (HERE / "supplement.tex").read_text()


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
k22 = int(det(b22).sum())
claims.append(("IV-2a 22 ch", f"{k22}/{len(b22)} (100, {ci(k22, len(b22)).replace('100.0', '100')})", k22 == len(b22)))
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


sp = pd.read_csv(HERE / "tables" / "ppv_patient_sensitivity.csv")


def spv(s, case, prev=0.15):
    d = sp[(sp.sensitivity.round(3) == round(s, 3)) & (sp.false_alarm_case == case) & (sp.prevalence == prev)]
    assert len(d) == 1, (s, case, prev)
    return r1(100 * d.ppv.iloc[0])


claims += [
    ("PPV C3/C4 15%", f"correct in {pv(0.15, 'C3/C4', 'ppv')} of cases (PPV)", True),
    ("NPV C3/C4 15%", f"negative result in {pv(0.15, 'C3/C4', 'npv')}", True),
    ("PPV 10/15/25% (suppl.)", f"the PPV was {pv(0.10, 'C3/C4', 'ppv')}, {pv(0.15, 'C3/C4', 'ppv')} and "
     f"{pv(0.25, 'C3/C4', 'ppv')} at prevalences", True),
    ("NPV 10/15/25% (suppl.)", f"and the NPV {pv(0.10, 'C3/C4', 'npv')}, {pv(0.15, 'C3/C4', 'npv')} and "
     f"{pv(0.25, 'C3/C4', 'npv')}", True),
    ("PPV upper CI 10/15/25% (suppl.)", f"the PPV was {pv(0.10, 'C3/C4, upper CI', 'ppv')}, "
     f"{pv(0.15, 'C3/C4, upper CI', 'ppv')} and {pv(0.25, 'C3/C4, upper CI', 'ppv')}.", True),
    ("upper-CI f", f"with a false-alarm rate of {r1(100 * ppv.loc[(0.15, 'C3/C4, upper CI'), 'false_alarm'])}\\%", True),
    ("PPV upper CI 15%", f"the PPV at 15\\% fell to {pv(0.15, 'C3/C4, upper CI', 'ppv')}", True),
    ("PPV upper CI s=20%", f"and to {spv(0.2, 'upper CI')}\\% with a patient sensitivity of 20\\%", True),
    ("PPV s grid", "the PPV at 15\\% was " + ", ".join(f"{spv(s, 'measured')}\\%" for s in (0.2, 0.3, 0.4))
     + f" and {spv(0.5, 'measured')}\\%", True),
    ("abstract PPV range", f"correct in {spv(0.2, 'measured')}--{pv(0.15, 'C3/C4', 'ppv')[:-2]}\\% of cases", True),
]

blk = pd.read_csv(HERE.parent / "outputs" / "o4_B1_block_design.csv")
blk = blk[blk["evaluable"].astype(str) == "True"]


def bcell(b, col):
    d = blk[blk.design == f"block{b}"]
    k, n = int((d[col] < 0.05).sum()), len(d)
    return k, n, f"{k} ({r1(100 * k / n)}\\%, {ci(k, n)})"


k10, n10, _ = bcell(10, "p_trialwise")
k50, n50, _ = bcell(50, "p_trialwise")
k5, n5, _ = bcell(5, "p_trialwise")
claims += [
    ("block text b5", f"{k5} of {n5} for blocks of 5", True),
    ("block text b10", f"{k10} of {n10} for blocks of 10 ({r1(100 * k10 / n10)}\\%, {ci(k10, n10)}\\%)", True),
    ("block text b50", f"{k50} of {n50} for blocks of 50 ({r1(100 * k50 / n50)}\\%, {ci(k50, n50)}\\%)", True),
    ("abstract blocks", f"to {r1(100 * k10 / n10)}\\% (blocks of 10) and {r1(100 * k50 / n50)}\\% (blocks of 50)", True),
]

# O4.B2 (addendum A-ROBUST): repeated label sets and exact block-wise test
import json  # noqa: E402

b2s = json.loads((HERE.parent / "outputs" / "o4_B2_summary.json").read_text())
rep = pd.read_csv(HERE.parent / "outputs" / "o4_B2_repeated_labels.csv")
rep = rep[rep.evaluable.astype(str) == "True"]
clb = pd.read_csv(HERE / "tables" / "b2_cluster_ci.csv").iloc[0]
assert int(clb.tests) == len(rep) and int(clb.false_alarms) == int(rep.p.lt(0.05).sum())
per_set = rep.assign(fa=rep.p < 0.05).groupby("label_set").fa.agg(["sum", "size"])
kp, np_ = int(rep.p.lt(0.05).sum()), len(rep)
assert (kp, np_) == (b2s["pooled"]["k"], b2s["pooled"]["n"]) and rep.patient.nunique() == 37 and len(per_set) == 20
mx = int(per_set["sum"].max())
per_rec = rep.assign(fa=rep.p < 0.05).groupby("patient").fa.sum()
ex = pd.read_csv(HERE.parent / "outputs" / "o4_B2_exact_blockwise.csv")
ex = ex[ex.evaluable.astype(str) == "True"]
e5, e10 = (int((ex[ex.design == f"block{b}"].p_exact < 0.05).sum()) for b in (5, 10))
claims += [
    ("B2 pooled", f"{kp} of {np_} tests ({pct(kp, np_)}\\%, {ci(kp, np_)}\\%, conditional on the 37 recordings; "
                  f"{r1(100 * clb.cluster_boot_lo)}--{r1(100 * clb.cluster_boot_hi)}\\% with recordings resampled)", True),
    ("B2 abstract", f"in a post hoc repetition, in {pct(kp, np_)}\\% of {np_} tests over 20 further label sets", True),
    ("B2 per-set", f"had a median of {int(per_set['sum'].median())} ({pct(int(per_set['sum'].median()), 37)}\\%) and ranged "
                   f"from {int(per_set['sum'].min())} to {mx} ({pct(mx, 37)}\\%)", True),
    ("B2 per-record max", f"more than {int(per_rec.max())} of the 20 assignments", True),
    ("B2 discussion range", f"varied from 0\\% to {pct(mx, 37)}\\%", True),
    ("B2 exact", f"kept false alarms at {e5} of 37 ({pct(e5, 37)[:-2]}\\%, 0--{ci(e5, 37).split('--')[1]}\\%) and {e10} of 37 "
     f"({pct(e10, 37)}\\%, {ci(e10, 37)}\\%)", e5 == 0),
    ("B2 exact = MC", "same decisions as with 1000 random block permutations",
     b2s["block5_exact"]["same_decisions_as_B1"] == 37 and b2s["block10_exact"]["same_decisions_as_B1"] == 37),
    ("B2 n assignments", f"$\\binom{{10}}{{5}}={b2s['block10_exact']['n_assignments']}$", True),
    ("abstract exact", f"kept them at 0--{pct(e10, 37)}\\%", True),
]

# robustness table (Table III) and data table (Table I)
names = {"secondary detector (band power + LR)": "Band power + LR", "epoch 0.5-3.5 s": "Epoch 0.5--3.5 s",
         "rejection 100 microvolt": "Rejection 100 $\\mu$V", "rejection 200 microvolt": "Rejection 200 $\\mu$V",
         "100 pseudo-trials": "100 pseudo-trials", "400 pseudo-trials": "400 pseudo-trials",
         "first half of the night only": "First night half", "second half of the night only": "Second night half"}
hvi = hv.set_index("variant")
for _, r in dv.iterrows():
    k, n = int(r.n_false_alarms), int(r.n_evaluable)
    row = f"{names[r.variant]} & {k} ({pct(k, n)}; {ci(k, n)}) & "
    if r.variant in hvi.index:
        h = int(hvi.loc[r.variant, "n_detected"])
        row += f"{h} ({pct(h, 54)}; {ci(h, 54)})"
    else:
        row += "n/a"
    claims.append((f"robust {r.variant}", row, True))
kd, kh = int(det(doc).sum()), int(det(ob2).sum())
claims.append(("robust primary", f"Primary (CSP + LDA) & {kd} ({pct(kd, 37)}; {ci(kd, 37)}) & "
               f"{kh} ({pct(kh, 54)}; {ci(kh, 54)})", True))
grp = pd.read_csv(F / "o4_01_primary_set.csv").set_index("patient").group
g = grp.loc[doc.patient].value_counts()
claims.append(("DoC diagnoses", f"37 evaluable recordings with distinct patient numbers ({g['VS_UWS']} UWS, {g['MCS']} MCS)",
               doc.patient.is_unique))
ep = (ob2.n_train.min(), ob2.n_train.max(), ob2.n_test.min(), ob2.n_test.max(), ob2.n_train.mean(), ob2.n_test.mean())
claims.append(("epochs OpenBMI", f"OpenBMI kept {ep[0]}--{ep[1]} training and {ep[2]}--{ep[3]} test epochs per person "
               f"(mean {ep[4]:.1f} and {ep[5]:.1f})", True))
claims.append(("epochs IV-2a", "BCI IV-2a kept all 144", bool((b2.n_train == 144).all() and (b2.n_test == 144).all())))
claims.append(("epochs DoC", f"DoC recordings kept {int(min(doc.n_train.min(), doc.n_test.min()))}--"
               f"{int(max(doc.n_train.max(), doc.n_test.max()))} per phase", True))

# published cohort (cohort_check.py)
nk = pd.read_csv(HERE / "tables" / "nekrasova2020_table1.csv")
claims.append(("published cohort", f"analyzed {len(nk)} patients ({int((nk.sex == 'f').sum())} female; aged "
               f"{nk.age.min()}--{nk.age.max()} years, mean {nk.age.mean():.1f}; traumatic "
               f"{int((nk.aetiology == 'TBI').sum())}, anoxic {int((nk.aetiology == 'ABI').sum())}, vascular "
               f"{int((nk.aetiology == 'VL').sum())}, inflammatory {int((nk.aetiology == 'ID').sum())}; median "
               f"{nk.months_since_injury.median():.1f} months after injury)", True))
import re  # noqa: E402

sys.path.insert(0, str(HERE.parent))
from src.o4 import common  # noqa: E402

files = {int(re.search(r"(\d+)", f.name).group(1)): f.name.rsplit("_", 1)[-1][:-4] for f in common.doc_edfs()}
paper_dx = dict(zip(nk.case, nk.state, strict=True))
agree, both = sum(paper_dx[i] == s for i, s in files.items() if i in paper_dx), sum(i in paper_dx for i in files)
claims.append(("diagnosis agreement", f"the diagnosis agrees for {agree} of {both}", True))

nfiles = len(common.doc_edfs()) + 1  # + the excluded byte-identical duplicate (D3)
claims.append(("files obtained", f"we obtained {nfiles} files, two of which were byte-identical", nfiles == 42))
xs_cum = pd.read_csv(F / "o4_08_cumulative.csv")
claims.append(("cumulative training", "Training on session 1 plus the session-2 offline phase detected "
               f"{int((xs_cum.p < 0.05).sum())} of {len(xs_cum)}", True))

bd = pd.read_csv(HERE / "tables" / "train_test_boundary.csv")
nadj = int((bd.gap_s < 1e-6).sum())
claims.append(("boundary adjacent", f"were adjacent in {nadj} of {len(bd)} recordings", True))
b1all = pd.read_csv(HERE.parent / "outputs" / "o4_B1_block_design.csv")
b1e = b1all[(b1all.evaluable.astype(str) == "True") & (b1all.design == "block10")]
nrej, mrej = int(b1e.rejected.sum()), int(b1e.rejected.max())
claims.append(("rejected epochs", f"In total {nrej} epochs were rejected, at most {mrej} per "
               "recording.", True))

# ---- internal review 4 (draft v10) ----
b1k = {b: b1all[(b1all.evaluable.astype(str) == "True") & (b1all.design == f"block{b}")] for b in (5, 10)}
k5t = int((b1k[5].p_trialwise < 0.05).sum())
claims.append(("block5 trialwise CI", f"2 of 37 for blocks of 5 ({pct(k5t, 37)}\\%, {ci(k5t, 37)}\\%)", k5t == 2))
dr = pd.read_csv(HERE / "tables" / "decision_rules.csv")
lab = {("OpenBMI healthy", "C3/C4"): "OpenBMI C3/C4", ("OpenBMI healthy", "6 ch"): "OpenBMI 6 ch",
       ("OpenBMI healthy", "20 ch"): "OpenBMI 20 ch", ("BCI IV-2a healthy", "C3/C4"): "IV-2a C3/C4",
       ("DoC task-free", "C3/C4"): "DoC C3/C4", ("DoC task-free", "6 ch"): "DoC 6 ch"}
for _, r in dr.iterrows():
    cells = [f"{k} ({pct(k, r.n)}; {ci(k, r.n)})" for k in (r.naive_acc_gt_50, r.binomial_p_lt_05, r.permutation_p_lt_05)]
    sup = "$^{a}$" if r.data.startswith("DoC") else ""
    claims.append((f"rules CI {r.data} {r.montage}", f"{lab[(r.data, r.montage)]} ({r.n}){sup} & " + " & ".join(cells), True))
tm = pd.read_csv(HERE / "tables" / "pseudo_trial_timing.csv")


def mn(x):  # minutes, 1 decimal
    return r1(x)


claims += [
    ("timing gap median", "median gap 69~s", int(round(tm.gap_median_s.median())) == 69),
    ("timing gap range", f"was {int(tm.gap_median_s.min())}--{int(tm.gap_median_s.max())}~s per recording "
     f"(median {int(round(tm.gap_median_s.median()))}~s)", True),
    ("timing b10 main", f"a block of 10 spanned a median of {round(tm.block10_median_min.median())}~min", True),
    ("timing blocks suppl", f"a median of {mn(tm.block5_median_min.median())}~min (per-recording medians "
     f"{mn(tm.block5_median_min.min())}--{mn(tm.block5_median_min.max())}~min) for $b=5$, "
     f"{mn(tm.block10_median_min.median())}~min ({mn(tm.block10_median_min.min())}--{mn(tm.block10_median_min.max())}~min) "
     f"for $b=10$ and {mn(tm.block50_median_min.median())}~min ({mn(tm.block50_median_min.min())}--"
     f"{mn(tm.block50_median_min.max())}~min) for $b=50$", True),
    ("timing span", f"spanned a median of {r1(tm.span_h.median())}~h ({r1(tm.span_h.min())}--{r1(tm.span_h.max())}~h)", True),
    ("timing recording", f"({r1(tm.recording_h.min())}--{r1(tm.recording_h.max())}~h, median {r1(tm.recording_h.median())}~h)",
     True),
    ("timing first/last", f"first {r1(100 * tm.first_frac.max())}\\% of the recording and the last after "
     f"{r1(100 * tm.last_frac.min())}\\%", True),
    ("timing adjacent share", f"{round(100 * tm.frac_gaps_zero.min())}--{round(100 * tm.frac_gaps_zero.max())}\\% of consecutive",
     True),
    ("timing longest gap", f"up to {round(tm.gap_max_s.max() / 60)}~min", True),
    ("boundary gap range", f"0--{int(tm.boundary_gap_s.max())}~s (median {int(tm.boundary_gap_s.median())}~s)",
     tm.boundary_gap_s.min() == 0),
    ("boundary epoch sep", f"at least {r1(tm.boundary_epoch_sep_s.min())}~s apart in every recording (median "
     f"{int(tm.boundary_epoch_sep_s.median())}~s)", not tm.boundary_within_filter.any()),
]
doc_all = pd.read_csv(HERE.parent / "outputs" / "o4_06_doc_null.csv")
excl = doc_all[doc_all.evaluable.astype(str) != "True"].patient.tolist()
claims.append(("reconciliation excluded", "(P26, P27, P33; all UWS)", excl == ["P26", "P27", "P33", "P35"]))
n_uws = sum(v == "VS" for v in files.values())
claims.append(("reconciliation unique", f"{len(files)} ({n_uws} UWS, {len(files) - n_uws} MCS)", len(doc_all) == len(files)))
claims.append(("reconciliation excluded dx", "(P35; MCS)", files[35].startswith("MCS")
               and all(files[i] == "VS" for i in (26, 27, 33))))

# ---- internal review 5 (draft v11) ----
fsup = pd.read_csv(HERE / "tables" / "filter_support.csv").set_index("item").value
f_theo = float(fsup["theoretical reach DoC (s)"])
f_meas = float(fsup["reach DoC 128 Hz, tol 1e-12 (s)"])
f_shared = float(fsup["max shared raw EEG between boundary epochs 2.0 s apart (s)"])
f_var = float(fsup["variance share of test epoch from shared raw EEG"])
claims += [
    ("filter reach theory", f"extends this to $\\pm${f_theo:.2f}~s in DoC EEG (measured $\\pm${f_meas:.2f}~s", True),
    ("filter shared raw", f"at most {f_shared:.2f}~s of common raw EEG", True),
    ("filter variance share", f"contributes $1\\times10^{{{int(np.floor(np.log10(f_var)))}}}$", f_var < 2e-13),
]
rc = pd.read_csv(HERE / "tables" / "reconciliation.csv").set_index("check").result
claims += [
    ("recon recomputed", "confirmed every count in Table~\\ref{tab:recon}",
     rc["EDF files obtained"] == "42" and rc["byte-identical pairs"] == "P40=P42" and rc["unique recordings"] == "41"
     and rc["UWS / MCS among unique recordings"] == "29 / 12" and rc["evaluable recordings"] == "37"
     and rc["UWS / MCS among evaluable recordings"] == "26 / 11"
     and rc["unique patient numbers among unique recordings"] == "41"),
    ("recon no signal copies", "no two recordings had identical C3/C4 sample data",
     rc["recordings with identical C3/C4 sample data (other than the byte duplicate)"] == "0"),
    ("recon max r", f"was {rc['max |r| of the first 10 min of C3 between two recordings'].split()[0][:4]} (at zero lag)", True),
]

fails = 0
for name, text, ok in claims:
    hit = ok and text in TEX
    fails += not hit
    print(("PASS" if hit else "FAIL"), f"{name}: {text}")
print(f"\n{len(claims) - fails}/{len(claims)} claims verified")
sys.exit(1 if fails else 0)
