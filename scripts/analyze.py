"""Pre-registered analysis: results/final/*.json -> results/summary.{json,md}.
Cells: precision (fp, absmean ternary) x training length (30, 100 epochs), 8 seeds each, test accuracy in %, standard augmentation. A diverged run is scored 10.0 (chance) and counted.
Delta_L = mean acc of the ternary network minus mean acc of the dense network at length L (negative = ternary penalty).
Confirmatory (Holm over the 2 contrasts), each by two one-sided Welch-Satterthwaite tests (TOST) against a margin of +-1.0 pp:
  C1: Delta_100 inside +-1.0 pp (the equivalence of E000007 still holds at 100 epochs);
  C2: D = Delta_100 - Delta_30 inside +-1.0 pp (the penalty does not change with the training length by 1 pp or more).
The p-value of a TOST is the larger of its two one-sided p-values. H1 = both C1 and C2 shown (Holm-adjusted p < 0.05).
Exploratory (uncorrected): Delta_30 (the E000007 claim under this tuning protocol), gain of each precision from 30 to 100 epochs, train accuracy on 5000 training images, seconds per run, best configurations, diverged runs."""
import json, math
from pathlib import Path

import numpy as np
import yaml
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
SP = yaml.safe_load(open(ROOT / "configs" / "search_space.yaml", encoding="utf-8"))
ARMS, LENGTHS = SP["precisions"], SP["lengths"]
MARGIN = 1.0


def cell(arm, length, field="acc"):
    return np.array([json.loads(p.read_text(encoding="utf-8"))[field] for p in sorted((RES / "final").glob(f"{arm}_e{length}_seed*.json"))], dtype=float)


def holm(ps):
    order = np.argsort(ps); adj = np.empty(len(ps)); run = 0.0
    for r, i in enumerate(order):
        run = max(run, (len(ps) - r) * ps[i]); adj[i] = min(1.0, run)
    return adj


def combo(groups, weights):
    est = sum(w * g.mean() for g, w in zip(groups, weights))
    v = [w * w * g.var(ddof=1) / len(g) for g, w in zip(groups, weights)]
    se = math.sqrt(sum(v)); df = sum(v) ** 2 / sum(x * x / (len(g) - 1) for x, g in zip(v, groups))
    t95, t90 = stats.t.ppf(0.975, df), stats.t.ppf(0.95, df)
    p_low = float(1 - stats.t.cdf((est + MARGIN) / se, df))     # H0 est <= -margin
    p_up = float(stats.t.cdf((est - MARGIN) / se, df))          # H0 est >= +margin
    return {"est": float(est), "se": float(se), "ci95": [float(est - t95 * se), float(est + t95 * se)], "ci90": [float(est - t90 * se), float(est + t90 * se)], "df": float(df), "p_tost": max(p_low, p_up)}


def main():
    out = {"cells": {}, "contrasts": {}}
    L = ["Test accuracy (%), mean +- std over 8 seeds; train accuracy (%) on 5000 training images; seconds per run", "",
         "| Precision | Epochs | Test acc. | Train acc. | Train s / run | Diverged | Tuning best val / median val |", "|---|---|---|---|---|---|---|"]
    for ln in LENGTHS:
        for a in ARMS:
            t = cell(a, ln); tr = cell(a, ln, "train_acc"); sec = cell(a, ln, "train_seconds"); dv = int(cell(a, ln, "diverged").sum())
            cfg = yaml.safe_load(open(ROOT / "configs" / f"best_{a}_e{ln}.yaml", encoding="utf-8"))
            out["cells"][f"{a}_e{ln}"] = {"mean": float(t.mean()), "std": float(t.std(ddof=1)), "train_acc": float(tr.mean()), "seconds": float(sec.mean()), "diverged": dv, "lr": cfg["lr"], "weight_decay": cfg["weight_decay"]}
            L.append(f"| {a} | {ln} | {t.mean():.2f} +- {t.std(ddof=1):.2f} | {tr.mean():.2f} | {sec.mean():.0f} | {dv} | {cfg['val_acc']:.2f} / {cfg['median_val_acc']:.2f} |")
    t30, f30, t100, f100 = cell("absmean", 30), cell("fp", 30), cell("absmean", 100), cell("fp", 100)
    c1 = combo([t100, f100], [1, -1]); c2 = combo([t100, f100, t30, f30], [1, -1, -1, 1]); d30 = combo([t30, f30], [1, -1])
    adj = holm(np.array([c1["p_tost"], c2["p_tost"]]))
    gain_fp = combo([f100, f30], [1, -1]); gain_t = combo([t100, t30], [1, -1])
    rows = [("C1 Delta_100 (ternary - dense, 100 epochs)", c1, adj[0], True), ("C2 D = Delta_100 - Delta_30", c2, adj[1], True), ("Delta_30 (ternary - dense, 30 epochs; exploratory)", d30, None, False),
            ("Gain dense 30 -> 100 epochs (exploratory)", gain_fp, None, False), ("Gain ternary 30 -> 100 epochs (exploratory)", gain_t, None, False)]
    L += ["", "Contrasts (pp)", "", "| Contrast | Estimate [95% CI] | 90% CI | TOST p | p (Holm) | Inside +-1 pp? |", "|---|---|---|---|---|---|"]
    for name, r, ph, conf in rows:
        eq = bool(r["ci90"][0] > -MARGIN and r["ci90"][1] < MARGIN)
        shown = bool(ph is not None and ph < 0.05)
        key = name.split(" ")[0] if conf else name
        out["contrasts"][name] = {"est": r["est"], "ci95": r["ci95"], "ci90": r["ci90"], "p_tost": r["p_tost"], "p_holm": None if ph is None else float(ph), "shown": shown if conf else None, "inside_1pp_90ci": eq}
        L.append(f"| {name} | {r['est']:+.2f} [{r['ci95'][0]:+.2f}, {r['ci95'][1]:+.2f}] | [{r['ci90'][0]:+.2f}, {r['ci90'][1]:+.2f}] | {r['p_tost']:.4g} | {'%.4g' % ph if ph is not None else '(exploratory)'} | {'yes' if eq else 'no'} |")
    h1 = bool(adj[0] < 0.05 and adj[1] < 0.05)
    out["h1"] = h1
    L += ["", "H1 (C1 and C2 both shown, Holm over 2): " + ("**supported**" if h1 else "**not supported**")]
    (RES / "summary.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    (RES / "summary.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
