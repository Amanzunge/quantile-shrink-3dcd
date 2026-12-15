"""
fpr_analiza.py - Stopa laznih alarma (FPR = FP / (FP + TN)) za disertaciju.

Racuna FPR iz zamrznutih predikcija projekta Threshold, bez ikakvog novog
obucavanja i bez izmena u folderu Threshold (samo cita i uvozi njegov kod).

Pravila odlucivanja se rekonstruisu ISTIM kodom kao u radu (paper_stats.py:
load_artefacts, build_ctx, build_masks) i pre upotrebe se proveravaju prema
F1 po sceni sacuvanoj u kalibracionim JSON fajlovima (tolerancija 3e-3).

Izlazi (folder thesis/fpr/):
  fpr_po_pravilima.csv   FPR (srednja po sceni i objedinjena) i F1 za svih 7 pravila,
                         val i test, svih 22 kombinacija model-skup
  fpr_po_kvadrima.csv    test kvadri: broj tacaka, FP i TN pri pragu podesenom na
                         validaciji (f1_optimal), pri 0,5 i pri quantile-shrink
  h1_heterogenost.csv    H1: raspodela FPR po kvadru pri pragu podesenom na validaciji,
                         hi-kvadrat test homogenosti po sceni i Cramerov V
  h2a_poredjenje.csv     H2a: FPR quantile-shrink naspram praga podesenog na validaciji,
                         uparen bootstrap po kvadrima unutar scena, Wilcoxon preko 22

Pokretanje (lokalno, CPU, iz korena repozitorijuma):  python thesis/fpr_analiza.py
"""

import os
import sys
import csv
import json

# Ne pisati __pycache__ u folder Threshold (on se samo cita).
sys.dont_write_bytecode = True

import numpy as np
import yaml
from scipy.stats import chi2_contingency, wilcoxon

# Putanje: ovaj fajl je u thesis/, kod rada je u src/ istog repozitorijuma.
HERE = os.path.dirname(os.path.abspath(__file__))
THRESHOLD = os.path.abspath(os.path.join(HERE, ".."))
OUT_DIR = os.path.join(HERE, "fpr")
sys.path.insert(0, os.path.join(THRESHOLD, "src"))

# Kod rada koristi relativne putanje (predictions/, calibration/, configs/).
os.chdir(THRESHOLD)

from paper_stats import load_scenes, load_artefacts, build_ctx, build_masks, METHODS, VERIFY_TOL

CONFIGS = ["configs/urb3dcd_v2_ld.yaml", "configs/urb3dcd_v2_ms.yaml",
           "configs/hkcd.yaml", "configs/indoorcd.yaml"]

GLOBAL = "f1_optimal"          # jedinstveni prag = prag podesen na validaciji
OURS = "quantile_shrink"       # predlozena metoda
B_BOOT = 10000                 # broj bootstrap uzoraka, isto kao u radu
SEED = 42                      # seme projekta
MIN_NEG = 100                  # kvadar ulazi u opis raspodele FPR ako ima bar ovoliko nepromenjenih tacaka


def rnd(x, n=4):
    """Zaokruzivanje za CSV; prazno polje za nedefinisanu vrednost."""
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return ""
    return round(float(x), n)


def fpr_of(fp, tn):
    """Stopa laznih alarma; nedefinisana (nan) kad nema nepromenjenih tacaka."""
    den = fp + tn
    return fp / den if den > 0 else float("nan")


def f1_of(tp, fp, fn):
    """F1 klase promene iz brojeva, ista konvencija kao u radu."""
    den = 2 * tp + fp + fn
    return 2 * tp / den if den > 0 else 0.0


def split_map(cfg):
    """Ime scene -> train/val/test, iz zamrznutog splits.json."""
    splits = json.load(open(cfg["splits_file"]))
    split_of = {}
    for split in ["train", "val", "test"]:
        for rel in splits.get(split, []):
            split_of[rel.split("/")[-1]] = split
    return split_of


def bootstrap_fpr(cubes_a, cubes_b, n_boot, seed):
    """Uparen bootstrap razlike srednjeg FPR po sceni (a - b).
    cubes_x je lista po test scenama nizova (K, 2) sa FP i TN po kvadru.
    Kvadri se uzorkuju sa vracanjem unutar scene, isti izbor za oba pravila."""
    rng = np.random.default_rng(seed)
    n_scenes = len(cubes_a)
    fpr_a = np.full((n_scenes, n_boot), np.nan)
    fpr_b = np.full((n_scenes, n_boot), np.nan)
    for si in range(n_scenes):
        n_cubes = cubes_a[si].shape[0]
        idx = rng.integers(0, n_cubes, size=(n_boot, n_cubes))   # zajednicki izbor = uparen test
        sum_a = cubes_a[si][idx].sum(axis=1)                       # (B, 2): FP, TN
        sum_b = cubes_b[si][idx].sum(axis=1)
        den = sum_a[:, 0] + sum_a[:, 1]                            # broj nepromenjenih, isti za oba
        ok = den > 0
        fpr_a[si, ok] = sum_a[ok, 0] / den[ok]
        fpr_b[si, ok] = sum_b[ok, 0] / den[ok]
    delta = np.nanmean(fpr_a, axis=0) - np.nanmean(fpr_b, axis=0)
    delta = delta[~np.isnan(delta)]
    ci_lo, ci_hi = np.percentile(delta, [2.5, 97.5])
    # Dvostrana p-vrednost po znaku, sa uobicajenom +1 korekcijom.
    p_lo = (1 + np.sum(delta <= 0.0)) / (len(delta) + 1)
    p_hi = (1 + np.sum(delta >= 0.0)) / (len(delta) + 1)
    return float(ci_lo), float(ci_hi), float(min(2.0 * min(p_lo, p_hi), 1.0))


def process_model(dataset, model, split_of):
    """Jedna kombinacija model-skup: rekonstruise pravila, proverava F1,
    vraca redove za sve izlazne tabele."""
    val, test = load_scenes(os.path.join("predictions", dataset, model), split_of)
    art = load_artefacts(dataset, model)
    ctx = build_ctx(art, val, test)

    scene_rows = {m: [] for m in METHODS}      # po sceni: (split, tp, fp, fn, tn)
    cube_rows = []                              # test kvadri za fpr_po_kvadrima.csv
    cubes_fp_tn = {GLOBAL: [], OURS: []}        # po test sceni: niz (K, 2) FP, TN
    h1_scene = []                               # po test sceni: hi-kvadrat i Cramerov V
    max_diff = 0.0

    for rec, split in [(r, "val") for r in val] + [(r, "test") for r in test]:
        masks = build_masks(rec, ctx)
        is_pos = rec["labels"] == 1
        is_neg = ~is_pos
        n_pos = int(is_pos.sum())
        n_neg = int(is_neg.sum())

        for m in METHODS:
            mask = masks[m]
            tp = int(np.sum(mask & is_pos))
            fp = int(np.sum(mask & is_neg))
            fn = n_pos - tp
            tn = n_neg - fp
            scene_rows[m].append((split, tp, fp, fn, tn))
            # Provera: rekonstruisano pravilo mora dati F1 sacuvanu u JSON-u.
            diff = abs(f1_of(tp, fp, fn) - art[m]["per_scene"][rec["scene"]]["f1"])
            max_diff = max(max_diff, diff)

        if split != "test":
            continue

        # Brojevi po kvadru za test scenu.
        inv = ctx["inv"][rec["scene"]]
        n_cubes = len(ctx["tau_qs"][rec["scene"]])
        pts_c = np.bincount(inv, minlength=n_cubes)
        neg_c = np.bincount(inv, weights=is_neg, minlength=n_cubes).astype(np.int64)
        pos_c = pts_c - neg_c
        fp_c = {}
        for m in [GLOBAL, "fixed_05", OURS]:
            fp_c[m] = np.bincount(inv, weights=(masks[m] & is_neg), minlength=n_cubes).astype(np.int64)
        for m in [GLOBAL, OURS]:
            cubes_fp_tn[m].append(np.stack([fp_c[m], neg_c - fp_c[m]], axis=1))

        for ci in range(n_cubes):
            cube_rows.append({
                "dataset": dataset, "model": model, "scene": rec["scene"], "cube": ci,
                "n_pts": int(pts_c[ci]), "n_neg": int(neg_c[ci]), "n_pos": int(pos_c[ci]),
                "fp_f1_optimal": int(fp_c[GLOBAL][ci]), "fp_fixed_05": int(fp_c["fixed_05"][ci]),
                "fp_quantile_shrink": int(fp_c[OURS][ci]),
                "tau_f1_optimal": rnd(ctx["tau_f1opt"]),
                "tau_quantile_shrink": rnd(ctx["tau_qs"][rec["scene"]][ci]),
            })

        # H1, hi-kvadrat test homogenosti: tabela 2 x K (FP, TN po kvadru) pri jedinstvenom pragu.
        keep = neg_c > 0
        fp_k = fp_c[GLOBAL][keep]
        tn_k = neg_c[keep] - fp_k
        if keep.sum() >= 2 and fp_k.sum() > 0 and tn_k.sum() > 0:
            table = np.stack([fp_k, tn_k])
            table = table[:, table.sum(axis=0) > 0]
            chi2, p, dof, _ = chi2_contingency(table, correction=False)
            cramer_v = np.sqrt(chi2 / table.sum())     # za tabelu 2 x K: V = sqrt(chi2 / N)
            h1_scene.append((p, cramer_v))
        del masks

    assert max_diff <= VERIFY_TOL, "%s/%s: odstupanje F1 od sacuvanih JSON-a %.5f" % (dataset, model, max_diff)
    print("  %-20s provereno (najvece odstupanje F1 po sceni %.5f)" % (model, max_diff), flush=True)

    # --- fpr_po_pravilima.csv ---
    rule_rows = []
    for m in METHODS:
        row = {"dataset": dataset, "model": model, "method": m}
        for split in ["val", "test"]:
            rows = [x for x in scene_rows[m] if x[0] == split]
            fprs = [fpr_of(fp, tn) for _, _, fp, _, tn in rows]
            tot = np.sum([x[1:] for x in rows], axis=0)        # tp, fp, fn, tn zbirno
            row[split + "_mean_fpr"] = rnd(np.nanmean(fprs), 5)
            row[split + "_pool_fpr"] = rnd(fpr_of(tot[1], tot[3]), 5)
            row[split + "_mean_f1"] = rnd(np.mean([f1_of(tp, fp, fn) for _, tp, fp, fn, _ in rows]))
        rule_rows.append(row)

    # --- h1_heterogenost.csv: raspodela FPR po kvadru pri jedinstvenom pragu ---
    cr = [c for c in cube_rows]
    neg = np.array([c["n_neg"] for c in cr])
    pos = np.array([c["n_pos"] for c in cr])
    fpg = np.array([c["fp_f1_optimal"] for c in cr])
    scene_of = np.array([c["scene"] for c in cr])
    use = neg >= MIN_NEG
    cube_fpr = fpg[use] / neg[use]
    # FPR scene kojoj kvadar pripada, da bi se odnos racunao unutar scene.
    scene_fpr = {}
    for s in np.unique(scene_of):
        sel = scene_of == s
        scene_fpr[s] = fpr_of(fpg[sel].sum(), neg[sel].sum() - fpg[sel].sum())
    ratio = np.array([f / scene_fpr[s] if scene_fpr[s] > 0 else np.nan
                      for f, s in zip(cube_fpr, scene_of[use])])
    zero = (pos == 0) & (neg > 0)                     # kvadri bez ijedne stvarne promene
    withc = (pos > 0) & (neg > 0)
    test_rows = [x for x in scene_rows[GLOBAL] if x[0] == "test"]
    tot = np.sum([x[1:] for x in test_rows], axis=0)
    ps = np.array([p for p, _ in h1_scene])
    vs = np.array([v for _, v in h1_scene])
    h1_row = {
        "dataset": dataset, "model": model, "tau_f1_optimal": rnd(ctx["tau_f1opt"]),
        "n_test_scenes": len(test), "n_cubes": len(cr), "n_cubes_eval": int(use.sum()),
        "scene_pool_fpr": rnd(fpr_of(tot[1], tot[3]), 5),
        "cube_fpr_p10": rnd(np.percentile(cube_fpr, 10), 5) if use.any() else "",
        "cube_fpr_p25": rnd(np.percentile(cube_fpr, 25), 5) if use.any() else "",
        "cube_fpr_median": rnd(np.median(cube_fpr), 5) if use.any() else "",
        "cube_fpr_p75": rnd(np.percentile(cube_fpr, 75), 5) if use.any() else "",
        "cube_fpr_p90": rnd(np.percentile(cube_fpr, 90), 5) if use.any() else "",
        "cube_fpr_max": rnd(np.max(cube_fpr), 5) if use.any() else "",
        "share_cubes_over_2x_scene": rnd(np.nanmean(ratio > 2.0)) if use.any() else "",
        "share_cubes_under_half_scene": rnd(np.nanmean(ratio < 0.5)) if use.any() else "",
        "share_cubes_fpr_zero": rnd(np.mean(cube_fpr == 0.0)) if use.any() else "",
        "pool_fpr_zero_change_cubes": rnd(fpr_of(fpg[zero].sum(), neg[zero].sum() - fpg[zero].sum()), 5),
        "pool_fpr_cubes_with_change": rnd(fpr_of(fpg[withc].sum(), neg[withc].sum() - fpg[withc].sum()), 5),
        "n_scenes_chi2": len(h1_scene),
        "share_scenes_chi2_p_lt_005": rnd(np.mean(ps < 0.05)) if len(ps) else "",
        "chi2_p_max": "%.3g" % ps.max() if len(ps) else "",
        "cramer_v_median": rnd(np.median(vs)) if len(vs) else "",
    }

    # --- h2a_poredjenje.csv: FPR quantile-shrink naspram jedinstvenog praga ---
    test_ours = [x for x in scene_rows[OURS] if x[0] == "test"]
    test_glob = [x for x in scene_rows[GLOBAL] if x[0] == "test"]
    fpr_ours = np.nanmean([fpr_of(fp, tn) for _, _, fp, _, tn in test_ours])
    fpr_glob = np.nanmean([fpr_of(fp, tn) for _, _, fp, _, tn in test_glob])
    ci_lo, ci_hi, boot_p = bootstrap_fpr(cubes_fp_tn[OURS], cubes_fp_tn[GLOBAL], B_BOOT, SEED)
    t_o = np.sum([x[1:] for x in test_ours], axis=0)
    t_g = np.sum([x[1:] for x in test_glob], axis=0)
    h2a_row = {
        "dataset": dataset, "model": model,
        "fpr_quantile_shrink": rnd(fpr_ours, 5), "fpr_f1_optimal": rnd(fpr_glob, 5),
        "delta": rnd(fpr_ours - fpr_glob, 5), "boot_ci_lo": rnd(ci_lo, 5), "boot_ci_hi": rnd(ci_hi, 5),
        "boot_p": rnd(boot_p, 6),
        "pool_fpr_quantile_shrink": rnd(fpr_of(t_o[1], t_o[3]), 5),
        "pool_fpr_f1_optimal": rnd(fpr_of(t_g[1], t_g[3]), 5),
        "f1_quantile_shrink": rnd(np.mean([f1_of(tp, fp, fn) for _, tp, fp, fn, _ in test_ours])),
        "f1_f1_optimal": rnd(np.mean([f1_of(tp, fp, fn) for _, tp, fp, fn, _ in test_glob])),
    }
    return rule_rows, cube_rows, h1_row, h2a_row


def write_csv(path, rows):
    """CSV sa zaglavljem iz kljuceva prvog reda."""
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        for row in rows:
            w.writerow(row)


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    rule_rows, cube_rows, h1_rows, h2a_rows = [], [], [], []

    for config in CONFIGS:
        cfg = yaml.safe_load(open(config))
        dataset = cfg["dataset_name"]
        split_of = split_map(cfg)
        pred_root = os.path.join("predictions", dataset)
        models = sorted(m for m in os.listdir(pred_root) if os.path.isdir(os.path.join(pred_root, m)))
        print("\n== %s ==" % dataset, flush=True)
        for model in models:
            rr, cr, h1, h2 = process_model(dataset, model, split_of)
            rule_rows.extend(rr)
            cube_rows.extend(cr)
            h1_rows.append(h1)
            h2a_rows.append(h2)
            print("    FPR test: f1_optimal %.5f  quantile_shrink %.5f  (delta %+.5f, p %.4f)"
                  % (h2["fpr_f1_optimal"], h2["fpr_quantile_shrink"], h2["delta"], h2["boot_p"]), flush=True)

    # Zbirni red preko svih 22 kombinacija (Wilcoxon nad razlikama po kombinaciji).
    deltas = np.array([row["delta"] for row in h2a_rows], dtype=float)
    w_p = float(wilcoxon(deltas).pvalue) if np.count_nonzero(deltas) > 0 else float("nan")
    h2a_rows.append({
        "dataset": "SVE_KOMBINACIJE", "model": "%d kombinacija" % len(deltas),
        "fpr_quantile_shrink": "", "fpr_f1_optimal": "", "delta": rnd(deltas.mean(), 5),
        "boot_ci_lo": "", "boot_ci_hi": "",
        "boot_p": "wilcoxon_p=%.4g; manji FPR %d, veci %d, jednak %d"
                  % (w_p, np.sum(deltas < 0), np.sum(deltas > 0), np.sum(deltas == 0)),
        "pool_fpr_quantile_shrink": "", "pool_fpr_f1_optimal": "",
        "f1_quantile_shrink": "", "f1_f1_optimal": "",
    })

    write_csv(os.path.join(OUT_DIR, "fpr_po_pravilima.csv"), rule_rows)
    write_csv(os.path.join(OUT_DIR, "fpr_po_kvadrima.csv"), cube_rows)
    write_csv(os.path.join(OUT_DIR, "h1_heterogenost.csv"), h1_rows)
    write_csv(os.path.join(OUT_DIR, "h2a_poredjenje.csv"), h2a_rows)
    print("\nZapisano u %s: %d pravila, %d kvadara, %d kombinacija"
          % (OUT_DIR, len(rule_rows), len(cube_rows), len(h1_rows)))
    print("H2a preko %d kombinacija: srednja razlika FPR %+.5f, Wilcoxon p %.4g, manji FPR u %d, veci u %d"
          % (len(deltas), deltas.mean(), w_p, np.sum(deltas < 0), np.sum(deltas > 0)))


if __name__ == "__main__":
    main()
