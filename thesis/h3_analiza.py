"""
h3_analiza.py - Provera hipoteze H3 (konacni Obrazac 1, 9. 12. 2026).

H3: Kombinovanje lokalne procene i procene na nivou cele scene daje nizu stopu
laznih alarma uz F1 meru koja nije niza od one dobijene lokalnom procenom, pri
cemu je razlika najveca u podcelinama sa malim brojem tacaka.

Predlozena metoda (quantile_shrink) poredi se sa dva lokalna pravila:
  otsu_cube  Otsu-ov prag po kvadru (poznata metoda koja lokalno odredjuje prag)
  quantile   ista metoda bez skupljanja ka sceni (kvadar sa manje od MIN_NC tacaka
             u referentnom uzorku dobija jedinstveni prag podesen na validaciji)

Sva pravila se rekonstruisu ISTIM kodom kao u radu (paper_stats.py, calibrate_v2.py)
i proveravaju prema F1 po sceni sacuvanoj u kalibracionim JSON fajlovima.
Velicina referentnog uzorka kvadra je broj njegovih tacaka sa izlaznom procenom
<= 0,5 (n_nc u calibrate_v2.precompute_scene), bez upotrebe oznaka.

Izlazi (folder thesis/fpr/):
  h3_po_pravilima.csv   test: srednja FPR i srednja F1 po sceni za tri pravila, 22 kombinacije
  h3_po_kvadrima.csv    test kvadri: n_nc, broj nepromenjenih tacaka, FP za tri pravila
  h3_po_velicini.csv    test: objedinjena FPR po grupama kvadara prema n_nc, po kombinaciji

Pokretanje (lokalno, CPU, iz korena repozitorijuma):  python thesis/h3_analiza.py
"""

import os
import sys
import csv
import json

sys.dont_write_bytecode = True

import numpy as np
import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
THRESHOLD = os.path.abspath(os.path.join(HERE, ".."))
OUT_DIR = os.path.join(HERE, "fpr")
sys.path.insert(0, os.path.join(THRESHOLD, "src"))
os.chdir(THRESHOLD)

from paper_stats import load_scenes, load_artefacts, build_ctx, build_masks, VERIFY_TOL
from calibrate_v2 import ALPHA_GRID, precompute_scene, tau_quantile

CONFIGS = ["configs/urb3dcd_v2_ld.yaml", "configs/urb3dcd_v2_ms.yaml",
           "configs/hkcd.yaml", "configs/indoorcd.yaml"]
OURS, OTSU, QUANT = "quantile_shrink", "otsu_cube", "quantile"
RULES = [OURS, OTSU, QUANT]
# Grupe kvadara prema velicini referentnog uzorka n_nc (granica 10 = MIN_NC iz rada).
BINS = [(0, 10), (10, 100), (100, 1000), (1000, 10000), (10000, None)]
BIN_NAMES = ["<10", "10-99", "100-999", "1000-9999", ">=10000"]
MIN_CUBES_BIN = 5        # grupa se uzima u obzir ako ima bar ovoliko kvadara
MIN_NEG_BIN = 100        # i bar ovoliko stvarno nepromenjenih tacaka


def rnd(x, n=5):
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return ""
    return round(float(x), n)


def fpr_of(fp, tn):
    den = fp + tn
    return fp / den if den > 0 else float("nan")


def f1_of(tp, fp, fn):
    den = 2 * tp + fp + fn
    return 2 * tp / den if den > 0 else 0.0


def split_map(cfg):
    splits = json.load(open(cfg["splits_file"]))
    out = {}
    for split in ["train", "val", "test"]:
        for rel in splits.get(split, []):
            out[rel.split("/")[-1]] = split
    return out


def process_model(dataset, model, split_of):
    val, test = load_scenes(os.path.join("predictions", dataset, model), split_of)
    art = load_artefacts(dataset, model)
    ctx = build_ctx(art, val, test)
    q = json.load(open(os.path.join("calibration_v2", dataset, model, QUANT + ".json")))
    fpq = q["fitted_params"]
    ai = int(np.argmin(np.abs(ALPHA_GRID - float(fpq["alpha"]))))
    assert abs(ALPHA_GRID[ai] - float(fpq["alpha"])) < 1e-9
    c_q, fb = float(fpq["c"]), float(fpq["fallback_tau"])

    scene_rows = {m: [] for m in RULES}
    cube_rows = []
    max_diff = 0.0
    for rec in test:
        pre = precompute_scene(rec)
        assert np.array_equal(pre["inv"], ctx["inv"][rec["scene"]])
        tau_q = tau_quantile(pre, c_q, ai, fb)
        masks = build_masks(rec, ctx)
        masks[QUANT] = rec["scores"] > tau_q[pre["inv"]]
        is_pos = rec["labels"] == 1
        is_neg = ~is_pos
        n_pos, n_neg = int(is_pos.sum()), int(is_neg.sum())
        for m in RULES:
            tp = int(np.sum(masks[m] & is_pos))
            fp = int(np.sum(masks[m] & is_neg))
            scene_rows[m].append((tp, fp, n_pos - tp, n_neg - fp))
            stored = (q if m == QUANT else art[m])["per_scene"][rec["scene"]]["f1"]
            max_diff = max(max_diff, abs(f1_of(tp, fp, n_pos - tp) - stored))

        inv = pre["inv"]
        K = len(tau_q)
        neg_c = np.bincount(inv, weights=is_neg, minlength=K).astype(np.int64)
        fp_c = {m: np.bincount(inv, weights=(masks[m] & is_neg), minlength=K).astype(np.int64) for m in RULES}
        for ci in range(K):
            cube_rows.append({
                "dataset": dataset, "model": model, "scene": rec["scene"], "cube": ci,
                "n_nc": int(pre["n_nc"][ci]), "n_neg": int(neg_c[ci]),
                "fp_quantile_shrink": int(fp_c[OURS][ci]), "fp_otsu_cube": int(fp_c[OTSU][ci]),
                "fp_quantile": int(fp_c[QUANT][ci]),
            })
        del masks

    assert max_diff <= VERIFY_TOL, "%s/%s: odstupanje F1 %.5f" % (dataset, model, max_diff)
    print("  %-20s provereno (najvece odstupanje F1 po sceni %.5f)" % (model, max_diff), flush=True)

    rule_row = {"dataset": dataset, "model": model}
    for m in RULES:
        rule_row["fpr_" + m] = rnd(np.nanmean([fpr_of(fp, tn) for _, fp, _, tn in scene_rows[m]]))
        rule_row["f1_" + m] = rnd(np.mean([f1_of(tp, fp, fn) for tp, fp, fn, _ in scene_rows[m]]), 4)

    # Objedinjena FPR po grupama velicine referentnog uzorka.
    nnc = np.array([c["n_nc"] for c in cube_rows])
    neg = np.array([c["n_neg"] for c in cube_rows])
    fps = {m: np.array([c["fp_" + m] for c in cube_rows]) for m in RULES}
    bin_rows = []
    for (lo, hi), name in zip(BINS, BIN_NAMES):
        sel = (nnc >= lo) & ((nnc < hi) if hi is not None else True)
        row = {"dataset": dataset, "model": model, "grupa_n_nc": name,
               "n_kvadara": int(sel.sum()), "n_neg": int(neg[sel].sum())}
        for m in RULES:
            row["fpr_" + m] = rnd(fpr_of(fps[m][sel].sum(), neg[sel].sum() - fps[m][sel].sum()))
        ok = sel.sum() >= MIN_CUBES_BIN and neg[sel].sum() >= MIN_NEG_BIN
        row["uzima_se"] = int(ok)
        for m in [OTSU, QUANT]:
            row["razlika_" + m] = rnd(row["fpr_" + m] - row["fpr_" + OURS]) if ok else ""
        bin_rows.append(row)
    return rule_row, cube_rows, bin_rows


def write_csv(path, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        for row in rows:
            w.writerow(row)


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    rules, cubes, bins = [], [], []
    for config in CONFIGS:
        cfg = yaml.safe_load(open(config))
        dataset = cfg["dataset_name"]
        split_of = split_map(cfg)
        root = os.path.join("predictions", dataset)
        models = sorted(m for m in os.listdir(root) if os.path.isdir(os.path.join(root, m)))
        print("\n== %s ==" % dataset, flush=True)
        for model in models:
            rr, cr, br = process_model(dataset, model, split_of)
            rules.append(rr)
            cubes.extend(cr)
            bins.extend(br)
    write_csv(os.path.join(OUT_DIR, "h3_po_pravilima.csv"), rules)
    write_csv(os.path.join(OUT_DIR, "h3_po_kvadrima.csv"), cubes)
    write_csv(os.path.join(OUT_DIR, "h3_po_velicini.csv"), bins)
    print("\nZapisano u %s: %d kombinacija, %d kvadara" % (OUT_DIR, len(rules), len(cubes)))


if __name__ == "__main__":
    main()
