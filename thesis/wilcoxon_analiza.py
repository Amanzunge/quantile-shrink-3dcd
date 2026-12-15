"""
wilcoxon_analiza.py - Statisticka provera hipoteza H2a, H2b i H3 (konacni Obrazac 1, 12. 12. 2026;
disertacija 4.6, unos 14. 12. 2026).

Predlozena metoda (quantile_shrink) poredi se sa drugim pravilima u svakoj od 22 kombinacije
modela i skupa podataka. Jedinica poredjenja je kombinacija (srednja vrednost po test sceni),
a ne tacka ni kvadar, jer susedne tacke nisu nezavisne. Koristi se Wilcoxonov test za uparene
uzorke (Demsar 2006, [63] u disertaciji), nivo znacajnosti 0,05.

  H2a  stopa laznih alarma (FPR) nize od svakog od pet pravila sa globalnim pragom:
       jednostrani test, razlike d = FPR_metoda - FPR_pravilo, alternativa: medijana d < 0.
  H2b  F1 nije niza za vise od delta = 0,002 (neinferiornost):
       jednostrani test nad d = F1_metoda - F1_pravilo + delta, alternativa: medijana d > 0.
  H3   isto kao H2a i H2b, naspram cisto lokalne procene (varijanta bez skupljanja, "quantile")
       i, dopunski, naspram Otsu-ovog praga po kvadru.
  H4   bez testa: po modelu i po skupu broji se da li su efekti H2a i H2b naspram jedinstvenog
       praga (f1_optimal) prisutni u vecini kombinacija.

Brojanje po kombinacijama: F1 je jednaka kada je |razlika| < delta; FPR je jednaka kada su
vrednosti iste na pet decimala (kako su sacuvane u CSV-u).

Ulazi (vec izracunati, folder thesis/fpr/):
  fpr_po_pravilima.csv   (fpr_analiza.py)  test_mean_fpr i test_mean_f1 za 7 pravila
  h3_po_pravilima.csv    (h3_analiza.py)   FPR i F1 za quantile_shrink, otsu_cube i quantile
Izlazi (folder thesis/fpr/):
  wilcoxon_poredjenja.csv   jedan red po poredjenju: hipoteza, pravilo, brojevi, statistika, p
  wilcoxon_h4.csv           H4: ishodi naspram f1_optimal po modelu i po skupu
  wilcoxon_sazetak.txt      sazetak za poglavlje 6

Pokretanje (iz korena repozitorijuma):  python thesis/wilcoxon_analiza.py
"""

import os
import csv
from collections import defaultdict

import numpy as np
from scipy.stats import wilcoxon

HERE = os.path.dirname(os.path.abspath(__file__))
FPR_DIR = os.path.join(HERE, "fpr")

DELTA = 0.002
ALPHA = 0.05
OURS = "quantile_shrink"
GLOBAL_RULES = ["fixed_05", "f1_optimal", "temperature_scaling", "platt", "isotonic"]
NAMES = {
    "fixed_05": "fiksni prag 0,5",
    "f1_optimal": "jedinstveni prag (validacija)",
    "temperature_scaling": "temperaturno skaliranje",
    "platt": "Platt-ovo skaliranje",
    "isotonic": "izotonicna regresija",
    "quantile": "cisto lokalna procena (bez skupljanja)",
    "otsu_cube": "Otsu-ov prag po kvadru",
}


def read_csv(name):
    with open(os.path.join(FPR_DIR, name), encoding="utf-8") as f:
        return list(csv.DictReader(f))


def load():
    """Vraca dict: (dataset, model) -> {pravilo: (fpr, f1)}."""
    data = defaultdict(dict)
    for r in read_csv("fpr_po_pravilima.csv"):
        data[(r["dataset"], r["model"])][r["method"]] = (float(r["test_mean_fpr"]), float(r["test_mean_f1"]))
    for r in read_csv("h3_po_pravilima.csv"):
        key = (r["dataset"], r["model"])
        for rule in ("otsu_cube", "quantile"):
            data[key][rule] = (float(r["fpr_" + rule]), float(r["f1_" + rule]))
        # provera: quantile_shrink mora biti isti u oba fajla
        fq, f1q = float(r["fpr_quantile_shrink"]), float(r["f1_quantile_shrink"])
        f0, f10 = data[key][OURS]
        if abs(fq - f0) > 1e-4 or abs(f1q - f10) > 1e-3:
            raise SystemExit(f"neslaganje quantile_shrink za {key}: {fq} / {f0}, {f1q} / {f10}")
    keys = sorted(data)
    if len(keys) != 22:
        raise SystemExit(f"ocekivane 22 kombinacije, nadjeno {len(keys)}")
    return data, keys


def one_sided(d, alternative):
    """Wilcoxonov test za uparene uzorke; nule se izostavljaju (podrazumevano u scipy)."""
    d = np.asarray(d, dtype=float)
    if np.all(np.isclose(d, 0.0)):
        return float("nan"), 1.0
    res = wilcoxon(d, alternative=alternative)
    return float(res.statistic), float(res.pvalue)


def compare(data, keys, rule, hypothesis):
    fpr_d = [round(data[k][OURS][0] - data[k][rule][0], 5) for k in keys]
    f1_d = [data[k][OURS][1] - data[k][rule][1] for k in keys]
    fpr_lower = sum(d < 0 for d in fpr_d)
    fpr_higher = sum(d > 0 for d in fpr_d)
    fpr_same = len(keys) - fpr_lower - fpr_higher
    f1_better = sum(d >= DELTA for d in f1_d)
    f1_equal = sum(abs(d) < DELTA for d in f1_d)
    f1_worse = sum(d <= -DELTA for d in f1_d)
    both = sum(a < 0 and b > -DELTA for a, b in zip(fpr_d, f1_d))
    w_fpr, p_fpr = one_sided(fpr_d, "less")
    w_f1, p_f1 = one_sided([d + DELTA for d in f1_d], "greater")
    n = len(keys)
    return {
        "hipoteza": hypothesis, "pravilo": rule, "naziv": NAMES[rule], "n": n,
        "fpr_niza": fpr_lower, "fpr_ista": fpr_same, "fpr_visa": fpr_higher,
        "fpr_medijana_razlike": round(float(np.median(fpr_d)), 5),
        "fpr_W": w_fpr, "fpr_p": round(p_fpr, 5),
        "fpr_vecina": fpr_lower > n / 2, "fpr_znacajno": p_fpr < ALPHA,
        "f1_bolja": f1_better, "f1_jednaka": f1_equal, "f1_losija": f1_worse,
        "f1_medijana_razlike": round(float(np.median(f1_d)), 5),
        "f1_W": w_f1, "f1_p": round(p_f1, 5),
        "f1_vecina": (f1_better + f1_equal) > n / 2, "f1_znacajno": p_f1 < ALPHA,
        "oba_uslova": both,
    }


def h4(data, keys):
    rows = []
    for field, idx in (("model", 1), ("skup", 0)):
        for g in sorted({k[idx] for k in keys}):
            ks = [k for k in keys if k[idx] == g]
            lower = sum(data[k][OURS][0] < data[k]["f1_optimal"][0] for k in ks)
            noninf = sum(data[k][OURS][1] - data[k]["f1_optimal"][1] > -DELTA for k in ks)
            rows.append({"po": field, "grupa": g, "kombinacija": len(ks),
                         "fpr_niza": lower, "f1_nije_niza": noninf,
                         "h2a_vecina": lower > len(ks) / 2, "h2b_vecina": noninf > len(ks) / 2})
    return rows


def write_csv(name, rows):
    with open(os.path.join(FPR_DIR, name), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def main():
    data, keys = load()
    rows = [compare(data, keys, r, "H2a/H2b") for r in GLOBAL_RULES]
    rows += [compare(data, keys, "quantile", "H3"), compare(data, keys, "otsu_cube", "H3 (dopunski)")]
    write_csv("wilcoxon_poredjenja.csv", rows)
    h4rows = h4(data, keys)
    write_csv("wilcoxon_h4.csv", h4rows)

    L = [f"Wilcoxonov test za uparene uzorke po 22 kombinacije (wilcoxon_analiza.py); delta = {DELTA}, nivo {ALPHA}.",
         "FPR: jednostrani test (metoda nize). F1: jednostrani test neinferiornosti (razlika + delta > 0).", ""]
    for r in rows:
        L.append(f"{r['hipoteza']:14s} naspram {r['naziv']}:")
        L.append(f"   FPR niza {r['fpr_niza']}, ista {r['fpr_ista']}, visa {r['fpr_visa']} | p = {r['fpr_p']:.4f}"
                 f" -> vecina {'da' if r['fpr_vecina'] else 'ne'}, znacajno {'da' if r['fpr_znacajno'] else 'ne'}")
        L.append(f"   F1 bolja {r['f1_bolja']}, jednaka {r['f1_jednaka']}, losija {r['f1_losija']} | p = {r['f1_p']:.4f}"
                 f" -> vecina {'da' if r['f1_vecina'] else 'ne'}, znacajno {'da' if r['f1_znacajno'] else 'ne'}")
        L.append(f"   oba uslova istovremeno: {r['oba_uslova']} od {r['n']}")
    L.append("")
    L.append("H4 (bez testa), naspram jedinstvenog praga: broj kombinacija sa nizom FPR / F1 koja nije niza za vise od delta")
    for r in h4rows:
        L.append(f"   {r['po']:5s} {r['grupa']:22s} {r['fpr_niza']}/{r['kombinacija']}  {r['f1_nije_niza']}/{r['kombinacija']}")
    for field in ("model", "skup"):
        g = [r for r in h4rows if r["po"] == field]
        L.append(f"   vecina po {field}: H2a u {sum(r['h2a_vecina'] for r in g)} od {len(g)}, H2b u {sum(r['h2b_vecina'] for r in g)} od {len(g)}")
    txt = "\n".join(L) + "\n"
    with open(os.path.join(FPR_DIR, "wilcoxon_sazetak.txt"), "w", encoding="utf-8") as f:
        f.write(txt)
    print(txt)


if __name__ == "__main__":
    main()
