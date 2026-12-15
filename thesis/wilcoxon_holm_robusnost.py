"""
wilcoxon_holm_robusnost.py - dopuna statisticke provere (15. 12. 2026), bez novih eksperimenata.

1. Holm-ova korekcija za visestruka poredjenja: H2a (FPR, 5 pravila), H2b (F1, 5 pravila),
   H3 FPR i H3 F1 (po 2 pravila: cisto lokalna procena i Otsu po kvadru).
2. Provera osetljivosti na zavisnost kombinacija: test i Holm-ova korekcija ponavljaju se
   kada se izostavi jedan model (6 puta) ili jedan skup podataka (4 puta), pa se proverava
   da li se odluka (p < 0,05 posle korekcije) menja.
Testovi su isti kao u wilcoxon_analiza.py: FPR jednostrano (razlika metoda - pravilo < 0),
F1 jednostrano nad razlikom uvecanom za delta (F1_metoda - F1_pravilo + delta > 0).
Ulazi: fpr/fpr_po_pravilima.csv, fpr/h3_po_pravilima.csv. Izlazi: fpr/wilcoxon_holm.csv,
fpr/wilcoxon_robusnost.csv, fpr/wilcoxon_holm_sazetak.txt.
Pokretanje (iz korena repozitorijuma):  python thesis/wilcoxon_holm_robusnost.py
"""
import csv, os
import numpy as np
from scipy.stats import wilcoxon
import wilcoxon_analiza as wa

FPR_DIR = wa.FPR_DIR
DELTA, ALPHA, OURS = wa.DELTA, wa.ALPHA, wa.OURS
GRUPE = [("H2a", "fpr", wa.GLOBAL_RULES), ("H2b", "f1", wa.GLOBAL_RULES),
         ("H3 FPR", "fpr", ["quantile", "otsu_cube"]), ("H3 F1", "f1", ["quantile", "otsu_cube"])]


def p_test(data, keys, rule, mera):
    if mera == "fpr":
        d = [round(data[k][OURS][0] - data[k][rule][0], 5) for k in keys]
        return wa.one_sided(d, "less")[1]
    d = [data[k][OURS][1] - data[k][rule][1] + DELTA for k in keys]
    return wa.one_sided(d, "greater")[1]


def holm(ps):
    n = len(ps); red = sorted(range(n), key=lambda i: ps[i]); out = [0.0] * n; tek = 0.0
    for r, i in enumerate(red):
        tek = max(tek, min(1.0, (n - r) * ps[i])); out[i] = tek
    return out


def odluke(data, keys):
    res = {}
    for g, mera, pravila in GRUPE:
        ps = [p_test(data, keys, p, mera) for p in pravila]
        for p, raw, adj in zip(pravila, ps, holm(ps)):
            res[(g, p)] = (raw, adj)
    return res


data, keys = wa.load()
pun = odluke(data, keys)
with open(os.path.join(FPR_DIR, "wilcoxon_holm.csv"), "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f); w.writerow(["grupa", "pravilo", "p", "p_holm", "znacajno_holm"])
    for (g, p), (raw, adj) in pun.items():
        w.writerow([g, p, round(raw, 5), round(adj, 5), adj < ALPHA])

L = ["Holm-ova korekcija (22 kombinacije):"]
for (g, p), (raw, adj) in pun.items():
    L.append(f"  {g:7s} {wa.NAMES[p]:40s} p = {raw:.5f}  p_Holm = {adj:.5f}  {'znacajno' if adj < ALPHA else 'nije'}")

rob = []
izost = [("model", m) for m in sorted({k[1] for k in keys})] + [("skup", s) for s in sorted({k[0] for k in keys})]
for vrsta, x in izost:
    ks = [k for k in keys if (k[1] if vrsta == "model" else k[0]) != x]
    od = odluke(data, ks)
    for (g, p), (raw, adj) in od.items():
        rob.append({"izostavljen": vrsta, "vrednost": x, "n": len(ks), "grupa": g, "pravilo": p,
                    "p_holm": round(adj, 5), "znacajno": adj < ALPHA,
                    "isto_kao_pun": (adj < ALPHA) == (pun[(g, p)][1] < ALPHA)})
with open(os.path.join(FPR_DIR, "wilcoxon_robusnost.csv"), "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=list(rob[0])); w.writeheader(); w.writerows(rob)

L.append("")
L.append("Izostavljanje jednog modela ili skupa (10 smanjenih skupova kombinacija): odluka posle Holm-a")
for (g, p) in pun:
    r = [x for x in rob if x["grupa"] == g and x["pravilo"] == p]
    prom = [f"{x['izostavljen']} {x['vrednost']} (p_Holm {x['p_holm']:.4f})" for x in r if not x["isto_kao_pun"]]
    najv = max(x["p_holm"] for x in r)
    L.append(f"  {g:7s} {wa.NAMES[p]:40s} pun: {'znac.' if pun[(g,p)][1] < ALPHA else 'nije'}; "
             f"najveci p_Holm {najv:.4f}; menja se u: {', '.join(prom) if prom else 'nijednom'}")
txt = "\n".join(L) + "\n"
open(os.path.join(FPR_DIR, "wilcoxon_holm_sazetak.txt"), "w", encoding="utf-8").write(txt)
print(txt)
