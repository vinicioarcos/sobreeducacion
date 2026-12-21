# -*- coding: utf-8 -*-
"""
Tablas descriptivas de la versión revisada (R1) del artículo
"Sobreeducación y brechas salariales entre trabajadores con título de educación superior
en Ecuador: evidencia de la ENEMDU 2025".

Genera: Tabla 1, Tabla 2 (kappa), Tablas A2, A3 y A4 y Tabla S1.
Entrada: datos/processed/enemdu_2025_rae_r1.csv (de clean_data_rae_r1.py)
         datos/referencias/esco_isco08_es_v108.tsv (nombres CIUO-08 en español, ESCO v1.0.8)
Salida:  resultados/tablas_python/

Uso: python codigo/python/tablas_rae_r1.py [ruta_al_csv]
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DATA = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "datos" / "processed" / "enemdu_2025_rae_r1.csv"
ESCO = ROOT / "datos" / "referencias" / "esco_isco08_es_v108.tsv"
OUT = ROOT / "resultados" / "tablas_python"
OUT.mkdir(parents=True, exist_ok=True)
SEED, REPS = 20261221, 500


def wmean(x, w):
    ok = x.notna()
    return float(np.average(x[ok], weights=w[ok]))


def wsd(x, w):
    ok = x.notna()
    m = np.average(x[ok], weights=w[ok])
    return float(np.sqrt(np.average((x[ok] - m) ** 2, weights=w[ok])))


def wmedian(x, w):
    ok = x.notna()
    o = np.argsort(x[ok].values)
    xs, ws = x[ok].values[o], w[ok].values[o]
    c = np.cumsum(ws)
    return float(xs[np.searchsorted(c, 0.5 * c[-1])])


def skill_level(code):
    """Nivel de competencias OIT (2012); grandes grupos 0 y 1 por subgrupo."""
    o = int(code); mg, sm = o // 1000, o // 100
    if mg == 0:
        return 4 if sm == 1 else (2 if sm == 2 else 1)
    if mg == 1:
        return 3 if sm == 14 else 4
    return {2: 4, 3: 3, 9: 1}.get(mg, 2)


df = pd.read_csv(DATA, low_memory=False)
S = df[df["Sample_R1"] == 1].copy()
w = S["fexp"]
S["Asalariado"] = S["EmpCat"].isin([1, 2, 3]).astype(int)
W = S[S["WageSample"] == 1]
print(f"Muestra R1: {len(S)}; asalariados con ingreso válido: {len(W)}")

# --- Tabla 1 -------------------------------------------------------------
t1_vars = [
    ("Edad (años)", "Age", 1, True), ("Mujer (%)", "Woman", 100, False),
    ("Título universitario (%)", "University", 100, False), ("Escolaridad (años)", "Schooling", 1, True),
    ("Experiencia potencial (años)", "PotentialExperience", 1, True),
    ("Antigüedad en el empleo (años)", "Experience", 1, True), ("Indígena (%)", "Indigen", 100, False),
    ("Afroecuatoriano (%)", "Black", 100, False), ("Mestizo (%)", "HalfBlood", 100, False),
    ("Nacido en el extranjero (%)", "Foreing", 100, False), ("Área rural (%)", "Rural", 100, False),
    ("Unión libre (%)", "Cohabitation", 100, False), ("Soltero (%)", "Single", 100, False),
    ("Afiliación a seguridad social (%)", "HealthSocialSecurity", 100, False),
    ("Asalariado (%)", "Asalariado", 100, False), ("Capacitación (%)", "training", 100, False),
]
ov = S["Overeducation_Title"] == 1
rows = []
for lab, v, m, sd in t1_vars:
    rows.append([lab, m * wmean(S[v], w), wsd(S[v], w) if sd else np.nan,
                 m * wmean(S.loc[ov, v], w[ov]), m * wmean(S.loc[~ov, v], w[~ov])])
inc, wv = "Income_Real_Dic2025", W["fexp"]
ovw = W["Overeducation_Title"] == 1
rows.append(["Salario mensual real de asalariados (USD dic-2025)", wmean(W[inc], wv), wsd(W[inc], wv),
             wmean(W.loc[ovw, inc], wv[ovw]), wmean(W.loc[~ovw, inc], wv[~ovw])])
rows.append(["Mediana del salario mensual real (USD dic-2025)", wmedian(W[inc], wv), np.nan,
             wmedian(W.loc[ovw, inc], wv[ovw]), wmedian(W.loc[~ovw, inc], wv[~ovw])])
pd.DataFrame(rows, columns=["variable", "media", "de", "sobreeducados", "emparejados"]).to_csv(
    OUT / "T1_descriptivas_R1.csv", index=False)

# --- Tabla 2: kappa de Cohen con factores de expansión -------------------
def kappa_stats(a, b, ww):
    tw = ww.sum()
    p11 = ww[(a == 1) & (b == 1)].sum() / tw; p00 = ww[(a == 0) & (b == 0)].sum() / tw
    pa, pb = ww[a == 1].sum() / tw, ww[b == 1].sum() / tw
    po = p11 + p00; pe = pa * pb + (1 - pa) * (1 - pb)
    pomax = min(pa, pb) + min(1 - pa, 1 - pb)
    k = (po - pe) / (1 - pe); kmax = (pomax - pe) / (1 - pe)
    only_a = ww[(a == 1) & (b == 0)].sum() / tw; only_b = ww[(a == 0) & (b == 1)].sum() / tw
    return po, k, kmax, only_a, only_b

pairs = [("Overeducation_Title", "Overeducation_RM"), ("Overeducation_Title", "Overeducation_Mode"),
         ("Overeducation_RM", "Overeducation_Mode"), ("Overeducation_G13", "Overeducation_RM")]
rng = np.random.default_rng(SEED)
upms = S.groupby("estrato")["upm"].unique()
boot_idx = []
for _ in range(REPS):
    chosen = np.concatenate([rng.choice(u, size=len(u), replace=True) for u in upms])
    boot_idx.append(chosen)
by_upm = {u: g.index.values for u, g in S.groupby("upm")}
krows = []
for a_, b_ in pairs:
    po, k, kmax, oa, ob = kappa_stats(S[a_].values, S[b_].values, w.values)
    ks = []
    for chosen in boot_idx:
        ix = np.concatenate([by_upm[u] for u in chosen])
        sub = S.loc[ix]
        ks.append(kappa_stats(sub[a_].values, sub[b_].values, sub["fexp"].values)[1])
    lo, hi = np.percentile(ks, [2.5, 97.5])
    krows.append([f"{a_} x {b_}", 100 * po, k, lo, hi, kmax, 100 * oa, 100 * ob])
pd.DataFrame(krows, columns=["par", "acuerdo_pct", "kappa", "ic_lo", "ic_hi", "kappa_max",
                             "solo_primera_pct", "solo_segunda_pct"]).to_csv(OUT / "T_kappa_R1.csv", index=False)

# --- Tabla A2: grandes grupos por tipo de título --------------------------
S["g1"] = S["MajorGroup"].astype(int)
tw_u = S.loc[S.University == 1, "fexp"].sum(); tw_t = S.loc[S.University == 0, "fexp"].sum()
a2 = pd.DataFrame({
    "Universitario": S[S.University == 1].groupby("g1")["fexp"].sum() / tw_u * 100,
    "No universitario": S[S.University == 0].groupby("g1")["fexp"].sum() / tw_t * 100,
    "Total": S.groupby("g1")["fexp"].sum() / w.sum() * 100}).round(1)
a2.to_csv(OUT / "T_grandes_grupos_R1.csv")

# --- Tabla A3: escolaridad y moda ocupacional ----------------------------
for col, name in [("Schooling", "T_A3_escolaridad_R1.csv"), ("Schooling_Required_Mode", "T_A3_modas_R1.csv")]:
    t = S.groupby(col).agg(N=("fexp", "size"), w=("fexp", "sum"))
    t["pct"] = 100 * t["w"] / w.sum()
    t.to_csv(OUT / name)

# --- Tabla A4: asalariados y no asalariados -------------------------------
a4_vars = [("Sobreeducación normativa (%)", "Overeducation_Title", 100), ("Sobreeducación RM-Media (%)", "Overeducation_RM", 100),
           ("Sobreeducación RM-Moda (%)", "Overeducation_Mode", 100), ("Edad (años)", "Age", 1), ("Mujer (%)", "Woman", 100),
           ("Título universitario (%)", "University", 100), ("Escolaridad (años)", "Schooling", 1),
           ("Experiencia potencial (años)", "PotentialExperience", 1), ("Antigüedad en el empleo (años)", "Experience", 1),
           ("Área rural (%)", "Rural", 100), ("Afiliación a seguridad social (%)", "HealthSocialSecurity", 100),
           ("Indígena (%)", "Indigen", 100), ("Nacido en el extranjero (%)", "Foreing", 100)]
r4 = []
for lab, v, m in a4_vars:
    g = [m * wmean(S.loc[S.Asalariado == a, v], S.loc[S.Asalariado == a, "fexp"]) for a in (1, 0)]
    r4.append([lab] + g)
pd.DataFrame(r4, columns=["var", "asalariados", "no_asalariados"]).to_csv(OUT / "T_A4_asalariados_R1.csv", index=False)

# --- Tabla S1: correspondencia de ocupaciones -----------------------------
names = dict(l.split("\t") for l in ESCO.read_text(encoding="utf-8").splitlines() if l.strip())
S["occ"] = S["Ocupation"].astype(int).astype(str).str.zfill(4)
s1 = S.groupby("occ").apply(lambda g: pd.Series({
    "N": len(g), "poblacion": g.fexp.sum(),
    "escolaridad_requerida_media": g.Schooling_Required.iloc[0],
    "escolaridad_requerida_moda": g.Schooling_Required_Mode.iloc[0],
    "nivel_celda_RM": g.RM_Fallback_Level.mode().iloc[0],
    "pct_sobre_normativa": 100 * np.average(g.Overeducation_Title, weights=g.fexp),
    "pct_sobre_RM_media": 100 * np.average(g.Overeducation_RM, weights=g.fexp),
    "pct_sobre_RM_moda": 100 * np.average(g.Overeducation_Mode, weights=g.fexp)}), include_groups=False).reset_index()
s1 = s1.rename(columns={"occ": "codigo_CIUO08"})
s1.insert(1, "ocupacion", s1.codigo_CIUO08.map(names).fillna("[código sin equivalente en la CIUO-08 internacional]"))
s1.insert(2, "gran_grupo", s1.codigo_CIUO08.astype(int) // 1000)
s1.insert(3, "subgrupo", s1.codigo_CIUO08.astype(int) // 100)
s1.insert(4, "nivel_competencias_OIT", s1.codigo_CIUO08.map(skill_level))
s1.insert(5, "emparejado_universitario", np.where(s1.nivel_competencias_OIT == 4, "sí", "no"))
s1.insert(6, "emparejado_tecnico", np.where(s1.nivel_competencias_OIT >= 3, "sí", "no"))
s1.to_csv(OUT / "T_S1_correspondencia_ocupaciones_R1.csv", index=False, encoding="utf-8-sig")
print("Tablas escritas en", OUT)
