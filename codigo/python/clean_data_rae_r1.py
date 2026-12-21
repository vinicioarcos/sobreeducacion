"""
clean_data_rae_r1.py
Datos para la primera revisión de RAE (informe del árbitro, 14-nov-2026).

No modifica clean_data.py ni enemdu_2025_cleaned.csv. Parte de ese archivo
(que reproduce la construcción aprobada de variables y las medidas RM) y le
añade, desde la base cruda, las variables que pide el árbitro:

  * Muestra (comentarios 1b y 2e; decisión del investigador, 21-dic-2026):
    ocupados de 22 a 65 años con educación superior (p10a = 8 o 9) y título
    obtenido (p12a = 1).
  * Medida normativa principal según el título (comentarios 1a-1c;
    decisión del investigador, 21-dic-2026), con OIT (2012):
      universitario (p10a = 9): emparejado en subgrupos 11-13, gran grupo 2
        y código 0110; sobreeducado en el resto (incluidos 14, 3-9, 02, 03).
      superior no universitario (p10a = 8): además emparejado en el gran
        grupo 3 y el subgrupo 14.
    Se conservan como sensibilidad la regla 1-3 anterior y la estricta.
  * Categorías de empleo mutuamente excluyentes (comentario 3d), p42:
    1 gobierno, 2 privado, 3 tercerizado, 4 jornalero, 5 patrono,
    6 cuenta propia, 7-9 no remunerado, 10 doméstico.
  * Identificador de persona entre meses (comentario 5b).
  * Cuadrados reescalados (÷100) y experiencia potencial (menores 6 y 9).
  * Medias y modas RM por ocupación y grupo de edad (comentario 4, robustez
    al estilo de Quinn y Rubb, 2006).
"""
import numpy as np
import pandas as pd
from pathlib import Path

base = Path(__file__).resolve().parents[2]
raw_file = base / "datos" / "raw" / "BDDenemdu_personas_2025_anual.csv"
cleaned_file = base / "datos" / "processed" / "enemdu_2025_cleaned.csv"
out_file = base / "datos" / "processed" / "enemdu_2025_rae_r1.csv"

raw_cols = ["id_persona", "id_vivienda", "hogar", "p01", "p02", "p03", "p10a",
            "p10b", "p12a", "p40", "p41", "p42", "p43", "empleo", "fexp", "ingrl", "mes"]
raw = pd.read_csv(raw_file, sep=";", usecols=raw_cols, dtype=str)
for c in ["p02", "p03", "p10a", "p10b", "p12a", "p42", "p43", "empleo", "fexp", "ingrl", "mes"]:
    raw[c] = pd.to_numeric(raw[c].str.replace(",", "."), errors="coerce")

# --- 1. Reproducir la población de clean_data.py y alinear fila a fila ------
tgt = raw[raw["p10a"].isin([8, 9]) & (raw["empleo"] == 1) & raw["p03"].notna()].reset_index(drop=True)
cl = pd.read_csv(cleaned_file)
assert len(tgt) == len(cl), "La población no coincide con enemdu_2025_cleaned.csv"
assert np.allclose(tgt["fexp"].to_numpy(), cl["fexp"].to_numpy()), "fexp no coincide"
assert (tgt["p03"].to_numpy() == cl["Age"].to_numpy()).all(), "edad no coincide"
for c in ["id_persona", "p10a", "p10b", "p12a", "p42", "p43", "ingrl"]:
    cl["r_" + c] = tgt[c].to_numpy()

# Sector por secciones CIIU Rev. 4 (corrige sectorEconomico de clean_data.py,
# cuyos rangos dejaban sin sector al 28% de la muestra, sobre todo el comercio).
div = pd.to_numeric(tgt["p40"], errors="coerce").to_numpy() // 100
cl["Sector_CIIU4"] = np.select(
    [(div >= 1) & (div <= 3), (div >= 5) & (div <= 9), (div >= 10) & (div <= 33),
     (div >= 35) & (div <= 39), (div >= 41) & (div <= 43), (div >= 45) & (div <= 47),
     (div >= 49) & (div <= 53), (div >= 55) & (div <= 56), (div >= 58) & (div <= 63),
     (div >= 64) & (div <= 66), (div >= 68) & (div <= 82), div == 84, div == 85,
     (div >= 86) & (div <= 88), (div >= 90) & (div <= 99)],
    list(range(1, 16)), default=0)
# 1 agro, 2 minas, 3 manufactura, 4 electricidad/agua, 5 construcción, 6 comercio,
# 7 transporte, 8 alojamiento y comidas, 9 información, 10 financieras,
# 11 inmobiliarias/profesionales/administrativas, 12 administración pública,
# 13 enseñanza (referencia), 14 salud, 15 otros servicios; 0 sin código.

# Identificador de persona entre meses: id_vivienda termina en el mes (2 dígitos).
cl["person_key"] = (tgt["id_vivienda"].str[:-2] + "_" + tgt["hogar"] + "_" + tgt["p01"]).to_numpy()
grp = cl.groupby("person_key")
consistent = (grp["Woman"].transform("nunique") == 1) & \
             ((grp["Age"].transform("max") - grp["Age"].transform("min")) <= 1)
cl["person_id"] = np.where(consistent, cl["person_key"], cl["r_id_persona"])
cl["n_interviews"] = cl.groupby("person_id")["fexp"].transform("size")

# --- 2. Medida normativa según el título --------------------------------------
occ = cl["Ocupation"].astype(str).str.split(".").str[0].str.zfill(4)
g1, g2 = occ.str[0], occ.str[:2]
match_univ = (g1 == "2") | g2.isin(["11", "12", "13"]) | (occ == "0110")
match_tec = match_univ | (g1 == "3") | (g2 == "14")
cl["University"] = (cl["r_p10a"] == 9).astype(int)
cl["Overeducation_Title"] = np.where(cl["University"] == 1, ~match_univ, ~match_tec).astype(int)
cl["Overeducation_Strict"] = (~match_univ).astype(int)          # sin distinguir título
cl["Overeducation_G13"] = cl["Overeducation"]                    # regla anterior 1-3
cl["MajorGroup"] = pd.to_numeric(g1, errors="coerce")
cl["SubMajorGroup"] = pd.to_numeric(g2, errors="coerce")

# --- 3. Categorías de empleo mutuamente excluyentes ---------------------------
p42, p43 = cl["r_p42"], cl["r_p43"]
cl["EmpCat"] = np.select(
    [(p42 == 1) & (p43 == 1), p42 == 1, p42.isin([2, 3]), p42 == 4, p42 == 5,
     p42 == 6, p42.isin([7, 8, 9]), p42 == 10],
    [1, 2, 3, 4, 5, 6, 7, 8], default=np.nan)
# 1 público con nombramiento, 2 público otro, 3 privado (incluye tercerizado),
# 4 jornalero, 5 patrono, 6 cuenta propia, 7 no remunerado, 8 doméstico.

# --- 4. Escalas y experiencia --------------------------------------------------
cl["Age2_100"] = cl["Age"] ** 2 / 100
cl["Experience2_100"] = cl["Experience"] ** 2 / 100
cl["PotentialExperience"] = (cl["Age"] - cl["Schooling"] - 6).clip(lower=0)
cl["PotentialExperience2_100"] = cl["PotentialExperience"] ** 2 / 100

# --- 5. RM por ocupación y grupo de edad (robustez, comentario 4) --------------
ref = raw[(raw["empleo"] == 1)].copy()
def schooling(p10a, p10b):
    b = p10b.fillna(0)
    return np.select(
        [p10a == 1, p10a == 2, p10a == 3, p10a == 4, p10a == 5, p10a == 6, p10a == 7,
         p10a.isin([8, 9]), p10a == 10],
        [0, np.select([b == 0, b == 1, b == 2, b == 3, b >= 4], [0, 2, 4, 6, 7]), 1, 1 + b, b,
         7 + b, 10 + b, 13 + b, 18 + b], default=np.nan)
ref["Schooling"] = schooling(ref["p10a"], ref["p10b"])
ref["Ocupation"] = ref["p41"].fillna("").astype(str).str.split(".").str[0].apply(lambda x: x.zfill(4) if x else "")
ref = ref[ref["Schooling"].notna() & (ref["Ocupation"] != "")]
bins, labels = [0, 29, 44, 200], ["15-29", "30-44", "45+"]
ref["AgeGroup"] = pd.cut(ref["p03"], bins=bins, labels=labels)
cl["AgeGroup"] = pd.cut(cl["Age"], bins=bins, labels=labels)
MIN_OBS = 30
def wstats(df_, keys):
    def f(g):
        x, w_ = g["Schooling"].to_numpy(), g["fexp"].to_numpy()
        m = np.average(x, weights=w_)
        modev = pd.Series(w_).groupby(x).sum().idxmax()
        return pd.Series({"mean": m, "sd": np.sqrt(np.average((x - m) ** 2, weights=w_)),
                          "mode": modev, "n": len(x)})
    return df_.groupby(keys, observed=True).apply(f)
for lev, n in [("4", 4), ("2", 2), ("1", 1)]:
    ref["occ" + lev] = ref["Ocupation"].str[:n]
    cl["occ" + lev] = occ.str[:n]
res_mean = pd.Series(np.nan, index=cl.index); res_sd = res_mean.copy(); res_mode = res_mean.copy()
for lev in ["4", "2", "1"]:
    st = wstats(ref, ["occ" + lev, "AgeGroup"])
    st = st[st["n"] >= MIN_OBS]
    key = pd.MultiIndex.from_arrays([cl["occ" + lev], cl["AgeGroup"]])
    todo = res_mean.isna()
    res_mean[todo] = st["mean"].reindex(key).to_numpy()[todo.to_numpy()]
    res_sd[todo] = st["sd"].reindex(key).to_numpy()[todo.to_numpy()]
    res_mode[todo] = st["mode"].reindex(key).to_numpy()[todo.to_numpy()]
cl["Overeducation_RM_Age"] = (cl["Schooling"] > res_mean + res_sd.fillna(0)).astype(int)
cl["Overeducation_Mode_Age"] = (cl["Schooling"] > res_mode).astype(int)
cl.loc[res_mean.isna(), ["Overeducation_RM_Age", "Overeducation_Mode_Age"]] = np.nan
cl = cl.drop(columns=["occ4", "occ2", "occ1"])

# --- 6. Muestra revisada ----------------------------------------------------------
cl["Sample_R1"] = (cl["Age"].between(22, 65) & (cl["r_p12a"] == 1)).astype(int)
cl["IncomeSample"] = cl["lIncome_real"].notna().astype(int)
cl["WageSample"] = ((cl["WageEarner"] == 1) & (cl["IncomeSample"] == 1)).astype(int)
cl["IncomeCode"] = np.select(
    [cl["r_ingrl"].isna(), cl["r_ingrl"] == 999999, cl["r_ingrl"] == 0, cl["r_ingrl"] < 0],
    ["faltante", "999999", "cero", "codigo_-1"], default="valido")

cl.to_csv(out_file, index=False)
s = cl[cl["Sample_R1"] == 1]
print(f"Guardado {out_file} con {len(cl)} filas; muestra revisada N = {len(s)}; "
      f"asalariados con ingreso = {int(s['WageSample'].sum())}")
