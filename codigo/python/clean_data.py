import pandas as pd
import numpy as np
from pathlib import Path

# Paths
base_dir = Path(__file__).resolve().parents[2]
raw_file = base_dir / "datos" / "raw" / "BDDenemdu_personas_2025_anual.csv"
processed_dir = base_dir / "datos" / "processed"
processed_dir.mkdir(parents=True, exist_ok=True)
output_file = processed_dir / "enemdu_2025_cleaned.csv"

print(f"Reading raw data from: {raw_file}")
cols_to_use = [
    "ciudad", "area", "p02", "p03", "p05a", "p06", "p10a", "p10b", "p15",
    "p15aa", "p24", "p37", "p40", "p41", "p42", "p43", "p44i", "p45", "p47a", "p49",
    "p74a", "ingrl", "ingpc", "fexp", "pobreza", "epobreza", "empleo",
    # Variables de diseño muestral complejo (ENEMDU): UPM (conglomerado) y estrato
    "upm", "estrato",
    # Mes de levantamiento (entrevista) -- necesario para deflactar el ingreso
    # a precios constantes (ver bloque "Deflactación de ingresos" más abajo).
    "mes",
]

# Load dataset
df = pd.read_csv(raw_file, sep=";", usecols=cols_to_use, dtype=str)

# Clean and convert to numeric
for col in cols_to_use:
    if col != "p41" and col != "p40":  # CIUO and CIIU remain string
        df[col] = pd.to_numeric(df[col].str.replace(",", "."), errors="coerce")

# Handle missing or invalid values
df["fexp"] = df["fexp"].fillna(1.0)
df["p03"] = df["p03"].fillna(0).astype(int)

# Personal Variables
df["Age"] = df["p03"]
df["Age2"] = df["Age"] ** 2

df["Men"] = (df["p02"] == 1).astype(int)
df["Woman"] = (df["p02"] == 2).astype(int)

# Marital Status
df["Cohabitation"] = (df["p06"] == 5).astype(int)
df["Single"] = (df["p06"] == 6).astype(int)

# Ethnicity
df["HalfBlood"] = (df["p15"] == 6).astype(int)
df["Black"] = (df["p15"] == 3).astype(int)
df["Indigen"] = (df["p15"] == 5).astype(int)

# Schooling (Años de escolaridad)
schooling = np.nan * np.ones(len(df))

# Ninguno
idx = df["p10a"] == 1
schooling[idx] = 0

# Centro de alfabetización
idx = df["p10a"] == 2
p10b_val = df.loc[idx, "p10b"].fillna(0)
schooling[idx] = np.select(
    [p10b_val == 0, p10b_val == 1, p10b_val == 2, p10b_val == 3, p10b_val >= 4],
    [0, 2, 4, 6, 7],
    default=0
)

# Jardín de infantes
idx = df["p10a"] == 3
schooling[idx] = 1

# Primaria
idx = df["p10a"] == 4
schooling[idx] = 1 + df.loc[idx, "p10b"].fillna(0)

# Educación básica
idx = df["p10a"] == 5
schooling[idx] = df.loc[idx, "p10b"].fillna(0)

# Secundaria
idx = df["p10a"] == 6
schooling[idx] = 7 + df.loc[idx, "p10b"].fillna(0)

# Educación media
idx = df["p10a"] == 7
schooling[idx] = 10 + df.loc[idx, "p10b"].fillna(0)

# Superior no universitario / Universitario
idx = df["p10a"].isin([8, 9])
schooling[idx] = 13 + df.loc[idx, "p10b"].fillna(0)

# Posgrado
idx = df["p10a"] == 10
schooling[idx] = 18 + df.loc[idx, "p10b"].fillna(0)

df["Schooling"] = schooling

# Education Level
# 1: Elementary, 2: High School, 3: Undergraduate, 4: Postgraduate
edu_level = np.nan * np.ones(len(df))
edu_level[(df["p10a"] == 4) | ((df["p10a"] == 5) & (df["p10b"] < 6))] = 1
edu_level[(df["p10a"] == 6) | ((df["p10a"] == 5) & (df["p10b"] >= 6)) | (df["p10a"] == 7)] = 2
edu_level[df["p10a"].isin([8, 9])] = 3
edu_level[df["p10a"] == 10] = 4
df["EducationLevel"] = edu_level

df["Postgraduate"] = (df["EducationLevel"] == 4).astype(int)

# Income cleaning
df["ingrl"] = pd.to_numeric(df["ingrl"], errors="coerce")
df["Income"] = np.where((df["ingrl"] != 999999) & (df["ingrl"] > 0), df["ingrl"], np.nan)
df["lIncome"] = np.log(df["Income"])

# --- Deflactación de ingresos a dólares constantes de diciembre de 2025 ---
# Fuente: IPC General Nacional, INEC, base 2014=100 (serie oficial mensual 2025,
# proporcionada y verificada por el investigador el 2026-08-07).
# Período de referencia del ingreso: el Manual del Encuestador ENEMDU (junio 2025),
# sección "Período de referencia", establece que ingrl corresponde al MES ANTERIOR
# al mes de levantamiento (entrevista) -- no al mes de la entrevista misma. Por
# eso el IPC de cada mes de entrevista se toma del mes previo (p. ej. entrevistas
# de enero de 2025 reportan ingreso de diciembre de 2024).
IPC_DIC_2025 = 114.46  # mes base de referencia para expresar todos los ingresos
# Clave = mes de entrevista (1-12, variable `mes`); valor = IPC del mes de ingreso
# (mes de entrevista - 1).
IPC_POR_MES_ENTREVISTA = {
    1: 112.31,   # ingreso de dic-2024
    2: 112.14,   # ingreso de ene-2025
    3: 112.24,   # ingreso de feb-2025
    4: 112.63,   # ingreso de mar-2025
    5: 112.93,   # ingreso de abr-2025
    6: 114.10,   # ingreso de may-2025
    7: 114.16,   # ingreso de jun-2025
    8: 114.36,   # ingreso de jul-2025
    9: 114.71,   # ingreso de ago-2025
    10: 114.81,  # ingreso de sep-2025
    11: 115.13,  # ingreso de oct-2025
    12: 114.62,  # ingreso de nov-2025
}
df["IPC_Referencia"] = df["mes"].map(IPC_POR_MES_ENTREVISTA)
df["Income_Real_Dic2025"] = df["Income"] * (IPC_DIC_2025 / df["IPC_Referencia"])
df["lIncome_real"] = np.log(df["Income_Real_Dic2025"])

# Horas trabajadas la semana pasada (p24): margen intensivo.
# Se construye ingreso laboral por hora para separar la penalización salarial
# del efecto de menor jornada entre sobreeducados.
df["Hours"] = np.where((df["p24"] >= 1) & (df["p24"] <= 120), df["p24"], np.nan)
df["MonthlyHours"] = df["Hours"] * 4.33
df["HourlyIncome"] = df["Income"] / df["MonthlyHours"]
df["lHourlyIncome"] = np.log(df["HourlyIncome"])
df["HourlyIncome_Real_Dic2025"] = df["Income_Real_Dic2025"] / df["MonthlyHours"]
df["lHourlyIncome_real"] = np.log(df["HourlyIncome_Real_Dic2025"])

# Experience
df["Experience"] = pd.to_numeric(df["p45"], errors="coerce").fillna(0)
df["Experience2"] = df["Experience"] ** 2

df["Employment"] = (df["empleo"] == 1).astype(int)

# Occupational roles
df["GovernmentEmployee"] = (df["p42"] == 1).astype(int)
df["PrivateEmployee"] = (df["p42"] == 2).astype(int)
df["OutsourcedEmployee"] = (df["p42"] == 3).astype(int)
df["Patron"] = (df["p42"] == 5).astype(int)
df["WageEarner"] = (
    (df["GovernmentEmployee"] == 1)
    | (df["PrivateEmployee"] == 1)
    | (df["OutsourcedEmployee"] == 1)
).astype(int)

# Sector Económico (CIIU)
df["p40_num"] = pd.to_numeric(df["p40"], errors="coerce").fillna(-1).astype(int)
df["sectorEconomico"] = np.select(
    [
        df["p40_num"].between(0, 1302),
        df["p40_num"].between(2100, 2909),
        df["p40_num"].between(3111, 3909),
        df["p40_num"].between(4101, 4200),
        df["p40_num"].between(5000, 6000),
        df["p40_num"].between(6000, 6999),
        df["p40_num"].between(7000, 7199),
        df["p40_num"].between(7200, 9600)
    ],
    [1, 2, 3, 4, 5, 6, 7, 8], # Labels map to 1: Agric, 2: Mines, 3: Manuf, 4: Energy, 5: Const, 6: Commerce, 7: Trans, 8: Serv
    default=np.nan
)

# Informal (no social security health affiliation)
df["Informal"] = df["p05a"].isin([4, 5, 6, 7, 8, 9, 10]).astype(int)
df["Foreing"] = (df["p15aa"] == 3).astype(int)
df["Remittances"] = (df["p74a"] == 1).astype(int)
df["WorkPreviously"] = (df["p37"] == 1).astype(int)
df["training"] = (df["p44i"] == 1).astype(int)
df["VolunteerSocSecurity"] = (df["p05a"] == 2).astype(int)
df["HealthSocialSecurity"] = df["p05a"].isin([1, 2, 3]).astype(int)
df["PublicContractPermanet"] = (df["p43"] == 1).astype(int)
# Formalidad por definición oficial del INEC: el establecimiento de trabajo tiene RUC (p49 == 1).
# Distinta de HealthSocialSecurity (afiliación individual al seguro), que es un proxy de formalidad
# a nivel de trabajador, no la definición institucional a nivel de establecimiento (p49).
df["Formal_RUC"] = (df["p49"] == 1).astype(int)
df["Formal_RUC"] = np.where(df["p49"].isna(), np.nan, df["Formal_RUC"])

# Urban / Rural
df["Urban"] = (df["area"] == 1).astype(int)
df["Rural"] = (df["area"] == 2).astype(int)

# Pobreza (ENEMDU precalculated variable)
# In ENEMDU, poverty is often 1 (poor) and 2 (not poor). Let's clean it.
df["pobreza"] = pd.to_numeric(df["pobreza"], errors="coerce")
df["pobre"] = np.where(df["pobreza"] == 1, 1, np.where(df["pobreza"] == 2, 0, np.nan))
df["epobreza"] = pd.to_numeric(df["epobreza"], errors="coerce")
df["pobre_extremo"] = np.where(df["epobreza"] == 1, 1, np.where(df["epobreza"] == 2, 0, np.nan))

# Regional Mapping based on the real 2-digit province code embedded in `ciudad`.
# ENEMDU `ciudad` codes are 5 digits for provinces 1-9 (province = first digit)
# and 6 digits for provinces 10-24 (province = first two digits). The previous
# first-char heuristic mis-classified Amazonía (14,15,16,19,21,22) and Galápagos
# (20) as Sierra because any code starting with "1" fell into Sierra first.
SIERRA   = {1, 2, 3, 4, 5, 6, 10, 11, 17, 18}      # incl. Imbabura(10), Loja(11), Pichincha(17), Tungurahua(18)
COSTA    = {7, 8, 9, 12, 13, 23, 24}                # incl. Los Ríos(12), Manabí(13), Sto. Domingo(23), Sta. Elena(24)
AMAZONIA = {14, 15, 16, 19, 21, 22}                 # Morona, Napo, Pastaza, Zamora, Sucumbíos, Orellana
INSULAR  = {20}                                     # Galápagos

def get_province(ciudad_val):
    if pd.isna(ciudad_val):
        return np.nan
    s = str(int(ciudad_val))  # strip ".0" from numeric load; leading digit never zero
    if len(s) == 6:
        return int(s[:2])
    elif len(s) == 5:
        return int(s[0])
    return np.nan

def get_region(prov):
    if pd.isna(prov):
        return np.nan
    prov = int(prov)
    if prov in SIERRA:
        return 1
    elif prov in COSTA:
        return 2
    elif prov in AMAZONIA:
        return 3
    elif prov in INSULAR:
        return 4
    return 5  # Other / Outside

df["Province"] = df["ciudad"].apply(get_province)
df["Regional"] = df["Province"].apply(get_region)

# --- OVEREDUCATION CALCULATION ---
# Clean occupation code: fill na, ensure 4 chars string
df["Ocupation"] = df["p41"].fillna("").astype(str).str.split('.').str[0]
df["Ocupation"] = df["Ocupation"].apply(lambda x: x.zfill(4) if x else "")

# Ocupation a 2 dígitos y 1 dígito para agregación robusta si hay pocos datos
df["Ocupation_2d"] = df["Ocupation"].str[:2]
df["Ocupation_1d"] = df["Ocupation"].str[:1]

# Filtrar subgrupo de ocupados con escolaridad válida para calcular requerimientos
employed_valid = df[(df["Employment"] == 1) & (df["Schooling"].notna()) & (df["Ocupation"] != "")].copy()

# Requerimiento ocupacional de escolaridad (RM-Media): media y desviación
# estándar PONDERADAS por fexp dentro de cada grupo ocupacional, para que
# sean representativas de la población y no solo de quienes fueron
# efectivamente entrevistados en ese grupo. El conteo ("count") que decide
# si una celda alcanza MIN_OBS es el número de observaciones muestrales sin
# ponderar, porque MIN_OBS es un criterio de tamaño de muestra (confiabilidad
# estadística de la celda), no de representatividad poblacional.
def weighted_group_stats(group):
    x = group["Schooling"].to_numpy()
    w = group["fexp"].to_numpy()
    wmean = np.average(x, weights=w)
    wstd = np.sqrt(np.average((x - wmean) ** 2, weights=w))
    return pd.Series({"mean": wmean, "std": wstd, "count": len(x)})

def weighted_mode(values, weights):
    """Value with the largest total fexp weight (ties broken by the smallest value)."""
    totals = pd.Series(weights).groupby(pd.Series(values)).sum()
    return totals.idxmax()

_national_x = employed_valid["Schooling"].to_numpy()
_national_w = employed_valid["fexp"].to_numpy()
NATIONAL_MEAN = np.average(_national_x, weights=_national_w)
NATIONAL_STD = np.sqrt(np.average((_national_x - NATIONAL_MEAN) ** 2, weights=_national_w))
NATIONAL_MODE = weighted_mode(_national_x, _national_w)

# Agrupaciones
# A 4 dígitos
occ_4d_stats = employed_valid.groupby("Ocupation").apply(weighted_group_stats)
# A 2 dígitos
occ_2d_stats = employed_valid.groupby("Ocupation_2d").apply(weighted_group_stats)
# A 1 dígito
occ_1d_stats = employed_valid.groupby("Ocupation_1d").apply(weighted_group_stats)

# Umbral de observaciones
MIN_OBS = 30

print("Calculating occupational education requirements (Realized Matches)...")
def get_required_edu(row):
    occ = row["Ocupation"]
    occ2 = row["Ocupation_2d"]
    occ1 = row["Ocupation_1d"]

    if occ in occ_4d_stats.index and occ_4d_stats.loc[occ, "count"] >= MIN_OBS:
        return occ_4d_stats.loc[occ, "mean"], occ_4d_stats.loc[occ, "std"], "4_digitos"
    elif occ2 in occ_2d_stats.index and occ_2d_stats.loc[occ2, "count"] >= MIN_OBS:
        return occ_2d_stats.loc[occ2, "mean"], occ_2d_stats.loc[occ2, "std"], "2_digitos"
    elif occ1 in occ_1d_stats.index and occ_1d_stats.loc[occ1, "count"] >= MIN_OBS:
        return occ_1d_stats.loc[occ1, "mean"], occ_1d_stats.loc[occ1, "std"], "1_digito"
    else:
        # Fallback a la media nacional de ocupados
        return NATIONAL_MEAN, NATIONAL_STD, "nacional"

# Aplicar requerimientos
req_stats = df.apply(get_required_edu, axis=1)
df["Req_Schooling_Mean"] = [x[0] for x in req_stats]
df["Req_Schooling_Std"] = [x[1] for x in req_stats]
df["RM_Fallback_Level"] = [x[2] for x in req_stats]
df["Req_Schooling_Std"] = df["Req_Schooling_Std"].fillna(0)

df["Schooling_Required"] = df["Req_Schooling_Mean"]

# Variables ORU (Duncan)
df["Years_Overeducation"] = np.maximum(0, df["Schooling"] - df["Schooling_Required"])
df["Years_Undereducation"] = np.maximum(0, df["Schooling_Required"] - df["Schooling"])

# Dummies de desajuste Realized Matches (RM) — método media+1SD (Hartog)
df["Overeducation_RM"] = np.where(df["Schooling"] > (df["Schooling_Required"] + df["Req_Schooling_Std"]), 1, 0)
df["Undereducation_RM"] = np.where(df["Schooling"] < (df["Schooling_Required"] - df["Req_Schooling_Std"]), 1, 0)

# --- RM POR MODA (método alternativo recomendado por literatura) ---
print("Calculating mode-based occupational education requirements (RM-Mode)...")

def get_mode_edu(group):
    return weighted_mode(group["Schooling"].to_numpy(), group["fexp"].to_numpy())

occ_mode_4d = employed_valid.groupby("Ocupation").apply(get_mode_edu)
occ_mode_2d = employed_valid.groupby("Ocupation_2d").apply(get_mode_edu)
occ_mode_1d = employed_valid.groupby("Ocupation_1d").apply(get_mode_edu)
national_mode = NATIONAL_MODE

def get_required_edu_mode(row):
    occ = row["Ocupation"]
    occ2 = row["Ocupation_2d"]
    occ1 = row["Ocupation_1d"]
    if occ in occ_4d_stats.index and occ_4d_stats.loc[occ, "count"] >= MIN_OBS:
        return occ_mode_4d.get(occ, national_mode)
    elif occ2 in occ_2d_stats.index and occ_2d_stats.loc[occ2, "count"] >= MIN_OBS:
        return occ_mode_2d.get(occ2, national_mode)
    elif occ1 in occ_1d_stats.index and occ_1d_stats.loc[occ1, "count"] >= MIN_OBS:
        return occ_mode_1d.get(occ1, national_mode)
    else:
        return national_mode

df["Schooling_Required_Mode"] = df.apply(get_required_edu_mode, axis=1)
df["Overeducation_Mode"] = np.where(df["Schooling"] > df["Schooling_Required_Mode"], 1, 0)
df["Undereducation_Mode"] = np.where(df["Schooling"] < df["Schooling_Required_Mode"], 1, 0)

# --- VARIANTES DE SENSIBILIDAD DE MEDICIÓN RM ---
# (a) RM-Moda estricta: sobreeducado solo si supera la moda en más de 1 año.
df["Overeducation_Mode_Plus1"] = np.where(df["Schooling"] > (df["Schooling_Required_Mode"] + 1), 1, 0)
# (b) RM-Media con umbral en años (media + 1 año) en lugar de ±1 DE.
df["Overeducation_RM_1yr"] = np.where(df["Schooling"] > (df["Schooling_Required"] + 1), 1, 0)

# Términos de interacción para modelos extendidos
df["Woman_x_Rural"] = df["Woman"] * df["Rural"]
df["Indigen_x_GovEmp"] = df["Indigen"] * df["GovernmentEmployee"]

# --- CIUO-08 Major-Group Classification (Normativa/Fija) ---
# Clasificación por grupo ocupacional CIUO-08 de 1 dígito según nivel de competencias OIT:
#   Grupos 1-3 (directivos, profesionales, técnicos): nivel de competencias 3-4, asociado a educación terciaria.
#   Grupo 4 (personal de apoyo administrativo): nivel de competencias 2, igual que los grupos 5-8, NO terciario.
#   Grupos 5-9: nivel de competencias 1-2.
# Definición principal: 1-3 = adecuadamente emparejado; 4-9 = sobreeducado (para submuestra universitaria).
# El grupo 4 se trata como sobreeducación, no como emparejamiento, siguiendo la clasificación oficial de
# niveles de competencias ISCO-08 (ILO, 2012) — un universitario en apoyo administrativo (nivel 2) no
# está adecuadamente emparejado con su nivel de educación terciaria.
MATCHED_GROUPS_MAIN = {"1", "2", "3"}       # Definición principal (nueva)
MATCHED_GROUPS_LEGACY = {"1", "2", "3", "4"}  # Definición anterior del repositorio (para comparación/transparencia)
MATCHED_GROUPS_STRICT = {"1", "2"}          # Sensibilidad estricta: grupo 3 (técnicos) tratado aparte
OVEREDUCATED_GROUPS_MAIN = {"4", "5", "6", "7", "8", "9"}
OVEREDUCATED_GROUPS_LEGACY = {"5", "6", "7", "8", "9"}
OVEREDUCATED_GROUPS_STRICT = {"3", "4", "5", "6", "7", "8", "9"}
# En el gran grupo 0, CIUO-08 aplica el nivel de competencias al segundo nivel:
# 01 (oficiales comisionados) = nivel 4; 02 (suboficiales) = nivel 2; 03 (otros
# rangos) = nivel 1. Fuente: OIT, ISCO-08, tabla de correspondencia de niveles.
# No se usa una regla residual para códigos desconocidos.
SPECIAL_MATCHED_CODES = {"0110"}
SPECIAL_OVEREDUCATED_CODES = {"0210", "0310"}

df["Overeducation"] = np.select(
    [
        df["Ocupation_1d"].isin(MATCHED_GROUPS_MAIN)
        | df["Ocupation"].isin(SPECIAL_MATCHED_CODES),
        df["Ocupation_1d"].isin(OVEREDUCATED_GROUPS_MAIN)
        | df["Ocupation"].isin(SPECIAL_OVEREDUCATED_CODES),
    ],
    [0, 1],
    default=np.nan,
)

# Variantes de sensibilidad de la medición normativa (grupo ocupacional)
df["Overeducation_Group_Legacy14"] = np.select(
    [
        df["Ocupation_1d"].isin(MATCHED_GROUPS_LEGACY)
        | df["Ocupation"].isin(SPECIAL_MATCHED_CODES),
        df["Ocupation_1d"].isin(OVEREDUCATED_GROUPS_LEGACY)
        | df["Ocupation"].isin(SPECIAL_OVEREDUCATED_CODES),
    ],
    [0, 1],
    default=np.nan,
)

df["Overeducation_Group_Strict12"] = np.select(
    [
        df["Ocupation_1d"].isin(MATCHED_GROUPS_STRICT)
        | df["Ocupation"].isin(SPECIAL_MATCHED_CODES),
        df["Ocupation_1d"].isin(OVEREDUCATED_GROUPS_STRICT)
        | df["Ocupation"].isin(SPECIAL_OVEREDUCATED_CODES),
    ],
    [0, 1],
    default=np.nan,
)
# Marca aparte para el grupo 3 (técnicos/profesionales de nivel medio), tratado como categoría intermedia
df["Occupation_Group3_Technician"] = (df["Ocupation_1d"] == "3").astype(int)

# --- Merge AI Exposure Index ---
print("Merging AI exposure index...")
aioe_path = processed_dir / "occupation_ai_exposure.csv"
if aioe_path.exists():
    df_aioe = pd.read_csv(aioe_path)
    # Convert occupation_code to string and zfill
    df_aioe["occupation_code"] = df_aioe["occupation_code"].astype(str).str.split('.').str[0].apply(lambda x: x.zfill(4) if x else "")
    df_aioe = df_aioe[["occupation_code", "ai_exposure", "ai_exposure_q"]]

    # Merge
    df = df.merge(df_aioe, left_on="Ocupation", right_on="occupation_code", how="left")
    df = df.drop(columns=["occupation_code"])
    # Impute missing with median
    median_val = df["ai_exposure"].median()
    df["ai_exposure"] = df["ai_exposure"].fillna(median_val if not pd.isna(median_val) else 0.5)
    df["ai_exposure_q"] = df["ai_exposure_q"].fillna("Q2 media-baja")
    print(f"AI Exposure merged. Non-null count: {df['ai_exposure'].notna().sum()}")
else:
    print("WARNING: occupation_ai_exposure.csv not found!")
    df["ai_exposure"] = 0.5
    df["ai_exposure_q"] = "Q2 media-baja"

# --- SENSIBILIDAD AL TAMAÑO MÍNIMO DE CELDA (MIN_OBS) ---
# Recalcula la tasa RM-Media (±1 DE) con celdas mínimas de 20 y 50 observaciones
# para documentar la robustez de la medición (Leuven & Oosterbeek, 2011).
print("Computing RM cell-size sensitivity (MIN_OBS = 20, 30, 50)...")

def rm_rate_for_min_obs(min_obs, target_mask):
    def req_edu(row):
        occ, occ2, occ1 = row["Ocupation"], row["Ocupation_2d"], row["Ocupation_1d"]
        if occ in occ_4d_stats.index and occ_4d_stats.loc[occ, "count"] >= min_obs:
            return occ_4d_stats.loc[occ, "mean"], occ_4d_stats.loc[occ, "std"]
        elif occ2 in occ_2d_stats.index and occ_2d_stats.loc[occ2, "count"] >= min_obs:
            return occ_2d_stats.loc[occ2, "mean"], occ_2d_stats.loc[occ2, "std"]
        elif occ1 in occ_1d_stats.index and occ_1d_stats.loc[occ1, "count"] >= min_obs:
            return occ_1d_stats.loc[occ1, "mean"], occ_1d_stats.loc[occ1, "std"]
        return NATIONAL_MEAN, NATIONAL_STD

    sub = df[target_mask].copy()
    stats = sub.apply(req_edu, axis=1)
    mean_req = np.array([s[0] for s in stats])
    std_req = np.nan_to_num(np.array([s[1] for s in stats]))
    overed = (sub["Schooling"].values > (mean_req + std_req)).astype(float)
    return np.average(overed, weights=sub["fexp"].values) * 100

target_mask = (df["EducationLevel"] == 3) & (df["Employment"] == 1) & df["Schooling"].notna()
sens_rows = []
for mo in [20, 30, 50]:
    rate = rm_rate_for_min_obs(mo, target_mask)
    sens_rows.append({"Variante": f"RM-Media ±1 DE (celda mínima = {mo})", "Tasa_ponderada_%": rate})

# Variantes de umbral sobre la muestra objetivo (celda mínima base = 30)
sub_t = df[target_mask]
w = sub_t["fexp"].values
sens_rows.append({"Variante": "RM-Media +1 año (celda mínima = 30)",
                  "Tasa_ponderada_%": np.average(sub_t["Overeducation_RM_1yr"], weights=w) * 100})
sens_rows.append({"Variante": "RM-Moda estricta (> moda)",
                  "Tasa_ponderada_%": np.average(sub_t["Overeducation_Mode"], weights=w) * 100})
sens_rows.append({"Variante": "RM-Moda +1 año (> moda + 1)",
                  "Tasa_ponderada_%": np.average(sub_t["Overeducation_Mode_Plus1"], weights=w) * 100})

sens_dir = base_dir / "resultados" / "robustness"
sens_dir.mkdir(parents=True, exist_ok=True)
pd.DataFrame(sens_rows).to_csv(sens_dir / "rm_sensitivity.csv", index=False)
print(f"RM sensitivity table saved to: {sens_dir / 'rm_sensitivity.csv'}")

# --- MUESTRA DE SELECCIÓN PARA HECKMAN ---
# Universitarios en edad de trabajar (empleados y no empleados) para modelar
# la selección al empleo (primera etapa del procedimiento de dos etapas).
sel_mask = (df["EducationLevel"] == 3) & (df["Age"].between(22, 65)) & df["Schooling"].notna()
sel_cols = ["fexp", "upm", "estrato", "Employment", "Age", "Age2", "Woman", "Cohabitation",
            "Single", "Black", "Indigen", "HalfBlood", "Foreing", "Rural", "Regional",
            "Schooling", "Remittances", "WorkPreviously"]
df_sel = df.loc[sel_mask, sel_cols].dropna(subset=["Age", "Schooling"])
sel_file = processed_dir / "enemdu_2025_selection.csv"
df_sel.to_csv(sel_file, index=False)
print(f"Selection sample (employed + non-employed) saved to: {sel_file} (n = {len(df_sel)})")

# Filter for the target population (Employed with Higher Education)
df_target = df[(df["EducationLevel"] == 3) & (df["Employment"] == 1)].copy()

print(f"Total target population (Employed Higher Ed): {len(df_target)}")
print(f"Overeducated (Fija) in target: {df_target['Overeducation'].sum()} ({df_target['Overeducation'].mean() * 100:.2f}%)")
print(f"Overeducated (RM) in target: {df_target['Overeducation_RM'].sum()} ({df_target['Overeducation_RM'].mean() * 100:.2f}%)")

# Documentar el retroceso jerárquico usado por RM. Las estadísticas ocupacionales
# se estiman con todos los ocupados con escolaridad válida, pero estos resúmenes
# describen su aplicación en la población objetivo universitaria.
diagnostic_dir = base_dir / "resultados" / "tablas"
diagnostic_dir.mkdir(parents=True, exist_ok=True)

fallback_summary = (
    df_target.groupby("RM_Fallback_Level", observed=True)
    .agg(
        observaciones=("fexp", "size"),
        poblacion_ponderada=("fexp", "sum"),
        ocupaciones_4d=("Ocupation", "nunique"),
    )
    .reset_index()
)
fallback_summary["proporcion_observaciones_pct"] = (
    fallback_summary["observaciones"] / len(df_target) * 100
)
fallback_summary["proporcion_ponderada_pct"] = (
    fallback_summary["poblacion_ponderada"] / df_target["fexp"].sum() * 100
)
fallback_summary.to_csv(
    diagnostic_dir / "occupation_fallback_summary.csv", index=False
)

fallback_codes = (
    df_target.groupby(
        ["Ocupation", "Ocupation_2d", "Ocupation_1d", "RM_Fallback_Level"],
        observed=True,
    )
    .agg(observaciones=("fexp", "size"), poblacion_ponderada=("fexp", "sum"))
    .reset_index()
    .sort_values(["RM_Fallback_Level", "Ocupation"])
)
fallback_codes["normativa_principal"] = np.where(
    fallback_codes["Ocupation_1d"].isin(MATCHED_GROUPS_MAIN)
    | fallback_codes["Ocupation"].isin(SPECIAL_MATCHED_CODES),
    "emparejado",
    "sobreeducado",
)
fallback_codes["normativa_alternativa_1_4"] = np.where(
    fallback_codes["Ocupation_1d"].isin(MATCHED_GROUPS_LEGACY)
    | fallback_codes["Ocupation"].isin(SPECIAL_MATCHED_CODES),
    "emparejado",
    "sobreeducado",
)
fallback_codes["normativa_estricta_1_2"] = np.where(
    fallback_codes["Ocupation_1d"].isin(MATCHED_GROUPS_STRICT)
    | fallback_codes["Ocupation"].isin(SPECIAL_MATCHED_CODES),
    "emparejado",
    "sobreeducado",
)
fallback_codes["proporcion_ponderada_pct"] = (
    fallback_codes["poblacion_ponderada"] / df_target["fexp"].sum() * 100
)
fallback_codes.to_csv(
    diagnostic_dir / "occupation_fallback_codes.csv", index=False
)

# Columns to keep for modeling
cols_to_keep = [
    "fexp", "upm", "estrato", "pobre", "pobre_extremo",
    "Overeducation", "Overeducation_RM", "Undereducation_RM",
    "Overeducation_Group_Legacy14", "Overeducation_Group_Strict12", "Occupation_Group3_Technician",
    "Overeducation_Mode", "Undereducation_Mode",
    "Overeducation_Mode_Plus1", "Overeducation_RM_1yr",
    "Ocupation", "Ocupation_2d", "Ocupation_1d", "RM_Fallback_Level",
    "Schooling_Required", "Schooling_Required_Mode",
    "Years_Overeducation", "Years_Undereducation",
    "Age", "Age2", "Woman", "Men",
    "p06", "p15", "Cohabitation", "Single", "Black", "Indigen", "HalfBlood", "Foreing",
    "Schooling", "Postgraduate", "Experience", "Experience2", "Income", "lIncome",
    "mes", "IPC_Referencia", "Income_Real_Dic2025", "lIncome_real",
    "Hours", "MonthlyHours", "HourlyIncome", "lHourlyIncome",
    "HourlyIncome_Real_Dic2025", "lHourlyIncome_real",
    "HealthSocialSecurity", "Formal_RUC", "PublicContractPermanet", "GovernmentEmployee", "PrivateEmployee",
    "OutsourcedEmployee", "WageEarner", "Patron", "Informal", "Remittances", "WorkPreviously", "training",
    "VolunteerSocSecurity", "Urban", "Rural", "Regional", "sectorEconomico",
    "Woman_x_Rural", "Indigen_x_GovEmp", "ai_exposure", "ai_exposure_q"
]

df_target = df_target[cols_to_keep]

# Drop rows missing the regressors needed by every downstream model (overeducation
# rate, kappa, logit determinants). Income/lIncome are deliberately NOT required
# here: they are only needed by the wage models (Mincer/ORU/hourly/Heckman), which
# restrict to income-available rows themselves in run_models.py. Requiring income
# at this stage would drop ~3,266 income-non-respondents from the prevalence rate
# and logit models too, even though those don't use income at all.
df_target = df_target.dropna(subset=["Age", "Schooling"])

print(f"Final clean sample size for modeling: {len(df_target)}")
print(f"  of which with valid income (used by wage models): {df_target['Income'].notna().sum()}")

# Save to CSV
df_target.to_csv(output_file, index=False)
print(f"Cleaned dataset saved to: {output_file}")
