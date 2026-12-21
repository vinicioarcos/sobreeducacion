# Sobreeducación y brechas salariales entre titulados de educación superior en Ecuador (ENEMDU 2025)

Paquete de replicación de la versión revisada del artículo *Sobreeducación y brechas salariales entre trabajadores con título de educación superior en Ecuador: evidencia de la ENEMDU 2025*.

DOI de Zenodo (versión v1.0-rae-r1): [10.5281/zenodo.25498294](https://doi.org/10.5281/zenodo.25498294). DOI de concepto (apunta siempre a la última versión): [10.5281/zenodo.25498293](https://doi.org/10.5281/zenodo.25498293).

## Contenido

```
codigo/python/clean_data.py          Limpieza de la base anual ENEMDU 2025 (versión base)
codigo/python/clean_data_rae_r1.py   Variables y muestra de la versión revisada
codigo/python/tablas_rae_r1.py       Tabla 1, kappa (Tabla 2), Tablas A2-A4 y S1
codigo/stata/04_svy_rae_r1.do        Prevalencias, logit (AME), salarios, ORU y robustez (Stata 18)
datos/referencias/esco_isco08_es_v108.tsv  Nombres en español de la CIUO-08 (ESCO v1.0.8)
resultados/tablas_python/            Salidas de tablas_rae_r1.py
resultados/stata/                    Salidas del do-file
```

## Datos

Los microdatos no se incluyen porque son públicos. Descargue del INEC (https://www.ecuadorencifras.gob.ec, Empleo, ENEMDU anual 2025) el archivo `BDDenemdu_personas_2025_anual.csv` y guárdelo en `datos/raw/`.

## Orden de ejecución

Desde la carpeta raíz del repositorio:

1. `python codigo/python/clean_data.py` genera `datos/processed/enemdu_2025_cleaned.csv`.
2. `python codigo/python/clean_data_rae_r1.py` genera `datos/processed/enemdu_2025_rae_r1.csv` (N = 28.844 en la muestra del artículo).
3. `python codigo/python/tablas_rae_r1.py` escribe las tablas descriptivas en `resultados/tablas_python/`.
4. En Stata 18, con la carpeta raíz como directorio de trabajo: `do codigo/stata/04_svy_rae_r1.do`, que escribe en `resultados/stata/`.

Requisitos de Python: ver `requirements.txt`. El bootstrap del kappa usa 500 réplicas por UPM dentro de cada estrato, con semilla 20261221.

## Notas

- `clean_data.py` incorpora, si existe `datos/processed/occupation_ai_exposure.csv`, un índice de exposición a la IA que este artículo no usa; sin ese archivo el script avisa y continúa.

- Las estimaciones usan los factores de expansión de la base anual del INEC, los estratos y las UPM, con linealización de Taylor.
- La regla normativa de sobreeducación depende del título: los universitarios están emparejados en los subgrupos 11-13, el gran grupo 2 y el código 0110 de la CIUO-08; los técnicos y tecnólogos, además, en el gran grupo 3 y el subgrupo 14.
