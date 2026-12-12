"""
oulad_features.py
Construcción del dataset de modelado a partir de los CSV crudos de OULAD.

Lo usan las dos notebooks de entrega:
  - 01_entrenamiento_modelo_final.ipynb
  - 02_aplicacion_modelo_test.ipynb

Toda la información se calcula con datos anteriores al día CUTOFF_DAY de
cada curso (momento de la predicción), para evitar data leakage.
"""
from pathlib import Path

import numpy as np
import pandas as pd

# -------------------------------------------------------------------
# Parámetros fijos del modelo final
# -------------------------------------------------------------------
CUTOFF_DAY = 28            # predicción al comenzar el día 28 del curso
PASS_SCORE = 40            # en OULAD, nota < 40 = evaluación desaprobada
TEST_PRESENTATION = "2014J"

KEYS_STUDENT = ["id_student", "code_module", "code_presentation"]
KEYS_COURSE = ["code_module", "code_presentation"]

# Variables categóricas con orden natural: mapeo fijo (no se aprende de los datos)
ORDEN_EDUCATION = [
    "No Formal quals", "Lower Than A Level", "A Level or Equivalent",
    "HE Qualification", "Post Graduate Qualification",
]
ORDEN_IMD_BAND = [
    "0-10%", "10-20%", "20-30%", "30-40%", "40-50%",
    "50-60%", "60-70%", "70-80%", "80-90%", "90-100%",
]
ORDEN_AGE_BAND = ["0-35", "35-55", "55<="]
MAPEOS_ORDINALES = {
    "highest_education": {c: i for i, c in enumerate(ORDEN_EDUCATION)},
    "imd_band": {c: i for i, c in enumerate(ORDEN_IMD_BAND)},
    "age_band": {c: i for i, c in enumerate(ORDEN_AGE_BAND)},
}

# Variables nominales (one-hot dentro del pipeline)
NOMINALES = ["gender", "region", "disability", "code_module"]

# Features construidas (todas conocidas al día CUTOFF_DAY)
FEATURES_BASE = [
    # Perfil del estudiante (conocido al inscribirse)
    "gender", "region", "highest_education", "imd_band", "age_band",
    "num_of_prev_attempts", "studied_credits", "disability", "date_registration",
    # Contexto del curso (conocido de antemano)
    "code_module", "module_presentation_length", "n_assessments_due",
    # Actividad en el campus virtual antes del corte
    "total_clicks", "n_active_days", "n_distinct_materials", "first_access_day",
    "avg_clicks_per_active_day", "days_since_last_access",
    "pct_clicks_segunda_mitad", "pct_dias_activos_segunda_mitad",
    # Evaluaciones antes del corte
    "n_assessments_submitted", "mean_score", "n_failed_assessments",
    "n_assessments_due_completed", "n_assessments_missing",
    "completion_rate", "has_banked_assessment",
]

# Features relativas a la cohorte (módulo + presentación): robustas a cambios
# de escala entre presentaciones (p. ej. el drift de notas de BBB-2014J)
RELATIVAS = [
    "mean_score_z", "mean_score_pct",
    "total_clicks_rel", "n_active_days_rel", "n_distinct_materials_rel",
]
# Puntualidad de las entregas anteriores al corte
PUNTUALIDAD = ["anticipacion_media", "entregas_tarde"]
# Versiones absolutas que el modelo final reemplaza por las relativas
ABSOLUTAS = ["mean_score", "total_clicks", "n_active_days", "n_distinct_materials"]

# Lista final y ordenada de features que recibe el modelo
FEATURES_MODELO = [
    c for c in FEATURES_BASE + ["sin_actividad"] if c not in ABSOLUTAS
] + RELATIVAS + PUNTUALIDAD
NUMERICAS_MODELO = [c for c in FEATURES_MODELO if c not in NOMINALES]


# -------------------------------------------------------------------
# Carga
# -------------------------------------------------------------------
def cargar_tablas(data_dir):
    """Lee los CSV de OULAD. En OULAD, '?' representa un valor faltante."""
    data_dir = Path(data_dir)

    def leer(nombre, **kwargs):
        ruta = data_dir / nombre
        if not ruta.exists():
            raise FileNotFoundError(f"No se encontró {ruta}")
        return pd.read_csv(ruta, **kwargs)

    student_info = leer("studentInfo.csv", na_values=["?"])
    # Inconsistencia de formato conocida: "10-20" sin el "%"
    student_info["imd_band"] = student_info["imd_band"].replace("10-20", "10-20%")

    tablas = {
        "student_info": student_info,
        "student_vle": leer("studentVle.csv"),
        "student_registration": leer("studentRegistration.csv", na_values=["?"]),
        "courses": leer("courses.csv"),
        "assessments": leer("assessments.csv", na_values=["?"]),
        "student_assessment": leer("studentAssessment.csv", na_values=["?"]),
    }
    assert not tablas["student_info"].duplicated(KEYS_STUDENT).any()
    assert not tablas["student_registration"].duplicated(KEYS_STUDENT).any()
    assert not tablas["courses"].duplicated(KEYS_COURSE).any()
    return tablas


# -------------------------------------------------------------------
# Construcción del dataset
# -------------------------------------------------------------------
def _features_vle(student_vle, cutoff_day):
    """Actividad en el campus virtual con date < cutoff_day."""
    vle = student_vle.loc[student_vle["date"] < cutoff_day].copy()

    feats = vle.groupby(KEYS_STUDENT, as_index=False).agg(
        total_clicks=("sum_click", "sum"),
        n_active_days=("date", "nunique"),
        n_distinct_materials=("id_site", "nunique"),
        first_access_day=("date", "min"),
        last_access_day=("date", "max"),
    )
    feats["avg_clicks_per_active_day"] = feats["total_clicks"] / feats["n_active_days"]
    feats["days_since_last_access"] = cutoff_day - feats["last_access_day"]

    # Tendencia: proporción de actividad en la segunda mitad de la ventana
    # (solo actividad desde el inicio oficial del curso, día 0)
    durante = vle.loc[vle["date"].ge(0)].copy()
    durante["mitad_ventana"] = np.where(
        durante["date"] < cutoff_day / 2, "primera_mitad", "segunda_mitad")
    trend = durante.groupby(KEYS_STUDENT + ["mitad_ventana"], as_index=False).agg(
        clicks=("sum_click", "sum"), dias_activos=("date", "nunique"))
    trend = trend.pivot_table(index=KEYS_STUDENT, columns="mitad_ventana",
                              values=["clicks", "dias_activos"], fill_value=0)
    trend.columns = [f"{m}_{mitad}" for m, mitad in trend.columns]
    trend = trend.reset_index()

    totales = durante.groupby(KEYS_STUDENT, as_index=False).agg(
        total_clicks_durante_curso=("sum_click", "sum"),
        n_active_days_durante_curso=("date", "nunique"))
    trend = trend.merge(totales, on=KEYS_STUDENT, how="left", validate="one_to_one")
    trend["pct_clicks_segunda_mitad"] = (
        trend.get("clicks_segunda_mitad", 0) / trend["total_clicks_durante_curso"])
    trend["pct_dias_activos_segunda_mitad"] = (
        trend.get("dias_activos_segunda_mitad", 0) / trend["n_active_days_durante_curso"])
    trend = trend[KEYS_STUDENT + ["pct_clicks_segunda_mitad",
                                  "pct_dias_activos_segunda_mitad"]]
    return feats, trend


def _features_evaluaciones(assessments, student_assessment, cutoff_day):
    """Evaluaciones vencidas, entregas y notas conocidas antes del corte."""
    assessments = assessments.copy()
    student_assessment = student_assessment.copy()
    assessments["assessment_date"] = pd.to_numeric(assessments["date"], errors="coerce")
    student_assessment["score_num"] = pd.to_numeric(student_assessment["score"],
                                                    errors="coerce")

    eventos = student_assessment.merge(
        assessments[["id_assessment", "code_module", "code_presentation",
                     "assessment_date"]],
        on="id_assessment", how="left", validate="many_to_one")

    # A. Evaluaciones vencidas antes del corte (nivel curso)
    n_due = (assessments.loc[assessments["assessment_date"] < cutoff_day]
             .groupby(KEYS_COURSE, as_index=False)
             .agg(n_assessments_due=("id_assessment", "nunique")))

    # B. Entregas propias (no transferidas) antes del corte
    actuales = eventos.loc[eventos["is_banked"].eq(0)
                           & eventos["date_submitted"].lt(cutoff_day)].copy()
    actuales["failed_assessment"] = actuales["score_num"].lt(PASS_SCORE)
    # Días de anticipación respecto del vencimiento (negativo = entrega tarde)
    actuales["anticipacion"] = actuales["assessment_date"] - actuales["date_submitted"]
    entregas = actuales.groupby(KEYS_STUDENT, as_index=False).agg(
        n_assessments_submitted=("id_assessment", "nunique"),
        mean_score=("score_num", "mean"),
        n_failed_assessments=("failed_assessment", "sum"),
        anticipacion_media=("anticipacion", "mean"),
        entregas_tarde=("anticipacion", lambda x: (x < 0).sum()))

    # C. Evaluaciones vencidas que fueron completadas
    completadas = (eventos.loc[
        eventos["assessment_date"].lt(cutoff_day)
        & (eventos["is_banked"].eq(1)
           | (eventos["is_banked"].eq(0) & eventos["date_submitted"].lt(cutoff_day)))]
        .groupby(KEYS_STUDENT, as_index=False)
        .agg(n_assessments_due_completed=("id_assessment", "nunique")))

    # D. Evaluaciones transferidas de una presentación anterior (banked)
    banked = (eventos.loc[eventos["is_banked"].eq(1)]
              .groupby(KEYS_STUDENT, as_index=False)
              .agg(has_banked_assessment=("id_assessment", lambda x: 1)))

    # E. Nota relativa: posición del alumno en cada evaluación de su cohorte
    #    (id_assessment ya es propio de cada módulo-presentación)
    subm = actuales.loc[actuales["score_num"].notna()].copy()
    g = subm.groupby("id_assessment")["score_num"]
    subm["score_z"] = (subm["score_num"] - g.transform("mean")) / \
        g.transform("std").replace(0, np.nan)
    subm["score_pct"] = g.rank(pct=True)
    nota_rel = subm.groupby(KEYS_STUDENT, as_index=False).agg(
        mean_score_z=("score_z", "mean"), mean_score_pct=("score_pct", "mean"))

    return n_due, entregas, completadas, banked, nota_rel


def construir_dataset(data_dir, cutoff_day=CUTOFF_DAY):
    """Devuelve una fila por estudiante-módulo-presentación de la población
    objetivo, con las features del modelo final y el target `target_riesgo`
    (1 = Fail o Withdrawn posterior al corte, 0 = Pass o Distinction)."""
    t = cargar_tablas(data_dir)
    vle_feats, trend = _features_vle(t["student_vle"], cutoff_day)
    n_due, entregas, completadas, banked, nota_rel = _features_evaluaciones(
        t["assessments"], t["student_assessment"], cutoff_day)

    reg = t["student_registration"][KEYS_STUDENT + ["date_registration",
                                                    "date_unregistration"]]
    df = (t["student_info"]
          .merge(vle_feats, on=KEYS_STUDENT, how="left", validate="one_to_one")
          .merge(reg, on=KEYS_STUDENT, how="left", validate="one_to_one")
          .merge(t["courses"], on=KEYS_COURSE, how="left", validate="many_to_one"))

    # ---- Población objetivo: inscriptos y sin baja al momento del corte ----
    registro_tardio = df["date_registration"].notna() & \
        df["date_registration"].ge(cutoff_day)
    baja_hasta_corte = df["date_unregistration"].le(cutoff_day)
    # Withdrawn sin fecha de baja: no se puede saber si seguía activo al corte
    withdrawn_sin_fecha = df["final_result"].eq("Withdrawn") & \
        df["date_unregistration"].isna()
    df = df.loc[~registro_tardio & ~baja_hasta_corte & ~withdrawn_sin_fecha].copy()

    # ---- Target ----
    df["target_riesgo"] = df["final_result"].map(
        {"Pass": 0, "Distinction": 0, "Fail": 1, "Withdrawn": 1})
    assert df["target_riesgo"].notna().all()

    # ---- Evaluaciones y tendencia ----
    df = (df.merge(n_due, on=KEYS_COURSE, how="left", validate="many_to_one")
            .merge(entregas, on=KEYS_STUDENT, how="left", validate="one_to_one")
            .merge(completadas, on=KEYS_STUDENT, how="left", validate="one_to_one")
            .merge(banked, on=KEYS_STUDENT, how="left", validate="one_to_one"))
    conteos = ["n_assessments_due", "n_assessments_submitted", "n_failed_assessments",
               "n_assessments_due_completed", "has_banked_assessment"]
    df[conteos] = df[conteos].fillna(0)   # faltante = el evento no ocurrió
    # (la puntualidad queda NaN si no hubo entregas: el modelo lo trata como faltante)
    df["n_assessments_missing"] = df["n_assessments_due"] - df["n_assessments_due_completed"]
    df["completion_rate"] = np.where(
        df["n_assessments_due"] > 0,
        df["n_assessments_due_completed"] / df["n_assessments_due"], np.nan)
    df = df.merge(trend, on=KEYS_STUDENT, how="left", validate="one_to_one")

    # ---- Dataset de modelado: solo columnas permitidas (sin fugas) ----
    dm = df[["id_student", "code_presentation"] + FEATURES_BASE + PUNTUALIDAD
            + ["target_riesgo"]].copy()
    dm["sin_actividad"] = dm["total_clicks"].isna().astype(int)
    dm["target_riesgo"] = dm["target_riesgo"].astype(int)

    # ---- Features relativas a la cohorte ----
    dm = dm.merge(nota_rel, on=KEYS_STUDENT, how="left", validate="one_to_one")
    for col in ["total_clicks", "n_active_days", "n_distinct_materials"]:
        mediana = dm.groupby(["code_module", "code_presentation"])[col].transform("median")
        dm[f"{col}_rel"] = dm[col] / mediana

    assert not dm.duplicated(KEYS_STUDENT).any()
    return dm.reset_index(drop=True)


def construir_modelo(semilla=42):
    """Modelo final: HistGradientBoosting con las nominales como categóricas."""
    from sklearn.compose import ColumnTransformer
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import OrdinalEncoder

    prep = ColumnTransformer([
        ("cat", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=np.nan),
         NOMINALES),
        ("num", "passthrough", NUMERICAS_MODELO),
    ])
    modelo = HistGradientBoostingClassifier(
        max_iter=400, learning_rate=0.04, max_leaf_nodes=15, min_samples_leaf=80,
        l2_regularization=1.0,
        categorical_features=list(range(len(NOMINALES))),  # las primeras columnas
        random_state=semilla)
    return Pipeline([("prep", prep), ("modelo", modelo)])


def preparar_X(df):
    """Aplica el mapeo ordinal fijo y devuelve las features del modelo, en orden."""
    X = df[FEATURES_MODELO].copy()
    for col, mapeo in MAPEOS_ORDINALES.items():
        X[col] = X[col].map(mapeo)
    for col in NOMINALES:
        X[col] = X[col].astype(object)
    return X
