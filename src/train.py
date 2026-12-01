"""Script reproducible de entrenamiento del modelo de satisfacción de pasajeros."""

import json
import sqlite3
from pathlib import Path
import joblib
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from src.preprocess import (
    COLS_CAT,
    COLS_NUM,
    cargar_y_preparar_datos,
    construir_preprocesador,
    limpiar_dataframe,
)

RUTA_DATOS = Path("data/airline_passenger_satisfaction.csv")
RUTA_DB = Path("data/predicciones.db")
RUTA_MODELO = Path("models/modelo_satisfaccion.joblib")

# Hiperparámetros óptimos hallados mediante 5-Fold + RandomizedSearchCV en 02_modelado.ipynb
MEJORES_PARAMS = {
    "max_iter": 150,
    "learning_rate": 0.05,
    "max_depth": None,
    "max_leaf_nodes": 127,
    "min_samples_leaf": 15,
    "l2_regularization": 0.0,
    "random_state": 42,
}


def entrenar_y_guardar(
    ruta_csv: Path = RUTA_DATOS,
    ruta_modelo: Path = RUTA_MODELO,
) -> dict:
    """Entrena el Pipeline final, evalúa overfitting y guarda el modelo en disco."""
    X, y = cargar_y_preparar_datos(ruta_csv)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )

    pipeline = Pipeline([
        ("prep", construir_preprocesador()),
        ("model", HistGradientBoostingClassifier(**MEJORES_PARAMS)),
    ])

    pipeline.fit(X_train, y_train)

    acc_train = accuracy_score(y_train, pipeline.predict(X_train)) * 100
    acc_test = accuracy_score(y_test, pipeline.predict(X_test)) * 100
    overfitting = acc_train - acc_test
    f1_test = f1_score(y_test, pipeline.predict(X_test)) * 100
    roc_test = roc_auc_score(y_test, pipeline.predict_proba(X_test)[:, 1])

    ruta_modelo.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, ruta_modelo)

    metricas = {
        "acc_train": acc_train,
        "acc_test": acc_test,
        "overfitting_pp": overfitting,
        "f1_test": f1_test,
        "roc_auc_test": roc_test,
    }
    print(f"Modelo guardado en: {ruta_modelo}")
    print(f"Accuracy Train: {acc_train:.2f}% | Test: {acc_test:.2f}% | Overfitting: {overfitting:.2f} pp")
    print(f"F1 Test: {f1_test:.2f}% | ROC-AUC Test: {roc_test:.4f}")
    return metricas


def reentrenar_con_feedback(
    ruta_csv: Path = RUTA_DATOS,
    ruta_db: Path = RUTA_DB,
    ruta_modelo: Path = RUTA_MODELO,
) -> dict:
    """Reentrena el modelo sumando en memoria los registros confirmados (no pendientes) de SQLite."""
    if not ruta_db.exists():
        raise ValueError("Todavía no existe la base de datos de feedback.")

    with sqlite3.connect(ruta_db) as conn:
        df_fb = pd.read_sql_query(
            "SELECT datos_json, feedback_real FROM predicciones WHERE feedback_real IS NOT NULL",
            conn,
        )

    if len(df_fb) == 0:
        raise ValueError("No hay registros con feedback confirmado (no pendientes) para reentrenar.")

    # 1. Datos históricos base (el CSV original NO se modifica)
    X_base, y_base = cargar_y_preparar_datos(ruta_csv)

    # 2. Nuevos registros confirmados en SQLite
    filas_nuevas = [json.loads(txt) for txt in df_fb["datos_json"]]
    X_nuevos = limpiar_dataframe(pd.DataFrame(filas_nuevas))[COLS_CAT + COLS_NUM]
    y_nuevos = df_fb["feedback_real"].astype("int8").reset_index(drop=True)

    # Alineamos tipos a texto en categóricas antes de concatenar para evitar conflictos de categorías
    X_total = pd.concat([X_base.astype({c: "object" for c in COLS_CAT}), X_nuevos], ignore_index=True)
    y_total = pd.concat([y_base.reset_index(drop=True), y_nuevos], ignore_index=True)

    X_train, X_test, y_train, y_test = train_test_split(
        X_total, y_total, test_size=0.20, random_state=42, stratify=y_total
    )

    pipeline = Pipeline([
        ("prep", construir_preprocesador()),
        ("model", HistGradientBoostingClassifier(**MEJORES_PARAMS)),
    ])
    pipeline.fit(X_train, y_train)

    acc_train = accuracy_score(y_train, pipeline.predict(X_train)) * 100
    acc_test = accuracy_score(y_test, pipeline.predict(X_test)) * 100
    overfitting = acc_train - acc_test
    f1_test = f1_score(y_test, pipeline.predict(X_test)) * 100
    roc_test = roc_auc_score(y_test, pipeline.predict_proba(X_test)[:, 1])

    # Control de calidad (quality gate): solo reemplazamos el modelo si cumple las métricas mínimas
    aprobado = (acc_test >= 95.0) and (overfitting < 5.0)
    if aprobado:
        ruta_modelo.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(pipeline, ruta_modelo)

    return {
        "nuevos_registros": len(df_fb),
        "total_registros": len(X_total),
        "acc_train": round(acc_train, 2),
        "acc_test": round(acc_test, 2),
        "overfitting_pp": round(overfitting, 2),
        "f1_test": round(f1_test, 2),
        "roc_auc_test": round(roc_test, 4),
        "modelo_actualizado": aprobado,
    }


if __name__ == "__main__":
    entrenar_y_guardar()