"""Módulo de inferencia (predicción) y persistencia de feedback/datos nuevos en SQLite."""

import json
import sqlite3
from datetime import datetime
from pathlib import Path
import joblib
import pandas as pd

from src.preprocess import COLS_CAT, COLS_NUM, limpiar_dataframe

RUTA_MODELO = Path("models/modelo_satisfaccion.joblib")
RUTA_DB = Path("data/predicciones.db")


# --- BLOQUE 1: Cargar el modelo entrenado ---
def cargar_modelo(ruta_modelo: Path = RUTA_MODELO):
    """Carga el Pipeline completo (preprocesador + HistGradientBoosting) desde disco."""
    if not ruta_modelo.exists():
        raise FileNotFoundError(
            f"No se encontró el modelo en {ruta_modelo}. Ejecuta primero: python -m src.train"
        )
    return joblib.load(ruta_modelo)


# --- BLOQUE 2: Predecir un pasajero nuevo ---
def predecir_pasajero(datos_pasajero: dict, modelo=None) -> dict:
    """Recibe un diccionario con las 22 variables de un pasajero y devuelve predicción y probabilidad."""
    if modelo is None:
        modelo = cargar_modelo()

    df_fila = pd.DataFrame([datos_pasajero])
    df_fila = limpiar_dataframe(df_fila)
    X_fila = df_fila[COLS_CAT + COLS_NUM]

    pred = int(modelo.predict(X_fila)[0])
    prob_sat = float(modelo.predict_proba(X_fila)[0, 1]) * 100

    return {
        "prediccion": pred,
        "etiqueta": "Satisfecho" if pred == 1 else "Neutral o Insatisfecho",
        "prob_satisfecho": round(prob_sat, 2),
    }


# --- BLOQUE 3: Base de datos SQLite (guardar predicciones y datos nuevos) ---
def inicializar_db(ruta_db: Path = RUTA_DB) -> None:
    """Crea la tabla de predicciones y feedback en SQLite si todavía no existe."""
    ruta_db.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(ruta_db) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS predicciones (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                fecha TEXT NOT NULL,
                clase TEXT,
                tipo_viaje TEXT,
                tipo_cliente TEXT,
                datos_json TEXT NOT NULL,
                prediccion INTEGER NOT NULL,
                prob_satisfecho REAL NOT NULL,
                feedback_real INTEGER
            )
            """
        )


def guardar_prediccion(datos_pasajero: dict, resultado: dict, ruta_db: Path = RUTA_DB) -> int:
    """Inserta una predicción y sus 22 variables en SQLite; devuelve el ID del registro."""
    inicializar_db(ruta_db)
    with sqlite3.connect(ruta_db) as conn:
        cursor = conn.execute(
            """
            INSERT INTO predicciones (
                fecha, clase, tipo_viaje, tipo_cliente,
                datos_json, prediccion, prob_satisfecho, feedback_real
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, NULL)
            """,
            (
                datetime.now().isoformat(timespec="seconds"),
                datos_pasajero.get("Class"),
                datos_pasajero.get("Type of Travel"),
                datos_pasajero.get("Customer Type"),
                json.dumps(datos_pasajero, ensure_ascii=False),
                resultado["prediccion"],
                resultado["prob_satisfecho"],
            ),
        )
        return int(cursor.lastrowid)


# --- BLOQUE 4: Registrar feedback real y calcular métricas en producción ---
def guardar_feedback(registro_id: int, satisfaccion_real: int, ruta_db: Path = RUTA_DB) -> None:
    """Actualiza el valor real (1 = Satisfecho, 0 = Neutral/Insatisfecho) para monitorizar rendimiento."""
    inicializar_db(ruta_db)
    with sqlite3.connect(ruta_db) as conn:
        conn.execute(
            "UPDATE predicciones SET feedback_real = ? WHERE id = ?",
            (int(satisfaccion_real), int(registro_id)),
        )


def obtener_metricas_produccion(ruta_db: Path = RUTA_DB) -> dict:
    """Devuelve estadísticas en tiempo real de las predicciones y el feedback guardado en SQLite."""
    inicializar_db(ruta_db)
    with sqlite3.connect(ruta_db) as conn:
        df_db = pd.read_sql_query("SELECT * FROM predicciones ORDER BY id DESC", conn)

    total = len(df_db)
    con_feedback = df_db["feedback_real"].dropna()
    n_feedback = len(con_feedback)

    if n_feedback > 0:
        df_fb = df_db.dropna(subset=["feedback_real"])
        aciertos = (df_fb["prediccion"] == df_fb["feedback_real"]).mean() * 100
    else:
        aciertos = None

    return {
        "total_predicciones": total,
        "total_con_feedback": n_feedback,
        "accuracy_produccion": round(aciertos, 2) if aciertos is not None else None,
        "historial": df_db,
    }


# --- BLOQUE 5: Prueba rápida desde terminal ---
if __name__ == "__main__":
    ejemplo = {
        "Gender": "Male",
        "Customer Type": "Loyal Customer",
        "Age": 35,
        "Type of Travel": "Business travel",
        "Class": "Eco",
        "Flight Distance": 800,
        "Inflight wifi service": 2,
        "Departure/Arrival time convenient": 3,
        "Ease of Online booking": 2,
        "Gate location": 3,
        "Food and drink": 3,
        "Online boarding": 2,
        "Seat comfort": 3,
        "Inflight entertainment": 3,
        "On-board service": 3,
        "Leg room service": 3,
        "Baggage handling": 4,
        "Checkin service": 3,
        "Inflight service": 4,
        "Cleanliness": 3,
        "Departure Delay in Minutes": 15,
        "Arrival Delay in Minutes": 15,
    }
    res = predecir_pasajero(ejemplo)
    print("Resultado de prueba:", res)