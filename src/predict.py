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

SERVICIOS_ACCIONABLES = {
    "Inflight wifi service": "WiFi a bordo",
    "Online boarding": "Embarque online",
    "Ease of Online booking": "Facilidad reserva online",
    "Inflight entertainment": "Entretenimiento a bordo",
    "Seat comfort": "Comodidad del asiento",
    "Leg room service": "Espacio para piernas",
    "On-board service": "Servicio a bordo",
    "Inflight service": "Atención en vuelo",
    "Baggage handling": "Gestión de equipaje",
    "Checkin service": "Servicio de check-in",
    "Cleanliness": "Limpieza",
    "Food and drink": "Comida y bebida",
    "Gate location": "Ubicación de puerta",
    "Departure/Arrival time convenient": "Horario conveniente",
}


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
        "etiqueta": "Satisfecho" if pred == 1 else "Insatisfecho",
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
def guardar_feedback(registro_id: int, satisfaccion_real: int | None, ruta_db: Path = RUTA_DB) -> None:
    """Actualiza el valor real (1 = Satisfecho, 0 = Neutral/Insatisfecho, None = Pendiente)."""
    inicializar_db(ruta_db)
    valor_sql = None if satisfaccion_real is None else int(satisfaccion_real)
    with sqlite3.connect(ruta_db) as conn:
        conn.execute(
            "UPDATE predicciones SET feedback_real = ? WHERE id = ?",
            (valor_sql, int(registro_id)),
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


# --- BLOQUE 4B: Recomendador prescriptivo (análisis contrafactual) ---
def _predecir_lote_probs(filas: list[dict], modelo) -> list[float]:
    """Predice probabilidades de satisfacción (%) para un lote de escenarios en una sola llamada."""
    df_lote = limpiar_dataframe(pd.DataFrame(filas))[COLS_CAT + COLS_NUM]
    probs = modelo.predict_proba(df_lote)[:, 1] * 100
    return [float(p) for p in probs]


def recomendar_mejoras(
    datos_pasajero: dict,
    modelo=None,
    objetivo_prob: float = 50.0,
    max_pasos: int = 4,
) -> dict:
    """Calcula el impacto individual de cada servicio y el plan mínimo para llevar al cliente a Satisfecho."""
    if modelo is None:
        modelo = cargar_modelo()

    base = predecir_pasajero(datos_pasajero, modelo=modelo)
    prob_base = base["prob_satisfecho"]

    # 1. Impacto individual de subir cada servicio mejorable (< 5) a 5
    escenarios_ind = []
    meta_ind = []
    for col, nombre_es in SERVICIOS_ACCIONABLES.items():
        val_actual = int(datos_pasajero[col])
        if val_actual < 5:
            copia = datos_pasajero.copy()
            copia[col] = 5
            escenarios_ind.append(copia)
            meta_ind.append((col, nombre_es, val_actual, 5))

    ranking_individual = []
    if escenarios_ind:
        probs_ind = _predecir_lote_probs(escenarios_ind, modelo)
        for (col, nombre_es, val_ini, val_fin), prob_nueva in zip(meta_ind, probs_ind):
            ranking_individual.append({
                "columna": col,
                "servicio": nombre_es,
                "valor_actual": val_ini,
                "valor_sugerido": val_fin,
                "prob_resultante": round(prob_nueva, 2),
                "ganancia_pp": round(prob_nueva - prob_base, 2),
            })
        ranking_individual.sort(key=lambda x: x["ganancia_pp"], reverse=True)

    # 2. Plan mínimo paso a paso (greedy counterfactual) hasta superar objetivo_prob
    ya_satisfecho = prob_base >= objetivo_prob
    plan_minimo = []
    estado = datos_pasajero.copy()
    prob_actual = prob_base
    usados = set()

    if not ya_satisfecho:
        for _ in range(max_pasos):
            if prob_actual >= objetivo_prob:
                break
            candidatos = []
            meta_cand = []
            for col, nombre_es in SERVICIOS_ACCIONABLES.items():
                if col in usados:
                    continue
                val_ini = int(estado[col])
                for objetivo_nota in (4, 5):
                    if val_ini < objetivo_nota:
                        copia = estado.copy()
                        copia[col] = objetivo_nota
                        candidatos.append(copia)
                        meta_cand.append((col, nombre_es, val_ini, objetivo_nota))

            if not candidatos:
                break

            probs_cand = _predecir_lote_probs(candidatos, modelo)

            # Preferimos una mejora menor (nota 4) si ya cumple el objetivo; si no, la mayor ganancia
            cumplen = [
                (m, p) for m, p in zip(meta_cand, probs_cand) if p >= objetivo_prob
            ]
            if cumplen:
                # Entre las que ya alcanzan el objetivo, elegimos el menor salto (nota 4 antes que 5) y mayor prob
                mejor_meta, mejor_prob = min(
                    cumplen, key=lambda item: (item[0][3] - item[0][2], -item[1])
                )
            else:
                mejor_meta, mejor_prob = max(zip(meta_cand, probs_cand), key=lambda item: item[1])

            ganancia = mejor_prob - prob_actual
            if ganancia <= 0.1:
                break

            col_win, nombre_win, val_ini, val_fin = mejor_meta
            estado[col_win] = val_fin
            usados.add(col_win)
            plan_minimo.append({
                "paso": len(plan_minimo) + 1,
                "columna": col_win,
                "servicio": nombre_win,
                "de": val_ini,
                "a": val_fin,
                "ganancia_pp": round(ganancia, 2),
                "prob_tras_paso": round(mejor_prob, 2),
            })
            prob_actual = mejor_prob

    return {
        "base": base,
        "objetivo_prob": objetivo_prob,
        "ya_satisfecho": ya_satisfecho,
        "objetivo_alcanzado": prob_actual >= objetivo_prob,
        "prob_final": round(prob_actual, 2),
        "plan_minimo": plan_minimo,
        "ranking_individual": ranking_individual,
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