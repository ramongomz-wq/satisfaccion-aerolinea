"""Tests unitarios de validación de preprocesamiento, inferencia y métricas mínimas."""

from pathlib import Path
import pandas as pd
import pytest
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import train_test_split

from src.predict import cargar_modelo, predecir_pasajero, recomendar_mejoras
from src.preprocess import COLS_CAT, COLS_NUM, cargar_y_preparar_datos, limpiar_dataframe

RUTA_CSV = Path("data/airline_passenger_satisfaction.csv")
RUTA_MODELO = Path("models/modelo_satisfaccion.joblib")


def test_limpiar_dataframe_imputa_nulos_y_elimina_ids():
    """Verifica que limpiar_dataframe imputa Arrival Delay con Departure Delay y elimina IDs."""
    df_prueba = pd.DataFrame([
        {
            "Unnamed: 0": 0,
            "id": 99999,
            "Departure Delay in Minutes": 25,
            "Arrival Delay in Minutes": None,
            "Class": "Eco",
        }
    ])
    limpio = limpiar_dataframe(df_prueba)
    assert "Unnamed: 0" not in limpio.columns
    assert "id" not in limpio.columns
    assert limpio["Arrival Delay in Minutes"].isna().sum() == 0
    assert int(limpio["Arrival Delay in Minutes"].iloc[0]) == 25


def test_cargar_y_preparar_datos_downcasting_y_sin_nulos():
    """Comprueba la carga del dataset con tipos optimizados (int8/int16/category) y 0 nulos."""
    X, y = cargar_y_preparar_datos(RUTA_CSV)
    assert X.shape[1] == len(COLS_CAT) + len(COLS_NUM) == 22
    assert X.isna().sum().sum() == 0
    assert str(X["Inflight wifi service"].dtype) == "int8"
    assert str(X["Arrival Delay in Minutes"].dtype) == "int16"
    assert str(X["Class"].dtype) == "category"
    assert set(y.unique()) == {0, 1}


def test_predecir_pasajero_formato_valido():
    """Comprueba que la inferencia devuelve predicción binaria, etiqueta limpia y probabilidad 0–100."""
    modelo = cargar_modelo(RUTA_MODELO)
    pasajero = {
        "Gender": "Male",
        "Customer Type": "Loyal Customer",
        "Age": 34,
        "Type of Travel": "Business travel",
        "Class": "Eco",
        "Flight Distance": 850,
        "Inflight wifi service": 2,
        "Departure/Arrival time convenient": 3,
        "Ease of Online booking": 2,
        "Gate location": 3,
        "Food and drink": 2,
        "Online boarding": 2,
        "Seat comfort": 3,
        "Inflight entertainment": 2,
        "On-board service": 3,
        "Leg room service": 3,
        "Baggage handling": 3,
        "Checkin service": 3,
        "Inflight service": 3,
        "Cleanliness": 3,
        "Departure Delay in Minutes": 15,
        "Arrival Delay in Minutes": 15,
    }
    res = predecir_pasajero(pasajero, modelo=modelo)
    assert res["prediccion"] in (0, 1)
    assert res["etiqueta"] in ("Satisfecho", "Insatisfecho")
    assert 0.0 <= res["prob_satisfecho"] <= 100.0


def test_recomendar_mejoras_sube_probabilidad_cliente_insatisfecho():
    """Comprueba que el recomendador prescriptivo encuentra un plan que eleva la probabilidad."""
    modelo = cargar_modelo(RUTA_MODELO)
    pasajero_insat = {
        "Gender": "Male",
        "Customer Type": "Loyal Customer",
        "Age": 34,
        "Type of Travel": "Business travel",
        "Class": "Eco",
        "Flight Distance": 850,
        "Inflight wifi service": 2,
        "Departure/Arrival time convenient": 3,
        "Ease of Online booking": 2,
        "Gate location": 3,
        "Food and drink": 2,
        "Online boarding": 2,
        "Seat comfort": 3,
        "Inflight entertainment": 2,
        "On-board service": 3,
        "Leg room service": 3,
        "Baggage handling": 3,
        "Checkin service": 3,
        "Inflight service": 3,
        "Cleanliness": 3,
        "Departure Delay in Minutes": 15,
        "Arrival Delay in Minutes": 15,
    }
    rec = recomendar_mejoras(pasajero_insat, modelo=modelo, objetivo_prob=50.0)
    assert rec["objetivo_alcanzado"] is True
    assert rec["prob_final"] >= 50.0
    assert len(rec["plan_minimo"]) >= 1


def test_metricas_minimas_y_overfitting_menor_5_por_ciento():
    """Valida los umbrales mínimos exigidos en el proyecto: Accuracy ≥ 95 %, ROC ≥ 0.99 y Overfitting < 5 %."""
    X, y = cargar_y_preparar_datos(RUTA_CSV)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )
    modelo = cargar_modelo(RUTA_MODELO)

    acc_train = accuracy_score(y_train, modelo.predict(X_train)) * 100
    acc_test = accuracy_score(y_test, modelo.predict(X_test)) * 100
    overfitting = acc_train - acc_test
    f1 = f1_score(y_test, modelo.predict(X_test)) * 100
    roc = roc_auc_score(y_test, modelo.predict_proba(X_test)[:, 1])

    assert acc_test >= 95.0, f"Accuracy Test demasiado baja: {acc_test:.2f}%"
    assert f1 >= 94.0, f"F1 Test demasiado bajo: {f1:.2f}%"
    assert roc >= 0.99, f"ROC-AUC Test demasiado bajo: {roc:.4f}"
    assert overfitting < 5.0, f"Overfitting supera el 5%: {overfitting:.2f} pp"
