"""Funciones de carga, limpieza y preprocesamiento del dataset de satisfacción."""

from pathlib import Path
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

COLS_CAT = ["Gender", "Customer Type", "Type of Travel", "Class"]

COLS_NUM = [
    "Age",
    "Flight Distance",
    "Inflight wifi service",
    "Departure/Arrival time convenient",
    "Ease of Online booking",
    "Gate location",
    "Food and drink",
    "Online boarding",
    "Seat comfort",
    "Inflight entertainment",
    "On-board service",
    "Leg room service",
    "Baggage handling",
    "Checkin service",
    "Inflight service",
    "Cleanliness",
    "Departure Delay in Minutes",
    "Arrival Delay in Minutes",
]

DTYPES_OPTIMIZADOS = {
    "Age": "int8",
    "Inflight wifi service": "int8",
    "Departure/Arrival time convenient": "int8",
    "Ease of Online booking": "int8",
    "Gate location": "int8",
    "Food and drink": "int8",
    "Online boarding": "int8",
    "Seat comfort": "int8",
    "Inflight entertainment": "int8",
    "On-board service": "int8",
    "Leg room service": "int8",
    "Baggage handling": "int8",
    "Checkin service": "int8",
    "Inflight service": "int8",
    "Cleanliness": "int8",
    "Flight Distance": "int16",
    "Departure Delay in Minutes": "int16",
    "Gender": "category",
    "Customer Type": "category",
    "Type of Travel": "category",
    "Class": "category",
    "satisfaction": "category",
}


def limpiar_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Aplica las reglas de limpieza definidas en el EDA."""
    df = df.copy()
    # Imputar nulos de Arrival Delay con Departure Delay (corr = 0,97)
    if "Arrival Delay in Minutes" in df.columns and "Departure Delay in Minutes" in df.columns:
        df["Arrival Delay in Minutes"] = (
            df["Arrival Delay in Minutes"]
            .fillna(df["Departure Delay in Minutes"])
            .astype("int16")
        )
    # Eliminar columnas identificadoras si existen
    df = df.drop(columns=["Unnamed: 0", "id"], errors="ignore")
    return df


def cargar_y_preparar_datos(ruta_csv: str | Path) -> tuple[pd.DataFrame, pd.Series]:
    """Carga el CSV con downcasting, limpia y separa X e y (1 = satisfied, 0 = neutral/dissatisfied)."""
    df = pd.read_csv(ruta_csv, dtype=DTYPES_OPTIMIZADOS)
    df = limpiar_dataframe(df)
    y = (df["satisfaction"] == "satisfied").astype("int8")
    X = df[COLS_CAT + COLS_NUM]
    return X, y


def construir_preprocesador() -> ColumnTransformer:
    """Construye el ColumnTransformer (StandardScaler + OneHotEncoder)."""
    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), COLS_NUM),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), COLS_CAT),
        ]
    )
