"""Script reproducible de entrenamiento del modelo de satisfacción de pasajeros."""

from pathlib import Path
import joblib
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from src.preprocess import cargar_y_preparar_datos, construir_preprocesador

RUTA_DATOS = Path("data/airline_passenger_satisfaction.csv")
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


if __name__ == "__main__":
    entrenar_y_guardar()