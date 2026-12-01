"""Aplicación web Streamlit para predecir, recomendar mejoras y monitorizar la satisfacción."""

import json
import sys
from pathlib import Path
import pandas as pd
import streamlit as st

# Aseguramos que la raíz del proyecto esté en sys.path (local, Docker y Streamlit Cloud)
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.predict import (
    cargar_modelo,
    guardar_feedback,
    guardar_prediccion,
    obtener_metricas_produccion,
    predecir_pasajero,
    recomendar_mejoras,
)
from src.train import reentrenar_con_feedback

RUTA_DATOS = ROOT_DIR / "data" / "airline_passenger_satisfaction.csv"
RUTA_MODELO = ROOT_DIR / "models" / "modelo_satisfaccion.joblib"
RUTA_DB = ROOT_DIR / "data" / "predicciones.db"

# Mapeos Español (interfaz) <-> Inglés (modelo entrenado)
MAP_GENERO = {"Mujer": "Female", "Hombre": "Male"}
MAP_FIDELIDAD = {"Cliente fiel": "Loyal Customer", "Cliente no fiel": "disloyal Customer"}
MAP_VIAJE = {"Viaje de negocios": "Business travel", "Viaje personal": "Personal Travel"}
MAP_CLASE = {"Turista (Eco)": "Eco", "Turista Superior (Eco Plus)": "Eco Plus", "Business": "Business"}

INV_FIDELIDAD = {v: k for k, v in MAP_FIDELIDAD.items()}
INV_VIAJE = {v: k for k, v in MAP_VIAJE.items()}
INV_CLASE = {v: k for k, v in MAP_CLASE.items()}

TXT_SATISFECHO = "🟢 Satisfecho"
TXT_INSATISFECHO = "🔴 Insatisfecho"
TXT_PENDIENTE = "⚪ Pendiente"

st.set_page_config(
    page_title="Satisfacción de Pasajeros · ML",
    page_icon="✈️",
    layout="wide",
)

# Inicializamos estado de sesión en un solo lugar
st.session_state.setdefault("form_version", 0)


@st.cache_resource
def get_modelo():
    """Carga el Pipeline entrenado una sola vez y lo mantiene en caché."""
    return cargar_modelo(RUTA_MODELO)


def formatear_estado_tabla(valor) -> str:
    """Convierte 1/0/NaN en etiqueta binaria limpia con indicador de color."""
    if pd.isna(valor):
        return TXT_PENDIENTE
    return TXT_SATISFECHO if int(valor) == 1 else TXT_INSATISFECHO


def mostrar_estado_coloreado(titulo: str, es_satisfecho: bool) -> None:
    """Muestra un bloque de estado en verde (Satisfecho) o rojo (Insatisfecho)."""
    st.caption(titulo)
    if es_satisfecho:
        st.markdown("### :green[Satisfecho]")
    else:
        st.markdown("### :red[Insatisfecho]")


@st.dialog("ℹ️ Acerca del proyecto y el modelo")
def mostrar_acerca_de():
    """Ventana modal con métricas del modelo, dataset y equipo."""
    st.markdown("Sistema predictivo y prescriptivo de satisfacción de pasajeros de aerolínea.")
    st.divider()
    st.markdown("**Rendimiento del modelo ganador en Test (`20.781` pasajeros)**")
    c1, c2 = st.columns(2)
    c1.metric("Accuracy", "96,48 %")
    c2.metric("F1-Score", "95,88 %")
    c3, c4 = st.columns(2)
    c3.metric("ROC-AUC", "0,9956")
    c4.metric("Overfitting", "1,13 pp (< 5 %)")
    st.divider()
    st.markdown(
        "- **Algoritmo ganador:** `HistGradientBoostingClassifier` "
        "(validado con `5-Fold CV` y optimizado con `RandomizedSearchCV`)\n"
        "- **Dataset:** `103.904` pasajeros · `22` variables predictoras · RAM optimizada (`-81,3 %`)\n"
        "- **Persistencia:** Base de datos `SQLite` (`data/predicciones.db`) para feedback y reentrenamiento\n"
        "- **Equipo:** Ray (Xiquilin) & Ramon_G@Katana"
    )


modelo = get_modelo()

# --- CABECERA PRINCIPAL (100 % ANCHO DE PANTALLA) ---
h_col1, h_col2 = st.columns([5, 1], vertical_alignment="center")
with h_col1:
    st.title("✈️ Predictor de Satisfacción de Pasajeros")
    st.caption(
        "Clasificación binaria · Recomendador prescriptivo · Simulador *What-if* · Actualización de datos en SQLite"
    )
with h_col2:
    if st.button("ℹ️ Acerca de...", width="stretch"):
        mostrar_acerca_de()

tab_pred, tab_rec, tab_sim, tab_mon = st.tabs([
    "✈️ Predictor y Feedback",
    "💡 Recomendador",
    "🎛️ Simulador 'Qué pasaría si...'",
    "🔄 Actualización de datos",
])

# ==============================================================================
# PESTAÑA 1: PREDICTOR INDIVIDUAL + REINICIO + FEEDBACK EN SQLITE
# ==============================================================================
with tab_pred:
    col_t1, col_t2 = st.columns([4, 1], vertical_alignment="bottom")
    col_t1.subheader("Introduce los datos del pasajero")
    if col_t2.button("🔄 Reiniciar predicción", width="stretch"):
        st.session_state["form_version"] += 1
        for k in ("ultimo_id", "ultimo_resultado", "ultimo_datos", "feedback_enviado"):
            st.session_state.pop(k, None)
        st.rerun()

    fv = st.session_state["form_version"]

    with st.form(f"form_pasajero_{fv}"):
        c1, c2, c3 = st.columns(3)

        with c1:
            st.markdown("**Perfil y vuelo**")
            gender_es = st.selectbox("Género", list(MAP_GENERO.keys()), key=f"p1_gen_{fv}")
            customer_es = st.selectbox("Fidelidad del cliente", list(MAP_FIDELIDAD.keys()), key=f"p1_fid_{fv}")
            age = st.number_input("Edad", min_value=7, max_value=95, value=35, key=f"p1_age_{fv}")
            travel_es = st.selectbox("Tipo de viaje", list(MAP_VIAJE.keys()), key=f"p1_trv_{fv}")
            class_es = st.selectbox("Clase del billete", list(MAP_CLASE.keys()), key=f"p1_cls_{fv}")
            distance = st.number_input("Distancia del vuelo (millas)", min_value=30, max_value=6000, value=900, key=f"p1_dst_{fv}")
            dep_delay = st.number_input("Retraso en salida (min)", min_value=0, max_value=1600, value=10, key=f"p1_dep_{fv}")
            arr_delay = st.number_input("Retraso en llegada (min)", min_value=0, max_value=1600, value=10, key=f"p1_arr_{fv}")

        with c2:
            st.markdown("**Experiencia digital y embarque (0–5)**")
            wifi = st.slider("WiFi a bordo", 0, 5, 2, key=f"p1_wifi_{fv}")
            online_boarding = st.slider("Embarque online", 0, 5, 2, key=f"p1_ob_{fv}")
            online_booking = st.slider("Facilidad reserva online", 0, 5, 2, key=f"p1_book_{fv}")
            time_conv = st.slider("Horario conveniente", 0, 5, 3, key=f"p1_time_{fv}")
            gate_loc = st.slider("Ubicación de la puerta", 0, 5, 3, key=f"p1_gate_{fv}")
            checkin = st.slider("Servicio de check-in", 0, 5, 3, key=f"p1_chk_{fv}")
            baggage = st.slider("Gestión de equipaje", 0, 5, 4, key=f"p1_bag_{fv}")

        with c3:
            st.markdown("**Experiencia en cabina (0–5)**")
            entertainment = st.slider("Entretenimiento a bordo", 0, 5, 3, key=f"p1_ent_{fv}")
            seat_comfort = st.slider("Comodidad del asiento", 0, 5, 3, key=f"p1_seat_{fv}")
            leg_room = st.slider("Espacio para piernas", 0, 5, 3, key=f"p1_leg_{fv}")
            onboard_srv = st.slider("Servicio a bordo", 0, 5, 3, key=f"p1_onb_{fv}")
            inflight_srv = st.slider("Atención en vuelo", 0, 5, 4, key=f"p1_inf_{fv}")
            food = st.slider("Comida y bebida", 0, 5, 3, key=f"p1_food_{fv}")
            cleanliness = st.slider("Limpieza", 0, 5, 3, key=f"p1_cln_{fv}")

        submitted = st.form_submit_button("🔮 Predecir satisfacción", type="primary", width="stretch")

    if submitted:
        datos_pasajero = {
            "Gender": MAP_GENERO[gender_es],
            "Customer Type": MAP_FIDELIDAD[customer_es],
            "Age": int(age),
            "Type of Travel": MAP_VIAJE[travel_es],
            "Class": MAP_CLASE[class_es],
            "Flight Distance": int(distance),
            "Inflight wifi service": int(wifi),
            "Departure/Arrival time convenient": int(time_conv),
            "Ease of Online booking": int(online_booking),
            "Gate location": int(gate_loc),
            "Food and drink": int(food),
            "Online boarding": int(online_boarding),
            "Seat comfort": int(seat_comfort),
            "Inflight entertainment": int(entertainment),
            "On-board service": int(onboard_srv),
            "Leg room service": int(leg_room),
            "Baggage handling": int(baggage),
            "Checkin service": int(checkin),
            "Inflight service": int(inflight_srv),
            "Cleanliness": int(cleanliness),
            "Departure Delay in Minutes": int(dep_delay),
            "Arrival Delay in Minutes": int(arr_delay),
        }
        resultado = predecir_pasajero(datos_pasajero, modelo=modelo)
        reg_id = guardar_prediccion(datos_pasajero, resultado, ruta_db=RUTA_DB)

        st.session_state["ultimo_id"] = reg_id
        st.session_state["ultimo_resultado"] = resultado
        st.session_state["ultimo_datos"] = datos_pasajero
        st.session_state["feedback_enviado"] = False

    if "ultimo_resultado" in st.session_state:
        res = st.session_state["ultimo_resultado"]
        st.divider()
        with st.container(border=True):
            col_r1, col_r2 = st.columns([2, 1])
            with col_r1:
                if res["prediccion"] == 1:
                    st.success("Predicción: **Satisfecho**", icon="✅")
                else:
                    st.error("Predicción: **Insatisfecho**", icon="⚠️")
                st.progress(int(round(res["prob_satisfecho"])))
            with col_r2:
                st.metric("Probabilidad de satisfacción", f"{res['prob_satisfecho']:.2f} %")

            st.markdown(
                "**¿Cuál fue la satisfacción real del pasajero?** "
                "*(Puedes registrarlo ahora o más tarde desde la pestaña Actualización de datos)*"
            )
            fb_col1, fb_col2 = st.columns(2)
            if fb_col1.button("🟢 Real: Satisfecho", width="stretch", key="fb_p1_yes"):
                guardar_feedback(st.session_state["ultimo_id"], 1, ruta_db=RUTA_DB)
                st.session_state["feedback_enviado"] = True
            if fb_col2.button("🔴 Real: Insatisfecho", width="stretch", key="fb_p1_no"):
                guardar_feedback(st.session_state["ultimo_id"], 0, ruta_db=RUTA_DB)
                st.session_state["feedback_enviado"] = True

            if st.session_state.get("feedback_enviado"):
                st.info(
                    f"Feedback guardado en SQLite para la consulta **#{st.session_state['ultimo_id']}**. "
                    "Puedes verlo en la pestaña **Actualización de datos**."
                )


# ==============================================================================
# PESTAÑA 2: RECOMENDADOR (ANÁLISIS CONTRAFACTUAL / IA PRESCRIPTIVA)
# ==============================================================================
with tab_rec:
    st.subheader("💡 Recomendador: cómo llevar un cliente a :green[Satisfecho]")
    st.write(
        "Configura un pasajero (o reutiliza el último de la Pestaña 1) y el modelo calculará "
        "**el plan mínimo de mejoras concretas** para convertirlo en :green[**Satisfecho**]."
    )

    tiene_ultimo = "ultimo_datos" in st.session_state
    if tiene_ultimo:
        origen = st.segmented_control(
            "Origen del pasajero",
            ["Usar último pasajero de la Pestaña 1", "Configurar pasajero aquí"],
            default="Usar último pasajero de la Pestaña 1",
        )
    else:
        origen = "Configurar pasajero aquí"

    if origen == "Usar último pasajero de la Pestaña 1" and tiene_ultimo:
        datos_rec = st.session_state["ultimo_datos"].copy()
        st.caption(
            f"Pasajero cargado de Pestaña 1: **{INV_CLASE.get(datos_rec['Class'], datos_rec['Class'])}** · "
            f"**{INV_VIAJE.get(datos_rec['Type of Travel'], datos_rec['Type of Travel'])}** · "
            f"**{INV_FIDELIDAD.get(datos_rec['Customer Type'], datos_rec['Customer Type'])}**"
        )
    else:
        with st.container(border=True):
            rc1, rc2, rc3 = st.columns(3)
            with rc1:
                r_clase = st.selectbox("Clase", list(MAP_CLASE.keys()), key="rec_cls")
                r_viaje = st.selectbox("Tipo de viaje", list(MAP_VIAJE.keys()), key="rec_trv")
                r_fid = st.selectbox("Fidelidad", list(MAP_FIDELIDAD.keys()), key="rec_fid")
                r_gen = st.selectbox("Género", list(MAP_GENERO.keys()), key="rec_gen")
                r_edad = st.number_input("Edad", 7, 95, 36, key="rec_age")
            with rc2:
                r_wifi = st.slider("WiFi a bordo", 0, 5, 2, key="rec_wifi")
                r_ob = st.slider("Embarque online", 0, 5, 2, key="rec_ob")
                r_book = st.slider("Reserva online", 0, 5, 2, key="rec_book")
                r_ent = st.slider("Entretenimiento", 0, 5, 2, key="rec_ent")
                r_seat = st.slider("Comodidad asiento", 0, 5, 3, key="rec_seat")
            with rc3:
                r_bag = st.slider("Gestión equipaje", 0, 5, 3, key="rec_bag")
                r_chk = st.slider("Check-in", 0, 5, 3, key="rec_chk")
                r_inf = st.slider("Atención en vuelo", 0, 5, 3, key="rec_inf")
                r_cln = st.slider("Limpieza", 0, 5, 2, key="rec_cln")
                r_food = st.slider("Comida y bebida", 0, 5, 2, key="rec_food")

            datos_rec = {
                "Gender": MAP_GENERO[r_gen],
                "Customer Type": MAP_FIDELIDAD[r_fid],
                "Age": int(r_edad),
                "Type of Travel": MAP_VIAJE[r_viaje],
                "Class": MAP_CLASE[r_clase],
                "Flight Distance": 950,
                "Inflight wifi service": int(r_wifi),
                "Departure/Arrival time convenient": 3,
                "Ease of Online booking": int(r_book),
                "Gate location": 3,
                "Food and drink": int(r_food),
                "Online boarding": int(r_ob),
                "Seat comfort": int(r_seat),
                "Inflight entertainment": int(r_ent),
                "On-board service": 3,
                "Leg room service": 3,
                "Baggage handling": int(r_bag),
                "Checkin service": int(r_chk),
                "Inflight service": int(r_inf),
                "Cleanliness": int(r_cln),
                "Departure Delay in Minutes": 10,
                "Arrival Delay in Minutes": 10,
            }

    objetivo = st.slider(
        "Objetivo mínimo de probabilidad de satisfacción (%)",
        min_value=50,
        max_value=90,
        value=55,
        step=5,
        help="50 % es el umbral estándar para pasar a Satisfecho; súbelo si quieres mayor margen de seguridad.",
    )

    analisis = recomendar_mejoras(datos_rec, modelo=modelo, objetivo_prob=float(objetivo), max_pasos=4)

    st.divider()
    k_r1, k_r2, k_r3 = st.columns(3)
    with k_r1:
        st.metric("Situación actual", f"{analisis['base']['prob_satisfecho']:.1f} %")
        if analisis["base"]["prediccion"] == 1:
            st.badge("Satisfecho", color="green")
        else:
            st.badge("Insatisfecho", color="red")
    with k_r2:
        delta_plan = analisis["prob_final"] - analisis["base"]["prob_satisfecho"]
        st.metric("Tras aplicar el plan", f"{analisis['prob_final']:.1f} %", f"{delta_plan:+.1f} pp")
    with k_r3:
        mostrar_estado_coloreado("Estado proyectado", analisis["prob_final"] >= 50.0)

    if analisis["ya_satisfecho"]:
        st.success(
            f"Este pasajero **ya supera el objetivo del {objetivo} %** "
            f"({analisis['base']['prob_satisfecho']:.1f} %). No requiere acciones urgentes."
        )
    elif analisis["plan_minimo"]:
        with st.container(border=True):
            if analisis["objetivo_alcanzado"]:
                st.success(
                    f"Plan mínimo encontrado en **{len(analisis['plan_minimo'])} acción(es)** "
                    f"para llevar al pasajero a **{analisis['prob_final']:.1f} % (Satisfecho)**:"
                )
            else:
                st.warning(
                    f"Con hasta 4 mejoras de servicio se alcanza **{analisis['prob_final']:.1f} %** "
                    "(el perfil base limita el techo máximo sin cambiar de tarifa):"
                )
            for p in analisis["plan_minimo"]:
                st.markdown(
                    f"**Paso {p['paso']}:** Mejorar **{p['servicio']}** de `{p['de']}` → **`{p['a']}`** "
                    f"*(ganancia: `{p['ganancia_pp']:+.1f} pp` · probabilidad acumulada: **`{p['prob_tras_paso']:.1f} %`**)*"
                )
    else:
        st.warning("No se encontraron mejoras de servicio individuales con impacto positivo adicional para este perfil.")

    if analisis["ranking_individual"]:
        st.markdown("### 📈 Impacto individual de subir cada servicio a `5` (para este pasajero)")
        df_ind = pd.DataFrame(analisis["ranking_individual"]).head(8)
        df_ind_chart = df_ind.set_index("servicio")[["ganancia_pp"]].rename(
            columns={"ganancia_pp": "Ganancia de probabilidad (+pp)"}
        )
        st.bar_chart(df_ind_chart, horizontal=True, color="#0B3D91")


# ==============================================================================
# PESTAÑA 3: SIMULADOR "QUÉ PASARÍA SI..." (10 ÍTEMS LIMPIOS POR IMPORTANCIA)
# ==============================================================================
with tab_sim:
    st.subheader("🎛️ Simulador de impacto: variables determinantes vs. no determinantes")
    st.write(
        "Los **10 factores de servicio** están ordenados de **mayor a menor importancia real** "
        "según el modelo entrenado."
    )

    perfiles = {
        "Pasajero Turista (Eco) típico — Insatisfecho": {
            "Gender": "Male", "Customer Type": "Loyal Customer", "Age": 34,
            "Type of Travel": "Business travel", "Class": "Eco", "Flight Distance": 850,
            "Inflight wifi service": 2, "Departure/Arrival time convenient": 3,
            "Ease of Online booking": 2, "Gate location": 3, "Food and drink": 2,
            "Online boarding": 2, "Seat comfort": 3, "Inflight entertainment": 2,
            "On-board service": 3, "Leg room service": 3, "Baggage handling": 3,
            "Checkin service": 3, "Inflight service": 3, "Cleanliness": 3,
            "Departure Delay in Minutes": 15, "Arrival Delay in Minutes": 15,
        },
        "Pasajero Turista Superior (Eco Plus) fiel — Insatisfecho": {
            "Gender": "Female", "Customer Type": "Loyal Customer", "Age": 42,
            "Type of Travel": "Business travel", "Class": "Eco Plus", "Flight Distance": 1100,
            "Inflight wifi service": 2, "Departure/Arrival time convenient": 3,
            "Ease of Online booking": 2, "Gate location": 3, "Food and drink": 2,
            "Online boarding": 2, "Seat comfort": 3, "Inflight entertainment": 2,
            "On-board service": 3, "Leg room service": 3, "Baggage handling": 3,
            "Checkin service": 3, "Inflight service": 3, "Cleanliness": 2,
            "Departure Delay in Minutes": 20, "Arrival Delay in Minutes": 20,
        },
        "Pasajero Business con servicio mejorable": {
            "Gender": "Male", "Customer Type": "Loyal Customer", "Age": 48,
            "Type of Travel": "Business travel", "Class": "Business", "Flight Distance": 2200,
            "Inflight wifi service": 3, "Departure/Arrival time convenient": 3,
            "Ease of Online booking": 3, "Gate location": 3, "Food and drink": 3,
            "Online boarding": 2, "Seat comfort": 3, "Inflight entertainment": 2,
            "On-board service": 2, "Leg room service": 3, "Baggage handling": 3,
            "Checkin service": 3, "Inflight service": 3, "Cleanliness": 3,
            "Departure Delay in Minutes": 10, "Arrival Delay in Minutes": 10,
        },
    }

    perfil_nombre = st.selectbox("Selecciona un perfil base", list(perfiles.keys()))
    base = perfiles[perfil_nombre].copy()
    res_antes = predecir_pasajero(base, modelo=modelo)

    # 10 ítems ordenados de más a menos determinante (limpios, sin cifras y con color por nivel)
    items_ordenados = [
        ("Inflight wifi service", "WiFi a bordo", "Muy determinante", "red"),
        ("Online boarding", "Embarque online", "Muy determinante", "red"),
        ("Baggage handling", "Gestión de equipaje", "Determinante", "orange"),
        ("Checkin service", "Servicio de check-in", "Determinante", "orange"),
        ("Inflight service", "Atención en vuelo", "Determinante", "orange"),
        ("Seat comfort", "Comodidad del asiento", "Determinante", "orange"),
        ("Cleanliness", "Limpieza", "Determinante", "orange"),
        ("Gate location", "Ubicación de puerta", "No determinante", "gray"),
        ("On-board service", "Servicio a bordo", "No determinante", "gray"),
        ("Food and drink", "Comida y bebida", "No determinante", "gray"),
    ]

    sim = base.copy()

    col_izq, col_der = st.columns(2)
    for idx, (col_key, titulo, nivel, color_nivel) in enumerate(items_ordenados):
        contenedor = col_izq if idx < 5 else col_der
        with contenedor:
            with st.container(border=True):
                h1, h2 = st.columns([3, 2], vertical_alignment="center")
                h1.markdown(f":{color_nivel}[**{titulo}**]")
                h2.badge(nivel, color=color_nivel)
                sim[col_key] = st.slider(
                    titulo,
                    min_value=0,
                    max_value=5,
                    value=base[col_key],
                    key=f"sim_{perfil_nombre}_{col_key}",
                    label_visibility="collapsed",
                )

    res_despues = predecir_pasajero(sim, modelo=modelo)
    delta = res_despues["prob_satisfecho"] - res_antes["prob_satisfecho"]

    st.divider()
    with st.container(border=True):
        m1, m2, m3 = st.columns(3)
        with m1:
            st.metric("Antes (perfil base)", f"{res_antes['prob_satisfecho']:.1f} %")
            if res_antes["prediccion"] == 1:
                st.badge("Satisfecho", color="green")
            else:
                st.badge("Insatisfecho", color="red")
        with m2:
            st.metric("Después (simulado)", f"{res_despues['prob_satisfecho']:.1f} %", f"{delta:+.1f} pp")
        with m3:
            mostrar_estado_coloreado("Nuevo estado predicho", res_despues["prediccion"] == 1)

        df_comp = pd.DataFrame(
            {"Probabilidad de satisfacción (%)": [res_antes["prob_satisfecho"], res_despues["prob_satisfecho"]]},
            index=["Antes (base)", "Después (simulado)"],
        )
        st.bar_chart(df_comp, horizontal=True, color="#0B3D91", height=160)

    st.info(
        "💡 **¿Por qué subir `WiFi a bordo` a 5 dispara la probabilidad casi al 100 %?** "
        "Es un patrón real del dataset histórico: casi el 100 % de los pasajeros que valoran el WiFi con `5/5` "
        "resultan satisfechos. En cambio, si subes ítems **no determinantes** (como *Ubicación de puerta* o *Comida*) "
        "de `2` a `5`, apenas cambia la predicción — confirmando en vivo el `Feature Importance` del modelo."
    )


# ==============================================================================
# PESTAÑA 4: ACTUALIZACIÓN DE DATOS, EDITOR DIRECTO Y REENTRENAMIENTO (SQLITE)
# ==============================================================================
with tab_mon:
    st.subheader("🔄 Actualización de datos y monitorización (SQLite)")
    metricas = obtener_metricas_produccion(ruta_db=RUTA_DB)

    k1, k2, k3 = st.columns(3)
    k1.metric("Predicciones guardadas", metricas["total_predicciones"])
    k2.metric("Registros con feedback real", metricas["total_con_feedback"])
    acc_txt = (
        f"{metricas['accuracy_produccion']:.1f} %"
        if metricas["accuracy_produccion"] is not None
        else "Sin feedback aún"
    )
    k3.metric("Accuracy real en producción", acc_txt)

    df_hist = metricas["historial"]

    if len(df_hist) > 0:
        st.markdown(
            "### 📋 Historial en `data/predicciones.db` "
            "*(haz clic en cualquier celda de **Feedback real** para cambiar su estado)*"
        )
        df_vista = pd.DataFrame({
            "ID": df_hist["id"],
            "Fecha": df_hist["fecha"],
            "Clase": df_hist["clase"].map(lambda x: INV_CLASE.get(x, x)),
            "Tipo de viaje": df_hist["tipo_viaje"].map(lambda x: INV_VIAJE.get(x, x)),
            "Fidelidad": df_hist["tipo_cliente"].map(lambda x: INV_FIDELIDAD.get(x, x)),
            "Predicción": df_hist["prediccion"].map(formatear_estado_tabla),
            "Prob. Satisfecho (%)": df_hist["prob_satisfecho"],
            "Feedback real": df_hist["feedback_real"].map(formatear_estado_tabla),
        })

        opciones_feedback = [TXT_PENDIENTE, TXT_SATISFECHO, TXT_INSATISFECHO]
        mapa_fb_a_sql = {
            TXT_PENDIENTE: None,
            TXT_SATISFECHO: 1,
            TXT_INSATISFECHO: 0,
        }

        df_editado = st.data_editor(
            df_vista,
            hide_index=True,
            disabled=[
                "ID", "Fecha", "Clase", "Tipo de viaje",
                "Fidelidad", "Predicción", "Prob. Satisfecho (%)",
            ],
            column_config={
                "Feedback real": st.column_config.SelectboxColumn(
                    "Feedback real",
                    help="Elige el resultado real tras el vuelo",
                    options=opciones_feedback,
                    required=True,
                ),
            },
            key="editor_feedback_sqlite",
        )

        if st.button("💾 Guardar cambios en SQLite", type="primary", width="stretch"):
            cambios = 0
            for idx_r in range(len(df_vista)):
                fb_orig = df_vista.iloc[idx_r]["Feedback real"]
                fb_nuevo = df_editado.iloc[idx_r]["Feedback real"]
                if fb_orig != fb_nuevo:
                    reg_id = int(df_editado.iloc[idx_r]["ID"])
                    guardar_feedback(reg_id, mapa_fb_a_sql[fb_nuevo], ruta_db=RUTA_DB)
                    cambios += 1
            if cambios > 0:
                st.toast(f"✅ {cambios} registro(s) actualizados en SQLite.")
                st.rerun()
            else:
                st.info("No hay cambios nuevos por guardar.")

        # Botones de descarga CSV
        st.markdown("### ⬇️ Exportar datos en CSV")
        st.caption("⚠️ Recuerda pulsar **Guardar cambios en SQLite** antes de exportar o actualizar el modelo.")
        dl1, dl2 = st.columns(2)

        csv_todo = df_vista.to_csv(index=False).encode("utf-8")
        dl1.download_button(
            "⬇️ Descargar historial completo (CSV)",
            data=csv_todo,
            file_name="historial_predicciones.csv",
            mime="text/csv",
            width="stretch",
        )

        df_fb = df_hist.dropna(subset=["feedback_real"]).copy()
        if len(df_fb) > 0:
            filas_export = []
            for _, row in df_fb.iterrows():
                fila = json.loads(row["datos_json"])
                fila["satisfaction"] = (
                    "satisfied" if int(row["feedback_real"]) == 1 else "neutral or dissatisfied"
                )
                filas_export.append(fila)
            csv_reentreno = pd.DataFrame(filas_export).to_csv(index=False).encode("utf-8")
            dl2.download_button(
                f"⬇️ Descargar {len(df_fb)} registro(s) con feedback para reentrenar (CSV)",
                data=csv_reentreno,
                file_name="nuevos_datos_reentrenamiento.csv",
                mime="text/csv",
                type="primary",
                width="stretch",
            )
        else:
            dl2.info("Cambia al menos un registro de Pendiente a Satisfecho o Insatisfecho y pulsa Guardar.")

        # Reentrenamiento seguro del modelo con registros confirmados (no pendientes)
        st.divider()
        st.markdown("### 🚀 Actualizar modelo con los nuevos datos confirmados")
        st.caption(
            "Incorpora en memoria solo los registros que **no están en Pendiente** al histórico de "
            "entrenamiento (sin modificar el CSV original), reentrena `HistGradientBoosting` y solo "
            "reemplaza el modelo si mantiene `Accuracy ≥ 95 %` y `Overfitting < 5 %`."
        )
        if st.button(
            f"🚀 Actualizar modelo ({len(df_fb)} registro(s) confirmados)",
            type="primary",
            disabled=(len(df_fb) == 0),
            width="stretch",
        ):
            with st.spinner("Reentrenando modelo con los nuevos datos confirmados (~2 s)..."):
                res_re = reentrenar_con_feedback(
                    ruta_csv=RUTA_DATOS,
                    ruta_db=RUTA_DB,
                    ruta_modelo=RUTA_MODELO,
                )
            if res_re["modelo_actualizado"]:
                get_modelo.clear()
                st.success(
                    f"✅ Modelo actualizado con **+{res_re['nuevos_registros']}** registro(s) "
                    f"(total: `{res_re['total_registros']:,}` filas) · "
                    f"Accuracy Test: **`{res_re['acc_test']:.2f} %`** · "
                    f"F1: **`{res_re['f1_test']:.2f} %`** · "
                    f"Overfitting: **`{res_re['overfitting_pp']:.2f} pp`** (< 5 %)."
                )
            else:
                st.error(
                    f"⚠️ El nuevo modelo no superó el control de calidad "
                    f"(Acc: {res_re['acc_test']:.2f} %, Overfitting: {res_re['overfitting_pp']:.2f} pp). "
                    "Se mantiene el modelo anterior."
                )
    else:
        st.info("Todavía no hay predicciones guardadas. Haz una prueba en la pestaña **Predictor y Feedback**.")
