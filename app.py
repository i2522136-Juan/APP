import streamlit as st
import sqlite3
import pandas as pd
import joblib
from datetime import datetime

# Configuración de página
st.set_page_config(
    page_title="Gestión Ganadera Inteligente",
    page_icon="🐄",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Estilos CSS personalizados
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        color: #2E86C1;
        font-weight: 700;
        text-align: center;
        margin-bottom: 2rem;
    }
    .metric-card {
        background-color: #F8F9F9;
        border-radius: 10px;
        padding: 20px;
        box-shadow: 0 4px 6px rgba(0,0,0,0.1);
        text-align: center;
    }
    .stButton>button {
        width: 100%;
        background-color: #28B463;
        color: white;
        font-weight: bold;
        border-radius: 8px;
    }
    .stButton>button:hover {
        background-color: #239B56;
    }
    div[data-testid="stMetricValue"] {
        font-size: 2rem;
        color: #117A65;
        font-weight: 800;
    }
</style>
""", unsafe_allow_html=True)

# Conexión a BD
@st.cache_data(ttl=60)
def load_data():
    conn = sqlite3.connect('ganaderia.db')
    
    # Animales
    query_animales = '''
        SELECT a.id, a.identificacion, a.nombre, e.nombre as especie, r.nombre as raza,
               a.sexo, a.fecha_nacimiento, a.peso_actual, a.estado
        FROM animales a
        LEFT JOIN especies e ON a.especie_id = e.id
        LEFT JOIN razas r ON a.raza_id = r.id
        WHERE a.estado = 'Activo'
    '''
    df_animales = pd.read_sql_query(query_animales, conn)
    
    # Para el predictor (necesita ids crudos)
    query_raw = "SELECT id, especie_id, raza_id, sexo, fecha_nacimiento FROM animales WHERE estado='Activo'"
    df_raw = pd.read_sql_query(query_raw, conn)
    
    conn.close()
    return df_animales, df_raw

df_animales, df_raw = load_data()

# Cargar Modelo de IA
@st.cache_resource
def load_model():
    try:
        return joblib.load('modelo_peso.pkl')
    except:
        return None

modelo_ia = load_model()

# Navegación lateral
st.sidebar.image("https://cdn-icons-png.flaticon.com/512/1908/1908298.png", width=100)
st.sidebar.title("Menú Principal")
menu = st.sidebar.radio("Navegación", 
    ["📊 Dashboard General", "📋 Inventario de Animales", "🤖 Predicciones con IA", "➕ Registrar Animal"]
)

st.sidebar.markdown("---")
st.sidebar.info("🐄 **Software Ganadero Integral**\nDesarrollado con Streamlit y AI")

# Contenido Principal
st.markdown('<div class="main-header">🌾 Sistema Integral de Gestión Ganadera</div>', unsafe_allow_html=True)

if menu == "📊 Dashboard General":
    st.subheader("Visión General de la Granja")
    
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("Total Animales Activos", f"{len(df_animales)}")
    with col2:
        if len(df_animales) > 0:
            bovinos = len(df_animales[df_animales['especie'] == 'Bovino'])
            st.metric("Total Bovinos", f"{bovinos}")
        else:
            st.metric("Total Bovinos", "0")
    with col3:
        if len(df_animales) > 0:
            peso_promedio = df_animales['peso_actual'].mean()
            st.metric("Peso Promedio", f"{peso_promedio:.1f} kg" if pd.notna(peso_promedio) else "N/A")
        else:
            st.metric("Peso Promedio", "0 kg")
    with col4:
        st.metric("Estado de IA", "Activa 🟢" if modelo_ia else "Inactiva 🔴")

    st.markdown("---")
    
    if not df_animales.empty:
        colA, colB = st.columns(2)
        with colA:
            st.write("### Distribución por Especie")
            especies_count = df_animales['especie'].value_counts()
            st.bar_chart(especies_count)
            
        with colB:
            st.write("### Distribución por Sexo")
            sexo_count = df_animales['sexo'].value_counts()
            st.bar_chart(sexo_count)

elif menu == "📋 Inventario de Animales":
    st.subheader("Directorio Principal de Ganado")
    
    if df_animales.empty:
        st.warning("No hay animales registrados aún en la base de datos.")
    else:
        # Filtros
        col1, col2 = st.columns(2)
        with col1:
            esp_filter = st.selectbox("Filtrar por Especie", ["Todas"] + list(df_animales['especie'].dropna().unique()))
        with col2:
            sex_filter = st.selectbox("Filtrar por Sexo", ["Todos", "Macho", "Hembra"])
            
        filtered_df = df_animales.copy()
        if esp_filter != "Todas":
            filtered_df = filtered_df[filtered_df['especie'] == esp_filter]
        if sex_filter != "Todos":
            filtered_df = filtered_df[filtered_df['sexo'] == sex_filter]
            
        st.dataframe(filtered_df, use_container_width=True, hide_index=True)

elif menu == "🤖 Predicciones con IA":
    st.subheader("🔮 Estimación de Pesos Asistida por IA")
    
    if not modelo_ia:
        st.error("El modelo de IA no está disponible o no se ha entrenado. Asegúrese de ejecutar `entrenar_ia.py` primero y generar el archivo `modelo_peso.pkl`.")
    elif df_animales.empty:
        st.warning("No hay animales para predecir.")
    else:
        st.markdown("""
        Selecciona un animal de la lista. El sistema utilizará su especie, raza, sexo y edad 
        para predecir su peso teórico utilizando un modelo de *Machine Learning* (Random Forest).
        """)
        
        # Crear diccionario para dropdown
        opciones = [f"{row['identificacion']} - {row['nombre']} ({row['especie']})" for _, row in df_animales.iterrows()]
        
        with st.form("ai_form"):
            seleccion = st.selectbox("Seleccione el Animal", opciones)
            submit = st.form_submit_button("Analizar con IA 🧠")
            
            if submit:
                # Extraer ID
                idx = opciones.index(seleccion)
                animal = df_animales.iloc[idx]
                animal_raw = df_raw[df_raw['id'] == animal['id']].iloc[0]
                
                f_nac = animal_raw['fecha_nacimiento']
                if pd.isna(f_nac):
                    st.error("⚠️ El animal seleccionado no tiene fecha de nacimiento registrada. Se requiere edad para el predictor.")
                else:
                    try:
                        f_nac_date = pd.to_datetime(f_nac)
                        edad_dias = (pd.Timestamp.now() - f_nac_date).days
                        sexo_num = 1 if animal_raw['sexo'] == 'Macho' else 0
                        esp_id = animal_raw['especie_id']
                        raz_id = animal_raw['raza_id'] if pd.notna(animal_raw['raza_id']) else 0
                        
                        if edad_dias < 0: edad_dias = 0
                        
                        X_pred = pd.DataFrame([[esp_id, raz_id, sexo_num, edad_dias]], 
                                              columns=['especie_id', 'raza_id', 'sexo_num', 'edad_dias'])
                                              
                        peso_predicho = modelo_ia.predict(X_pred)[0]
                        
                        st.success("Análisis Completado Exitosamente")
                        
                        colA, colB, colC = st.columns(3)
                        colA.metric("Peso Actual (DB)", f"{animal['peso_actual']} kg" if pd.notna(animal['peso_actual']) else "Desconocido")
                        colB.metric("Edad", f"{edad_dias} días")
                        colC.metric("Peso Estimado (IA)", f"{peso_predicho:.2f} kg", delta=f"{peso_predicho - (animal['peso_actual'] or peso_predicho):.2f} kg diff")
                        
                    except Exception as e:
                        st.error(f"Error procesando los datos: {e}")

elif menu == "➕ Registrar Animal":
    st.subheader("Registro de Nuevo Ejemplar")
    st.info("Para este demo web, le sugerimos usar la aplicación de escritorio (`software_ganadero.py`) para registrar todas las variables a nivel central. Esta interfaz es de Solo Lectura para propósitos de análisis interactivo y predicción de la IA.")
    st.image("https://images.unsplash.com/photo-1545468800-85cc9bc6ecf7?q=80&w=1000&auto=format&fit=crop", caption="El futuro de la ganadería")
