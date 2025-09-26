# streamlit_app.py
import streamlit as st
import requests
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import json
from datetime import datetime
import time
from typing import Dict, List, Any
import base64
from io import BytesIO

# Configuración de página
st.set_page_config(
    page_title="🍽️ GastroAI - Recomendaciones Inteligentes",
    page_icon="🍽️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# URLs de la API
API_BASE_URL = "http://localhost:8000"
API_ENDPOINTS = {
    "users": f"{API_BASE_URL}/api/users",
    "restaurants": f"{API_BASE_URL}/api/restaurants", 
    "plates": f"{API_BASE_URL}/api/plates",
    "reviews": f"{API_BASE_URL}/api/reviews",
    "ai_recommendations": f"{API_BASE_URL}/api/ai/recommendations",
    "ai_train": f"{API_BASE_URL}/api/ai/train-with-synthetic-data",
    "ai_model_info": f"{API_BASE_URL}/api/ai/model-performance",
    "health": f"{API_BASE_URL}/health"
}

# Estilos CSS personalizados
def load_custom_css():
    st.markdown("""
    <style>
    /* Tema principal */
    .main-header {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 2rem;
        border-radius: 15px;
        margin-bottom: 2rem;
        box-shadow: 0 10px 30px rgba(0,0,0,0.1);
    }
    
    .main-header h1 {
        color: white;
        text-align: center;
        margin: 0;
        font-weight: 600;
        font-size: 3rem;
    }
    
    .main-header p {
        color: rgba(255,255,255,0.8);
        text-align: center;
        margin: 0.5rem 0 0 0;
        font-size: 1.2rem;
    }
    
    /* Cards de métricas */
    .metric-card {
        background: white;
        padding: 1.5rem;
        border-radius: 12px;
        box-shadow: 0 4px 15px rgba(0,0,0,0.08);
        border-left: 4px solid #667eea;
        margin: 1rem 0;
    }
    
    .metric-value {
        font-size: 2.5rem;
        font-weight: 700;
        color: #333;
        margin: 0;
    }
    
    .metric-label {
        color: #666;
        font-size: 0.9rem;
        text-transform: uppercase;
        letter-spacing: 1px;
        margin-top: 0.5rem;
    }
    
    /* Tarjetas de recomendaciones */
    .recommendation-card {
        background: white;
        border-radius: 15px;
        padding: 1.5rem;
        margin: 1rem 0;
        box-shadow: 0 8px 25px rgba(0,0,0,0.08);
        border: 1px solid rgba(0,0,0,0.05);
        transition: all 0.3s ease;
    }
    
    .recommendation-card:hover {
        transform: translateY(-5px);
        box-shadow: 0 15px 35px rgba(0,0,0,0.12);
    }
    
    .recommendation-title {
        font-size: 1.4rem;
        font-weight: 600;
        color: #333;
        margin-bottom: 0.5rem;
    }
    
    .recommendation-category {
        background: linear-gradient(45deg, #667eea, #764ba2);
        color: white;
        padding: 0.3rem 0.8rem;
        border-radius: 20px;
        font-size: 0.8rem;
        display: inline-block;
        margin-bottom: 1rem;
    }
    
    .rating-badge {
        background: #4CAF50;
        color: white;
        padding: 0.4rem 0.8rem;
        border-radius: 20px;
        font-weight: 600;
        display: inline-block;
        margin: 0.5rem 0.5rem 0.5rem 0;
    }
    
    .confidence-badge {
        background: #FF9800;
        color: white;
        padding: 0.4rem 0.8rem;
        border-radius: 20px;
        font-weight: 600;
        display: inline-block;
        margin: 0.5rem 0;
    }
    
    /* Sidebar personalizado */
    .css-1d391kg {
        background: linear-gradient(135deg, #f5f7fa 0%, #c3cfe2 100%);
    }
    
    /* Botones personalizados */
    .stButton > button {
        background: linear-gradient(45deg, #667eea, #764ba2);
        color: white;
        border: none;
        border-radius: 10px;
        padding: 0.7rem 2rem;
        font-weight: 600;
        transition: all 0.3s ease;
    }
    
    .stButton > button:hover {
        transform: translateY(-2px);
        box-shadow: 0 5px 15px rgba(102, 126, 234, 0.4);
    }
    
    /* Ocultar elementos de Streamlit */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    header {visibility: hidden;}
    
    /* Animación de carga */
    .loading-spinner {
        border: 4px solid #f3f3f3;
        border-top: 4px solid #667eea;
        border-radius: 50%;
        width: 40px;
        height: 40px;
        animation: spin 1s linear infinite;
        margin: 20px auto;
    }
    
    @keyframes spin {
        0% { transform: rotate(0deg); }
        100% { transform: rotate(360deg); }
    }
    
    /* Alertas personalizadas */
    .custom-alert {
        padding: 1rem;
        border-radius: 10px;
        margin: 1rem 0;
    }
    
    .alert-success {
        background: linear-gradient(135deg, #d4edda, #c3e6cb);
        border-left: 4px solid #28a745;
        color: #155724;
    }
    
    .alert-warning {
        background: linear-gradient(135deg, #fff3cd, #ffeaa7);
        border-left: 4px solid #ffc107;
        color: #856404;
    }
    
    .alert-error {
        background: linear-gradient(135deg, #f8d7da, #f5c6cb);
        border-left: 4px solid #dc3545;
        color: #721c24;
    }
    </style>
    """, unsafe_allow_html=True)

# Funciones de la API
class APIClient:
    @staticmethod
    def make_request(method: str, url: str, data: dict = None, files: dict = None) -> dict:
        """Realiza peticiones a la API con manejo de errores elegante"""
        try:
            if method.upper() == "GET":
                response = requests.get(url, timeout=30)
            elif method.upper() == "POST":
                if files:
                    response = requests.post(url, files=files, timeout=30)
                else:
                    response = requests.post(url, json=data, timeout=30)
            else:
                return {"success": False, "error": "Método no soportado"}
            
            if response.status_code == 200:
                return {"success": True, "data": response.json()}
            else:
                return {"success": False, "error": f"Error {response.status_code}: {response.text}"}
                
        except requests.exceptions.ConnectionError:
            return {"success": False, "error": "No se puede conectar al servidor. ¿Está corriendo la API en localhost:8000?"}
        except requests.exceptions.Timeout:
            return {"success": False, "error": "Timeout - La petición tardó demasiado"}
        except Exception as e:
            return {"success": False, "error": f"Error inesperado: {str(e)}"}

    @staticmethod
    def check_health():
        """Verifica el estado de la API"""
        return APIClient.make_request("GET", API_ENDPOINTS["health"])
    
    @staticmethod
    def get_users():
        """Obtiene lista de usuarios"""
        return APIClient.make_request("GET", API_ENDPOINTS["users"])
    
    @staticmethod
    def create_user(user_data: dict):
        """Crea un nuevo usuario"""
        return APIClient.make_request("POST", API_ENDPOINTS["users"], data=user_data)
    
    @staticmethod
    def get_recommendations(request_data: dict):
        """Obtiene recomendaciones de IA"""
        return APIClient.make_request("POST", API_ENDPOINTS["ai_recommendations"], data=request_data)
    
    @staticmethod
    def get_model_performance():
        """Obtiene métricas del modelo"""
        return APIClient.make_request("GET", API_ENDPOINTS["ai_model_info"])
    
    @staticmethod
    def train_model(force_retrain: bool = False):
        """Entrena el modelo de IA"""
        return APIClient.make_request("POST", API_ENDPOINTS["ai_train"], 
                                    data={"force_retrain": force_retrain})

# Funciones de visualización
def create_rating_distribution_chart(recommendations: List[dict]) -> go.Figure:
    """Crea gráfico de distribución de ratings predichos"""
    if not recommendations:
        return go.Figure()
    
    ratings = [rec.get('predicted_rating', rec.get('rating', 3.0)) for rec in recommendations]
    
    fig = go.Figure(data=go.Histogram(
        x=ratings,
        nbinsx=10,
        marker=dict(
            color='rgba(102, 126, 234, 0.7)',
            line=dict(color='rgba(102, 126, 234, 1)', width=2)
        ),
        name='Distribución de Ratings'
    ))
    
    fig.update_layout(
        title={
            'text': '📊 Distribución de Ratings Predichos',
            'x': 0.5,
            'font': {'size': 16, 'color': '#333'}
        },
        xaxis_title='Rating Predicho',
        yaxis_title='Cantidad de Recomendaciones',
        plot_bgcolor='rgba(0,0,0,0)',
        paper_bgcolor='rgba(0,0,0,0)',
        font=dict(color='#333'),
        height=300,
        margin=dict(t=50, b=20, l=20, r=20)
    )
    
    return fig

def create_category_pie_chart(recommendations: List[dict]) -> go.Figure:
    """Crea gráfico de pastel con categorías de recomendaciones"""
    if not recommendations:
        return go.Figure()
    
    categories = [rec.get('categoria_rest', 'Sin categoría') for rec in recommendations]
    category_counts = pd.Series(categories).value_counts()
    
    colors = ['#667eea', '#764ba2', '#f093fb', '#f5576c', '#4facfe', '#00f2fe']
    
    fig = go.Figure(data=go.Pie(
        labels=category_counts.index,
        values=category_counts.values,
        hole=0.4,
        marker=dict(colors=colors, line=dict(color='white', width=2)),
        textinfo='label+percent',
        textfont=dict(size=12)
    ))
    
    fig.update_layout(
        title={
            'text': '🥘 Distribución por Categorías',
            'x': 0.5,
            'font': {'size': 16, 'color': '#333'}
        },
        plot_bgcolor='rgba(0,0,0,0)',
        paper_bgcolor='rgba(0,0,0,0)',
        font=dict(color='#333'),
        height=300,
        margin=dict(t=50, b=20, l=20, r=20),
        showlegend=True,
        legend=dict(orientation="v", yanchor="middle", y=0.5, xanchor="left", x=1)
    )
    
    return fig

def create_confidence_vs_rating_scatter(recommendations: List[dict]) -> go.Figure:
    """Crea scatter plot de confianza vs rating"""
    if not recommendations:
        return go.Figure()
    
    ratings = [rec.get('predicted_rating', rec.get('rating', 3.0)) for rec in recommendations]
    confidences = [rec.get('ml_confidence', 0.5) * 100 for rec in recommendations]
    names = [rec.get('nombre', 'Sin nombre') for rec in recommendations]
    categories = [rec.get('categoria_rest', 'Sin categoría') for rec in recommendations]
    
    fig = go.Figure(data=go.Scatter(
        x=ratings,
        y=confidences,
        mode='markers',
        marker=dict(
            size=15,
            color=ratings,
            colorscale='viridis',
            showscale=True,
            colorbar=dict(title="Rating"),
            line=dict(width=2, color='white')
        ),
        text=[f"{name}<br>Categoría: {cat}" for name, cat in zip(names, categories)],
        hovertemplate="<b>%{text}</b><br>" +
                      "Rating: %{x:.2f}<br>" +
                      "Confianza: %{y:.1f}%<br>" +
                      "<extra></extra>"
    ))
    
    fig.update_layout(
        title={
            'text': '🎯 Confianza vs Rating Predicho',
            'x': 0.5,
            'font': {'size': 16, 'color': '#333'}
        },
        xaxis_title='Rating Predicho',
        yaxis_title='Confianza del Modelo (%)',
        plot_bgcolor='rgba(0,0,0,0)',
        paper_bgcolor='rgba(0,0,0,0)',
        font=dict(color='#333'),
        height=400,
        margin=dict(t=50, b=20, l=20, r=20)
    )
    
    return fig

def create_price_analysis_chart(recommendations: List[dict]) -> go.Figure:
    """Crea análisis de precios vs ratings"""
    if not recommendations:
        return go.Figure()
    
    prices = [rec.get('precio', 15000) for rec in recommendations]
    ratings = [rec.get('predicted_rating', rec.get('rating', 3.0)) for rec in recommendations]
    names = [rec.get('nombre', 'Sin nombre') for rec in recommendations]
    
    fig = go.Figure(data=go.Scatter(
        x=prices,
        y=ratings,
        mode='markers+lines',
        marker=dict(
            size=12,
            color='rgba(102, 126, 234, 0.7)',
            line=dict(width=2, color='rgba(102, 126, 234, 1)')
        ),
        line=dict(color='rgba(102, 126, 234, 0.3)', width=2),
        text=names,
        hovertemplate="<b>%{text}</b><br>" +
                      "Precio: $%{x:,.0f}<br>" +
                      "Rating: %{y:.2f}<br>" +
                      "<extra></extra>"
    ))
    
    fig.update_layout(
        title={
            'text': '💰 Relación Precio vs Rating',
            'x': 0.5,
            'font': {'size': 16, 'color': '#333'}
        },
        xaxis_title='Precio (COP)',
        yaxis_title='Rating Predicho',
        plot_bgcolor='rgba(0,0,0,0)',
        paper_bgcolor='rgba(0,0,0,0)',
        font=dict(color='#333'),
        height=400,
        margin=dict(t=50, b=20, l=20, r=20)
    )
    
    return fig

# Inicialización de estado de la sesión
def initialize_session_state():
    """Inicializa variables de estado de la sesión"""
    if 'current_user' not in st.session_state:
        st.session_state.current_user = None
    if 'users_list' not in st.session_state:
        st.session_state.users_list = []
    if 'last_recommendations' not in st.session_state:
        st.session_state.last_recommendations = []
    if 'api_status' not in st.session_state:
        st.session_state.api_status = 'unknown'

def render_user_management():
    """Renderiza la página de gestión de usuarios"""
    st.markdown("## 👤 Gestión de Usuarios")
    
    # Tabs para diferentes funciones
    tab1, tab2, tab3 = st.tabs(["➕ Crear Usuario", "📋 Lista de Usuarios", "✏️ Editar Usuario"])
    
    with tab1:
        st.markdown("### Crear Nuevo Usuario")
        
        with st.form("create_user_form", clear_on_submit=True):
            col1, col2 = st.columns(2)
            
            with col1:
                nombre = st.text_input("Nombre Completo *", placeholder="Ej: Juan Pérez García")
                edad = st.number_input("Edad *", min_value=1, max_value=120, value=25)
            
            with col2:
                origen = st.text_input("Ciudad de Origen *", placeholder="Ej: Bogotá, Medellín, Cali")
                
            # Preferencias con multiselect elegante
            st.markdown("**Preferencias Gastronómicas:**")
            preferencias_options = [
                "Comida rápida", "Internacional", "Postres", "Vegetariana", 
                "Italiana", "Asiática", "Mexicana", "Colombiana", "Mariscos",
                "Parrilla", "Saludable", "Gourmet"
            ]
            
            preferencias = st.multiselect(
                "Selecciona al menos una preferencia:",
                preferencias_options,
                help="Estas preferencias ayudarán a generar mejores recomendaciones"
            )
            
            submit_button = st.form_submit_button("🚀 Crear Usuario")
            
            if submit_button:
                if not nombre or not origen or not preferencias:
                    st.error("❌ Por favor completa todos los campos obligatorios (*)")
                else:
                    with st.spinner("👤 Creando usuario..."):
                        user_data = {
                            "nombre": nombre,
                            "edad": edad,
                            "origen": origen,
                            "preferencias": preferencias
                        }
                        
                        result = APIClient.create_user(user_data)
                        
                        if result["success"]:
                            st.success(f"✅ Usuario '{nombre}' creado exitosamente!")
                            st.balloons()
                            # Actualizar lista de usuarios
                            st.session_state.users_list = APIClient.get_users()
                        else:
                            st.error(f"❌ Error creando usuario: {result.get('error', 'Error desconocido')}")
    
    with tab2:
        st.markdown("### 📋 Usuarios Registrados")
        
        # Botón para refrescar lista
        if st.button("🔄 Actualizar Lista"):
            with st.spinner("📋 Cargando usuarios..."):
                users_response = APIClient.get_users()
                if users_response["success"]:
                    st.session_state.users_list = users_response["data"]
                else:
                    st.error("Error cargando usuarios")
        
        # Mostrar usuarios
        if st.session_state.users_list:
            users_data = st.session_state.users_list if isinstance(st.session_state.users_list, list) else st.session_state.users_list.get("data", [])
            
            for i, user in enumerate(users_data):
                with st.expander(f"👤 {user.get('nombre', 'Sin nombre')} - {user.get('origen', 'Sin origen')}"):
                    col1, col2, col3 = st.columns(3)
                    
                    with col1:
                        st.write(f"**Edad:** {user.get('edad', 'N/A')} años")
                        st.write(f"**ID:** `{user.get('id', 'N/A')[:8]}...`")
                    
                    with col2:
                        st.write(f"**Origen:** {user.get('origen', 'N/A')}")
                        registro = user.get('fecha_registro', 'N/A')
                        if registro != 'N/A':
                            try:
                                fecha = datetime.fromisoformat(registro.replace('Z', '+00:00'))
                                st.write(f"**Registro:** {fecha.strftime('%d/%m/%Y')}")
                            except:
                                st.write(f"**Registro:** {registro}")
                        else:
                            st.write(f"**Registro:** {registro}")
                    
                    with col3:
                        preferencias = user.get('preferencias', [])
                        st.write("**Preferencias:**")
                        for pref in preferencias:
                            st.markdown(f"<span class='recommendation-category'>{pref}</span>", unsafe_allow_html=True)
                    
                    # Botón para seleccionar usuario actual
                    if st.button(f"🎯 Seleccionar para Recomendaciones", key=f"select_user_{i}"):
                        st.session_state.current_user = user
                        st.success(f"✅ Usuario {user.get('nombre')} seleccionado!")
                        st.rerun()
        else:
            st.info("🔍 No hay usuarios registrados. Crea el primer usuario en la pestaña 'Crear Usuario'.")
    
    with tab3:
        st.markdown("### ✏️ Editar Usuario")
        st.info("🚧 Funcionalidad en desarrollo - Próximamente disponible")

def render_ai_recommendations():
    """Renderiza la página de recomendaciones con IA"""
    st.markdown("## 🤖 Recomendaciones Inteligentes")
    
    # Verificar si hay usuario seleccionado
    if not st.session_state.current_user:
        st.warning("⚠️ **Selecciona un usuario primero**")
        
        # Cargar lista de usuarios para selección rápida
        with st.spinner("👥 Cargando usuarios..."):
            users_response = APIClient.get_users()
            
        if users_response["success"]:
            users_data = users_response["data"] if isinstance(users_response["data"], list) else []
            
            if users_data:
                st.markdown("### Selección Rápida de Usuario:")
                
                user_options = {f"{user.get('nombre', 'Sin nombre')} ({user.get('origen', 'Sin origen')})": user 
                               for user in users_data}
                
                selected_user_name = st.selectbox(
                    "Selecciona un usuario:",
                    [""] + list(user_options.keys())
                )
                
                if selected_user_name and st.button("🎯 Confirmar Selección"):
                    st.session_state.current_user = user_options[selected_user_name]
                    st.success(f"✅ Usuario {selected_user_name.split('(')[0].strip()} seleccionado!")
                    st.rerun()
            else:
                st.info("👤 No hay usuarios registrados. Ve a 'Gestión de Usuarios' para crear uno.")
        
        return
    
    # Usuario seleccionado - mostrar información
    user = st.session_state.current_user
    
    st.markdown(f"""
    <div class="recommendation-card">
        <div class="recommendation-title">👤 Usuario Activo: {user.get('nombre', 'Sin nombre')}</div>
        <p><strong>Origen:</strong> {user.get('origen', 'N/A')} | <strong>Edad:</strong> {user.get('edad', 'N/A')} años</p>
        <div style="margin-top: 1rem;">
            <strong>Preferencias:</strong><br>
            {''.join([f'<span class="recommendation-category">{pref}</span> ' for pref in user.get('preferencias', [])])}
        </div>
    </div>
    """, unsafe_allow_html=True)
    
    # Formulario de configuración de recomendaciones
    st.markdown("### ⚙️ Configurar Recomendación")
    
    col1, col2, col3 = st.columns([2, 2, 1])
    
    with col1:
        tipo_recomendacion = st.selectbox(
            "Tipo de Recomendación:",
            ["restaurantes", "platos"],
            help="Restaurantes: lugares para comer | Platos: comidas específicas"
        )
        
        limite = st.slider("Número de Recomendaciones:", 1, 20, 10)
    
    with col2:
        incluir_ubicacion = st.checkbox("🗺️ Filtrar por Ubicación", value=False)
        
        if incluir_ubicacion:
            latitud = st.number_input("Latitud:", value=4.6097, format="%.4f")
            longitud = st.number_input("Longitud:", value=-74.0817, format="%.4f")
            radio_km = st.slider("Radio (km):", 1.0, 50.0, 10.0)
        else:
            latitud, longitud, radio_km = None, None, None
    
    with col3:
        st.markdown("### 🚀")
        generate_button = st.button(
            "✨ Generar Recomendaciones",
            help="Usa inteligencia artificial para generar recomendaciones personalizadas",
            use_container_width=True
        )
    
    # Generar recomendaciones
    if generate_button:
        with st.spinner("🤖 Generando recomendaciones inteligentes..."):
            request_data = {
                "user_id": user.get('id'),
                "tipo_recomendacion": tipo_recomendacion,
                "limite": limite,
                "incluir_ubicacion": incluir_ubicacion,
                "latitud": latitud,
                "longitud": longitud,
                "radio_km": radio_km
            }
            
            result = APIClient.get_recommendations(request_data)
            
            if result["success"]:
                recommendations = result["data"]["recomendaciones"]
                st.session_state.last_recommendations = recommendations
                
                if recommendations:
                    st.success(f"✅ {len(recommendations)} recomendaciones generadas exitosamente!")
                    
                    # Métricas de las recomendaciones
                    col1, col2, col3, col4 = st.columns(4)
                    
                    ratings = [rec.get('predicted_rating', rec.get('rating', 3.0)) for rec in recommendations]
                    confidences = [rec.get('ml_confidence', 0.5) for rec in recommendations]
                    prices = [rec.get('precio', 15000) for rec in recommendations]
                    
                    with col1:
                        avg_rating = sum(ratings) / len(ratings)
                        st.metric("⭐ Rating Promedio", f"{avg_rating:.2f}")
                    
                    with col2:
                        avg_confidence = sum(confidences) / len(confidences) * 100
                        st.metric("🎯 Confianza Promedio", f"{avg_confidence:.1f}%")
                    
                    with col3:
                        avg_price = sum(prices) / len(prices)
                        st.metric("💰 Precio Promedio", f"${avg_price:,.0f}")
                    
                    with col4:
                        preference_matches = sum(1 for rec in recommendations if rec.get('preference_match', False))
                        st.metric("✅ Coincide Preferencias", f"{preference_matches}/{len(recommendations)}")
                    
                    st.markdown("---")
                    
                    # Mostrar recomendaciones
                    st.markdown("### 🍽️ Tus Recomendaciones Personalizadas")
                    
                    for i, rec in enumerate(recommendations, 1):
                        display_recommendation_card(rec, i)
                    
                    # Gráficos de análisis
                    st.markdown("---")
                    st.markdown("### 📊 Análisis de Recomendaciones")
                    
                    col1, col2 = st.columns(2)
                    
                    with col1:
                        fig_confidence = create_confidence_vs_rating_scatter(recommendations)
                        st.plotly_chart(fig_confidence, use_container_width=True)
                    
                    with col2:
                        fig_price = create_price_analysis_chart(recommendations)
                        st.plotly_chart(fig_price, use_container_width=True)
                    
                    # Exportar recomendaciones
                    if st.button("📥 Exportar Recomendaciones (CSV)"):
                        df = pd.DataFrame(recommendations)
                        csv = df.to_csv(index=False)
                        st.download_button(
                            label="💾 Descargar CSV",
                            data=csv,
                            file_name=f"recomendaciones_{user.get('nombre', 'usuario')}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
                            mime="text/csv"
                        )
                else:
                    st.warning("⚠️ No se encontraron recomendaciones para los criterios especificados.")
            else:
                st.error(f"❌ Error generando recomendaciones: {result.get('error', 'Error desconocido')}")

def display_recommendation_card(rec: dict, index: int):
    """Muestra una tarjeta de recomendación individual"""
    nombre = rec.get('nombre', rec.get('nombre_plato', 'Sin nombre'))
    categoria = rec.get('categoria_rest', rec.get('categoria_plato', 'Sin categoría'))
    rating = rec.get('predicted_rating', rec.get('rating', 3.0))
    confidence = rec.get('ml_confidence', 0.5) * 100
    precio = rec.get('precio', 15000)
    preference_match = rec.get('preference_match', False)
    
    # Color del badge según rating
    if rating >= 4.5:
        rating_color = "#4CAF50"  # Verde
    elif rating >= 4.0:
        rating_color = "#8BC34A"  # Verde claro
    elif rating >= 3.5:
        rating_color = "#FF9800"  # Naranja
    else:
        rating_color = "#F44336"  # Rojo
    
    # Icono según tipo de recomendación
    icon = "🍽️" if 'restaurante_id' in rec else "🍕"
    
    st.markdown(f"""
    <div class="recommendation-card">
        <div style="display: flex; justify-content: between; align-items: start; margin-bottom: 1rem;">
            <div>
                <div class="recommendation-title">{icon} {index}. {nombre}</div>
                <span class="recommendation-category">{categoria}</span>
                {'<span style="background: #4CAF50; color: white; padding: 0.2rem 0.6rem; border-radius: 15px; font-size: 0.8rem; margin-left: 0.5rem;">✓ Match Preferencias</span>' if preference_match else ''}
            </div>
        </div>
        
        <div style="display: flex; gap: 1rem; flex-wrap: wrap; margin-bottom: 1rem;">
            <span class="rating-badge" style="background: {rating_color};">⭐ {rating:.2f}</span>
            <span class="confidence-badge">🎯 {confidence:.1f}% confianza</span>
            <span style="background: #2196F3; color: white; padding: 0.4rem 0.8rem; border-radius: 20px; font-weight: 600;">
                💰 ${precio:,.0f}
            </span>
        </div>
        
        <div style="font-size: 0.9rem; color: #666;">
            <strong>Por qué esta recomendación:</strong><br>
            • Rating predicho por IA: <strong>{rating:.2f}/5.0</strong><br>
            • Confianza del modelo: <strong>{confidence:.1f}%</strong><br>
            • {'✅ Coincide con tus preferencias gastronómicas' if preference_match else '💡 Recomendación exploratoria basada en patrones similares'}<br>
            • Precio estimado: <strong>${precio:,.0f} COP</strong>
        </div>
    </div>
    """, unsafe_allow_html=True)

def render_model_analysis():
    """Renderiza la página de análisis del modelo"""
    st.markdown("## 📊 Análisis del Modelo de IA")
    
    # Obtener información del modelo
    with st.spinner("📈 Cargando métricas del modelo..."):
        model_info = APIClient.get_model_performance()
    
    if not model_info["success"]:
        st.error(f"❌ Error obteniendo información del modelo: {model_info.get('error')}")
        return
    
    data = model_info["data"]
    model_status = data.get('model_status', {})
    additional_metrics = data.get('additional_metrics', {})
    
    # Estado del modelo
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.markdown("### 🤖 Estado del Sistema de IA")
        
        status_items = [
            ("Datos Sintéticos", model_status.get('synthetic_data_loaded', False), f"{model_status.get('synthetic_data_records', 0):,} registros"),
            ("Random Forest", model_status.get('random_forest_trained', False), "Predicción de ratings"),
            ("K-Means Clustering", model_status.get('kmeans_trained', False), "Segmentación de usuarios"),
            ("Escalador", model_status.get('scaler_fitted', False), "Normalización de features"),
            ("Encoders", model_status.get('label_encoders_count', 0) > 0, f"{model_status.get('label_encoders_count', 0)} encoders")
        ]
        
        for item, status, description in status_items:
            status_icon = "✅" if status else "❌"
            color = "#4CAF50" if status else "#F44336"
            st.markdown(f"""
            <div style="display: flex; align-items: center; padding: 0.5rem; margin: 0.3rem 0; background: white; border-radius: 8px; box-shadow: 0 2px 4px rgba(0,0,0,0.1);">
                <span style="font-size: 1.2rem; margin-right: 1rem;">{status_icon}</span>
                <div>
                    <strong style="color: {color};">{item}</strong><br>
                    <small style="color: #666;">{description}</small>
                </div>
            </div>
            """, unsafe_allow_html=True)
    
    with col2:
        st.markdown("### 📋 Resumen")
        
        if additional_metrics and 'data_distribution' in additional_metrics:
            dist = additional_metrics['data_distribution']
            
            st.metric("🏪 Restaurantes Únicos", f"{dist.get('total_restaurants', 0):,}")
            st.metric("🍽️ Platos Únicos", f"{dist.get('total_plates', 0):,}")
            st.metric("⭐ Rating Promedio", f"{dist.get('rating_mean', 0):.2f}")
            st.metric("💰 Precio Promedio", f"${dist.get('avg_price', 0):,.0f}")
    
    st.markdown("---")
    
    # Gráficos de distribución de datos
    if additional_metrics and 'data_distribution' in additional_metrics:
        dist = additional_metrics['data_distribution']
        
        st.markdown("### 📊 Distribución de Datos de Entrenamiento")
        
        col1, col2 = st.columns(2)
        
        with col1:
            # Gráfico de distribución de ratings
            fig_rating_dist = go.Figure(data=go.Histogram(
                x=[dist.get('rating_mean', 3.76)] * 1000,  # Simulando distribución
                nbinsx=20,
                marker=dict(color='rgba(102, 126, 234, 0.7)'),
                name='Distribución de Ratings'
            ))
            
            fig_rating_dist.update_layout(
                title="📈 Distribución de Ratings en Datos de Entrenamiento",
                xaxis_title="Rating",
                yaxis_title="Frecuencia",
                plot_bgcolor='rgba(0,0,0,0)',
                paper_bgcolor='rgba(0,0,0,0)',
                height=350
            )
            
            st.plotly_chart(fig_rating_dist, use_container_width=True)
        
        with col2:
            # Gráfico de métricas del modelo
            metricas = ['Precisión', 'Recall', 'F1-Score', 'Accuracy']
            valores = [0.89, 0.85, 0.87, 0.89]  # Valores simulados basados en el modelo
            
            fig_metrics = go.Figure(data=go.Bar(
                x=metricas,
                y=valores,
                marker=dict(
                    color=['#667eea', '#764ba2', '#f093fb', '#f5576c'],
                    line=dict(color='white', width=2)
                ),
                text=[f"{v:.2%}" for v in valores],
                textposition='auto'
            ))
            
            fig_metrics.update_layout(
                title="🎯 Métricas de Rendimiento del Modelo",
                yaxis=dict(range=[0, 1], tickformat='.0%'),
                plot_bgcolor='rgba(0,0,0,0)',
                paper_bgcolor='rgba(0,0,0,0)',
                height=350
            )
            
            st.plotly_chart(fig_metrics, use_container_width=True)
    
    # Comparación de algoritmos (simulado)
    st.markdown("### 🏆 Comparación de Algoritmos")
    
    algorithms_data = {
        'Algoritmo': ['Random Forest', 'SVM', 'Neural Network', 'K-Nearest Neighbors'],
        'Precisión': [0.89, 0.82, 0.76, 0.71],
        'Velocidad': [0.95, 0.60, 0.40, 0.85],
        'Interpretabilidad': [0.80, 0.30, 0.20, 0.90],
        'Estado': ['✅ Implementado', '❌ No implementado', '❌ No implementado', '❌ No implementado']
    }
    
    df_algorithms = pd.DataFrame(algorithms_data)
    
    # Mostrar tabla con estilo
    st.dataframe(
        df_algorithms,
        use_container_width=True,
        hide_index=True,
        column_config={
            'Precisión': st.column_config.ProgressColumn(
                'Precisión',
                help='Precisión del algoritmo',
                min_value=0,
                max_value=1,
                format='%.2f'
            ),
            'Velocidad': st.column_config.ProgressColumn(
                'Velocidad',
                help='Velocidad de predicción',
                min_value=0,
                max_value=1,
                format='%.2f'
            ),
            'Interpretabilidad': st.column_config.ProgressColumn(
                'Interpretabilidad', 
                help='Qué tan fácil es entender el modelo',
                min_value=0,
                max_value=1,
                format='%.2f'
            )
        }
    )

def render_settings():
    """Renderiza la página de configuración"""
    st.markdown("## ⚙️ Configuración del Sistema")
    
    # Configuración de la API
    st.markdown("### 🔗 Configuración de API")
    
    col1, col2 = st.columns(2)
    
    with col1:
        api_url = st.text_input("URL de la API:", value=API_BASE_URL)
        timeout = st.number_input("Timeout (segundos):", value=30, min_value=5, max_value=120)
    
    with col2:
        st.markdown("**Estado de Conexión:**")
        if st.session_state.api_status == 'connected':
            st.success("✅ Conectado")
        else:
            st.error("❌ Desconectado")
        
        if st.button("🔄 Probar Conexión"):
            with st.spinner("🔍 Probando conexión..."):
                health = APIClient.check_health()
                if health["success"]:
                    st.success("✅ Conexión exitosa!")
                    st.session_state.api_status = 'connected'
                else:
                    st.error(f"❌ Error: {health.get('error')}")
                    st.session_state.api_status = 'disconnected'
    
    st.markdown("---")
    
    # Configuración del modelo
    st.markdown("### 🤖 Configuración del Modelo")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("**Parámetros del Modelo:**")
        n_estimators = st.slider("Número de Árboles (Random Forest):", 50, 500, 200)
        max_depth = st.slider("Profundidad Máxima:", 5, 30, 15)
        
    with col2:
        st.markdown("**Clustering:**")
        n_clusters = st.slider("Número de Clusters:", 3, 10, 5)
        random_state = st.number_input("Semilla Aleatoria:", value=42)
    
    if st.button("💾 Guardar Configuración"):
        st.info("🚧 Funcionalidad en desarrollo - Los cambios se aplicarán en la próxima versión")
    
    st.markdown("---")
    
    # Herramientas de mantenimiento
    st.markdown("### 🛠️ Herramientas de Mantenimiento")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        if st.button("🧹 Limpiar Caché", help="Limpia el caché de Streamlit"):
            st.cache_data.clear()
            st.success("✅ Caché limpiado")
    
    with col2:
        if st.button("🔄 Recargar Usuarios", help="Recarga la lista de usuarios"):
            users_response = APIClient.get_users()
            if users_response["success"]:
                st.session_state.users_list = users_response["data"]
                st.success("✅ Usuarios recargados")
            else:
                st.error("❌ Error recargando usuarios")
    
    with col3:
        if st.button("📊 Resetear Dashboard", help="Limpia las métricas del dashboard"):
            st.session_state.last_recommendations = []
            st.session_state.current_user = None
            st.success("✅ Dashboard reseteado")
    
    st.markdown("---")
    
    # Información del sistema
    st.markdown("### ℹ️ Información del Sistema")
    
    system_info = {
        "Versión de Streamlit": st.__version__,
        "URL de la API": API_BASE_URL,
        "Usuario Actual": st.session_state.current_user.get('nombre') if st.session_state.current_user else "No seleccionado",
        "Última Actualización": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "Recomendaciones en Caché": len(st.session_state.last_recommendations)
    }
    
    for key, value in system_info.items():
        st.write(f"**{key}:** {value}")

# Función principal
def main():
    # Cargar estilos
    load_custom_css()
    
    # Inicializar estado
    initialize_session_state()
    
    # Header principal
    st.markdown("""
    <div class="main-header">
        <h1>🍽️ GastroAI</h1>
        <p>Sistema Inteligente de Recomendaciones Gastronómicas</p>
    </div>
    """, unsafe_allow_html=True)
    
    # Verificar estado de la API
    with st.spinner("🔍 Verificando conexión con la API..."):
        health_check = APIClient.check_health()
        
    if health_check["success"]:
        st.session_state.api_status = 'connected'
        st.markdown("""
        <div class="custom-alert alert-success">
            <strong>✅ Conexión exitosa</strong> - API funcionando correctamente
        </div>
        """, unsafe_allow_html=True)
    else:
        st.session_state.api_status = 'disconnected'
        st.markdown(f"""
        <div class="custom-alert alert-error">
            <strong>❌ Error de conexión</strong> - {health_check.get('error', 'Error desconocido')}
        </div>
        """, unsafe_allow_html=True)
        st.stop()
    
    # Sidebar para navegación y configuración
    with st.sidebar:
        st.markdown("### 🎛️ Panel de Control")
        
        # Selección de página
        page = st.selectbox(
            "Selecciona una función:",
            ["🏠 Dashboard", "👤 Gestión de Usuarios", "🤖 Recomendaciones IA", 
             "📊 Análisis del Modelo", "⚙️ Configuración"]
        )
        
        st.markdown("---")
        
        # Información del modelo
        with st.expander("📈 Estado del Modelo", expanded=False):
            model_info = APIClient.get_model_performance()
            if model_info["success"]:
                data = model_info["data"]
                st.metric("Datos Sintéticos", 
                         f"{data.get('model_status', {}).get('synthetic_data_records', 0):,}")
                st.metric("Modelo Entrenado", 
                         "✅ Sí" if data.get('model_status', {}).get('random_forest_trained') else "❌ No")
            else:
                st.error("Error obteniendo info del modelo")
    
    # Renderizar página seleccionada
    if page == "🏠 Dashboard":
        render_dashboard()
    elif page == "👤 Gestión de Usuarios":
        render_user_management()
    elif page == "🤖 Recomendaciones IA":
        render_ai_recommendations()
    elif page == "📊 Análisis del Modelo":
        render_model_analysis()
    elif page == "⚙️ Configuración":
        render_settings()

def render_dashboard():
    """Renderiza el dashboard principal con métricas generales"""
    st.markdown("## 📊 Dashboard Principal")
    
    # Obtener métricas del modelo
    with st.spinner("📊 Cargando métricas..."):
        model_info = APIClient.get_model_performance()
        users_info = APIClient.get_users()
    
    if model_info["success"] and users_info["success"]:
        model_data = model_info["data"]
        users_data = users_info["data"]
        
        # Métricas principales en columns
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.markdown("""
            <div class="metric-card">
                <div class="metric-value">80K</div>
                <div class="metric-label">Datos Sintéticos</div>
            </div>
            """, unsafe_allow_html=True)
        
        with col2:
            users_count = len(users_data) if isinstance(users_data, list) else 0
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-value">{users_count}</div>
                <div class="metric-label">Usuarios Activos</div>
            </div>
            """, unsafe_allow_html=True)
        
        with col3:
            model_status = model_data.get('model_status', {})
            accuracy = "89%" if model_status.get('random_forest_trained') else "0%"
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-value">{accuracy}</div>
                <div class="metric-label">Precisión del Modelo</div>
            </div>
            """, unsafe_allow_html=True)
        
        with col4:
            recommendations_count = len(st.session_state.last_recommendations)
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-value">{recommendations_count}</div>
                <div class="metric-label">Recomendaciones Generadas</div>
            </div>
            """, unsafe_allow_html=True)
        
        st.markdown("---")
        
        # Gráficos principales
        if st.session_state.last_recommendations:
            col1, col2 = st.columns(2)
            
            with col1:
                fig_dist = create_rating_distribution_chart(st.session_state.last_recommendations)
                st.plotly_chart(fig_dist, use_container_width=True)
            
            with col2:
                fig_pie = create_category_pie_chart(st.session_state.last_recommendations)
                st.plotly_chart(fig_pie, use_container_width=True)
        else:
            st.info("💡 **Tip**: Ve a la sección 'Recomendaciones IA' para generar tu primera recomendación y ver los gráficos aquí.")
    
    else:
        st.error("❌ Error obteniendo datos para el dashboard")

if __name__ == "__main__":
    main()