import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image
from groq import Groq

# Configuración de la página
st.set_page_config(
    page_title="Detección de Enfermedades en Café",
    layout="wide"
)

st.title("Sistema de Detección de Enfermedades en Hojas de Café")
st.write("Sube una imagen para analizar el estado de la hoja y obtener un informe agronómico.")

# Clases identificadas por el modelo
CLASS_NAMES = [
    'Minador de la hoja',
    'Roya del café',
    'Mancha de hierro / Phoma',
    'Hoja sana'
]

@st.cache_resource
def cargar_modelo():
    return tf.keras.models.load_model('coffee_disease_model.h5')

# Cargar el modelo entrenado
try:
    model = cargar_modelo()
except Exception as e:
    st.error("No se encontró el archivo 'coffee_disease_model.h5'. Asegúrate de tenerlo en la misma carpeta.")
    st.stop()

# Menú lateral
st.sidebar.header("Configuración")
groq_api_key = st.sidebar.text_input("API Key de Groq:", type="password")

# Subida de archivo
archivo_subido = st.file_uploader("Selecciona una imagen de una hoja de café", type=["jpg", "jpeg", "png"])

if archivo_subido is not None:
    col1, col2 = st.columns(2)
    
    imagen = Image.open(archivo_subido).convert('RGB')
    with col1:
        st.image(imagen, caption="Imagen cargada", use_container_width=True)
    
    # Procesamiento de la imagen
    img_resized = imagen.resize((224, 224))
    img_array = np.array(img_resized) / 255.0
    img_array = np.expand_dims(img_array, axis=0)
    
    # Predicción
    predicciones = model.predict(img_array)
    indice_pred = np.argmax(predicciones[0])
    
    if indice_pred < len(CLASS_NAMES):
        clase_detectada = CLASS_NAMES[indice_pred]
    else:
        clase_detectada = f"Clase {indice_pred}"
        
    confianza = float(np.max(predicciones[0]) * 100)
    
    with col2:
        st.subheader("Resultado del Análisis")
        st.metric(label="Diagnóstico", value=clase_detectada)
        st.metric(label="Nivel de Confianza", value=f"{confianza:.2f}%")
        st.progress(int(confianza))

    # Consultar API de Groq para recomendaciones
    if groq_api_key:
        st.markdown("---")
        st.subheader("Informe Técnico Agronómico")
        
        with st.spinner("Generando reporte técnico con la API de Groq..."):
            try:
                cliente = Groq(api_key=groq_api_key)
                
                prompt = f"""
                Actúa como un ingeniero agrónomo especialista en el cultivo de café.
                Se ha analizado una muestra foliar y se detectó la siguiente condición: {clase_detectada} con una confianza del {confianza:.2f}%.
                
                Genera un informe técnico estructurado que responda a los siguientes puntos:
                1. Descripción detallada de la enfermedad o condición detectada.
                2. Recomendaciones técnicas para el manejo preventivo y curativo.
                3. Buenas prácticas agrícolas para el cuidado del cultivo.
                4. Acciones de seguimiento y monitoreo en el lote.
                
                Mantén un tono profesional, claro y directo.
                """
                
                respuesta = cliente.chat.completions.create(
                    messages=[{"role": "user", "content": prompt}],
                    model="llama-3.3-70b-versatile"
                )
                
                st.markdown(respuesta.choices[0].message.content)
            except Exception as e:
                st.error(f"Ocurrió un error al conectar con la API de Groq: {e}")
    else:
        st.info("Ingresa tu API Key de Groq en la barra lateral para obtener las recomendaciones agronómicas.")
