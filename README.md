# Sistema Web de Detección de Enfermedades en Hojas de Café

Este proyecto es una aplicación web desplegada en la nube que utiliza Visión Artificial y un Modelo de Lenguaje para diagnosticar enfermedades en plantas de café y emitir recomendaciones técnicas automáticas.

## Arquitectura del Sistema

1. **Interfaz de Usuario:** Desarrollada en Streamlit para facilitar la carga de imágenes y visualización de resultados.
2. **Modelo de Clasificación:** Modelo de Redes Neuronales Convolucionales (CNN) basado en MobileNetV2, entrenado en Google Colab con TensorFlow/Keras para detectar minador, roya, mancha de hierro u hojas sanas.
3. **Generación de Reportes Agronómicos:** Integración con la API de Groq (modelo Llama 3) para generar diagnósticos y recomendaciones personalizadas según la predicción obtenida.
4. **Despliegue:** Alojado de forma remota en Streamlit Community Cloud.

## Tecnologías Utilizadas

- **Lenguaje:** Python 3.10+
- **Framework Web:** Streamlit
- **Procesamiento de Imágenes y ML:** TensorFlow, Keras, NumPy, Pillow
- **API Externa:** Groq SDK
- **Control de Versiones:** Git y GitHub

## Instrucciones de Instalación y Ejecución Local

1. Clonar el repositorio:
   ```bash
   git clone [https://github.com/TU_USUARIO/PROYECTO_CAFE.git](https://github.com/TU_USUARIO/PROYECTO_CAFE.git)
   cd PROYECTO_CAFE