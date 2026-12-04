# Solución Predictiva de Riesgo de Impago - Banca de Empresas

Aplicación web desplegable mediante Docker que integra un modelo de Inteligencia Artificial (*Random Forest*) para la pre-evaluación de riesgo crediticio en carteras PyME.

## Arquitectura del Proyecto
* `app/main.py`: Backend y API REST construida con FastAPI. Expone los endpoints `/`, `/health` y `/api/evaluar`.
* `app/static/index.html`: Interfaz Frontend ejecutiva conectada de forma asíncrona mediante Fetch API.
* `modelo_riesgo_empresas.pkl`: Modelo clasificador entrenado y serializado con Joblib.
* `Dockerfile`: Definición del contenedor basado en `python:3.11-slim`.
* `requirements.txt`: Dependencias del entorno de ejecución.

## Instrucciones de Ejecución Local con Docker

1. Clonar este repositorio o extraer el ZIP.
2. Asegurarse de tener Docker instalado y ejecutándose.
3. Construir la imagen del contenedor:
```bash
docker build -t api-riesgo-empresas .
```
4. Ejecutar el contenedor:
```bash
docker run -d -p 8000:8000 api-riesgo-empresas
```
5. Acceder en el navegador a: `http://localhost:8000`
