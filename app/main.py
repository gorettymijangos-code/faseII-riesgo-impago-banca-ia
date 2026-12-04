from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
import joblib
import pandas as pd
import os

app = FastAPI(
    title="API de Riesgo Crediticio - Banca de Empresas",
    description="Servicio predictivo de impago para evaluación de carteras PyME",
    version="1.0.0"
)

RUTA_MODELO = "modelo_riesgo_empresas.pkl"
if not os.path.exists(RUTA_MODELO):
    raise RuntimeError(f"No se encontró el archivo del modelo en {RUTA_MODELO}")

modelo = joblib.load(RUTA_MODELO)

class SolicitudCredito(BaseModel):
    antiguedad_anios: int = Field(..., ge=0, le=120, description="Años de operación de la empresa")
    ventas_anuales_mdp: float = Field(..., gt=0, description="Ventas anuales en millones")
    monto_solicitado_mdp: float = Field(..., gt=0, description="Monto del crédito solicitado en millones")
    ratio_endeudamiento: float = Field(..., ge=0.0, le=5.0, description="Pasivo Total / Activo Total")
    score_buro_empresarial: int = Field(..., ge=300, le=850, description="Puntaje en buró empresarial")

app.mount("/static", StaticFiles(directory="app/static"), name="static")

@app.get("/")
def servir_frontend():
    return FileResponse("app/static/index.html")

@app.get("/health")
def verificar_estado():
    return {"estado": "activo", "modelo_cargado": True}

@app.post("/api/evaluar")
def evaluar_riesgo(solicitud: SolicitudCredito):
    try:
        datos_entrada = pd.DataFrame([{
            'antiguedad_anios': solicitud.antiguedad_anios,
            'ventas_anuales_mdp': solicitud.ventas_anuales_mdp,
            'monto_solicitado_mdp': solicitud.monto_solicitado_mdp,
            'ratio_endeudamiento': solicitud.ratio_endeudamiento,
            'score_buro_empresarial': solicitud.score_buro_empresarial
        }])

        prediccion = int(modelo.predict(datos_entrada)[0])
        probabilidad_impago = float(modelo.predict_proba(datos_entrada)[0][1])
        dictamen = "ALTO RIESGO DE IMPAGO (Revisión por Comité)" if prediccion == 1 else "VIABLE (Pre-Aprobado)"

        return {
            "prediccion_clase": prediccion,
            "probabilidad_impago_pct": round(probabilidad_impago * 100, 2),
            "dictamen_comercial": dictamen
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error al procesar la predicción: {str(e)}")
