import os
import joblib
import pandas as pd
from fastapi.testclient import TestClient
from app.main import app

client = TestClient(app)

def test_modelo_existe_y_predice():
    assert os.path.exists("modelo_riesgo_empresas.pkl"), "Falta el artefacto del modelo versionado"
    modelo = joblib.load("modelo_riesgo_empresas.pkl")
    muestra = pd.DataFrame([{
        "antiguedad_anios": 10,
        "ventas_anuales_mdp": 60.0,
        "monto_solicitado_mdp": 8.0,
        "ratio_endeudamiento": 0.35,
        "score_buro_empresarial": 740
    }])
    pred = modelo.predict(muestra)
    prob = modelo.predict_proba(muestra)
    assert pred[0] in [0, 1]
    assert prob.shape == (1, 2)

def test_endpoint_salud_y_evaluacion():
    res_health = client.get("/health")
    assert res_health.status_code == 200
    assert res_health.json()["estado"] == "activo"

    res_ok = client.post("/api/evaluar", json={
        "antiguedad_anios": 9,
        "ventas_anuales_mdp": 125.0,
        "monto_solicitado_mdp": 15.0,
        "ratio_endeudamiento": 0.42,
        "score_buro_empresarial": 710
    })
    assert res_ok.status_code == 200
    assert "probabilidad_impago_pct" in res_ok.json()

def test_validacion_datos_extremos_rechaza_negativos():
    res_bad = client.post("/api/evaluar", json={
        "antiguedad_anios": 5,
        "ventas_anuales_mdp": -10.0,
        "monto_solicitado_mdp": 5.0,
        "ratio_endeudamiento": 0.40,
        "score_buro_empresarial": 650
    })
    assert res_bad.status_code == 422
