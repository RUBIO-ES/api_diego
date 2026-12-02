from contextlib import asynccontextmanager
from pathlib import Path

import joblib
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

RUTA_MODELO = Path(__file__).parent / "modelo_bateria.pkl"
estado = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    if not RUTA_MODELO.exists():
        raise RuntimeError("Falta modelo_bateria.pkl. Ejecuta primero: python train.py")
    estado.update(joblib.load(RUTA_MODELO))
    yield
    estado.clear()


app = FastAPI(
    title="API Predicción de Duración de Batería",
    description="Regresión lineal: horas de uso diario (X) → duración de la batería en horas (Y). "
                "Modelo cargado desde un archivo .pkl con joblib.",
    version="1.0.0",
    lifespan=lifespan,
)


class EntradaPrediccion(BaseModel):
    horas_uso_diario: float = Field(..., ge=0, le=24, examples=[9], description="Horas de uso diario (0-24)")


class SalidaPrediccion(BaseModel):
    horas_uso_diario: float
    duracion_bateria_horas: float


class Metricas(BaseModel):
    pendiente: float
    intercepto: float
    r2: float
    mae: float


@app.get("/", tags=["General"])
def raiz():
    return {"mensaje": "API de predicción de batería activa. Documentación en /docs"}


@app.post("/predecir", response_model=SalidaPrediccion, tags=["Predicción"])
def predecir(datos: EntradaPrediccion):
    """Predice la duración de la batería para unas horas de uso diario."""
    pred = float(estado["modelo"].predict([[datos.horas_uso_diario]])[0])
    if pred < 0:
        raise HTTPException(422, "El valor está fuera del rango razonable del modelo.")
    return SalidaPrediccion(horas_uso_diario=datos.horas_uso_diario,
                            duracion_bateria_horas=round(pred, 2))


@app.get("/predecir/{horas}", response_model=SalidaPrediccion, tags=["Predicción"])
def predecir_get(horas: float):
    return predecir(EntradaPrediccion(horas_uso_diario=horas))


@app.get("/metricas", response_model=Metricas, tags=["Modelo"])
def metricas():
    """Pendiente, intercepto, R² y MAE del modelo entrenado."""
    return estado["metricas"]