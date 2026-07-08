"""
main.py
API FastAPI que expone los picks generados. Tu frontend en Netlify
(camilorey.netlify.app) le hace fetch a esto, ej:

  fetch("https://tu-backend.up.railway.app/picks/today")

Deploy sugerido: Railway o Render (tienen plan gratuito/barato,
soportan Python out-of-the-box, y te dan variables de entorno fácil).
"""

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
import pandas as pd

app = FastAPI(title="MLB Picks Engine")

# Permite que tu frontend en Netlify llame a esta API sin bloqueo CORS.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["https://camilorey.netlify.app", "http://localhost:8888"],
    allow_methods=["GET"],
    allow_headers=["*"],
)


@app.get("/")
def root():
    return {"status": "ok", "service": "mlb-picks-engine"}


@app.get("/picks/today")
def get_todays_picks():
    """
    Devuelve los picks del día. En producción, esto debería leer de
    una tabla en tu base de datos (poblada por un job programado que
    corre fetch_odds + build_features + ambos modelos + ensemble cada
    pocas horas), no recalcular todo en cada request.
    """
    try:
        # TODO: reemplazar por lectura real desde PostgreSQL
        # Ejemplo de shape esperado de respuesta:
        example_picks = [
            {
                "home_team": "New York Yankees",
                "away_team": "Boston Red Sox",
                "pick": "New York Yankees",
                "model_probability": 0.58,
                "market_probability": 0.51,
                "edge": 0.07,
                "confidence": 74,
                "bookmaker": "draftkings",
                "odds": -135,
            }
        ]
        return {"date": pd.Timestamp.now().strftime("%Y-%m-%d"), "picks": example_picks}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
