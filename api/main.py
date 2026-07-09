"""
main.py
API FastAPI que expone los picks generados con los modelos REALES.

Para no recalcular todo (llamadas a APIs externas + inferencia de
modelos) en cada request, se guarda un cache en memoria que se
refresca cada CACHE_HOURS horas.
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from datetime import datetime, timedelta

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from generate_todays_picks import generate_picks

app = FastAPI(title="MLB Picks Engine")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["https://camilorey.netlify.app", "http://localhost:8888"],
    allow_methods=["GET"],
    allow_headers=["*"],
)

CACHE_HOURS = 3
_cache = {"data": None, "timestamp": None}


@app.get("/")
def root():
    return {"status": "ok", "service": "mlb-picks-engine"}


@app.get("/picks/today")
def get_todays_picks():
    now = datetime.now()

    cache_is_fresh = (
        _cache["data"] is not None
        and _cache["timestamp"] is not None
        and now - _cache["timestamp"] < timedelta(hours=CACHE_HOURS)
    )

    if cache_is_fresh:
        return _cache["data"]

    try:
        picks_df = generate_picks()
    except FileNotFoundError:
        raise HTTPException(
            status_code=503,
            detail="Los modelos todavía no están disponibles en el servidor.",
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

    picks_list = picks_df.to_dict(orient="records") if not picks_df.empty else []

    result = {"date": now.strftime("%Y-%m-%d"), "picks": picks_list}
    _cache["data"] = result
    _cache["timestamp"] = now
    return result


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
