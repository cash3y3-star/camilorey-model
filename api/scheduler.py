"""
scheduler.py
Job que corre el pipeline completo cada N horas: trae odds y stats,
genera predicciones de ambos modelos, calcula edge, y guarda los
picks resultantes (aquí en CSV como placeholder; en producción,
en tu tabla de PostgreSQL para que /picks/today la lea).

Corre esto con: python api/scheduler.py
o prográmalo como proceso de fondo en Railway/Render.
"""

from apscheduler.schedulers.blocking import BlockingScheduler
from data.fetch_odds import fetch_current_odds
from data.build_features import build_features_for_date
from models.ensemble import build_picks
import joblib
import pandas as pd
from datetime import datetime


def run_pipeline():
    print(f"[{datetime.now()}] Corriendo pipeline de picks...")

    odds_df = fetch_current_odds()
    features_df = build_features_for_date(datetime.now().strftime("%Y-%m-%d"), season=datetime.now().year)

    if odds_df.empty or features_df.empty:
        print("No hay juegos hoy o faltan datos, saltando.")
        return

    # merged = odds_df.merge(features_df, on=["home_team", "away_team"])
    # ml_model = joblib.load("models/artifacts/xgb_moneyline.joblib")
    # merged["ml_prob_home"] = predict_proba(ml_model, merged)
    # merged["dl_prob_home"] = ... (cargar y correr el modelo DL)
    # picks = build_picks(merged)
    # TODO: guardar `picks` en PostgreSQL en vez de CSV
    # picks.to_csv(f"picks_{datetime.now().strftime('%Y%m%d')}.csv", index=False)

    print("Pipeline completo. (Conecta los TODOs cuando tengas los modelos entrenados)")


if __name__ == "__main__":
    scheduler = BlockingScheduler()
    # Corre cada 4 horas — ajústalo a la frecuencia que necesites
    scheduler.add_job(run_pipeline, "interval", hours=4)
    run_pipeline()  # corre una vez de inmediato al arrancar
    scheduler.start()
