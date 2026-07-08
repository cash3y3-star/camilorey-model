"""
log_todays_picks.py
Corre esto DESPUÉS de generate_todays_picks.py. Agrega los picks del
día a un log acumulado (picks_log.csv) con su cuota real capturada,
para poder revisar mañana si acertaron o no.

Corre esto todos los días que uses el sistema -- así vas construyendo
tu propio historial real de resultados, con cuotas reales (no
inventadas), que es la única forma honesta de saber si el sistema
genera valor con el tiempo.

USO:
    python log_todays_picks.py
"""

import os
import pandas as pd
from datetime import datetime

PICKS_FILE = "todays_picks.csv"
LOG_FILE = "picks_log.csv"


def main():
    if not os.path.exists(PICKS_FILE):
        print(f"No existe {PICKS_FILE}. Corre generate_todays_picks.py primero.")
        return

    today_picks = pd.read_csv(PICKS_FILE)
    if today_picks.empty:
        print("No hay picks hoy para registrar.")
        return

    today_picks["date_logged"] = datetime.now().strftime("%Y-%m-%d")
    today_picks["result"] = ""  # se llena después con check_pick_results.py
    today_picks["actual_winner"] = ""

    if os.path.exists(LOG_FILE):
        log = pd.read_csv(LOG_FILE)
        # evita duplicar si ya registraste los picks de hoy
        already_logged = (
            (log["date_logged"] == today_picks["date_logged"].iloc[0])
            if not log.empty else pd.Series([], dtype=bool)
        )
        if already_logged.any():
            print("Los picks de hoy ya estaban registrados. No se duplican.")
            return
        log = pd.concat([log, today_picks], ignore_index=True)
    else:
        log = today_picks

    log.to_csv(LOG_FILE, index=False)
    print(f"{len(today_picks)} pick(s) agregados a {LOG_FILE}.")
    print("Mañana corre check_pick_results.py para ver si acertaron.")


if __name__ == "__main__":
    main()
