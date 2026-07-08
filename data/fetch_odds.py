"""
fetch_odds.py
Trae cuotas (odds) de MLB desde The Odds API (https://the-odds-api.com)
y las normaliza a un DataFrame con probabilidad implícita ya "des-vigueada"
(quitando el margen de la casa).
"""

import os
import requests
import pandas as pd
from dotenv import load_dotenv

load_dotenv()

ODDS_API_KEY = os.getenv("ODDS_API_KEY")
SPORT = "baseball_mlb"
REGIONS = "us"
MARKETS = "h2h"  # moneyline. Puedes agregar "spreads,totals"
BASE_URL = f"https://api.the-odds-api.com/v4/sports/{SPORT}/odds"


def american_to_prob(odds: float) -> float:
    """Convierte cuota americana a probabilidad implícita cruda (con margen)."""
    if odds > 0:
        return 100 / (odds + 100)
    else:
        return -odds / (-odds + 100)


def devig_two_way(prob_a: float, prob_b: float) -> tuple[float, float]:
    """
    Quita el margen de la casa (vig) normalizando dos probabilidades
    complementarias para que sumen 1.0. Método simple de normalización
    proporcional; suficiente para arrancar.
    """
    overround = prob_a + prob_b
    return prob_a / overround, prob_b / overround


def fetch_current_odds() -> pd.DataFrame:
    """Trae los juegos de MLB de hoy con sus cuotas moneyline por casa."""
    if not ODDS_API_KEY:
        raise ValueError("Falta ODDS_API_KEY en tu .env")

    params = {
        "apiKey": ODDS_API_KEY,
        "regions": REGIONS,
        "markets": MARKETS,
        "oddsFormat": "american",
    }
    resp = requests.get(BASE_URL, params=params, timeout=15)
    resp.raise_for_status()
    games = resp.json()

    rows = []
    for game in games:
        home = game["home_team"]
        away = game["away_team"]
        commence = game["commence_time"]

        for bookmaker in game.get("bookmakers", []):
            book_name = bookmaker["key"]
            h2h = next((m for m in bookmaker["markets"] if m["key"] == "h2h"), None)
            if not h2h:
                continue

            outcomes = {o["name"]: o["price"] for o in h2h["outcomes"]}
            if home not in outcomes or away not in outcomes:
                continue

            raw_home = american_to_prob(outcomes[home])
            raw_away = american_to_prob(outcomes[away])
            fair_home, fair_away = devig_two_way(raw_home, raw_away)

            rows.append({
                "game_id": game["id"],
                "commence_time": commence,
                "home_team": home,
                "away_team": away,
                "bookmaker": book_name,
                "home_odds_american": outcomes[home],
                "away_odds_american": outcomes[away],
                "home_implied_prob_fair": fair_home,
                "away_implied_prob_fair": fair_away,
            })

    return pd.DataFrame(rows)


if __name__ == "__main__":
    df = fetch_current_odds()
    print(df.head(10))
    df.to_csv("odds_snapshot.csv", index=False)
    print(f"\n{len(df)} filas guardadas en odds_snapshot.csv")
