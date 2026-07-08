"""
build_historical_dataset.py (v2 - con reintentos y guardado incremental)
Construye el CSV histórico para entrenar los modelos.

Mejoras sobre la v1:
- Reintenta automáticamente si una request falla por timeout/conexión.
- Guarda el progreso DÍA POR DÍA en el CSV (no espera al final).
- Si el script se corta y lo vuelves a correr, retoma donde quedó
  en vez de empezar de cero.

USO (igual que antes):
    python data/build_historical_dataset.py --start 2024-04-01 --end 2024-06-30
"""

import argparse
import csv
import os
import time
from datetime import datetime, timedelta

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

BASE_URL = "https://statsapi.mlb.com/api/v1"

TEAM_IDS = {
    "Arizona Diamondbacks": 109, "Atlanta Braves": 144, "Baltimore Orioles": 110,
    "Boston Red Sox": 111, "Chicago Cubs": 112, "Chicago White Sox": 145,
    "Cincinnati Reds": 113, "Cleveland Guardians": 114, "Colorado Rockies": 115,
    "Detroit Tigers": 116, "Houston Astros": 117, "Kansas City Royals": 118,
    "Los Angeles Angels": 108, "Los Angeles Dodgers": 119, "Miami Marlins": 146,
    "Milwaukee Brewers": 158, "Minnesota Twins": 142, "New York Mets": 121,
    "New York Yankees": 147, "Oakland Athletics": 133, "Athletics": 133,
    "Philadelphia Phillies": 143, "Pittsburgh Pirates": 134, "San Diego Padres": 135,
    "San Francisco Giants": 137, "Seattle Mariners": 136, "St. Louis Cardinals": 138,
    "Tampa Bay Rays": 139, "Texas Rangers": 140, "Toronto Blue Jays": 141,
    "Washington Nationals": 120,
}

FIELDNAMES = [
    "game_pk", "date", "home_team", "away_team", "home_team_id", "away_team_id",
    "home_pitcher_era", "away_pitcher_era", "home_pitcher_whip", "away_pitcher_whip",
    "home_team_win_pct_last10", "away_team_win_pct_last10",
    "is_home_favorite_by_form", "home_win",
]


def make_session() -> requests.Session:
    """Sesión HTTP que reintenta automáticamente ante fallos de red."""
    session = requests.Session()
    retries = Retry(
        total=5,
        backoff_factor=2,  # espera 2s, 4s, 8s, 16s, 32s entre reintentos
        status_forcelist=[429, 500, 502, 503, 504],
    )
    adapter = HTTPAdapter(max_retries=retries)
    session.mount("https://", adapter)
    session.mount("http://", adapter)
    return session


SESSION = make_session()
REQUEST_TIMEOUT = 30


def safe_get(url: str, params: dict) -> dict | None:
    """GET con reintentos; devuelve None si falla definitivamente (no mata el script)."""
    try:
        resp = SESSION.get(url, params=params, timeout=REQUEST_TIMEOUT)
        resp.raise_for_status()
        return resp.json()
    except requests.RequestException as e:
        print(f"    [aviso] request falló tras reintentos: {e}")
        return None


def get_finished_games(date: str) -> list[dict]:
    url = f"{BASE_URL}/schedule"
    params = {"sportId": 1, "date": date, "hydrate": "probablePitcher,team"}
    data = safe_get(url, params)
    if not data:
        return []

    games = []
    for date_block in data.get("dates", []):
        for game in date_block.get("games", []):
            if game.get("status", {}).get("abstractGameState") != "Final":
                continue
            home = game["teams"]["home"]
            away = game["teams"]["away"]
            games.append({
                "game_pk": game["gamePk"],
                "date": date,
                "home_team": home["team"]["name"],
                "away_team": away["team"]["name"],
                "home_pitcher_id": home.get("probablePitcher", {}).get("id"),
                "away_pitcher_id": away.get("probablePitcher", {}).get("id"),
                "home_win": int(home.get("isWinner", False)),
            })
    return games


def get_pitcher_stats_cached(pitcher_id: int, season: int, cache: dict) -> dict:
    key = (pitcher_id, season)
    if key in cache:
        return cache[key]

    url = f"{BASE_URL}/people/{pitcher_id}/stats"
    params = {"stats": "season", "season": season, "group": "pitching"}
    data = safe_get(url, params)
    try:
        splits = data["stats"][0]["splits"][0]["stat"]
        result = {"era": float(splits.get("era", 0)), "whip": float(splits.get("whip", 0))}
    except (KeyError, IndexError, TypeError):
        result = {"era": None, "whip": None}

    cache[key] = result
    return result


def get_team_form_before_date(team_id: int, before_date: str, season: int, n: int = 10) -> float | None:
    season_start = f"{season}-03-01"
    url = f"{BASE_URL}/schedule"
    params = {"sportId": 1, "teamId": team_id, "startDate": season_start, "endDate": before_date}
    data = safe_get(url, params)
    if not data:
        return None

    results = []
    for date_block in data.get("dates", []):
        for game in date_block.get("games", []):
            if game.get("status", {}).get("abstractGameState") != "Final":
                continue
            home = game["teams"]["home"]
            away = game["teams"]["away"]
            is_home = home["team"]["id"] == team_id
            side = home if is_home else away
            results.append(bool(side.get("isWinner", False)))

    last_n = results[-n:] if len(results) >= n else results
    if not last_n:
        return None
    return sum(last_n) / len(last_n)


def load_processed_dates(out_path: str) -> set[str]:
    """Si ya existe un CSV parcial, devuelve las fechas ya guardadas para no repetirlas."""
    if not os.path.exists(out_path):
        return set()
    processed = set()
    with open(out_path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            processed.add(row["date"])
    return processed


def build_dataset(start_date: str, end_date: str, season: int, out_path: str):
    pitcher_cache = {}
    already_done = load_processed_dates(out_path)
    if already_done:
        print(f"Retomando: {len(already_done)} fechas ya estaban procesadas, se van a saltar.")

    file_exists = os.path.exists(out_path)
    with open(out_path, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDNAMES)
        if not file_exists:
            writer.writeheader()

        current = datetime.strptime(start_date, "%Y-%m-%d")
        end = datetime.strptime(end_date, "%Y-%m-%d")

        while current <= end:
            date_str = current.strftime("%Y-%m-%d")

            if date_str in already_done:
                current += timedelta(days=1)
                continue

            print(f"Procesando {date_str}...")
            games = get_finished_games(date_str)

            for game in games:
                home_id = TEAM_IDS.get(game["home_team"])
                away_id = TEAM_IDS.get(game["away_team"])
                if not home_id or not away_id:
                    continue

                home_pitcher = (
                    get_pitcher_stats_cached(int(game["home_pitcher_id"]), season, pitcher_cache)
                    if game["home_pitcher_id"] else {"era": None, "whip": None}
                )
                away_pitcher = (
                    get_pitcher_stats_cached(int(game["away_pitcher_id"]), season, pitcher_cache)
                    if game["away_pitcher_id"] else {"era": None, "whip": None}
                )

                home_form = get_team_form_before_date(home_id, date_str, season)
                away_form = get_team_form_before_date(away_id, date_str, season)

                home_era = home_pitcher["era"] if home_pitcher["era"] is not None else 99
                away_era = away_pitcher["era"] if away_pitcher["era"] is not None else 99

                writer.writerow({
                    "game_pk": game["game_pk"],
                    "date": date_str,
                    "home_team": game["home_team"],
                    "away_team": game["away_team"],
                    "home_team_id": home_id,
                    "away_team_id": away_id,
                    "home_pitcher_era": home_pitcher["era"],
                    "away_pitcher_era": away_pitcher["era"],
                    "home_pitcher_whip": home_pitcher["whip"],
                    "away_pitcher_whip": away_pitcher["whip"],
                    "home_team_win_pct_last10": home_form,
                    "away_team_win_pct_last10": away_form,
                    "is_home_favorite_by_form": int(home_era < away_era),
                    "home_win": game["home_win"],
                })

            f.flush()  # guarda a disco YA, no espera al final del script
            time.sleep(0.3)
            current += timedelta(days=1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--start", required=True, help="Fecha inicio YYYY-MM-DD")
    parser.add_argument("--end", required=True, help="Fecha fin YYYY-MM-DD")
    parser.add_argument("--season", type=int, default=None)
    parser.add_argument("--out", default="data/historical_games.csv")
    args = parser.parse_args()

    season = args.season or int(args.start[:4])
    build_dataset(args.start, args.end, season, args.out)
    print(f"\nListo. Revisa {args.out}")
