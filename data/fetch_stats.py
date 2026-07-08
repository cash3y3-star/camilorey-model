"""
fetch_stats.py
Trae estadísticas de MLB desde la API oficial y gratuita:
https://statsapi.mlb.com (no requiere API key).
"""

import requests
import pandas as pd
from datetime import datetime, timedelta

BASE_URL = "https://statsapi.mlb.com/api/v1"


def get_schedule(date: str | None = None) -> pd.DataFrame:
    """Trae el calendario de juegos de una fecha (YYYY-MM-DD). Default: hoy."""
    date = date or datetime.now().strftime("%Y-%m-%d")
    url = f"{BASE_URL}/schedule"
    params = {"sportId": 1, "date": date, "hydrate": "probablePitcher,team"}
    resp = requests.get(url, params=params, timeout=15)
    resp.raise_for_status()
    data = resp.json()

    rows = []
    for date_block in data.get("dates", []):
        for game in date_block.get("games", []):
            rows.append({
                "game_pk": game["gamePk"],
                "date": date_block["date"],
                "home_team": game["teams"]["home"]["team"]["name"],
                "away_team": game["teams"]["away"]["team"]["name"],
                "home_pitcher": game["teams"]["home"].get("probablePitcher", {}).get("fullName"),
                "away_pitcher": game["teams"]["away"].get("probablePitcher", {}).get("fullName"),
                "home_pitcher_id": game["teams"]["home"].get("probablePitcher", {}).get("id"),
                "away_pitcher_id": game["teams"]["away"].get("probablePitcher", {}).get("id"),
            })
    return pd.DataFrame(rows)


def get_team_stats(team_id: int, season: int) -> dict:
    """Stats de temporada de un equipo (hitting + pitching)."""
    url = f"{BASE_URL}/teams/{team_id}/stats"
    params = {"stats": "season", "season": season, "group": "hitting,pitching"}
    resp = requests.get(url, params=params, timeout=15)
    resp.raise_for_status()
    return resp.json()


def get_pitcher_recent_stats(pitcher_id: int, season: int) -> dict:
    """Stats de temporada de un pitcher: ERA, WHIP, IP, etc."""
    url = f"{BASE_URL}/people/{pitcher_id}/stats"
    params = {"stats": "season", "season": season, "group": "pitching"}
    resp = requests.get(url, params=params, timeout=15)
    resp.raise_for_status()
    data = resp.json()
    try:
        splits = data["stats"][0]["splits"][0]["stat"]
        return {
            "era": float(splits.get("era", 0)),
            "whip": float(splits.get("whip", 0)),
            "innings_pitched": float(splits.get("inningsPitched", 0)),
            "strikeouts": int(splits.get("strikeOuts", 0)),
            "walks": int(splits.get("baseOnBalls", 0)),
        }
    except (KeyError, IndexError):
        return {"era": None, "whip": None, "innings_pitched": None,
                "strikeouts": None, "walks": None}


def get_team_last_n_games_record(team_id: int, n: int = 10) -> dict:
    """Récord de los últimos N juegos de un equipo (forma reciente)."""
    end = datetime.now()
    start = end - timedelta(days=30)  # ventana amplia, filtramos luego
    url = f"{BASE_URL}/schedule"
    params = {
        "sportId": 1,
        "teamId": team_id,
        "startDate": start.strftime("%Y-%m-%d"),
        "endDate": end.strftime("%Y-%m-%d"),
    }
    resp = requests.get(url, params=params, timeout=15)
    resp.raise_for_status()
    data = resp.json()

    results = []
    for date_block in data.get("dates", []):
        for game in date_block.get("games", []):
            if game.get("status", {}).get("abstractGameState") != "Final":
                continue
            home = game["teams"]["home"]
            away = game["teams"]["away"]
            is_home = home["team"]["id"] == team_id
            team_side, opp_side = (home, away) if is_home else (away, home)
            won = team_side.get("isWinner", False)
            results.append(won)

    last_n = results[-n:] if len(results) >= n else results
    wins = sum(last_n)
    return {"last_n": len(last_n), "wins": wins, "losses": len(last_n) - wins,
            "win_pct": wins / len(last_n) if last_n else None}


if __name__ == "__main__":
    schedule = get_schedule()
    print(schedule)
