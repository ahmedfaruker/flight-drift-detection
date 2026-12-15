"""Record live ADS-B state vectors over the Marmara region into daily CSV files
under data/marmara/.

Setup:
    1. Create a free account on opensky-network.org and an API client.
    2. Set OPENSKY_ID and OPENSKY_SECRET as environment variables.
    3. pip install requests
    4. python scripts/record_marmara.py        (stop with Ctrl+C)

The box is 8 square degrees, so each request costs 1 credit. With 4000 credits
per day, polling every 10 s gives about 11 hours of recording per day.
"""
import csv
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import requests

TOKEN_URL = ("https://auth.opensky-network.org/auth/realms/opensky-network"
             "/protocol/openid-connect/token")
STATES_URL = "https://opensky-network.org/api/states/all"
BOX = {"lamin": 40.0, "lamax": 42.0, "lomin": 27.0, "lomax": 31.0}
PERIOD_S = 10
OUT_DIR = Path(__file__).resolve().parents[1] / "data" / "marmara"

# Order of the fields in each state vector returned by the API
FIELDS = ["icao24", "callsign", "origin_country", "time_position", "last_contact",
          "lon", "lat", "baro_altitude", "on_ground", "velocity", "true_track",
          "vertical_rate", "sensors", "geo_altitude", "squawk", "spi",
          "position_source"]
KEEP = ["icao24", "callsign", "time_position", "last_contact", "lon", "lat",
        "baro_altitude", "geo_altitude", "on_ground", "velocity", "true_track",
        "vertical_rate", "position_source"]


def get_token():
    r = requests.post(TOKEN_URL, timeout=20, data={
        "grant_type": "client_credentials",
        "client_id": os.environ["OPENSKY_ID"],
        "client_secret": os.environ["OPENSKY_SECRET"],
    })
    r.raise_for_status()
    # Tokens last 30 minutes, renew after 25
    return r.json()["access_token"], time.time() + 25 * 60


def append_rows(payload):
    states = payload.get("states") or []
    day = datetime.fromtimestamp(payload["time"], timezone.utc).strftime("%Y%m%d")
    path = OUT_DIR / f"marmara_{day}.csv"
    is_new = not path.exists()
    with path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        if is_new:
            writer.writerow(["time"] + KEEP)
        for state in states:
            row = dict(zip(FIELDS, state))
            row["callsign"] = (row["callsign"] or "").strip()
            writer.writerow([payload["time"]] + [row[k] for k in KEEP])
    return len(states)


def main():
    if "OPENSKY_ID" not in os.environ or "OPENSKY_SECRET" not in os.environ:
        sys.exit("Set OPENSKY_ID and OPENSKY_SECRET first.")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    token, renew_at = None, 0
    while True:
        started = time.time()
        wait = PERIOD_S
        try:
            if started >= renew_at:
                token, renew_at = get_token()
            r = requests.get(STATES_URL, params=BOX, timeout=20,
                             headers={"Authorization": f"Bearer {token}"})
            if r.status_code == 401:
                renew_at = 0
            elif r.status_code == 429:
                wait = int(r.headers.get("X-Rate-Limit-Retry-After-Seconds", 600))
                print(f"out of credits, waiting {wait} s")
            else:
                r.raise_for_status()
                count = append_rows(r.json())
                print(f"{datetime.now():%H:%M:%S}  {count} aircraft, credits left: "
                      f"{r.headers.get('X-Rate-Limit-Remaining', '?')}")
        except requests.RequestException as e:
            print("request failed:", e)
        time.sleep(max(0, wait - (time.time() - started)))


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("stopped")
