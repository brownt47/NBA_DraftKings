
import os
import time
import argparse
from pathlib import Path

import requests
import pandas as pd


# ---------------------------------------------------------
# CONFIGURATION
# ---------------------------------------------------------

SUMMARY_URL = (
    "https://site.api.espn.com/apis/site/v2/"
    "sports/basketball/nba/summary"
)

REQUEST_DELAY = 0.25
SAVE_INTERVAL = 25
MAX_RETRIES = 3


# ---------------------------------------------------------
# ODDS PARSING
# ---------------------------------------------------------

def parse_number(value):
    """Convert ESPN odds strings to numeric values."""

    if value is None:
        return None

    value = str(value).strip().lower()

    if value in {"pk", "pick", "pick'em"}:
        return 0.0

    try:
        return float(value.lstrip("ou"))
    except ValueError:
        return None


def get_nested(data, *keys):
    for key in keys:
        if not isinstance(data, dict):
            return None

        data = data.get(key)

    return data

def normalize_odds_dtypes(df):

    df = df.copy()

    string_columns = {
        "GAME_ID",
        "GAME_DATE",
        "GAME_START_UTC",
        "GAME_STATUS",
        "HOME_TEAM_ID",
        "AWAY_TEAM_ID",
        "HOME_TEAM",
        "AWAY_TEAM",
        "PROVIDER",
        "PROVIDER_ID",
        "FETCHED_AT_UTC"
    }

    for column in df.columns:

        if column in string_columns:

            df[column] = df[column].astype("string")

        elif column == "ODDS_AVAILABLE":

            df[column] = pd.to_numeric(
                df[column], errors="raise"
            ).astype("Int64")

        elif column.startswith(
            ("OPEN_", "CLOSE_", "CURRENT_")
        ):

            df[column] = pd.to_numeric(
                df[column], errors="raise"
            ).astype("Float64")

    return df


# ---------------------------------------------------------
# FETCH GAME ODDS
# ---------------------------------------------------------

def fetch_game_odds(session, game_id, pregame=False):

    for attempt in range(MAX_RETRIES):
        try:
            response = session.get(
                SUMMARY_URL,
                params={"event": game_id},
                timeout=30
            )

            response.raise_for_status()
            data = response.json()
            break

        except (requests.RequestException, ValueError):
            if attempt == MAX_RETRIES - 1:
                raise

            time.sleep(2 ** attempt)

    competition = data["header"]["competitions"][0]

    status = competition["status"]["type"]

    if pregame:
        if status.get("state") != "pre":
            raise ValueError("Game is not in pregame status.")

    elif not status.get("completed"):
        raise ValueError("Game is not completed.")

    competitors = competition["competitors"]

    home = next(
        c["team"] for c in competitors
        if c["homeAway"] == "home"
    )

    away = next(
        c["team"] for c in competitors
        if c["homeAway"] == "away"
    )

    entries = data.get("pickcenter") or []

    # Prefer DraftKings when available.
    odds = next(
        (
            o for o in entries
            if str(o.get("provider", {}).get("id")) == "100"
        ),
        entries[0] if entries else {}
    )

    row = {
        "GAME_ID": str(game_id),

        "GAME_DATE": (
            pd.to_datetime(competition["date"], utc=True)
            .tz_convert("America/New_York")
            .date()
            .isoformat()
        ),

        "GAME_START_UTC": competition["date"],
        "GAME_STATUS": status.get("state"),

        "HOME_TEAM_ID": str(home["id"]),
        "AWAY_TEAM_ID": str(away["id"]),
        "HOME_TEAM": home["abbreviation"],
        "AWAY_TEAM": away["abbreviation"],

        "PROVIDER": get_nested(odds, "provider", "name"),
        "PROVIDER_ID": get_nested(odds, "provider", "id"),

        "FETCHED_AT_UTC": pd.Timestamp.now(
            tz="UTC"
        ).isoformat()
    }

    for stage in ["open", "close"]:

        prefix = (
            "CURRENT"
            if pregame and stage == "close"
            else stage.upper()
)

        for side in ["home", "away"]:

            team_prefix = f"{prefix}_{side.upper()}"

            row[f"{team_prefix}_SPREAD"] = parse_number(
                get_nested(
                    odds, "pointSpread",
                    side, stage, "line"
                )
            )

            row[f"{team_prefix}_SPREAD_ODDS"] = parse_number(
                get_nested(
                    odds, "pointSpread",
                    side, stage, "odds"
                )
            )

            row[f"{team_prefix}_MONEYLINE"] = parse_number(
                get_nested(
                    odds, "moneyline",
                    side, stage, "odds"
                )
            )

        row[f"{prefix}_TOTAL"] = parse_number(
            get_nested(
                odds, "total", "over", stage, "line"
            )
        )

        for side in ["over", "under"]:

            row[f"{prefix}_{side.upper()}_ODDS"] = parse_number(
                get_nested(
                    odds, "total",
                    side, stage, "odds"
                )
            )

    latest_prefix = "CURRENT" if pregame else "CLOSE"

    row["ODDS_AVAILABLE"] = int(
        any(
            row[key] is not None
            for key in [
                "OPEN_HOME_SPREAD",
                f"{latest_prefix}_HOME_SPREAD",
                "OPEN_TOTAL",
                f"{latest_prefix}_TOTAL"
            ]
        )
    )

    return row


# ---------------------------------------------------------
# SAFELY SAVE DATA
# ---------------------------------------------------------

def save_records(existing, records, output_file):

    if not records:
        return existing

    new_df = normalize_odds_dtypes(
       pd.DataFrame(records)
    )

    if not existing.empty:

        existing = existing[
            ~existing["GAME_ID"].isin(new_df["GAME_ID"])
        ]

        existing = normalize_odds_dtypes(existing)

        df = pd.concat(
            [existing, new_df],
            ignore_index=True
        )

    else:
        df = new_df

    if df["GAME_ID"].duplicated().any():
        raise RuntimeError("Duplicate game IDs detected.")

    df = df.sort_values(
        ["GAME_DATE", "GAME_ID"]
    ).reset_index(drop=True)

    output_file.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    temporary_file = output_file.with_suffix(".tmp")

    try:
        df.to_csv(temporary_file, index=False)
        os.replace(temporary_file, output_file)

    finally:
        if temporary_file.exists():
            temporary_file.unlink()

    return df


# ---------------------------------------------------------
# MAIN SCRAPER
# ---------------------------------------------------------

def main(
    season="2026-27",
    batch_size=None,
    refresh=False,
    retry_missing=False
):

    season_suffix = season.replace("-", "_")

    team_file = Path(
        f"data/nba_team_games_{season_suffix}.csv"
    )

    output_file = Path(
        f"data/nba_game_odds_{season_suffix}.csv"
    )

    games = pd.read_csv(
        team_file,
        dtype={"GAME_ID": str}
    )

    games = (
        games.dropna(subset=["GAME_ID"])
        .drop_duplicates("GAME_ID")
        .sort_values(["GAME_DATE", "GAME_ID"])
    )

    game_ids = games["GAME_ID"].tolist()

    print(f"Season: {season}")
    print(f"Historical games: {len(game_ids)}")

    if output_file.exists():

        existing = pd.read_csv(
            output_file,
            dtype={"GAME_ID": str}
        )

        if existing["GAME_ID"].duplicated().any():
            raise RuntimeError(
                "Existing odds file contains duplicates."
            )

    else:
        existing = pd.DataFrame()

    completed_ids = set()

    if not existing.empty and not refresh:

        if retry_missing:

            completed_ids = set(
                existing.loc[
                    existing["ODDS_AVAILABLE"] == 1,
                    "GAME_ID"
                ]
            )

        else:
            completed_ids = set(existing["GAME_ID"])

    pending_ids = [
        game_id for game_id in game_ids
        if game_id not in completed_ids
    ]

    if batch_size is not None:
        pending_ids = pending_ids[:batch_size]

    print(f"Previously saved: {len(existing)}")
    print(f"Games to fetch: {len(pending_ids)}")

    records = []
    failed_games = []
    downloaded = 0

    with requests.Session() as session:

        for i, game_id in enumerate(
            pending_ids, start=1
        ):

            try:

                row = fetch_game_odds(session, game_id)

                records.append(row)
                downloaded += 1

                if row["ODDS_AVAILABLE"]:

                    print(
                        f"{i}/{len(pending_ids)}: "
                        f"{row['AWAY_TEAM']} @ "
                        f"{row['HOME_TEAM']} | "
                        f"Spread: "
                        f"{row['OPEN_HOME_SPREAD']} | "
                        f"Total: {row['OPEN_TOTAL']}"
                    )

                else:

                    print(
                        f"{i}/{len(pending_ids)}: "
                        f"Game {game_id}: No odds available"
                    )

            except Exception as error:

                failed_games.append(game_id)

                print(
                    f"ERROR: Game {game_id}: {error}"
                )

            if len(records) >= SAVE_INTERVAL:

                existing = save_records(
                    existing, records, output_file
                )

                records.clear()

                print(
                    f"Checkpoint: {len(existing)} "
                    "games saved."
                )

            time.sleep(REQUEST_DELAY)

    existing = save_records(
        existing, records, output_file
    )

    print("\n" + "=" * 50)
    print("ODDS SCRAPE COMPLETE")
    print(f"Season: {season}")
    print(f"New records: {downloaded}")
    print(f"Total saved games: {len(existing)}")

    if not existing.empty:

        available = int(
            existing["ODDS_AVAILABLE"].sum()
        )

        print(f"Games with odds: {available}")
        print(f"Games without odds: {len(existing) - available}")
        print(f"Coverage: {available / len(existing):.2%}")
        print(f"Saved to: {output_file}")

        print("\nMONTHLY COVERAGE")

        coverage = existing.assign(
            MONTH=pd.to_datetime(
                existing["GAME_DATE"]
            ).dt.to_period("M")
        )

        print(
            coverage.groupby("MONTH").agg(
                GAMES=("GAME_ID", "size"),
                AVAILABLE=("ODDS_AVAILABLE", "sum"),
                OPEN_SPREAD=("OPEN_HOME_SPREAD", "count"),
                CLOSE_SPREAD=("CLOSE_HOME_SPREAD", "count"),
                OPEN_TOTAL=("OPEN_TOTAL", "count"),
                CLOSE_TOTAL=("CLOSE_TOTAL", "count")
            ).to_string()
        )

    print(f"\nFailed games: {len(failed_games)}")

    if failed_games:

        print(
            f"Failed game IDs: {', '.join(failed_games)}"
        )

        raise RuntimeError(
            f"Failed to download {len(failed_games)} games."
        )



# ---------------------------------------------------------
# PREGAME ODDS SNAPSHOTS
# ---------------------------------------------------------

def collect_snapshot(game_date):

    date = pd.Timestamp(game_date).date()

    scoreboard_url = (
        "https://site.api.espn.com/apis/site/v2/"
        "sports/basketball/nba/scoreboard"
    )

    output_file = Path(
        "data/nba_odds_snapshots/"
        f"odds_{date.strftime('%Y_%m_%d')}.csv"
    )

    records = []
    failed_games = []
    skipped_games = []

    with requests.Session() as session:

        response = session.get(
            scoreboard_url,
            params={"dates": date.strftime("%Y%m%d")},
            timeout=30
        )

        response.raise_for_status()

        events = response.json().get("events", [])

        print(f"Snapshot date: {date}")
        print(f"Scheduled games: {len(events)}")

        for event in events:

            game_id = str(event["id"])

            state = get_nested(
                event, "status", "type", "state"
            )

            if state != "pre":

                skipped_games.append(game_id)

                print(
                    f"Skipping {game_id}: "
                    f"Game status is {state}"
                )

                continue

            try:

                row = fetch_game_odds(
                    session,
                    game_id,
                    pregame=True
                )

                fetched_at = pd.Timestamp(
                    row["FETCHED_AT_UTC"]
                )

                game_start = pd.to_datetime(
                    row["GAME_START_UTC"],
                    utc=True
                )

                if fetched_at >= game_start:
                    raise ValueError(
                        "Snapshot collected after scheduled start."
                    )

                records.append(row)

                print(
                    f"{row['AWAY_TEAM']} @ "
                    f"{row['HOME_TEAM']} | "
                    f"Open spread: "
                    f"{row['OPEN_HOME_SPREAD']} | "
                    f"Current spread: "
                    f"{row['CURRENT_HOME_SPREAD']} | "
                    f"Open total: "
                    f"{row['OPEN_TOTAL']} | "
                    f"Current total: "
                    f"{row['CURRENT_TOTAL']}"
                )

            except Exception as error:

                failed_games.append(game_id)

                print(
                    f"ERROR: Game {game_id}: {error}"
                )

            time.sleep(REQUEST_DELAY)

    if records:

        new_df = normalize_odds_dtypes(
            pd.DataFrame(records)
        )

        if output_file.exists():

            existing = pd.read_csv(
                output_file,
                dtype={"GAME_ID": str}
            )

            existing = normalize_odds_dtypes(existing)

            df = pd.concat(
                [existing, new_df],
                ignore_index=True
            )

        else:
            df = new_df

        df = (
            df.drop_duplicates(
                subset=["GAME_ID", "FETCHED_AT_UTC"]
            )
            .sort_values(
                ["GAME_START_UTC", "FETCHED_AT_UTC"]
            )
            .reset_index(drop=True)
        )

        output_file.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        temporary_file = output_file.with_suffix(".tmp")

        try:
            df.to_csv(temporary_file, index=False)
            os.replace(temporary_file, output_file)

        finally:
            if temporary_file.exists():
                temporary_file.unlink()

        print(f"\nSaved to: {output_file}")
        print(f"Total stored snapshots: {len(df)}")

    print("\n" + "=" * 50)
    print("PREGAME SNAPSHOT COMPLETE")
    print(f"Scheduled games: {len(events)}")
    print(f"New snapshots: {len(records)}")
    print(f"Games with odds: {sum(r['ODDS_AVAILABLE'] for r in records)}")
    print(f"Skipped games: {len(skipped_games)}")
    print(f"Failed games: {len(failed_games)}")

    if failed_games:

        print(
            f"Failed game IDs: {', '.join(failed_games)}"
        )

        raise RuntimeError(
            f"Failed to collect {len(failed_games)} snapshots."
        )



# ---------------------------------------------------------
# SCRIPT ENTRY POINT
# ---------------------------------------------------------

if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description="Download historical NBA game odds."
    )

    parser.add_argument(
        "--season",
        default="2026-27",
        choices=["2025-26", "2026-27"]
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=None
    )

    parser.add_argument(
        "--refresh",
        action="store_true"
    )

    parser.add_argument(
        "--retry-missing",
        action="store_true"
    )

    parser.add_argument(
        "--date",
        type=str,
        default=None,
        help="Collect pregame odds for YYYY-MM-DD."
    )

    args = parser.parse_args()

    if args.date:

        collect_snapshot(args.date)

    else:

        main(
            season=args.season,
            batch_size=args.batch_size,
            refresh=args.refresh,
            retry_missing=args.retry_missing
        )