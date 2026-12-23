
import warnings
from unittest.mock import Mock

import pandas as pd
import pytest

from src import nba_odds_scraper as scraper


# ---------------------------------------------------------
# MOCK ESPN RESPONSES
# ---------------------------------------------------------

def make_payload(state="post", include_odds=True):

    payload = {
        "header": {
            "competitions": [
                {
                    "date": "2026-12-26T01:00:00Z",
                    "status": {
                        "type": {
                            "state": state,
                            "completed": state == "post",
                        }
                    },
                    "competitors": [
                        {
                            "homeAway": "home",
                            "team": {
                                "id": "16",
                                "abbreviation": "MIN",
                            },
                        },
                        {
                            "homeAway": "away",
                            "team": {
                                "id": "25",
                                "abbreviation": "OKC",
                            },
                        },
                    ],
                }
            ]
        },
        "pickcenter": [],
    }

    if include_odds:

        payload["pickcenter"] = [
            {
                "provider": {
                    "id": "100",
                    "name": "DraftKings",
                },
                "pointSpread": {
                    "home": {
                        "open": {
                            "line": "+3.5",
                            "odds": "-102",
                        },
                        "close": {
                            "line": "-3.5",
                            "odds": "-114",
                        },
                    },
                    "away": {
                        "open": {
                            "line": "-3.5",
                            "odds": "-118",
                        },
                        "close": {
                            "line": "+3.5",
                            "odds": "-106",
                        },
                    },
                },
                "total": {
                    "over": {
                        "open": {
                            "line": "o231.5",
                            "odds": "-115",
                        },
                        "close": {
                            "line": "o226.5",
                            "odds": "-110",
                        },
                    },
                    "under": {
                        "open": {
                            "line": "u231.5",
                            "odds": "-105",
                        },
                        "close": {
                            "line": "u226.5",
                            "odds": "-110",
                        },
                    },
                },
                "moneyline": {
                    "home": {
                        "open": {"odds": "+142"},
                        "close": {"odds": "-163"},
                    },
                    "away": {
                        "open": {"odds": "-170"},
                        "close": {"odds": "+137"},
                    },
                },
            }
        ]

    return payload


def make_session(payload):

    session = Mock()
    response = Mock()

    response.json.return_value = payload
    session.get.return_value = response

    return session


# ---------------------------------------------------------
# NUMERICAL PARSING
# ---------------------------------------------------------

@pytest.mark.parametrize(
    "value, expected",
    [
        ("-3.5", -3.5),
        ("+3.5", 3.5),
        ("o231.5", 231.5),
        ("u226.5", 226.5),
        ("-110", -110.0),
        ("+142", 142.0),
        ("PK", 0.0),
        ("pick", 0.0),
        ("pick'em", 0.0),
        ("  +5.5  ", 5.5),
        (0, 0.0),
        (None, None),
        ("", None),
        ("invalid", None),
    ],
)
def test_parse_number(value, expected):

    assert scraper.parse_number(value) == expected


def test_get_nested():

    data = {"a": {"b": {"c": 10}}}

    assert scraper.get_nested(data, "a", "b", "c") == 10
    assert scraper.get_nested(data, "a", "missing") is None
    assert scraper.get_nested(data, "a", "b", "c", "d") is None


# ---------------------------------------------------------
# HISTORICAL AND PREGAME EXTRACTION
# ---------------------------------------------------------

def test_historical_odds_extraction():

    session = make_session(make_payload())

    row = scraper.fetch_game_odds(session, "123")

    assert row["GAME_ID"] == "123"
    assert row["GAME_DATE"] == "2026-12-25"
    assert row["GAME_STATUS"] == "post"

    assert row["HOME_TEAM"] == "MIN"
    assert row["AWAY_TEAM"] == "OKC"

    assert row["PROVIDER"] == "DraftKings"
    assert row["PROVIDER_ID"] == "100"

    assert row["OPEN_HOME_SPREAD"] == 3.5
    assert row["OPEN_AWAY_SPREAD"] == -3.5

    assert row["CLOSE_HOME_SPREAD"] == -3.5
    assert row["CLOSE_AWAY_SPREAD"] == 3.5

    assert row["OPEN_TOTAL"] == 231.5
    assert row["CLOSE_TOTAL"] == 226.5

    assert row["OPEN_HOME_MONEYLINE"] == 142
    assert row["CLOSE_HOME_MONEYLINE"] == -163

    assert row["OPEN_HOME_SPREAD_ODDS"] == -102
    assert row["CLOSE_UNDER_ODDS"] == -110

    assert row["ODDS_AVAILABLE"] == 1
    assert "CURRENT_HOME_SPREAD" not in row


def test_pregame_odds_extraction():

    session = make_session(make_payload(state="pre"))

    row = scraper.fetch_game_odds(
        session, "123", pregame=True
    )

    assert row["GAME_STATUS"] == "pre"

    assert row["OPEN_HOME_SPREAD"] == 3.5
    assert row["CURRENT_HOME_SPREAD"] == -3.5

    assert row["OPEN_TOTAL"] == 231.5
    assert row["CURRENT_TOTAL"] == 226.5

    assert row["CURRENT_HOME_MONEYLINE"] == -163

    assert row["ODDS_AVAILABLE"] == 1
    assert "CLOSE_HOME_SPREAD" not in row


def test_draftkings_provider_preferred():

    payload = make_payload()

    payload["pickcenter"].insert(
        0,
        {
            "provider": {
                "id": "999",
                "name": "Other Provider",
            }
        },
    )

    row = scraper.fetch_game_odds(
        make_session(payload), "123"
    )

    assert row["PROVIDER_ID"] == "100"
    assert row["OPEN_HOME_SPREAD"] == 3.5


def test_missing_odds():

    session = make_session(
        make_payload(include_odds=False)
    )

    row = scraper.fetch_game_odds(session, "123")

    assert row["ODDS_AVAILABLE"] == 0
    assert row["PROVIDER"] is None
    assert row["OPEN_HOME_SPREAD"] is None
    assert row["CLOSE_HOME_SPREAD"] is None
    assert row["OPEN_TOTAL"] is None
    assert row["CLOSE_TOTAL"] is None


@pytest.mark.parametrize("missing_field", ["total", "pointSpread"])
def test_partial_odds(missing_field):

    payload = make_payload()

    del payload["pickcenter"][0][missing_field]

    row = scraper.fetch_game_odds(
        make_session(payload), "123"
    )

    assert row["ODDS_AVAILABLE"] == 1

    if missing_field == "total":

        assert row["OPEN_TOTAL"] is None
        assert row["CLOSE_TOTAL"] is None
        assert row["OPEN_HOME_SPREAD"] == 3.5

    else:

        assert row["OPEN_HOME_SPREAD"] is None
        assert row["CLOSE_HOME_SPREAD"] is None
        assert row["OPEN_TOTAL"] == 231.5


# ---------------------------------------------------------
# GAME STATUS VALIDATION
# ---------------------------------------------------------

@pytest.mark.parametrize("state", ["pre", "in"])
def test_historical_rejects_unfinished_games(state):

    session = make_session(make_payload(state=state))

    with pytest.raises(ValueError, match="not completed"):

        scraper.fetch_game_odds(session, "123")


@pytest.mark.parametrize("state", ["in", "post"])
def test_pregame_rejects_started_games(state):

    session = make_session(make_payload(state=state))

    with pytest.raises(ValueError, match="not in pregame"):

        scraper.fetch_game_odds(
            session, "123", pregame=True
        )


# ---------------------------------------------------------
# DATA TYPES AND HISTORICAL STORAGE
# ---------------------------------------------------------

def test_normalize_odds_dtypes():

    df = pd.DataFrame(
        {
            "GAME_ID": ["123", "456"],
            "ODDS_AVAILABLE": [1, 0],
            "OPEN_HOME_SPREAD": [3.5, None],
            "OPEN_TOTAL": [None, None],
        }
    )

    result = scraper.normalize_odds_dtypes(df)

    assert str(result["GAME_ID"].dtype) == "string"
    assert str(result["ODDS_AVAILABLE"].dtype) == "Int64"
    assert str(result["OPEN_HOME_SPREAD"].dtype) == "Float64"
    assert str(result["OPEN_TOTAL"].dtype) == "Float64"

    assert pd.isna(result.loc[1, "OPEN_HOME_SPREAD"])
    assert result["OPEN_TOTAL"].isna().all()


def test_save_records_mixed_missing_odds(tmp_path):

    output_file = tmp_path / "odds.csv"

    missing = scraper.fetch_game_odds(
        make_session(make_payload(include_odds=False)),
        "123",
    )

    populated = scraper.fetch_game_odds(
        make_session(make_payload()),
        "456",
    )

    with warnings.catch_warnings():

        warnings.simplefilter("error", FutureWarning)

        existing = scraper.save_records(
            pd.DataFrame(),
            [missing],
            output_file,
        )

        existing = pd.read_csv(
            output_file,
            dtype={"GAME_ID": str},
        )

        result = scraper.save_records(
            existing,
            [populated],
            output_file,
        )

    assert len(result) == 2
    assert result["ODDS_AVAILABLE"].sum() == 1
    assert not result["GAME_ID"].duplicated().any()

    assert pd.isna(
        result.loc[
            result["GAME_ID"] == "123",
            "OPEN_TOTAL",
        ].iloc[0]
    )

    assert output_file.exists()
    assert not output_file.with_suffix(".tmp").exists()


def test_save_records_replaces_existing_game(tmp_path):

    output_file = tmp_path / "odds.csv"

    row = scraper.fetch_game_odds(
        make_session(make_payload()),
        "123",
    )

    existing = scraper.save_records(
        pd.DataFrame(),
        [row],
        output_file,
    )

    updated = row.copy()
    updated["CLOSE_TOTAL"] = 225.5

    result = scraper.save_records(
        existing,
        [updated],
        output_file,
    )

    assert len(result) == 1
    assert result.iloc[0]["CLOSE_TOTAL"] == 225.5


def test_save_records_rejects_duplicate_batch(tmp_path):

    row = scraper.fetch_game_odds(
        make_session(make_payload()),
        "123",
    )

    with pytest.raises(RuntimeError, match="Duplicate game IDs"):

        scraper.save_records(
            pd.DataFrame(),
            [row, row.copy()],
            tmp_path / "odds.csv",
        )


# ---------------------------------------------------------
# SNAPSHOT STORAGE
# ---------------------------------------------------------

@pytest.fixture
def snapshot_environment(monkeypatch, tmp_path):

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(scraper, "REQUEST_DELAY", 0)

    scoreboard = {
        "events": [
            {
                "id": "123",
                "status": {
                    "type": {"state": "pre"}
                },
            },
            {
                "id": "456",
                "status": {
                    "type": {"state": "in"}
                },
            },
        ]
    }

    session = make_session(scoreboard)

    session.__enter__ = Mock(return_value=session)
    session.__exit__ = Mock(return_value=False)

    monkeypatch.setattr(
        scraper.requests,
        "Session",
        lambda: session,
    )

    row = scraper.fetch_game_odds(
        make_session(make_payload(state="pre")),
        "123",
        pregame=True,
    )

    output_file = (
        tmp_path
        / "data"
        / "nba_odds_snapshots"
        / "odds_2026_12_25.csv"
    )

    return row, output_file


def test_snapshots_preserve_history(
    monkeypatch, snapshot_environment
):

    row, output_file = snapshot_environment

    row["FETCHED_AT_UTC"] = "2026-12-23T18:00:00+00:00"

    second = row.copy()
    second["FETCHED_AT_UTC"] = "2026-12-24T18:00:00+00:00"
    second["CURRENT_HOME_SPREAD"] = -4.5
    second["CURRENT_AWAY_SPREAD"] = 4.5

    fake_fetch = Mock(side_effect=[row, second, second])

    monkeypatch.setattr(
        scraper, "fetch_game_odds", fake_fetch
    )

    scraper.collect_snapshot("2026-12-25")
    scraper.collect_snapshot("2026-12-25")
    scraper.collect_snapshot("2026-12-25")

    result = pd.read_csv(
        output_file,
        dtype={"GAME_ID": str},
    )

    assert len(result) == 2
    assert result["GAME_ID"].nunique() == 1

    assert result["CURRENT_HOME_SPREAD"].tolist() == [
        -3.5, -4.5
    ]

    assert not result.duplicated(
        ["GAME_ID", "FETCHED_AT_UTC"]
    ).any()

    assert fake_fetch.call_count == 3

    for call in fake_fetch.call_args_list:

        assert call.args[1] == "123"
        assert call.kwargs["pregame"] is True


def test_snapshot_rejects_late_collection(
    monkeypatch, snapshot_environment
):

    row, output_file = snapshot_environment

    row["FETCHED_AT_UTC"] = "2026-12-26T01:00:01+00:00"

    monkeypatch.setattr(
        scraper,
        "fetch_game_odds",
        Mock(return_value=row),
    )

    with pytest.raises(RuntimeError, match="Failed to collect"):

        scraper.collect_snapshot("2026-12-25")

    assert not output_file.exists()
