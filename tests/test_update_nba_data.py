import subprocess

import pytest

from src import update_nba_data


EXPECTED_SCRAPERS = [
    ("src.nba_scraper", "--participation"),
    ("src.nba_team_scraper",),
    ("src.nba_odds_scraper", "--season", "2026-27"),
]


def test_update_runs_scrapers_in_order(monkeypatch):
    called = []

    def fake_run_scraper(module_name, *args):
        called.append((module_name, *args))

    monkeypatch.setattr(
        update_nba_data, "run_scraper", fake_run_scraper
    )

    update_nba_data.main()

    assert called == EXPECTED_SCRAPERS


@pytest.mark.parametrize("failure_index", [0, 1, 2])
def test_update_stops_on_failure(monkeypatch, failure_index):
    called = []

    def fake_run_scraper(module_name, *args):
        called.append((module_name, *args))

        if module_name == EXPECTED_SCRAPERS[failure_index][0]:
            raise subprocess.CalledProcessError(
                1, module_name
            )

    monkeypatch.setattr(
        update_nba_data, "run_scraper", fake_run_scraper
    )

    with pytest.raises(subprocess.CalledProcessError):
        update_nba_data.main()

    assert called == EXPECTED_SCRAPERS[:failure_index + 1]