
import subprocess

import pytest

from src import update_nba_data


def test_update_runs_scrapers_in_order(monkeypatch):
    called = []

    def fake_run_scraper(module_name, *args):
        called.append((module_name, *args))

    monkeypatch.setattr(
        update_nba_data, "run_scraper", fake_run_scraper
    )

    update_nba_data.main()

    assert called == [
        ("src.nba_scraper", "--participation"),
        ("src.nba_team_scraper",),
    ]


def test_update_stops_on_failure(monkeypatch):
    called = []

    def fake_run_scraper(module_name, *args):
        called.append((module_name, *args))

        if module_name == "src.nba_scraper":
            raise subprocess.CalledProcessError(
                1, module_name
            )

    monkeypatch.setattr(
        update_nba_data, "run_scraper", fake_run_scraper
    )

    with pytest.raises(subprocess.CalledProcessError):
        update_nba_data.main()

    assert called == [
        ("src.nba_scraper", "--participation")
    ]
