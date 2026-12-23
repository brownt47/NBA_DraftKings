"""Experimental NBA Classic optimizer maximizing projected improvement."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from src.optimizer.classic import optimize_classic


def main():
    parser = argparse.ArgumentParser(
        description="Optimize projected improvement over DraftKings averages."
    )

    parser.add_argument("--projections", type=Path, required=True)
    parser.add_argument("--min-salary", type=int, default=3100)
    parser.add_argument("--min-minutes", type=float, default=22)
    parser.add_argument("--max-players-per-team", type=int, default=3)
    parser.add_argument("--max-players-per-matchup", type=int, default=4)
    parser.add_argument("--num-lineups", type=int, default=3)
    parser.add_argument("--max-player-overlap", type=int, default=5)
    parser.add_argument("--allow-questionable", action="store_true")
    parser.add_argument("--exclude", nargs="+", default=[])

    args = parser.parse_args()

    team_cap = args.max_players_per_team or None
    matchup_cap = args.max_players_per_matchup or None

    slate = pd.read_pickle(args.projections).copy()

    for col in ["DK_AVG_POINTS", "PROJECTED_DK_POINTS"]:
        slate[col] = pd.to_numeric(slate[col], errors="coerce")

    slate["PROJECTION_VS_DK_AVG"] = (
        slate["PROJECTED_DK_POINTS"] - slate["DK_AVG_POINTS"]
    )

    # Pure Optimist objective.
    slate["OPTIMIZATION_SCORE"] = slate["PROJECTION_VS_DK_AVG"]

    # Preserve existing eligibility restrictions.
    slate["OPTIMIZER_ELIGIBLE"] = (
        slate["OPTIMIZER_ELIGIBLE"].eq(True)
        & np.isfinite(slate["OPTIMIZATION_SCORE"])
    )

    if not args.allow_questionable:
        slate["OPTIMIZER_ELIGIBLE"] &= ~slate["IS_QUESTIONABLE"]

    if args.exclude:
        unknown = set(args.exclude) - set(slate["DK_NAME"])
        if unknown:
            parser.error(f"Unknown player names: {sorted(unknown)}")

        slate["OPTIMIZER_ELIGIBLE"] &= (
            ~slate["DK_NAME"].isin(args.exclude)
        )

    print("\nOPTIMIST LINEUP EXPERIMENT")
    print("Objective: Maximize projected improvement over DK average")
    print(f"Minimum salary: ${args.min_salary:,}")
    print(f"Minimum minutes: {args.min_minutes:g}")
    print(f"Team cap: {team_cap or 'Unlimited'}")
    print(f"Matchup cap: {matchup_cap or 'Unlimited'}")
    print(f"Allow questionable: {args.allow_questionable}")

    previous_lineups = []
    summaries = []
    details = []

    display_columns = [
        "ROSTER_SLOT",
        "DK_NAME",
        "TEAM",
        "OPPONENT",
        "SALARY",
        "MIN_AVG_LAST_5",
        "DK_AVG_POINTS",
        "PROJECTED_DK_POINTS",
        "PROJECTION_VS_DK_AVG",
        "STATUS",
    ]

    for number in range(1, args.num_lineups + 1):

        try:
            result = optimize_classic(
                slate,
                previous_lineups=previous_lineups,
                max_player_overlap=args.max_player_overlap,
                max_players_per_team=team_cap,
                max_players_per_matchup=matchup_cap,
                min_salary=args.min_salary,
                min_minutes=args.min_minutes,
            )
        except RuntimeError as exc:
            print(f"Could not generate lineup {number}: {exc}")
            break

        lineup = result["lineup"].copy()

        dk_average = lineup["DK_AVG_POINTS"].sum()
        projected = result["projected_points"]
        improvement = result["optimization_score"]

        player_std = pd.to_numeric(
            lineup["DK_STD_LAST_10"], errors="coerce"
        )

        avg_std = player_std.mean()
        lineup_std = (player_std ** 2).sum(min_count=8) ** 0.5

        print(f"\nLINEUP {number}")

        print(
            lineup[display_columns].to_string(
                index=False,
                formatters={
                    "MIN_AVG_LAST_5": "{:.1f}".format,
                    "DK_AVG_POINTS": "{:.2f}".format,
                    "PROJECTED_DK_POINTS": "{:.2f}".format,
                    "PROJECTION_VS_DK_AVG": "{:+.2f}".format,
                },
            )
        )

        print(f"Total salary: ${result['total_salary']:,}")
        print(f"Remaining salary: ${result['remaining_salary']:,}")
        print(f"Total DK average: {dk_average:.2f}")
        print(f"Projected DK points: {projected:.2f}")
        print(f"Projected improvement: {improvement:+.2f}")

        summaries.append({
            "Lineup": number,
            "Strategy": "optimist",
            "Salary": result["total_salary"],
            "Remaining Salary": result["remaining_salary"],
            "DK Average": round(dk_average, 2),
            "Projected Points": round(projected, 2),
            "Projected Improvement": round(improvement, 2),
            "Avg Player STD": round(avg_std, 2),
            "Lineup STD Proxy": round(lineup_std, 2),
            "Min Salary": args.min_salary,
            "Min Minutes": args.min_minutes,
            "Max Players Per Team": team_cap or 0,
            "Max Players Per Matchup": matchup_cap or 0,
            "Players": ", ".join(lineup["DK_NAME"]),
        })

        previous_lineups.append(set(lineup["DK_ID"]))

        lineup.insert(0, "LINEUP_NUMBER", number)
        details.append(lineup)

    if not summaries:
        raise RuntimeError("No Optimist lineups generated.")

    summary = pd.DataFrame(summaries)

    print("\nOPTIMIST SUMMARY")
    print(
        summary[
            [
                "Lineup",
                "Salary",
                "Remaining Salary",
                "DK Average",
                "Projected Points",
                "Projected Improvement",
                "Avg Player STD",
                "Lineup STD Proxy",
            ]
        ].to_string(index=False)
    )

    slate_date = pd.to_datetime(
        slate["GAME_DATE"].iloc[0]
    ).strftime("%Y_%m_%d")

    output_dir = Path("data/dk_lineups")
    output_dir.mkdir(parents=True, exist_ok=True)

    tag = (
        f"lineups_{slate_date}_Main_optimist"
        f"_min{args.min_salary}"
        f"_minutes{args.min_minutes:g}"
        f"_teamcap{team_cap or 0}"
        f"_matchupcap{matchup_cap or 0}"
        f"_q{int(args.allow_questionable)}"
    )

    details_file = output_dir / f"{tag}_details.csv"
    summary_file = output_dir / f"{tag}_summary.csv"

    pd.concat(details, ignore_index=True).to_csv(
        details_file, index=False
    )

    summary.to_csv(summary_file, index=False)

    print(f"\nSaved lineup details: {details_file}")
    print(f"Saved lineup summary: {summary_file}")


if __name__ == "__main__":
    main()
