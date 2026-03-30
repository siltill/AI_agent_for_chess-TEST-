from __future__ import annotations

import argparse
from pathlib import Path

from chess_app.compare_ui import MODE_AI_VS_AI, MODE_HUMAN_VS_AI, run_app
from chess_app.engine_providers import build_provider, list_improved_versions
from chess_app.learning import LearningDatabase
from chess_app.runner import AgentConfig, MatchRunner, OPENING_POOL_DEFAULT

ARENA_CURATED_OPENINGS: list[list[str]] = [
    *OPENING_POOL_DEFAULT,
    ["e2e4", "e7e5", "f1c4", "g8f6", "d2d3", "f8c5"],
    ["d2d4", "d7d5", "c1f4", "g8f6", "e2e3", "c7c5"],
    ["c2c4", "e7e6", "g2g3", "d7d5", "f1g2", "g8f6"],
    ["b2b3", "e7e5", "c1b2", "b8c6", "e2e3", "d7d5"],
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="AI Compare Chess Framework")
    parser.add_argument(
        "--mode",
        choices=("gui", "human_vs_ai", "ai_vs_ai", "simulate", "arena", "snapshot", "list_versions"),
        default="gui",
        help="Execution mode",
    )
    parser.add_argument("--white-agent", choices=("basic", "improved"), default="basic")
    parser.add_argument("--black-agent", choices=("basic", "improved"), default="improved")
    parser.add_argument("--white-depth", type=int, default=4)
    parser.add_argument("--black-depth", type=int, default=5)
    parser.add_argument("--white-time", type=float, default=1.2)
    parser.add_argument("--black-time", type=float, default=1.2)
    parser.add_argument("--white-version", type=str, default="v1")
    parser.add_argument("--black-version", type=str, default="v1")
    parser.add_argument("--report-mode", choices=("simple", "advanced"), default="advanced")
    parser.add_argument("--games", type=int, default=20, help="Simulation games count")
    parser.add_argument("--max-plies", type=int, default=260, help="Safety limit for plies per game")
    parser.add_argument("--snapshot-name", type=str, default="")
    parser.add_argument(
        "--save-reports",
        action="store_true",
        help="Save HTML report for each simulation game",
    )
    return parser.parse_args()


def run_simulation(args: argparse.Namespace) -> None:
    project_root = Path(__file__).resolve().parent
    learning_db = LearningDatabase(project_root / "data" / "improved_selfplay.jsonl")
    learning_db.ensure_loaded()
    runner = MatchRunner(learning_db=learning_db, reports_dir=project_root / "reports")

    white_config = AgentConfig(
        name=args.white_agent,
        depth=args.white_depth,
        time_limit=args.white_time,
        use_learning=True,
        version=args.white_version,
    )
    black_config = AgentConfig(
        name=args.black_agent,
        depth=args.black_depth,
        time_limit=args.black_time,
        use_learning=True,
        version=args.black_version,
    )

    print(
        "Simulation started:",
        f"games={args.games}",
        f"white={args.white_agent}({args.white_version})"
        f"(d={args.white_depth},t={args.white_time})",
        f"black={args.black_agent}({args.black_version})"
        f"(d={args.black_depth},t={args.black_time})",
        f"max_plies={args.max_plies}",
    )

    def progress(done: int, total: int, record: dict) -> None:
        print(
            f"[{done}/{total}]",
            f"result={record.get('result')}",
            f"status={record.get('status')}",
            f"plies={record.get('total_plies')}",
        )

    summary = runner.simulate(
        games=max(1, int(args.games)),
        white_config=white_config,
        black_config=black_config,
        max_plies=max(10, int(args.max_plies)),
        save_reports=bool(args.save_reports),
        report_detail_mode=str(args.report_mode),
        progress_callback=progress,
    )

    print(
        "Simulation done:",
        f"W={summary['white_wins']}",
        f"B={summary['black_wins']}",
        f"D={summary['draws']}",
        f"avg_plies={summary['avg_plies']:.1f}",
    )
    print(
        "Learning dataset:",
        f"path={learning_db.path}",
        f"positions={learning_db.total_positions()}",
        f"samples={learning_db.total_samples()}",
    )


def run_arena(args: argparse.Namespace) -> None:
    project_root = Path(__file__).resolve().parent
    learning_db = LearningDatabase(project_root / "data" / "improved_selfplay.jsonl")
    learning_db.ensure_loaded()
    runner = MatchRunner(learning_db=learning_db, reports_dir=project_root / "reports")

    opponents: list[AgentConfig] = [
        AgentConfig(name="basic", depth=args.black_depth, time_limit=args.black_time, use_learning=True, version="v1")
    ]
    for version_name in list_improved_versions():
        opponents.append(
            AgentConfig(
                name="improved",
                depth=args.black_depth,
                time_limit=args.black_time,
                use_learning=True,
                version=version_name,
            )
        )

    improved_cfg = AgentConfig(
        name="improved",
        depth=args.white_depth,
        time_limit=args.white_time,
        use_learning=True,
        version=args.white_version,
    )

    print("Arena started:", f"games_per_pair={args.games}", f"report_mode={args.report_mode}")
    for opponent in opponents:
        print("Matchup:", f"improved({improved_cfg.version}) vs {opponent.name}({opponent.version})")
        summary_white = runner.simulate(
            games=max(1, int(args.games)),
            white_config=improved_cfg,
            black_config=opponent,
            max_plies=max(10, int(args.max_plies)),
            save_reports=bool(args.save_reports),
            report_detail_mode=str(args.report_mode),
            opening_pool=ARENA_CURATED_OPENINGS,
            mode_name="arena",
        )
        summary_black = runner.simulate(
            games=max(1, int(args.games)),
            white_config=opponent,
            black_config=improved_cfg,
            max_plies=max(10, int(args.max_plies)),
            save_reports=bool(args.save_reports),
            report_detail_mode=str(args.report_mode),
            opening_pool=ARENA_CURATED_OPENINGS,
            mode_name="arena",
        )
        total_games = summary_white["games"] + summary_black["games"]
        improved_wins = summary_white["white_wins"] + summary_black["black_wins"]
        improved_losses = summary_white["black_wins"] + summary_black["white_wins"]
        draws = summary_white["draws"] + summary_black["draws"]
        avg_plies = (
            (summary_white["avg_plies"] * summary_white["games"])
            + (summary_black["avg_plies"] * summary_black["games"])
        ) / max(1, total_games)
        print(
            "Result:",
            f"ImprovedWins={improved_wins}",
            f"ImprovedLosses={improved_losses}",
            f"Draws={draws}",
            f"games={total_games}",
            f"avg_plies={avg_plies:.1f}",
        )


def run_snapshot(args: argparse.Namespace) -> None:
    provider = build_provider(
        name="improved",
        depth=max(2, int(args.white_depth)),
        time_limit=max(0.1, float(args.white_time)),
        version_name=args.white_version,
    )
    path = provider.save_learning_data(
        version_name=(args.snapshot_name.strip() or None),
        metadata={
            "report_mode": args.report_mode,
            "source_mode": "snapshot_cli",
        },
    )
    if path is None:
        print("Snapshot failed: no active learning dataset found.")
        return
    print("Snapshot saved:", path)


def run_list_versions() -> None:
    versions = list_improved_versions()
    if not versions:
        print("No improved snapshots found.")
        return
    print("Available improved versions:")
    for item in versions:
        print("-", item)


def main() -> None:
    args = parse_args()
    if args.mode == "simulate":
        run_simulation(args)
        return
    if args.mode == "arena":
        run_arena(args)
        return
    if args.mode == "snapshot":
        run_snapshot(args)
        return
    if args.mode == "list_versions":
        run_list_versions()
        return
    if args.mode == "human_vs_ai":
        run_app(initial_mode=MODE_HUMAN_VS_AI)
        return
    if args.mode == "ai_vs_ai":
        run_app(initial_mode=MODE_AI_VS_AI)
        return
    run_app(initial_mode=MODE_AI_VS_AI)


if __name__ == "__main__":
    main()
