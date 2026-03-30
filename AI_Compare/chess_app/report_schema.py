from __future__ import annotations

from typing import Any


REQUIRED_REPORT_KEYS = {
    "schema_version",
    "game_id",
    "mode",
    "result",
    "status",
    "white",
    "black",
    "opening_name",
    "total_plies",
    "total_moves",
    "total_duration_sec",
    "final_eval_cp",
    "final_fen",
    "pgn",
    "accuracy",
    "confidence_mismatch",
    "phase_summary",
    "moves",
    "move_pairs",
    "judge_summary",
    "critical_ply",
    "simulation_metadata",
    "report_detail_mode",
    "advanced_report_file",
    "simple_report_file",
    "reasoning_basic_file",
    "reasoning_improved_file",
    "generated_at",
}

REQUIRED_MOVE_KEYS = {
    "ply",
    "move_no",
    "side",
    "move",
    "fen_before",
    "fen_after",
    "eval_before_cp",
    "eval_after_cp",
    "eval_delta_cp",
    "best_move",
    "alternatives",
    "centipawn_loss",
    "classification",
    "caused",
    "phase",
    "subjective",
    "opponent_context",
    "judge",
}


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def validate_report_schema(report: dict[str, Any]) -> list[str]:
    errors: list[str] = []
    missing = sorted(REQUIRED_REPORT_KEYS - set(report.keys()))
    for key in missing:
        errors.append(f"Missing root key: {key}")

    if not isinstance(report.get("moves"), list):
        errors.append("Root key 'moves' must be a list.")
        return errors
    if not isinstance(report.get("move_pairs"), list):
        errors.append("Root key 'move_pairs' must be a list.")

    total_plies = report.get("total_plies")
    if not isinstance(total_plies, int):
        errors.append("Root key 'total_plies' must be int.")
    if not isinstance(report.get("total_moves"), int):
        errors.append("Root key 'total_moves' must be int.")
    if not _is_number(report.get("total_duration_sec")):
        errors.append("Root key 'total_duration_sec' must be numeric.")
    if not _is_number(report.get("final_eval_cp")):
        errors.append("Root key 'final_eval_cp' must be numeric.")
    if not isinstance(report.get("final_fen"), str):
        errors.append("Root key 'final_fen' must be string.")
    if not isinstance(report.get("pgn"), str):
        errors.append("Root key 'pgn' must be string.")
    if not isinstance(report.get("report_detail_mode"), str):
        errors.append("Root key 'report_detail_mode' must be string.")
    if not isinstance(report.get("white"), dict):
        errors.append("Root key 'white' must be object.")
    if not isinstance(report.get("black"), dict):
        errors.append("Root key 'black' must be object.")
    if not isinstance(report.get("accuracy"), dict):
        errors.append("Root key 'accuracy' must be object.")
    if not isinstance(report.get("confidence_mismatch"), dict):
        errors.append("Root key 'confidence_mismatch' must be object.")
    for side_key in ("white", "black"):
        side_obj = report.get(side_key)
        if not isinstance(side_obj, dict):
            continue
        for required in ("agent", "version"):
            if required not in side_obj:
                errors.append(f"Root key '{side_key}' missing '{required}'.")

    moves = report.get("moves") or []
    for index, move in enumerate(moves):
        if not isinstance(move, dict):
            errors.append(f"Move #{index} is not an object.")
            continue
        missing_move_keys = sorted(REQUIRED_MOVE_KEYS - set(move.keys()))
        for key in missing_move_keys:
            errors.append(f"Move #{index} missing key: {key}")

        side = move.get("side")
        if side not in {"white", "black"}:
            errors.append(f"Move #{index} has invalid side: {side}")
        if not _is_number(move.get("eval_before_cp")):
            errors.append(f"Move #{index} eval_before_cp must be numeric.")
        if not _is_number(move.get("eval_after_cp")):
            errors.append(f"Move #{index} eval_after_cp must be numeric.")
        if not _is_number(move.get("eval_delta_cp")):
            errors.append(f"Move #{index} eval_delta_cp must be numeric.")
        if not isinstance(move.get("alternatives"), list):
            errors.append(f"Move #{index} alternatives must be list.")
        if not _is_number(move.get("centipawn_loss")):
            errors.append(f"Move #{index} centipawn_loss must be numeric.")
        if not isinstance(move.get("classification"), str):
            errors.append(f"Move #{index} classification must be string.")
        if not isinstance(move.get("caused"), dict):
            errors.append(f"Move #{index} caused must be object.")
        if not isinstance(move.get("phase"), str):
            errors.append(f"Move #{index} phase must be string.")
        if not isinstance(move.get("fen_before"), str) or not move.get("fen_before"):
            errors.append(f"Move #{index} fen_before must be non-empty string.")
        if not isinstance(move.get("fen_after"), str) or not move.get("fen_after"):
            errors.append(f"Move #{index} fen_after must be non-empty string.")

        subjective = move.get("subjective")
        if not isinstance(subjective, dict):
            errors.append(f"Move #{index} subjective must be object.")
        else:
            for key in ("eval_cp", "confidence", "reasoning", "planned_line"):
                if key not in subjective:
                    errors.append(f"Move #{index} subjective missing key: {key}")

        opponent_context = move.get("opponent_context")
        if not isinstance(opponent_context, dict):
            errors.append(f"Move #{index} opponent_context must be object.")
        else:
            for key in ("opponent_to_move", "opponent_eval_cp_rel", "opponent_best_reply"):
                if key not in opponent_context:
                    errors.append(f"Move #{index} opponent_context missing key: {key}")

        judge = move.get("judge")
        if not isinstance(judge, dict):
            errors.append(f"Move #{index} judge must be object.")
        else:
            for key in (
                "eval_cp",
                "best_move",
                "classification",
                "centipawn_loss",
                "objective_verdict",
                "critical_mistake",
                "confidence_vs_reality_mismatch",
            ):
                if key not in judge:
                    errors.append(f"Move #{index} judge missing key: {key}")

    return errors
