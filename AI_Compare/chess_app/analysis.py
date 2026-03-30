from __future__ import annotations

import html
import json
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

from .judge import Judge
from .report_schema import validate_report_schema


def classify_move_quality(loss_cp: Optional[int]) -> str:
    if loss_cp is None:
        return "unknown"
    loss = abs(int(loss_cp))
    if loss <= 20:
        return "best"
    if loss <= 70:
        return "good"
    if loss <= 140:
        return "inaccuracy"
    if loss <= 300:
        return "mistake"
    return "blunder"


def _quality_color(label: str) -> str:
    return {
        "best": "#2f8f4e",
        "strong": "#3d9f5c",
        "good": "#5aa874",
        "inaccuracy": "#d19e33",
        "mistake": "#d46e2f",
        "blunder": "#bc3434",
    }.get(label, "#777777")


def _quality_bg(label: str) -> str:
    return {
        "best": "#dff1e3",
        "strong": "#e3f4e7",
        "good": "#e8f6ec",
        "inaccuracy": "#fff2c9",
        "mistake": "#ffd9bf",
        "blunder": "#ffc7c7",
    }.get(label, "#efefef")


OPENING_BOOK: list[tuple[tuple[str, ...], str]] = [
    (("e2e4", "c7c5"), "Sicilian Defense"),
    (("e2e4", "e7e5", "g1f3", "b8c6", "f1b5"), "Ruy Lopez"),
    (("e2e4", "e7e5", "g1f3", "b8c6", "f1c4"), "Italian Game"),
    (("e2e4", "e7e6"), "French Defense"),
    (("e2e4", "c7c6"), "Caro-Kann Defense"),
    (("d2d4", "d7d5", "c2c4"), "Queen's Gambit"),
    (("d2d4", "g8f6", "c2c4", "g7g6"), "King's Indian Defense"),
    (("c2c4",), "English Opening"),
    (("g1f3", "d7d5", "g2g3"), "Reti Opening"),
]


def _detect_opening(moves_uci: list[str]) -> str:
    if not moves_uci:
        return "Unknown opening"
    best_name = "Unknown opening"
    best_len = 0
    for sequence, name in OPENING_BOOK:
        if len(sequence) > len(moves_uci):
            continue
        if tuple(moves_uci[: len(sequence)]) == sequence and len(sequence) > best_len:
            best_name = name
            best_len = len(sequence)
    return best_name


def _build_eval_svg(evals: list[int], width: int = 960, height: int = 280) -> str:
    if not evals:
        return f"<svg width='{width}' height='{height}'></svg>"

    max_cp = 1200
    left = 44
    right = 14
    top = 16
    bottom = 26
    plot_w = width - left - right
    plot_h = height - top - bottom

    def to_x(index: int) -> float:
        if len(evals) == 1:
            return float(left + (plot_w / 2))
        return float(left + (index / (len(evals) - 1)) * plot_w)

    def to_y(eval_cp: int) -> float:
        clamped = max(-max_cp, min(max_cp, int(eval_cp)))
        normalized = (clamped + max_cp) / (2 * max_cp)
        return float(top + (1 - normalized) * plot_h)

    points = " ".join(f"{to_x(i):.1f},{to_y(cp):.1f}" for i, cp in enumerate(evals))
    zero_y = to_y(0)
    white_adv_y = to_y(400)
    black_adv_y = to_y(-400)

    return (
        f"<svg width='{width}' height='{height}' viewBox='0 0 {width} {height}' "
        "xmlns='http://www.w3.org/2000/svg'>"
        "<rect x='0' y='0' width='100%' height='100%' fill='#fbfbfb'/>"
        f"<line x1='{left}' y1='{zero_y:.1f}' x2='{width - right}' y2='{zero_y:.1f}' stroke='#8f8f8f' stroke-width='1'/>"
        f"<line x1='{left}' y1='{white_adv_y:.1f}' x2='{width - right}' y2='{white_adv_y:.1f}' stroke='#d4e6d2' stroke-width='1'/>"
        f"<line x1='{left}' y1='{black_adv_y:.1f}' x2='{width - right}' y2='{black_adv_y:.1f}' stroke='#f0d2d2' stroke-width='1'/>"
        f"<polyline points='{points}' fill='none' stroke='#1f5f99' stroke-width='2'/>"
        f"<text x='{left}' y='12' font-size='11' fill='#2b2b2b'>+12.00</text>"
        f"<text x='{left}' y='{zero_y - 4:.1f}' font-size='11' fill='#2b2b2b'>0.00</text>"
        f"<text x='{left}' y='{height - 4}' font-size='11' fill='#2b2b2b'>-12.00</text>"
        "</svg>"
    )


def _accuracy_from_judge(moves: list[dict[str, Any]], side: str) -> dict[str, Any]:
    side_rows = [row for row in moves if row.get("side") == side]
    counts = {
        "best": 0,
        "strong": 0,
        "good": 0,
        "inaccuracy": 0,
        "mistake": 0,
        "blunder": 0,
    }
    losses: list[int] = []
    for row in side_rows:
        judge = dict(row.get("judge") or {})
        label = str(judge.get("classification", "good"))
        if label in counts:
            counts[label] += 1
        losses.append(abs(int(judge.get("centipawn_loss", 0) or 0)))
    if not losses:
        accuracy = 100.0
        avg_cpl = 0.0
    else:
        avg_cpl = sum(losses) / len(losses)
        accuracy = max(0.0, min(100.0, 100.0 - (avg_cpl * 0.13) - (counts["mistake"] * 1.5) - (counts["blunder"] * 2.8)))
    return {
        "side": side,
        "moves": len(side_rows),
        "accuracy": round(accuracy, 2),
        "avg_cpl": round(avg_cpl, 2),
        "counts": counts,
    }


def _confidence_mismatch(moves: list[dict[str, Any]], side: str) -> dict[str, Any]:
    side_rows = [row for row in moves if row.get("side") == side]
    mismatches: list[float] = []
    high_conf_wrong = 0
    for row in side_rows:
        subjective = dict(row.get("subjective") or {})
        judge = dict(row.get("judge") or {})
        mismatch = float(judge.get("confidence_vs_reality_mismatch", 0.0) or 0.0)
        mismatches.append(mismatch)
        confidence = float(subjective.get("confidence", 0.0) or 0.0)
        label = str(judge.get("classification", "good"))
        if confidence >= 0.70 and label in {"mistake", "blunder"}:
            high_conf_wrong += 1
    avg_mismatch = (sum(mismatches) / len(mismatches)) if mismatches else 0.0
    return {
        "side": side,
        "avg_mismatch": round(avg_mismatch, 3),
        "high_conf_wrong": high_conf_wrong,
    }


def _build_move_pairs(moves: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[int, dict[str, Any]] = {}
    for move in moves:
        move_no = int(move.get("move_no", 0) or 0)
        if move_no not in grouped:
            grouped[move_no] = {"move_no": move_no, "white": None, "black": None}
        grouped[move_no][str(move.get("side", "white"))] = move
    return [grouped[idx] for idx in sorted(grouped.keys())]


def _build_phase_summary(moves: list[dict[str, Any]]) -> dict[str, int]:
    summary = {"Opening": 0, "Middlegame": 0, "Endgame": 0}
    for move in moves:
        phase = str(move.get("phase", "Middlegame"))
        if phase not in summary:
            summary[phase] = 0
        summary[phase] += 1
    return summary


def _build_pgn(moves: list[dict[str, Any]]) -> str:
    parts: list[str] = []
    for index in range(0, len(moves), 2):
        white = str(moves[index].get("move", ""))
        black = str(moves[index + 1].get("move", "")) if index + 1 < len(moves) else ""
        parts.append(f"{index // 2 + 1}. {white} {black}".strip())
    return " ".join(parts)


def _render_main_html(report: dict[str, Any], detail_mode: str) -> str:
    moves = list(report.get("moves") or [])
    move_pairs = list(report.get("move_pairs") or [])
    eval_series = [int(move.get("judge", {}).get("eval_cp", 0) or 0) for move in moves]
    svg = _build_eval_svg(eval_series)
    advanced = detail_mode == "advanced"

    def render_accuracy(metric: dict[str, Any]) -> str:
        counts = metric.get("counts", {})
        return (
            "<tr>"
            f"<td>{str(metric.get('side', '')).capitalize()}</td>"
            f"<td>{metric.get('moves', 0)}</td>"
            f"<td>{metric.get('accuracy', 0):.2f}%</td>"
            f"<td>{metric.get('avg_cpl', 0):.2f}</td>"
            f"<td>{counts.get('best', 0)}</td>"
            f"<td>{counts.get('strong', 0)}</td>"
            f"<td>{counts.get('good', 0)}</td>"
            f"<td>{counts.get('inaccuracy', 0)}</td>"
            f"<td>{counts.get('mistake', 0)}</td>"
            f"<td>{counts.get('blunder', 0)}</td>"
            "</tr>"
        )

    def render_mismatch(metric: dict[str, Any]) -> str:
        return (
            "<tr>"
            f"<td>{str(metric.get('side', '')).capitalize()}</td>"
            f"<td>{float(metric.get('avg_mismatch', 0.0)):.3f}</td>"
            f"<td>{int(metric.get('high_conf_wrong', 0))}</td>"
            "</tr>"
        )

    def side_cell(move: Optional[dict[str, Any]]) -> tuple[str, str, str, str]:
        if not move:
            return ("-", "-", "-", "-")
        judge = dict(move.get("judge") or {})
        opponent = dict(move.get("opponent_context") or {})
        subjective = dict(move.get("subjective") or {})
        label = str(judge.get("classification", "good"))
        move_text = html.escape(str(move.get("move", "-")))
        eval_before = int(move.get("eval_before_cp", 0) or 0)
        eval_after = int(move.get("eval_after_cp", 0) or 0)
        delta = int(move.get("eval_delta_cp", eval_after - eval_before) or (eval_after - eval_before))
        eval_text = f"{eval_before / 100:+.2f} -> {eval_after / 100:+.2f} (d{delta / 100:+.2f})"
        verdict = html.escape(str(judge.get("objective_verdict", "-")))
        detail = html.escape(str(judge.get("best_move", "-")))
        badge = (
            f"<span style='padding:2px 6px;border-radius:999px;background:{_quality_bg(label)};"
            f"color:{_quality_color(label)};font-weight:700'>{html.escape(label.title())}</span>"
        )
        if not advanced:
            verdict = ""
        return (
            (
                f"<div><b>{move_text}</b></div>"
                f"<div class='small'>Judge best: {detail}</div>"
                f"<div class='small'>Opponent best reply: {html.escape(str(opponent.get('opponent_best_reply', '-')))}</div>"
                f"{'<div class=\"small\" style=\"color:#b04a2a\">Fallback move used</div>' if bool(subjective.get('fallback_used', False)) else ''}"
            ),
            eval_text,
            badge,
            verdict,
        )

    pair_rows: list[str] = []
    for pair in move_pairs:
        white = side_cell(pair.get("white"))
        black = side_cell(pair.get("black"))
        pair_rows.append(
            "<tr>"
            f"<td>{pair.get('move_no', 0)}</td>"
            f"<td>{white[0]}</td><td>{white[1]}</td><td>{white[2]}</td><td>{white[3]}</td>"
            f"<td>{black[0]}</td><td>{black[1]}</td><td>{black[2]}</td><td>{black[3]}</td>"
            "</tr>"
        )

    turning_points = list(report.get("turning_points") or [])
    turning_rows = []
    for item in turning_points:
        judge = dict(item.get("judge") or {})
        turning_rows.append(
            "<tr>"
            f"<td>{item.get('ply', 0)}</td>"
            f"<td>{html.escape(str(item.get('side', '-')))}</td>"
            f"<td>{html.escape(str(item.get('move', '-')))}</td>"
            f"<td>{judge.get('eval_cp', 0) / 100:+.2f}</td>"
            f"<td>{html.escape(str(judge.get('classification', '-')))}</td>"
            f"<td>{html.escape(str(judge.get('objective_verdict', '-')))}</td>"
            "</tr>"
        )

    mode_links = (
        f"<a href='{html.escape(report.get('simple_report_file', ''))}'>Simple Mode</a> | "
        f"<a href='{html.escape(report.get('advanced_report_file', ''))}'>Advanced Mode</a>"
    )

    return f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <title>Unified Chess Report {html.escape(str(report.get("game_id", "")))}</title>
  <style>
    body {{ font-family: "Segoe UI", Arial, sans-serif; margin: 24px; color: #1d1d1d; background: #f4f6f7; }}
    .card {{ background: #ffffff; border: 1px solid #d9dfe3; border-radius: 10px; padding: 16px; margin-bottom: 16px; }}
    h1 {{ font-size: 24px; margin: 0 0 10px; }}
    h2 {{ font-size: 18px; margin: 0 0 8px; }}
    .meta {{ display: flex; gap: 18px; flex-wrap: wrap; font-size: 14px; }}
    .meta b {{ color: #2e4b5f; }}
    table {{ border-collapse: collapse; width: 100%; font-size: 12px; }}
    th, td {{ border-bottom: 1px solid #ebeff2; text-align: left; padding: 6px 8px; vertical-align: top; }}
    th {{ background: #f7fafc; color: #29495d; position: sticky; top: 0; }}
    .table-wrap {{ max-height: 500px; overflow: auto; border: 1px solid #e7ecef; }}
    .small {{ font-size: 11px; color: #555; }}
  </style>
</head>
<body>
  <div class="card">
    <h1>Game Summary ({html.escape(detail_mode.title())} Mode)</h1>
    <div class="small">Switch report mode: {mode_links}</div>
    <div class="meta">
      <div><b>Game:</b> {html.escape(str(report.get("game_id", "")))}</div>
      <div><b>Mode:</b> {html.escape(str(report.get("mode", "")))}</div>
      <div><b>Result:</b> {html.escape(str(report.get("result", "")))}</div>
      <div><b>Status:</b> {html.escape(str(report.get("status", "")))}</div>
      <div><b>White:</b> {html.escape(str(report.get("white", {}).get("agent", "")))} ({html.escape(str(report.get("white", {}).get("version", "v1")))})</div>
      <div><b>Black:</b> {html.escape(str(report.get("black", {}).get("agent", "")))} ({html.escape(str(report.get("black", {}).get("version", "v1")))})</div>
      <div><b>Opening:</b> {html.escape(str(report.get("opening_name", "Unknown opening")))}</div>
      <div><b>Total moves:</b> {int(report.get("total_moves", 0))}</div>
      <div><b>Duration:</b> {float(report.get("total_duration_sec", 0.0)):.2f}s</div>
      <div><b>Final eval:</b> {int(report.get("final_eval_cp", 0)) / 100:+.2f}</div>
      <div><b>Judge:</b> {html.escape(str(report.get("judge_summary", {}).get("provider", "")))} ({html.escape(str(report.get("judge_summary", {}).get("version", "")))})</div>
    </div>
  </div>

  <div class="card">
    <h2>Judge Evaluation Graph</h2>
    {svg}
  </div>

  <div class="card">
    <h2>Judge Accuracy</h2>
    <table>
      <thead><tr><th>Side</th><th>Moves</th><th>Accuracy</th><th>Avg CPL</th><th>Best</th><th>Strong</th><th>Good</th><th>Inaccuracy</th><th>Mistake</th><th>Blunder</th></tr></thead>
      <tbody>
        {render_accuracy(report.get("accuracy", {}).get("white", {}))}
        {render_accuracy(report.get("accuracy", {}).get("black", {}))}
      </tbody>
    </table>
  </div>

  <div class="card">
    <h2>Confidence vs Reality Mismatch</h2>
    <table>
      <thead><tr><th>Side</th><th>Avg mismatch</th><th>High-confidence mistakes/blunders</th></tr></thead>
      <tbody>
        {render_mismatch(report.get("confidence_mismatch", {}).get("white", {}))}
        {render_mismatch(report.get("confidence_mismatch", {}).get("black", {}))}
      </tbody>
    </table>
  </div>

  <div class="card">
    <h2>Paired Moves (White | Black)</h2>
    <div class="table-wrap">
      <table>
        <thead><tr><th>#</th><th>White Move</th><th>White Eval</th><th>White Quality</th><th>White Judge Verdict</th><th>Black Move</th><th>Black Eval</th><th>Black Quality</th><th>Black Judge Verdict</th></tr></thead>
        <tbody>{''.join(pair_rows) if pair_rows else '<tr><td colspan=\"9\">No moves</td></tr>'}</tbody>
      </table>
    </div>
  </div>

  <div class="card">
    <h2>Critical Turning Points</h2>
    <table>
      <thead><tr><th>Ply</th><th>Side</th><th>Move</th><th>Judge Eval</th><th>Class</th><th>Explanation</th></tr></thead>
      <tbody>{''.join(turning_rows) if turning_rows else '<tr><td colspan=\"6\">No major swings</td></tr>'}</tbody>
    </table>
  </div>

  <div class="card">
    <h2>Model Reasoning Pages</h2>
    <div class="small">
      <a href="{html.escape(str(report.get("reasoning_basic_file", "")))}">AI_Basic reasoning</a> |
      <a href="{html.escape(str(report.get("reasoning_improved_file", "")))}">AI_Improved reasoning</a>
    </div>
  </div>
</body>
</html>
"""


def _render_reasoning_html(report: dict[str, Any], model_name: str) -> str:
    target = model_name.lower()
    aliases = {
        "ai_basic": {"ai_basic", "basic"},
        "ai_improved": {"ai_improved", "improved"},
    }.get(target, {target})
    moves = [
        move
        for move in report.get("moves", [])
        if str(move.get("subjective", {}).get("provider", "")).lower() in aliases
    ]
    rows: list[str] = []
    for move in moves:
        subjective = dict(move.get("subjective") or {})
        judge = dict(move.get("judge") or {})
        chosen_move = str(move.get("move", "-"))
        judge_best = str(judge.get("best_move", "-"))
        divergence = "Aligned" if chosen_move == judge_best else f"Diverged (best: {judge_best})"
        rows.append(
            "<tr>"
            f"<td>{move.get('ply', 0)}</td>"
            f"<td>{html.escape(str(move.get('side', '-')))}</td>"
            f"<td>{html.escape(chosen_move)}</td>"
            f"<td>{int(subjective.get('eval_cp', 0)) / 100:+.2f}</td>"
            f"<td>{float(subjective.get('confidence', 0.0)):.2f}</td>"
            f"<td>{'yes' if bool(subjective.get('fallback_used', False)) else 'no'}</td>"
            f"<td>{html.escape(str(subjective.get('reasoning', {})))}</td>"
            f"<td>{html.escape(str(subjective.get('planned_line', [])))}</td>"
            f"<td>{html.escape(judge_best)}</td>"
            f"<td>{html.escape(divergence)}</td>"
            f"<td>{html.escape(str(judge.get('classification', '-')))}</td>"
            f"<td>{float(judge.get('confidence_vs_reality_mismatch', 0.0)):.3f}</td>"
            "</tr>"
        )
    return f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <title>{html.escape(model_name)} reasoning</title>
  <style>
    body {{ font-family: "Segoe UI", Arial, sans-serif; margin: 24px; color: #1d1d1d; background: #f4f6f7; }}
    .card {{ background: #ffffff; border: 1px solid #d9dfe3; border-radius: 10px; padding: 16px; margin-bottom: 16px; }}
    table {{ border-collapse: collapse; width: 100%; font-size: 12px; }}
    th, td {{ border-bottom: 1px solid #ebeff2; text-align: left; padding: 6px 8px; vertical-align: top; }}
    th {{ background: #f7fafc; color: #29495d; }}
  </style>
</head>
<body>
  <div class="card">
    <h1>{html.escape(model_name)} Internal Reasoning (Subjective)</h1>
    <p>These values are model-internal beliefs and are separate from Judge objective truth.</p>
    <table>
      <thead><tr><th>Ply</th><th>Side</th><th>Move</th><th>Model Eval</th><th>Confidence</th><th>Fallback</th><th>Model Reasoning</th><th>Planned Continuation</th><th>Judge Best</th><th>Divergence</th><th>Judge Class</th><th>Mismatch</th></tr></thead>
      <tbody>{''.join(rows) if rows else '<tr><td colspan=\"12\">No moves for this model</td></tr>'}</tbody>
    </table>
  </div>
</body>
</html>
"""


def generate_game_report(
    record: dict[str, Any],
    output_dir: str | Path,
    detail_mode: str = "advanced",
) -> Path:
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    game_id = str(record.get("game_id") or datetime.now().strftime("%Y%m%d_%H%M%S"))
    json_path = output_path / f"{game_id}.json"
    advanced_html_path = output_path / f"{game_id}.html"
    simple_html_path = output_path / f"{game_id}_simple.html"
    basic_reasoning_path = output_path / f"{game_id}_reasoning_basic.html"
    improved_reasoning_path = output_path / f"{game_id}_reasoning_improved.html"

    judge = Judge()
    judge_data = judge.analyze_game(record)
    judged_moves = list(judge_data.get("moves") or [])
    move_pairs = _build_move_pairs(judged_moves)
    opening = _detect_opening([str(move.get("move", "")) for move in judged_moves])
    accuracy_white = _accuracy_from_judge(judged_moves, "white")
    accuracy_black = _accuracy_from_judge(judged_moves, "black")
    phase_summary = _build_phase_summary(judged_moves)
    mismatch_white = _confidence_mismatch(judged_moves, "white")
    mismatch_black = _confidence_mismatch(judged_moves, "black")
    pgn = _build_pgn(judged_moves)
    final_fen = judged_moves[-1]["fen_after"] if judged_moves else ""
    turning_points = sorted(
        judged_moves,
        key=lambda move: abs(int(move.get("judge", {}).get("centipawn_loss", 0) or 0)),
        reverse=True,
    )[:10]

    report = {
        "schema_version": "1.0.0",
        "game_id": game_id,
        "mode": str(record.get("mode", "unknown")),
        "result": str(record.get("result", "draw")),
        "status": str(record.get("status", "unknown")),
        "white": dict(record.get("white") or {}),
        "black": dict(record.get("black") or {}),
        "opening_name": opening,
        "total_plies": int(record.get("total_plies", len(judged_moves)) or len(judged_moves)),
        "total_moves": int((int(record.get("total_plies", len(judged_moves)) or len(judged_moves)) + 1) // 2),
        "total_duration_sec": float(record.get("total_duration_sec", 0.0) or 0.0),
        "final_eval_cp": int(record.get("final_eval_cp", judged_moves[-1]["judge"]["eval_cp"] if judged_moves else 0) or 0),
        "final_fen": final_fen,
        "pgn": pgn,
        "accuracy": {
            "white": accuracy_white,
            "black": accuracy_black,
        },
        "confidence_mismatch": {
            "white": mismatch_white,
            "black": mismatch_black,
        },
        "phase_summary": phase_summary,
        "moves": judged_moves,
        "move_pairs": move_pairs,
        "turning_points": turning_points,
        "judge_summary": dict(judge_data.get("judge") or {}),
        "critical_ply": judge_data.get("critical_ply"),
        "simulation_metadata": dict(record.get("simulation_metadata") or {}),
        "report_detail_mode": detail_mode,
        "generated_at": datetime.utcnow().strftime("%Y-%m-%dT%H:%M:%SZ"),
        "advanced_report_file": advanced_html_path.name,
        "simple_report_file": simple_html_path.name,
        "reasoning_basic_file": basic_reasoning_path.name,
        "reasoning_improved_file": improved_reasoning_path.name,
    }

    white_meta = report.get("white")
    if isinstance(white_meta, dict):
        white_meta.setdefault("agent", "unknown")
        white_meta.setdefault("version", "v1")
    black_meta = report.get("black")
    if isinstance(black_meta, dict):
        black_meta.setdefault("agent", "unknown")
        black_meta.setdefault("version", "v1")

    errors = validate_report_schema(report)
    if errors:
        message = "\n".join(errors[:20])
        raise ValueError(f"Report schema validation failed for {game_id}:\n{message}")

    json_path.write_text(json.dumps(report, ensure_ascii=True, indent=2), encoding="utf-8")

    advanced_html_path.write_text(_render_main_html(report, detail_mode="advanced"), encoding="utf-8")
    simple_html_path.write_text(_render_main_html(report, detail_mode="simple"), encoding="utf-8")
    basic_reasoning_path.write_text(_render_reasoning_html(report, model_name="AI_Basic"), encoding="utf-8")
    improved_reasoning_path.write_text(_render_reasoning_html(report, model_name="AI_Improved"), encoding="utf-8")

    if detail_mode == "simple":
        return simple_html_path
    return advanced_html_path
