import csv
import time
import random
from datetime import datetime
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed

import torch
import numpy as np

from architecture import load_gomoku_model
from mcts import MCTS
from gomoku_engine import GomokuEngine
from players_logic import select_weighted_move


def _is_heuristic(model_path: str) -> bool:
    return str(model_path).strip().lower() == "heuristic"

STANDARD_OPENINGS = [
    [(0, 0), (1, 0), (2, 0)],
    [(0, 0), (1, 1), (2, 2)],
    [(0, 0), (1, 0), (1, 1)],
    [(0, 0), (1, 1), (0, 2)],
    [(0, 0), (0, 1), (2, 1)],
    [(0, 0), (1, 0), (0, -1)],
    [(0, 0), (1, 1), (-1, 1)],
    [(0, 0), (1, 1), (1, -1)],
]


def _sample_standard_opening(rng: random.Random, board_size: int, opening: bool) -> list[tuple[int, int]]:
    """Samples one of the standard relative openings with a random [-3, 3] shift."""
    if not opening:
        return []

    chosen_opening = rng.choice(STANDARD_OPENINGS)
    shift_r = rng.randint(-3, 3)
    shift_c = rng.randint(-3, 3)
    center = board_size // 2

    return [
        (center + shift_r + r_rel, center + shift_c + c_rel)
        for r_rel, c_rel in chosen_opening
    ]

def play_benchmark_game(
    game_id,
    model_a,
    model_b,
    sims_a,
    sims_b,
    cp_a,
    cp_b,
    a_plays_x,
    opening_moves,
):
    engine = GomokuEngine()

    for r, c in opening_moves:
        engine.make_move(r, c)
    move_history = list(opening_moves)
    mcts_a = MCTS(model_a, num_simulations=sims_a, c_puct=cp_a) if model_a is not None else None
    mcts_b = MCTS(model_b, num_simulations=sims_b, c_puct=cp_b) if model_b is not None else None

    symbol_a = 'X' if a_plays_x else 'O'

    time_a = 0.0
    time_b = 0.0
    moves_a = 0
    moves_b = 0
    game_start = time.perf_counter()

    while not engine.is_game_over:
        current_p = engine.current_player
        t0 = time.perf_counter()

        if current_p == symbol_a:
            if mcts_a is not None:
                pi = mcts_a.get_action_probs(engine, temperature=0.0)
                action = int(np.argmax(pi))
                row, col = action // engine.board_size, action % engine.board_size
            else:
                row, col = select_weighted_move(engine)
                action = row * engine.board_size + col
            time_a += time.perf_counter() - t0
            moves_a += 1
        else:
            if mcts_b is not None:
                pi = mcts_b.get_action_probs(engine, temperature=0.0)
                action = int(np.argmax(pi))
                row, col = action // engine.board_size, action % engine.board_size
            else:
                row, col = select_weighted_move(engine)
                action = row * engine.board_size + col
            time_b += time.perf_counter() - t0
            moves_b += 1

        engine.make_move(row, col)
        move_history.append((row, col))
        if mcts_a is not None:
            mcts_a.update_with_move(action)
        if mcts_b is not None:
            mcts_b.update_with_move(action)

    game_time = time.perf_counter() - game_start
    total_moves = len(opening_moves) + moves_a + moves_b

    if engine.winner == 'Draw':
        result_a = 0.5
        outcome = 'draw'
    elif engine.winner == symbol_a:
        result_a = 1.0
        outcome = 'A'
    else:
        result_a = 0.0
        outcome = 'B'

    return {
        "game_id": game_id,
        "a_plays_x": a_plays_x,
        "outcome": outcome,
        "score_a": result_a,
        "total_moves": total_moves,
        "moves_a": moves_a,
        "moves_b": moves_b,
        "avg_move_ms_a": (time_a / moves_a * 1000.0) if moves_a > 0 else 0.0,
        "avg_move_ms_b": (time_b / moves_b * 1000.0) if moves_b > 0 else 0.0,
        "game_time_sec": round(game_time, 3),
        "opening": str(opening_moves),
        "moves_history": ";".join(f"{r},{c}" for r, c in move_history),
    }


def _append_csv_rows(csv_path: Path, rows: list[dict]):
    if not rows:
        return
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    file_exists = csv_path.exists()
    with open(csv_path, mode="a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        if not file_exists:
            writer.writeheader()
        writer.writerows(rows)


def run_benchmark_match(
    model_a_path: str,
    model_b_path: str,
    sims_a: int = 200,
    sims_b: int = 200,
    cp_a: float = 3.0,
    cp_b: float = 3.0,
    num_games: int = 60,
    opening: bool = True,
    max_threads: int = 8,
    paired_openings: bool = True,
    seed: int = 42,
    out_dir: str = "benchmark_logs",
):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    rng = random.Random(seed)

    heur_a = _is_heuristic(model_a_path)
    heur_b = _is_heuristic(model_b_path)

    name_a = "heuristic" if heur_a else Path(model_a_path).stem
    name_b = "heuristic" if heur_b else Path(model_b_path).stem

    desc_a = "heuristic" if heur_a else f"{name_a} (sims={sims_a}, c_puct={cp_a})"
    desc_b = "heuristic" if heur_b else f"{name_b} (sims={sims_b}, c_puct={cp_b})"

    print(f"[*] Match: {desc_a} vs {desc_b}")
    print(f"[*] Games: {num_games} | opening: {opening} | paired: {paired_openings} | threads: {max_threads}")

    # Load models (skip loading for heuristic; reuse weights if both players share the same checkpoint)
    model_a = None if heur_a else load_gomoku_model(model_a_path, device=device)
    if model_a is not None:
        model_a.eval()

    if heur_b:
        model_b = None
    elif not heur_a and Path(model_a_path).resolve() == Path(model_b_path).resolve():
        model_b = model_a
    else:
        model_b = load_gomoku_model(model_b_path, device=device)
        model_b.eval()

    # Prepare opening sequences and side assignments

    board_size = GomokuEngine().board_size
    tasks = []

    if paired_openings:
        num_pairs = num_games // 2
        for pair_idx in range(num_pairs):
            opening_moves = _sample_standard_opening(rng,board_size, opening)
            tasks.append((2 * pair_idx + 1, True, opening_moves))
            tasks.append((2 * pair_idx + 2, False, opening_moves))
        if num_games % 2 == 1:
            opening_moves = _sample_standard_opening(rng,board_size, opening)
            tasks.append((num_games, True, opening_moves))
    else:
        for i in range(num_games):
            opening_moves =  _sample_standard_opening(rng,board_size,opening)
            tasks.append((i + 1, i % 2 == 0, opening_moves))

    match_start = time.perf_counter()
    game_results = []

    with ThreadPoolExecutor(max_workers=max_threads) as executor:
        futures = [
            executor.submit(
                play_benchmark_game,
                game_id, model_a, model_b, sims_a, sims_b, cp_a, cp_b, a_plays_x, opening
            )
            for game_id, a_plays_x, opening in tasks
        ]

        for completed, future in enumerate(as_completed(futures), start=1):
            game_results.append(future.result())
            if completed % 10 == 0 or completed == num_games:
                print(f"> Completed {completed}/{num_games} games...")

    total_time_sec = time.perf_counter() - match_start
    game_results.sort(key=lambda x: x["game_id"])

    # Aggregate match statistics
    wins_a = sum(1 for g in game_results if g["outcome"] == "A")
    wins_b = sum(1 for g in game_results if g["outcome"] == "B")
    draws = sum(1 for g in game_results if g["outcome"] == "draw")
    score_a = sum(g["score_a"] for g in game_results)
    winrate_a = (score_a / num_games) * 100.0

    wins_a_as_x = sum(1 for g in game_results if g["outcome"] == "A" and g["a_plays_x"])
    wins_a_as_o = sum(1 for g in game_results if g["outcome"] == "A" and not g["a_plays_x"])
    moves_list = [g["total_moves"] for g in game_results]

    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    match_id = datetime.now().strftime("%Y%m%d_%H%M%S")

    summary_row = {
        "match_id": match_id,
        "timestamp": timestamp,
        "model_a": name_a,
        "model_b": name_b,
        "sims_a": None if heur_a else sims_a,
        "sims_b": None if heur_b else sims_b,
        "cp_a": None if heur_a else cp_a,
        "cp_b": None if heur_b else cp_b,
        "num_games": num_games,
        "opening": opening,
        "paired_openings": paired_openings,
        "seed": seed,
        "wins_a": wins_a,
        "draws": draws,
        "wins_b": wins_b,
        "winrate_a_pct": round(winrate_a, 2),
        "winrate_b_pct": round(100.0 - winrate_a, 2),
        "wins_a_as_x": wins_a_as_x,
        "wins_a_as_o": wins_a_as_o,
        "avg_moves": round(float(np.mean(moves_list)), 2),
        "median_moves": round(float(np.median(moves_list)), 1),
        "min_moves": int(np.min(moves_list)),
        "max_moves": int(np.max(moves_list)),
        "avg_move_ms_a": round(float(np.mean([g["avg_move_ms_a"] for g in game_results])), 1),
        "avg_move_ms_b": round(float(np.mean([g["avg_move_ms_b"] for g in game_results])), 1),
        "total_time_sec": round(total_time_sec, 1),
    }

    out_path = Path(out_dir)
    _append_csv_rows(out_path / "benchmark_summary.csv", [summary_row])

    for g in game_results:
        g["match_id"] = match_id
    _append_csv_rows(out_path / f"games_{match_id}_{name_a}_vs_{name_b}.csv", game_results)

    print("\n=========================================")
    print(f" {name_a} vs {name_b} ({num_games} games, {total_time_sec / 60:.1f} min)")
    print(f" W / D / L (Player A): {wins_a} / {draws} / {wins_b}  ->  {winrate_a:.1f}%")
    print(f" Player A wins as X: {wins_a_as_x} | as O: {wins_a_as_o}")
    print(
        f" Moves (avg / med / min-max): {summary_row['avg_moves']} / "
        f"{summary_row['median_moves']} / {summary_row['min_moves']}-{summary_row['max_moves']}"
    )
    print(f" Avg move time: A={summary_row['avg_move_ms_a']} ms | B={summary_row['avg_move_ms_b']} ms")
    print(f" Saved to: {out_path / 'benchmark_summary.csv'}")
    print("=========================================\n")

    return summary_row


if __name__ == "__main__":
    cp_heur = [5.0]
    sims_heur = [50]
    models = ["models/model_1_rl.pt","models/model_2_rl.pt","models/model_5_rl.pt","models/model_10_rl.pt","models/model_15_rl.pt"]
    for cp in cp_heur:
        for model in models:
            for n_sim in sims_heur:
                run_benchmark_match(
                    model_a_path="models/model_19_rl.pt",
                    model_b_path= model,
                    sims_a=50,
                    sims_b=50,
                    cp_a=cp,
                    cp_b=cp,
                    num_games=100,
                    opening=True,
                    max_threads=8,
                )
    # Example 2: Same model with different c_puct values
    # run_benchmark_match(
    #     model_a_path="models/model_19_rl.pt",
    #     model_b_path="models/model_19_rl.pt",
    #     sims_a=200,
    #     sims_b=200,
    #     cp_a=3.0,
    #     cp_b=2.0,
    #     num_games=60,
    #     opening=2,
    #     max_threads=8,
    # )