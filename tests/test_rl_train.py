import os
import threading
from pathlib import Path
from typing import List

import numpy as np
import pytest
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

import rl_train
from architecture import AlphaZeroLoss
from gomoku_engine import GomokuEngine


# ==========================================
# HELPER MOCKS
# ==========================================

class ScriptedMCTS:
    """Deterministic MCTS mock for fast evaluation logic testing."""

    def __init__(self, moves: List[tuple], board_size: int = 15):
        self._moves = iter(moves)
        self.board_size = board_size
        self.updated_moves: List[int] = []

    def get_action_probs(self, engine, temperature=0.0):
        r, c = next(self._moves)
        pi = np.zeros(self.board_size * self.board_size, dtype=np.float32)
        pi[r * self.board_size + c] = 1.0
        return pi

    def update_with_move(self, action: int):
        self.updated_moves.append(action)


class DummyRawNet(nn.Module):
    """Mock network for opponent_type='raw_net' with controlled logits."""

    def __init__(self, fixed_logits: torch.Tensor):
        super().__init__()
        self.dummy_param = nn.Parameter(torch.zeros(1))
        self.fixed_logits = fixed_logits

    def forward(self, x: torch.Tensor):
        batch = x.size(0)
        logits = self.fixed_logits.to(x.device).unsqueeze(0).expand(batch, -1)
        value = torch.zeros((batch, 1), device=x.device)
        return logits, value


class TinyTrainableNet(nn.Module):
    """Lightweight network for fast CPU testing of train_rl_epoch."""

    def __init__(self, board_size: int = 5):
        super().__init__()
        in_features = 3 * board_size * board_size
        self.policy_head = nn.Linear(in_features, board_size * board_size)
        self.value_head = nn.Linear(in_features, 1)

    def forward(self, x: torch.Tensor):
        flat = x.view(x.size(0), -1)
        return self.policy_head(flat), torch.tanh(self.value_head(flat))


def make_dummy_samples(rewards: List[float], board_size: int = 5):
    samples = []
    for r in rewards:
        state = np.zeros((3, board_size, board_size), dtype=np.float32)
        state[2] = 1.0
        pi = np.full(board_size * board_size, 1.0 / (board_size * board_size), dtype=np.float32)
        samples.append((state, pi, r))
    return samples


# ==========================================
# 1. RLDataset AND train_rl_epoch
# ==========================================

def test_rl_dataset_loads_and_casts_to_float32(tmp_path: Path):
    data_path = tmp_path / "sample_buffer.pt"
    samples = make_dummy_samples([1.0, -1.0, 0.0], board_size=5)
    torch.save(samples, data_path)

    dataset = rl_train.RLDataset(str(data_path))
    assert len(dataset) == 3

    state, pi, reward = dataset[1]
    assert state.dtype == torch.float32 and state.shape == (3, 5, 5)
    assert pi.dtype == torch.float32 and pi.shape == (25,)
    assert reward.dtype == torch.float32 and reward.item() == pytest.approx(-1.0)


def test_train_rl_epoch_updates_weights_and_handles_uneven_last_batch(tmp_path: Path):
    torch.manual_seed(42)
    data_path = tmp_path / "train_buf.pt"
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    # 5 samples with batch_size=4 verifies proper loss weighting on an uneven final batch
    torch.save(make_dummy_samples([1.0, -1.0, 1.0, -1.0, 0.5], board_size=5), data_path)

    dataset = rl_train.RLDataset(str(data_path))
    loader = DataLoader(dataset, batch_size=4, shuffle=False)

    model = TinyTrainableNet(board_size=5)
    weights_before = model.policy_head.weight.detach().clone()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-2)
    criterion = AlphaZeroLoss()
    scaler = torch.amp.GradScaler(device.type, enabled=(device.type == 'cuda'))

    avg_loss = rl_train.train_rl_epoch(
        model, loader, optimizer, criterion, torch.device("cpu"), scaler
    )

    assert model.training is True
    assert np.isfinite(avg_loss) and avg_loss > 0.0
    assert not torch.equal(weights_before, model.policy_head.weight.detach())


# ==========================================
# 2. MODEL DISCOVERY (get_latest_master)
# ==========================================

def test_get_latest_master_numeric_sorting_and_ignores_candidate(tmp_path: Path):
    models_dir = tmp_path / "models"
    models_dir.mkdir()

    # Deliberately include versions 2, 9, and 10 (lexicographic sorting would pick 9 over 10)
    for name in ["model_2_rl.pt", "model_9_rl.pt", "model_10_rl.pt", "model_99_candidate.pt"]:
        (models_dir / name).touch()

    version, path = rl_train.get_latest_master(models_dir=str(models_dir))

    assert version == 10
    assert os.path.basename(path) == "model_10_rl.pt"


def test_get_latest_master_empty_directory_fallback(tmp_path: Path):
    models_dir = tmp_path / "empty_models"
    models_dir.mkdir()

    version, path = rl_train.get_latest_master(models_dir=str(models_dir))

    assert version == 0
    assert path == f"{models_dir}/model_0_rl.pt"


# ==========================================
# 3. REPLAY BUFFER WINDOW (get_sliding_window_data)
# ==========================================

def test_sliding_window_returns_zero_when_no_files(monkeypatch, tmp_path: Path):
    monkeypatch.chdir(tmp_path)
    out_path, count, files_used = rl_train.get_sliding_window_data(output_path="Data_rfl/agg.pt")

    assert out_path == "Data_rfl/agg.pt"
    assert count == 0
    assert files_used == 0


def test_sliding_window_respects_window_size_target_moves_and_only_winners(monkeypatch, tmp_path: Path):
    monkeypatch.chdir(tmp_path)
    data_dir = tmp_path / "Data_rfl"
    data_dir.mkdir()

    # 3 chronological files with 4 samples each (2 wins, 2 losses)
    torch.save(make_dummy_samples([1.0, -1.0, 0.5, -0.5]), data_dir / "replay_buffer_20261101_000001.pt")
    torch.save(make_dummy_samples([1.0, -1.0, 0.8, -0.8]), data_dir / "replay_buffer_20261102_000001.pt")
    torch.save(make_dummy_samples([1.0, -1.0, 0.9, -0.9]), data_dir / "replay_buffer_20261103_000001.pt")

    # window_size=2, target_moves=5 with only_winners=True:
    # The 2 latest files yield only 4 winning samples (< 5), so the loop must pull the 3rd file -> 6 samples
    out_path, total, files_used = rl_train.get_sliding_window_data(
        window_size=2,
        target_moves=5,
        output_path="Data_rfl/agg.pt",
        only_winners=True,
    )

    assert files_used == 3
    assert total == 6
    saved = torch.load(out_path, weights_only=False)
    assert len(saved) == 6
    assert all(item[2] > 0 for item in saved)


@pytest.mark.parametrize("warmup_ratio, expected_total", [
    (0.5, 8),   # 4 mcts + int(4 * 0.5 / 0.5) = 4 warmup -> 8 samples
    (1.0, 14),  # 4 mcts + all 10 warmup samples -> 14 samples
])
def test_sliding_window_mixes_warmup_data(monkeypatch, tmp_path: Path, warmup_ratio, expected_total):
    monkeypatch.chdir(tmp_path)
    data_dir = tmp_path / "Data_rfl"
    data_dir.mkdir()

    torch.save(make_dummy_samples([1.0, -1.0, 1.0, -1.0]), data_dir / "replay_buffer_20261101_000001.pt")
    torch.save(make_dummy_samples([1.0] * 10), data_dir / "warmup_buffer.pt")

    _, total, files_used = rl_train.get_sliding_window_data(
        window_size=1,
        target_moves=1,
        output_path="Data_rfl/agg.pt",
        warmup_path="Data_rfl/warmup_buffer.pt",
        warmup_ratio=warmup_ratio,
    )

    assert files_used == 1
    assert total == expected_total


# ==========================================
# 4. SINGLE-GAME AND PARALLEL MATCH EVALUATION
# ==========================================

@pytest.mark.parametrize("candidate_plays_x, expected_score", [
    (True, 1.0),   # X wins -> candidate (X) scores 1.0
    (False, 0.0),  # X wins -> candidate (O) scores 0.0
])
def test_play_single_eval_game_mcts_vs_mcts_and_tree_sync(monkeypatch, candidate_plays_x, expected_score):
    x_moves = [(0, 0), (0, 1), (0, 2), (0, 3), (0, 4)]
    o_moves = [(14, 0), (14, 2), (14, 4), (14, 6)]

    cand_moves = x_moves if candidate_plays_x else o_moves
    opp_moves = o_moves if candidate_plays_x else x_moves

    created = []

    def mcts_factory(model, num_simulations, c_puct):
        moves = cand_moves if model == "CANDIDATE" else opp_moves
        inst = ScriptedMCTS(moves)
        created.append(inst)
        return inst

    monkeypatch.setattr(rl_train, "MCTS", mcts_factory)

    score = rl_train.play_single_eval_game(
        candidate_model="CANDIDATE",
        opponent_model="OPPONENT",
        opponent_type="mcts",
        candidate_plays_x=candidate_plays_x,
        num_simulations=5,
        c_puct=1.5,
        opening_moves_k=0,
    )

    assert score == expected_score
    # Both MCTS trees must receive all 9 moves played in the game
    assert len(created) == 2
    assert len(created[0].updated_moves) == 9
    assert len(created[1].updated_moves) == 9


def test_play_single_eval_game_draw_returns_half(monkeypatch):
    monkeypatch.setattr(rl_train, "GomokuEngine", lambda: GomokuEngine(board_size=3))
    all_cells = [(r, c) for r in range(3) for c in range(3)]
    x_moves = all_cells[0::2]
    o_moves = all_cells[1::2]

    def mcts_factory(model, num_simulations, c_puct):
        return ScriptedMCTS(x_moves if model == "CAND" else o_moves, board_size=3)

    monkeypatch.setattr(rl_train, "MCTS", mcts_factory)

    score = rl_train.play_single_eval_game(
        candidate_model="CAND",
        opponent_model="OPP",
        opponent_type="mcts",
        candidate_plays_x=True,
        num_simulations=5,
        c_puct=1.5,
        opening_moves_k=0,
    )
    assert score == 0.5


def test_play_single_eval_game_raw_net_masks_illegal_moves(monkeypatch):
    # Candidate (X) occupies (0,0)..(0,4). RawNet has the highest logit (100.0) on occupied cell (0,0),
    # so legal_mask must force it to pick the next free cells in row 14 instead.
    x_moves = [(0, 0), (0, 1), (0, 2), (0, 3), (0, 4)]
    monkeypatch.setattr(rl_train, "MCTS", lambda model, num_simulations, c_puct: ScriptedMCTS(x_moves))

    logits = torch.full((225,), -10.0)
    logits[0 * 15 + 0] = 100.0  # Occupied after X's 1st move — must be masked out
    for idx, col in enumerate([0, 2, 4, 6]):
        logits[14 * 15 + col] = 50.0 - idx * 5.0

    raw_opponent = DummyRawNet(logits)

    score = rl_train.play_single_eval_game(
        candidate_model="CAND",
        opponent_model=raw_opponent,
        opponent_type="raw_net",
        candidate_plays_x=True,
        num_simulations=5,
        c_puct=1.5,
        opening_moves_k=0,
    )
    assert score == 1.0


def test_play_single_eval_game_heuristic_opponent(monkeypatch):
    x_moves = [(0, 0), (0, 1), (0, 2), (0, 3), (0, 4)]
    o_moves = iter([(14, 0), (14, 2), (14, 4), (14, 6)])

    created_mcts = []

    def mcts_factory(model, num_simulations, c_puct):
        inst = ScriptedMCTS(x_moves)
        created_mcts.append(inst)
        return inst

    heuristic_calls = 0

    def fake_heuristic(engine):
        nonlocal heuristic_calls
        heuristic_calls += 1
        return next(o_moves)

    monkeypatch.setattr(rl_train, "MCTS", mcts_factory)
    monkeypatch.setattr(rl_train, "select_weighted_move", fake_heuristic)

    score = rl_train.play_single_eval_game(
        candidate_model="CAND",
        opponent_model=None,
        opponent_type="heuristic",
        candidate_plays_x=True,
        num_simulations=5,
        c_puct=1.5,
        opening_moves_k=0,
    )

    assert score == 1.0
    assert heuristic_calls == 4
    # Only one MCTS tree (candidate) should be instantiated, and it must receive all 9 moves
    assert len(created_mcts) == 1
    assert len(created_mcts[0].updated_moves) == 9


def test_run_parallel_match_edge_case_color_balance_and_score(monkeypatch):
    assert rl_train.run_parallel_match(None, None, "mcts", 0, 5, 1.5, 0) == 100.0

    lock = threading.Lock()
    sides_seen = []

    def fake_eval_game(cand, opp, opp_type, candidate_plays_x, sims, c_puct, open_k):
        with lock:
            sides_seen.append(candidate_plays_x)
        # Candidate wins as X (1.0) and draws as O (0.5) -> average 0.75 (75%)
        return 1.0 if candidate_plays_x else 0.5

    monkeypatch.setattr(rl_train, "play_single_eval_game", fake_eval_game)

    winrate = rl_train.run_parallel_match(
        None, None, "mcts", num_games=6, num_simulations=5, c_puct=1.5, opening_moves_k=0, max_threads=3
    )

    assert sides_seen.count(True) == 3
    assert sides_seen.count(False) == 3
    assert winrate == pytest.approx(75.0)


# ==========================================
# 5. THREE-STAGE EVALUATION (evaluate_candidate)
# ==========================================

@pytest.mark.parametrize(
    "match_scores, expected_passed, expected_calls, expected_result",
    [
        # 1. Lost to Master -> immediate early exit (1 match)
        (
            [45.0],
            False,
            1,
            {"passed": False, "winrate_master": 45.0, "winrate_base": 0.0, "winrate_base_resnet": 0.0},
        ),
        # 2. Beat Master, lost to Base CNN -> early exit after 2nd match
        (
            [60.0, 50.0],
            False,
            2,
            {"passed": False, "winrate_master": 60.0, "winrate_base": 50.0, "winrate_base_resnet": 0.0},
        ),
        # 3. Beat Master and Base CNN, lost to Base ResNet -> fail after 3rd match
        (
            [60.0, 80.0, 55.0],
            False,
            3,
            {"passed": False, "winrate_master": 60.0, "winrate_base": 80.0, "winrate_base_resnet": 55.0},
        ),
        # 4. Passed all 3 thresholds -> promoted
        (
            [55.0, 85.0, 75.0],
            True,
            3,
            {"passed": True, "winrate_master": 55.0, "winrate_base": 85.0, "winrate_base_resnet": 75.0},
        ),
    ],
)
def test_evaluate_candidate_short_circuit_and_pass(
    monkeypatch, match_scores, expected_passed, expected_calls, expected_result
):
    scores_iter = iter(match_scores)
    loaded_paths = []
    match_calls = 0

    def fake_load(path, device=None):
        loaded_paths.append(path)
        return path

    def fake_match(**kwargs):
        nonlocal match_calls
        match_calls += 1
        return next(scores_iter)

    monkeypatch.setattr(rl_train, "load_gomoku_model", fake_load)
    monkeypatch.setattr(rl_train, "run_parallel_match", fake_match)

    result = rl_train.evaluate_candidate(
        candidate_model_path="cand.pt",
        current_master_model_path="master.pt",
        baseline_model_path="base_cnn.pt",
        baseline_resnet_path="base_resnet.pt",
        base_opponent_type="mcts",
        threshold_old=52.0,
        threshold_base=60.0,
        threshold_base_resnet=60.0,
    )

    assert result == expected_result
    assert result["passed"] is expected_passed
    assert match_calls == expected_calls
    # Ensure unneeded models are not loaded from disk on early exit