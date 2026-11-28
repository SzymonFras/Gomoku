import copy
import numpy as np
import pytest
import torch
import torch.nn as nn

import players_logic
from gomoku_engine import GomokuEngine



class DummyTupleModel(nn.Module):

    def __init__(self, fixed_logits: torch.Tensor, fixed_value: float = 0.75):
        super().__init__()
        self.fixed_logits = fixed_logits
        self.fixed_value = fixed_value
        self.last_input: torch.Tensor = None

    def forward(self, x: torch.Tensor):
        self.last_input = x.detach().clone()
        batch = x.size(0)
        logits = self.fixed_logits.to(device=x.device, dtype=torch.float32).unsqueeze(0).expand(batch, -1)
        value = torch.full((batch, 1), self.fixed_value, device=x.device, dtype=torch.float32)
        return logits, value


class DummyLogitsOnlyModel(nn.Module):

    def __init__(self, fixed_logits: torch.Tensor):
        super().__init__()
        self.fixed_logits = fixed_logits

    def forward(self, x: torch.Tensor):
        batch = x.size(0)
        return self.fixed_logits.to(device=x.device, dtype=torch.float32).unsqueeze(0).expand(batch, -1)


def setup_board(stones_x, stones_o, current_player='X', board_size=15) -> GomokuEngine:
    engine = GomokuEngine(board_size=board_size)
    for r, c in stones_x:
        engine.board[r][c] = 'X'
    for r, c in stones_o:
        engine.board[r][c] = 'O'
    engine.move_number = len(stones_x) + len(stones_o)
    engine.current_player = current_player
    return engine



def test_heuristic_first_move_returns_center():
    engine = GomokuEngine(board_size=15)
    assert players_logic.select_weighted_move(engine) == (7, 7)

# test if heuristic is choosing winning over blocking
def test_heuristic_priority_1_immediate_win_beats_blocking_opponent_win():
    engine = setup_board(
        stones_x=[(7, 0), (7, 1), (7, 2), (7, 3)],
        stones_o=[(10, 0), (10, 1), (10, 2), (10, 3)],
        current_player='X',
    )
    board_snapshot = copy.deepcopy(engine.board)

    move = players_logic.select_weighted_move(engine)

    assert move == (7, 4)
    assert engine.board == board_snapshot

#test if heuristic blocks win over own four
def test_heuristic_priority_2_block_opponent_win_beats_own_four():
    engine = setup_board(
        stones_x=[(7, 0), (7, 1), (7, 2)],
        stones_o=[(10, 0), (10, 1), (10, 2), (10, 3)],
        current_player='X',
    )
    board_snapshot = copy.deepcopy(engine.board)

    move = players_logic.select_weighted_move(engine)

    assert move == (10, 4)
    assert engine.board == board_snapshot

#test if heuristic prefers own 4 over enemy 3
def test_heuristic_priority_3_build_own_four_beats_blocking_opponent_four():
    engine = setup_board(
        stones_x=[(7, 0), (7, 1), (7, 2)],
        stones_o=[(10, 0), (10, 1), (10, 2)],
        current_player='X',
    )
    board_snapshot = copy.deepcopy(engine.board)

    move = players_logic.select_weighted_move(engine)

    assert move == (7, 3)
    assert engine.board == board_snapshot

# test if heuristic blocks enemy 4
def test_heuristic_priority_4_blocks_opponent_four():
    engine = setup_board(
        stones_x=[(2, 2)],
        stones_o=[(10, 0), (10, 1), (10, 2)],
        current_player='X',
    )
    board_snapshot = copy.deepcopy(engine.board)

    move = players_logic.select_weighted_move(engine)

    assert move == (10, 3)
    assert engine.board == board_snapshot

# test if heuristic move weights are correctly calculated
def test_heuristic_weighted_fallback_scoring_and_board_integrity(monkeypatch):
    engine = setup_board(
        stones_x=[(7, 7)],
        stones_o=[(7, 9)],
        current_player='X',
    )
    board_snapshot = copy.deepcopy(engine.board)
    captured = {}

    def fake_choices(population, weights, k):
        captured["weights_map"] = dict(zip(population, weights))
        return [population[0]]

    monkeypatch.setattr(players_logic.random, "choices", fake_choices)

    players_logic.select_weighted_move(engine)

    assert engine.board == board_snapshot
    w = captured["weights_map"]

    # (7, 8) neighbour with X (+1000) and O (+700) + base 1 = 1701
    assert w[(7, 8)] == 1701
    # (7, 6) neighbour with X (+1000) + base 1 = 1001
    assert w[(7, 6)] == 1001
    # (7, 10) neighbour with (+700) + base 1 = 701
    assert w[(7, 10)] == 701
    # (5, 5) no neighubour base 1
    assert w[(5, 5)] == 1

#CNN tests

@pytest.mark.parametrize("current_player, expected_my, expected_opp", [
    ('X', (7, 7), (7, 8)),
    ('O', (7, 8), (7, 7)),
])
# check if input values are correct
def test_get_network_output_encodes_3_channels_from_current_player_perspective(
    current_player, expected_my, expected_opp
):
    engine = setup_board(stones_x=[(7, 7)], stones_o=[(7, 8)], current_player=current_player)
    fixed_logits = torch.arange(225, dtype=torch.float32)
    model = DummyTupleModel(fixed_logits=fixed_logits, fixed_value=-0.35)
    model.train()

    logits, value, state_3c = players_logic.get_network_output(
        model, engine.board, current_player, device="cpu"
    )

    assert model.training is False
    assert logits.shape == (225,)
    assert value == pytest.approx(-0.35, abs=1e-5)
    assert state_3c.shape == (3, 15, 15)
    assert state_3c.dtype == np.float32

    assert np.all(state_3c.sum(axis=0) == 1.0)
    assert state_3c[0, expected_my[0], expected_my[1]] == 1.0
    assert state_3c[1, expected_opp[0], expected_opp[1]] == 1.0
    assert state_3c[2, expected_my[0], expected_my[1]] == 0.0
    assert state_3c[2, expected_opp[0], expected_opp[1]] == 0.0

    assert model.last_input.shape == (1, 3, 15, 15)
    assert np.allclose(model.last_input.squeeze(0).numpy(), state_3c)

# test output
def test_get_network_output_single_tensor_model_defaults_value_to_zero():
    engine = GomokuEngine(board_size=15)
    fixed_logits = torch.ones(225, dtype=torch.float32)
    model = DummyLogitsOnlyModel(fixed_logits=fixed_logits)

    logits, value, state_3c = players_logic.get_network_output(
        model, engine.board, 'X', device="cpu"
    )

    assert logits.shape == (225,)
    assert value == 0.0
    assert state_3c.shape == (3, 15, 15)


# test if there are no legal moves return is None
def test_make_cnn_prediction_empty_legal_moves_returns_none():
    engine = GomokuEngine(board_size=15)
    model = DummyTupleModel(fixed_logits=torch.zeros(225))

    result = players_logic.make_cnn_prediction(
        model, engine.board, legal_moves=[], current_player='X', device="cpu"
    )
    assert result is None


@pytest.mark.parametrize("temperature, top_k", [
    (0.0, 5),
    (1.0, 1),
])
# test if illegal moves are masked with 0 temperature
def test_make_cnn_prediction_masks_illegal_moves_in_greedy_mode(temperature, top_k):
    engine = setup_board(stones_x=[(7, 7)], stones_o=[], current_player='O')
    logits = torch.zeros(225, dtype=torch.float32)
    logits[7 * 15 + 7] = 100.0
    logits[0 * 15 + 0] = 90.0
    logits[7 * 15 + 8] = 5.0
    logits[7 * 15 + 6] = 2.0

    model = DummyTupleModel(fixed_logits=logits)
    legal_moves = [(7, 6), (7, 8)]

    move = players_logic.make_cnn_prediction(
        model, engine.board, legal_moves=legal_moves, current_player='O',
        device="cpu", temperature=temperature, top_k=top_k
    )
    assert move == (7, 8)

# test if corerect moves are taken into sampling when temp is 1
def test_make_cnn_prediction_top_k_sampling_and_return_state():
    torch.manual_seed(42)
    engine = setup_board(stones_x=[(7, 7)], stones_o=[], current_player='O')

    logits = torch.full((225,), -5.0, dtype=torch.float32)
    logits[7 * 15 + 7] = 100.0
    logits[7 * 15 + 8] = 10.0
    logits[7 * 15 + 6] = 9.5
    logits[8 * 15 + 7] = 1.0

    model = DummyTupleModel(fixed_logits=logits)
    legal_moves = [(7, 8), (7, 6), (8, 7)]

    sampled = set()
    for _ in range(20):
        move, state_3c = players_logic.make_cnn_prediction(
            model, engine.board, legal_moves=legal_moves, current_player='O',
            device="cpu", temperature=1.0, top_k=2, return_state=True
        )
        assert state_3c.shape == (3, 15, 15)
        sampled.add(move)

    assert sampled.issubset({(7, 8), (7, 6)})
    assert (8, 7) not in sampled
    assert (7, 7) not in sampled

# test if number of moves for sampling is higher than num of legal moves doesn't give an error
def test_make_cnn_prediction_handles_top_k_larger_than_legal_moves():
    torch.manual_seed(42)
    engine = setup_board(stones_x=[(7, 7)], stones_o=[], current_player='O')
    model = DummyTupleModel(fixed_logits=torch.zeros(225))
    legal_moves = [(7, 8), (7, 6)]

    move = players_logic.make_cnn_prediction(
        model, engine.board, legal_moves=legal_moves, current_player='O',
        device="cpu", temperature=1.0, top_k=10
    )
    assert move in legal_moves