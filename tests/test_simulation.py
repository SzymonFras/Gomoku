import glob
import threading
from collections import Counter
from typing import List, Tuple

import numpy as np
import pytest
import torch
import torch.nn as nn

import simulation
from gomoku_engine import GomokuEngine


# ==========================================
# POMOCNICZE ATRAPY (Scripted MCTS & Model)
# ==========================================

class ScriptedMCTS:
    """Deterministyczna atrapa MCTS zwracająca zadane rozkłady pi i śledząca synchronizację."""

    def __init__(self, model, num_simulations=25, c_puct=1.5, scripted_pis=None):
        self.model = model
        self.num_simulations = num_simulations
        self.c_puct = c_puct
        self._pis = iter(scripted_pis or [])
        self.updated_moves: List[int] = []
        self.get_probs_calls: List[Tuple[float, bool]] = []

    def get_action_probs(self, engine, temperature=1.0, add_noise=False):
        self.get_probs_calls.append((temperature, add_noise))
        return next(self._pis)

    def update_with_move(self, action: int):
        self.updated_moves.append(action)


def make_one_hot_pi(row: int, col: int, board_size: int = 15) -> np.ndarray:
    pi = np.zeros(board_size * board_size, dtype=np.float32)
    pi[row * board_size + col] = 1.0
    return pi


def expected_dihedral_coords(r: int, c: int, n: int = 15) -> List[Tuple[int, int]]:
    """Zwraca 8 współrzędnych odpowiadających kolejności pętli (rot90 + fliplr) w simulation.py."""
    coords = []
    cur_r, cur_c = r, c
    for _ in range(4):
        coords.append((cur_r, cur_c))                  # rot90(k)
        coords.append((cur_r, n - 1 - cur_c))          # fliplr(rot90(k))
        cur_r, cur_c = n - 1 - cur_c, cur_r            # kolejny obrót 90° CCW
    return coords


# ==========================================
# 1. AUGMENTACJA 8-KROTNEJ SYMETRII I KODOWANIE STANU
# ==========================================

def test_dihedral_symmetry_augmentation_preserves_alignment(monkeypatch):
    # Asymetryczna sekwencja startowa:
    # Ruch 0 (X): (2, 5)
    # Ruch 1 (O): (10, 11)
    # Ruch 2 (X): (2, 6) -> testujemy krok 2, gdzie X=(2,5), O=(10,11), cel pi=(2,6)
    moves = [
        (2, 5), (10, 11),
        (2, 6), (10, 12),
        (2, 7), (10, 13),
        (2, 8), (10, 14),
        (2, 9),  # X wygrywa w 9. ruchu
    ]
    pis = [make_one_hot_pi(r, c) for r, c in moves]
    monkeypatch.setattr(
        simulation, "MCTS",
        lambda model, num_simulations, c_puct: ScriptedMCTS(model, num_simulations, c_puct, pis)
    )

    game_data, winner, total_moves = simulation.play_single_game(
        model=None, num_simulations=5, c_puct=1.5,
        temp_moves=0, temp=1.0, opening_moves_k=0, gamma=1.0,
        player_x_type='M', player_o_type='M'
    )

    assert winner == 'X'
    assert total_moves == 9
    assert len(game_data) == 9 * 8

    # Krok 2 (indeksy 16..23 w game_data) to 8 transformacji planszy z X=(2,5), O=(10,11) i pi=(2,6)
    step2_samples = game_data[2 * 8 : 3 * 8]
    exp_my = expected_dihedral_coords(2, 5, n=15)
    exp_opp = expected_dihedral_coords(10, 11, n=15)
    exp_pi = expected_dihedral_coords(2, 6, n=15)

    seen_signatures = set()
    for idx, (state, pi, reward) in enumerate(step2_samples):
        assert state.shape == (3, 15, 15)
        assert pi.shape == (225,)
        assert np.isclose(np.sum(pi), 1.0)
        # Kanały my / opp / empty muszą być wzajemnie wykluczające się na każdym polu
        assert np.all(state.sum(axis=0) == 1.0)

        my_coords = [tuple(x) for x in np.argwhere(state[0] == 1.0)]
        opp_coords = [tuple(x) for x in np.argwhere(state[1] == 1.0)]
        pi_r, pi_c = divmod(int(np.argmax(pi)), 15)

        assert my_coords == [exp_my[idx]]
        assert opp_coords == [exp_opp[idx]]
        assert (pi_r, pi_c) == exp_pi[idx]
        # Pole wskazywane przez pi po transformacji musi być puste w kanale empty
        assert state[2, pi_r, pi_c] == 1.0

        seen_signatures.add((my_coords[0], opp_coords[0], (pi_r, pi_c)))

    # Wszystkie 8 symetrii w grupie dihedralnej muszą być unikalne
    assert len(seen_signatures) == 8


def test_perspective_encoding_switches_between_players(monkeypatch):
    moves = [
        (7, 7), (7, 8),
        (7, 6), (0, 0),
        (7, 5), (0, 1),
        (7, 4), (0, 2),
        (7, 3),  # X wygrywa
    ]
    pis = [make_one_hot_pi(r, c) for r, c in moves]
    monkeypatch.setattr(
        simulation, "MCTS",
        lambda model, num_simulations, c_puct: ScriptedMCTS(model, num_simulations, c_puct, pis)
    )

    game_data, _, _ = simulation.play_single_game(
        model=None, num_simulations=5, c_puct=1.5,
        temp_moves=0, temp=1.0, opening_moves_k=0, gamma=1.0,
        player_x_type='M', player_o_type='M'
    )

    # Pierwsza próbka z każdego kroku to k=0 bez odbicia (oryginalny stan)
    state_step0 = game_data[0 * 8][0]  # Tura X, pusta plansza
    state_step1 = game_data[1 * 8][0]  # Tura O, X stoi na (7, 7)
    state_step2 = game_data[2 * 8][0]  # Tura X, X=(7, 7), O=(7, 8)

    assert np.sum(state_step0[0]) == 0 and np.sum(state_step0[1]) == 0

    # W turze O kamień X musi trafić do channel_opp (kanał 1)
    assert np.sum(state_step1[0]) == 0
    assert state_step1[1, 7, 7] == 1.0

    # W turze X jego kamień jest w channel_my (kanał 0), a O w channel_opp (kanał 1)
    assert state_step2[0, 7, 7] == 1.0
    assert state_step2[1, 7, 8] == 1.0

def test_dihedral_augmentation_preserves_soft_policy_distribution(monkeypatch):
    """Sprawdza, czy cały miękki rozkład pi (nie tylko argmax) obraca się i odbija zgodnie z planszą."""
    moves = [
        (2, 5), (10, 11),
        (2, 6), (10, 12),
        (2, 7), (10, 13),
        (2, 8), (10, 14),
        (2, 9),
    ]
    pis = [make_one_hot_pi(r, c) for r, c in moves]

    # W kroku 2 zastępujemy one-hot miękkim rozkładem na 3 asymetrycznych, wolnych polach
    soft_targets = [((2, 6), 0.55), ((0, 14), 0.30), ((13, 3), 0.15)]
    soft_pi = np.zeros(225, dtype=np.float32)
    for (r, c), prob in soft_targets:
        soft_pi[r * 15 + c] = prob
    pis[2] = soft_pi

    monkeypatch.setattr(
        simulation, "MCTS",
        lambda model, num_simulations, c_puct: ScriptedMCTS(model, num_simulations, c_puct, pis)
    )

    game_data, winner, _ = simulation.play_single_game(
        model=None, num_simulations=5, c_puct=1.5,
        temp_moves=0, temp=1.0, opening_moves_k=0, gamma=1.0,
        player_x_type='M', player_o_type='M'
    )

    assert winner == 'X'
    step2_samples = game_data[2 * 8 : 3 * 8]
    expected_tracks = [(expected_dihedral_coords(r, c, n=15), prob) for (r, c), prob in soft_targets]

    for idx, (state, pi, _) in enumerate(step2_samples):
        pi_2d = pi.reshape(15, 15)
        assert np.count_nonzero(pi) == len(soft_targets)
        assert np.sum(pi) == pytest.approx(1.0)

        for coords_list, expected_prob in expected_tracks:
            tr, tc = coords_list[idx]
            assert pi_2d[tr, tc] == pytest.approx(expected_prob)
            # Każde pole z niezerowym prawdopodobieństwem po transformacji musi być puste
            assert state[2, tr, tc] == 1.0


def test_dihedral_augmentation_outputs_contiguous_independent_copies(monkeypatch):
    """Weryfikuje brak ujemnych stride'ów (wymagane przez PyTorch) oraz niezależność pamięci kopii."""
    moves = [
        (2, 5), (10, 11),
        (2, 6), (10, 12),
        (2, 7), (10, 13),
        (2, 8), (10, 14),
        (2, 9),
    ]
    pis = [make_one_hot_pi(r, c) for r, c in moves]
    monkeypatch.setattr(
        simulation, "MCTS",
        lambda model, num_simulations, c_puct: ScriptedMCTS(model, num_simulations, c_puct, pis)
    )

    game_data, _, _ = simulation.play_single_game(
        model=None, num_simulations=5, c_puct=1.5,
        temp_moves=0, temp=1.0, opening_moves_k=0, gamma=1.0,
        player_x_type='M', player_o_type='M'
    )

    step2_samples = game_data[2 * 8 : 3 * 8]
    for state, pi, _ in step2_samples:
        assert state.dtype == np.float32 and pi.dtype == np.float32
        assert state.flags["C_CONTIGUOUS"]
        assert pi.flags["C_CONTIGUOUS"]
        # torch.from_numpy natychmiast rzuca ValueError, jeśli tablica ma ujemne stride'y
        assert torch.from_numpy(state).shape == (3, 15, 15)
        assert torch.from_numpy(pi).shape == (225,)

    # Mutacja jednej symetrii nie może wpłynąć na pozostałe 7
    step2_samples[0][0][0, 0, 0] = 999.0
    step2_samples[0][1][0] = 999.0
    for state, pi, _ in step2_samples[1:]:
        assert not np.any(state == 999.0)
        assert not np.any(pi == 999.0)

# ==========================================
# 2. DYSKONTOWANIE NAGRÓD (gamma) I REMIS
# ==========================================

@pytest.mark.parametrize("gamma", [1.0, 0.9])
def test_gamma_reward_discounting_win_and_loss(monkeypatch, gamma):
    moves = [
        (0, 0), (14, 0),
        (0, 1), (14, 2),
        (0, 2), (14, 4),
        (0, 3), (14, 6),
        (0, 4),  # X wygrywa w 9. ruchu (move_no=8)
    ]
    pis = [make_one_hot_pi(r, c) for r, c in moves]
    monkeypatch.setattr(
        simulation, "MCTS",
        lambda model, num_simulations, c_puct: ScriptedMCTS(model, num_simulations, c_puct, pis)
    )

    game_data, winner, total_moves = simulation.play_single_game(
        model=None, num_simulations=5, c_puct=1.5,
        temp_moves=0, temp=1.0, opening_moves_k=0, gamma=gamma,
        player_x_type='M', player_o_type='M'
    )

    assert winner == 'X'
    assert total_moves == 9

    for move_no in range(9):
        base_reward = 1.0 if move_no % 2 == 0 else -1.0  # Parzyste move_no to X (zwycięzca)
        steps_from_end = (total_moves - 1) - move_no
        expected_reward = base_reward * (gamma ** steps_from_end)

        step_rewards = [sample[2] for sample in game_data[move_no * 8 : (move_no + 1) * 8]]
        assert all(r == pytest.approx(expected_reward) for r in step_rewards)


def test_draw_assigns_zero_reward_to_all_steps(monkeypatch):
    # Plansza 3x3 gwarantuje remis po 9 ruchach (brak możliwości ułożenia 5 w linii)
    monkeypatch.setattr(simulation, "GomokuEngine", lambda: GomokuEngine(board_size=3))
    moves = [(r, c) for r in range(3) for c in range(3)]
    pis = [make_one_hot_pi(r, c, board_size=3) for r, c in moves]
    monkeypatch.setattr(
        simulation, "MCTS",
        lambda model, num_simulations, c_puct: ScriptedMCTS(model, num_simulations, c_puct, pis)
    )

    game_data, winner, total_moves = simulation.play_single_game(
        model=None, num_simulations=5, c_puct=1.5,
        temp_moves=0, temp=1.0, opening_moves_k=0, gamma=0.95,
        player_x_type='M', player_o_type='M'
    )

    assert winner == 'Draw'
    assert total_moves == 9
    assert len(game_data) == 9 * 8
    assert all(sample[2] == 0.0 for sample in game_data)


# ==========================================
# 3. OTWARCIA, TEMPERATURA I MECZE MIESZANE (M vs H)
# ==========================================

@pytest.mark.parametrize("shift_val", [-3, 0, 3])
def test_opening_moves_applied_and_excluded_from_game_data(monkeypatch, shift_val):
    # Otwarcia z przesunięciem [-3, 3] zawsze mieszczą się w wierszach [3, 12],
    # więc wiersze 0 i 14 są w 100% wolne dla skryptowanej rozgrywki.
    monkeypatch.setattr(simulation.random, "randint", lambda a, b: shift_val)

    # Po 3 ruchach otwarcia (X, O, X) turę ma O; O wygrywa w wierszu 0
    moves = [
        (0, 0), (14, 0),
        (0, 1), (14, 2),
        (0, 2), (14, 4),
        (0, 3), (14, 6),
        (0, 4),
    ]
    pis = [make_one_hot_pi(r, c) for r, c in moves]
    monkeypatch.setattr(
        simulation, "MCTS",
        lambda model, num_simulations, c_puct: ScriptedMCTS(model, num_simulations, c_puct, pis)
    )

    game_data, winner, total_moves = simulation.play_single_game(
        model=None, num_simulations=5, c_puct=1.5,
        temp_moves=0, temp=1.0, opening_moves_k=3, gamma=1.0,
        player_x_type='M', player_o_type='M'
    )

    assert winner == 'O'
    assert total_moves == 3 + 9
    # 3 ruchy otwarcia nie mogą trafić do bufora uczącego
    assert len(game_data) == 9 * 8


def test_temperature_scaling_and_greedy_cutoff(monkeypatch):
    # Dwa legalne ruchy z niezerowym pi w każdym kroku, aby sprawdzić skalowanie p**(1/temp)
    moves = [
        (0, 0), (14, 0),
        (0, 1), (14, 2),
        (0, 2), (14, 4),
        (0, 3), (14, 6),
        (0, 4),
    ]
    pis = []
    for r, c in moves:
        pi = np.zeros(225, dtype=np.float32)
        pi[r * 15 + c] = 0.6
        pi[7 * 15 + 7] = 0.4  # Drugi kandydat (nieużywany przez naszego deterministic choice)
        pis.append(pi)

    monkeypatch.setattr(
        simulation, "MCTS",
        lambda model, num_simulations, c_puct: ScriptedMCTS(model, num_simulations, c_puct, pis)
    )

    choice_calls = []

    def fake_choice(n, p):
        choice_calls.append(p.copy())
        return int(np.argmax(p))

    monkeypatch.setattr(simulation.np.random, "choice", fake_choice)

    simulation.play_single_game(
        model=None, num_simulations=5, c_puct=1.5,
        temp_moves=2, temp=0.5, opening_moves_k=0, gamma=1.0,
        player_x_type='M', player_o_type='M'
    )

    # Tylko dla ruchów 0 i 1 (moves_played < temp_moves=2) powinno zajść losowanie z temperaturą
    assert len(choice_calls) == 2

    # Weryfikacja wzoru skalowania: p^(1/0.5) = p^2 -> [0.36, 0.16] / 0.52
    expected_top = (0.6 ** 2) / (0.6 ** 2 + 0.4 ** 2)
    expected_alt = (0.4 ** 2) / (0.6 ** 2 + 0.4 ** 2)
    assert np.max(choice_calls[0]) == pytest.approx(expected_top, rel=1e-5)
    assert choice_calls[0][7 * 15 + 7] == pytest.approx(expected_alt, rel=1e-5)


@pytest.mark.parametrize("px, po, expected_mcts_moves", [
    ('M', 'H', 5),  # X (MCTS) wygrywa w 9. ruchu -> 5 ruchów MCTS, 4 heurystyki
    ('H', 'M', 4),  # X (Heurystyka) wygrywa w 9. ruchu -> 4 ruchy MCTS, 5 heurystyki
])
def test_mixed_matchup_excludes_heuristic_moves_and_syncs_mcts(monkeypatch, px, po, expected_mcts_moves):
    x_moves = [(0, 0), (0, 1), (0, 2), (0, 3), (0, 4)]
    o_moves = [(14, 0), (14, 2), (14, 4), (14, 6)]

    mcts_moves = x_moves if px == 'M' else o_moves
    heur_moves = iter(x_moves if px == 'H' else o_moves)

    pis = [make_one_hot_pi(r, c) for r, c in mcts_moves]
    created_mcts = []

    def mcts_factory(model, num_simulations, c_puct):
        inst = ScriptedMCTS(model, num_simulations, c_puct, pis)
        created_mcts.append(inst)
        return inst

    monkeypatch.setattr(simulation, "MCTS", mcts_factory)
    monkeypatch.setattr(simulation, "select_weighted_move", lambda engine: next(heur_moves))

    game_data, winner, total_moves = simulation.play_single_game(
        model=None, num_simulations=5, c_puct=1.5,
        temp_moves=0, temp=1.0, opening_moves_k=0, gamma=1.0,
        player_x_type=px, player_o_type=po
    )

    assert winner == 'X'
    assert total_moves == 9
    # Do bufora trafiają wyłącznie ruchy MCTS (x8 augmentacji)
    assert len(game_data) == expected_mcts_moves * 8
    # Drzewo MCTS musi być aktualizowane po KAŻDYM ruchu (w tym przeciwnika heurystycznego)
    assert len(created_mcts[0].updated_moves) == 9


# ==========================================
# 4. GENEROWANIE BUFORA (generate_bootstrapping_data)
# ==========================================

def test_generate_bootstrapping_data_matchups_eval_mode_and_file_save(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)

    model = nn.Linear(1, 1)
    model.train()  # Sprawdzamy, czy funkcja przełączy model w tryb eval()

    lock = threading.Lock()
    recorded_matchups = []

    def fake_play_single_game(model, num_simulations, c_puct, temp_moves, temp,
                              opening_moves_k, gamma, px, po):
        with lock:
            recorded_matchups.append((px, po))
        dummy_sample = (np.zeros((3, 15, 15), dtype=np.float32), np.zeros(225, dtype=np.float32), 1.0)
        return [dummy_sample] * 8, 'X', 10

    monkeypatch.setattr(simulation, "play_single_game", fake_play_single_game)

    simulation.generate_bootstrapping_data(
        model=model,
        num_games=10,
        heuristic_ratio=0.3,  # int(10 * 0.3) = 3 -> 1x (H,M), 2x (M,H), 7x (M,M)
        max_threads=4
    )

    assert model.training is False

    counts = Counter(recorded_matchups)
    assert counts[('M', 'M')] == 7
    assert counts[('H', 'M')] == 1
    assert counts[('M', 'H')] == 2

    saved_files = glob.glob("Data_rfl/replay_buffer_*.pt")
    assert len(saved_files) == 1

    loaded_buffer = torch.load(saved_files[0], weights_only=False)
    assert len(loaded_buffer) == 10 * 8