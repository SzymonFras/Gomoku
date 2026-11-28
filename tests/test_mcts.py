import math
import pytest
import numpy as np
import torch
import torch.nn as nn

from gomoku_engine import GomokuEngine
from mcts import MCTS, Node


# ==========================================
# ATRAPA SIECI NEURONOWEJ (Fast CPU Stub)
# ==========================================

class DummyModel(nn.Module):
    """Deterministyczna atrapa sieci do izolowanych testów MCTS na CPU."""

    def __init__(self, board_size: int = 15, fixed_logits: torch.Tensor = None, fixed_value: float = 0.0):
        super().__init__()
        self.board_size = board_size
        # Wymagane, ponieważ MCTS pobiera device przez next(self.model.parameters()).device
        self.dummy_param = nn.Parameter(torch.zeros(1))
        self.fixed_logits = fixed_logits
        self.fixed_value = fixed_value
        self.call_count = 0

    def forward(self, x: torch.Tensor):
        self.call_count += 1
        batch_size = x.size(0)
        if self.fixed_logits is not None:
            logits = (
                self.fixed_logits.to(dtype=torch.float32, device=x.device)
                .unsqueeze(0)
                .expand(batch_size, -1)
            )
        else:
            logits = torch.zeros(
                (batch_size, self.board_size * self.board_size),
                dtype=torch.float32,
                device=x.device,
            )
        value = torch.full((batch_size, 1), self.fixed_value, dtype=torch.float32, device=x.device)
        return logits, value


# ==========================================
# FIXTURES
# ==========================================

@pytest.fixture
def engine() -> GomokuEngine:
    return GomokuEngine(board_size=15)


@pytest.fixture
def uniform_model() -> DummyModel:
    return DummyModel(board_size=15, fixed_value=0.0)


# ==========================================
# 1. MATEMATYKA WĘZŁA (Node)
# ==========================================

def test_node_q_value_and_updates():
    node = Node(prior_prob=0.5)
    assert node.q_value() == 0.0
    assert node.is_expanded() is False

    node.update(1.0)
    node.update(-0.5)
    assert node.visit_count == 2
    assert node.value_sum == pytest.approx(0.5)
    assert node.q_value() == pytest.approx(0.25)


def test_node_expand_does_not_overwrite_existing_children():
    root = Node()
    root.expand({10: 0.6, 20: 0.4})
    assert root.is_expanded() is True
    assert set(root.children.keys()) == {10, 20}

    root.children[10].update(1.0)
    # Ponowne wywołanie expand nie może nadpisać statystyk istniejącego potomka
    root.expand({10: 0.1, 30: 0.9})
    assert root.children[10].visit_count == 1
    assert root.children[10].prior_prob == pytest.approx(0.6)
    assert 30 in root.children


def test_node_ucb_score_formula():
    child = Node(prior_prob=0.25)
    # Nieodwiedzony węzeł: Q=0, U = c_puct * P * sqrt(max(1, N_parent)) / (1 + 0)
    expected_unvisited = 2.0 * 0.25 * math.sqrt(16) / 1.0
    assert child.ucb_score(parent_visit_count=16, c_puct=2.0) == pytest.approx(expected_unvisited)

    # Po 3 wizytach (Q = 0.5)
    child.update(1.0)
    child.update(0.5)
    child.update(0.0)
    expected_visited = 0.5 + 2.0 * 0.25 * math.sqrt(16) / (1 + 3)
    assert child.ucb_score(parent_visit_count=16, c_puct=2.0) == pytest.approx(expected_visited)


# ==========================================
# 2. BACKPROPAGATION I ZARZĄDZANIE DRZEWEM
# ==========================================

def test_backpropagate_alternates_signs(uniform_model: DummyModel):
    mcts = MCTS(uniform_model)
    root = Node()
    child = Node(parent=root)
    grandchild = Node(parent=child)

    # Wartość w liściu z perspektywy gracza wykonującego ruch w grandchild to +0.8.
    # _backpropagate najpierw odwraca znak dla liścia (ocena ruchu z perspektywy rodzica).
    mcts._backpropagate([root, child, grandchild], value=0.8)

    assert grandchild.visit_count == 1
    assert child.visit_count == 1
    assert root.visit_count == 1

    assert grandchild.value_sum == pytest.approx(-0.8)
    assert child.value_sum == pytest.approx(0.8)
    assert root.value_sum == pytest.approx(-0.8)


def test_update_with_move_reuses_subtree_and_detaches_parent(uniform_model: DummyModel):
    mcts = MCTS(uniform_model)
    mcts.root.expand({112: 0.7, 113: 0.3})
    target_child = mcts.root.children[112]
    target_child.update(1.0)

    mcts.update_with_move(112)
    assert mcts.root is target_child
    assert mcts.root.parent is None
    assert mcts.root.visit_count == 1


def test_update_with_move_unknown_action_resets_root(uniform_model: DummyModel):
    mcts = MCTS(uniform_model)
    mcts.root.expand({112: 1.0})
    old_root = mcts.root

    mcts.update_with_move(999)
    assert mcts.root is not old_root
    assert mcts.root.is_expanded() is False
    assert mcts.root.visit_count == 0


# ==========================================
# 3. MASKOWANIE RUCHÓW I NN CACHE
# ==========================================

def test_active_legal_moves_empty_and_occupied(engine: GomokuEngine, uniform_model: DummyModel):
    mcts = MCTS(uniform_model)

    # Pusta plansza -> centralny kwadrat 3x3 (9 ruchów wokół (7, 7))
    empty_moves = mcts._get_active_legal_moves(engine, radius=2)
    assert len(empty_moves) == 9
    assert (7, 7) in empty_moves
    assert (6, 6) in empty_moves and (8, 8) in empty_moves

    # Jeden kamień w rogu (0, 0) -> kwadrat 3x3 bez (0, 0) = 8 ruchów
    engine.make_move(0, 0)
    corner_moves = mcts._get_active_legal_moves(engine, radius=2)
    assert len(corner_moves) == 8
    assert (0, 0) not in corner_moves
    assert (2, 2) in corner_moves


def test_evaluate_masks_illegal_moves_before_softmax(engine: GomokuEngine):
    engine.make_move(7, 7)  # Zajęte pole -> indeks 112

    logits = torch.zeros(15 * 15, dtype=torch.float32)
    # Ekstremalnie wysokie logity na zajętym polu (7, 7) i dalekim rogu (0, 0)
    logits[7 * 15 + 7] = 100.0
    logits[0] = 100.0
    # Podwyższony logit na legalnym polu (7, 8)
    legal_action = 7 * 15 + 8
    logits[legal_action] = 5.0

    model = DummyModel(board_size=15, fixed_logits=logits, fixed_value=0.42)
    mcts = MCTS(model)

    policy, value = mcts._evaluate(engine)

    assert (7 * 15 + 7) not in policy
    assert 0 not in policy
    assert legal_action in policy
    assert sum(policy.values()) == pytest.approx(1.0, rel=1e-5)
    assert max(policy, key=policy.get) == legal_action
    assert value == pytest.approx(0.42)


def test_nn_cache_hits_misses_and_eviction(engine: GomokuEngine, uniform_model: DummyModel):
    mcts = MCTS(uniform_model, max_cache_size=2)

    # 1. Pierwsze wywołanie -> cache miss
    mcts._evaluate(engine)
    assert uniform_model.call_count == 1

    # 2. Ten sam stan i gracz -> cache hit
    mcts._evaluate(engine)
    assert uniform_model.call_count == 1

    # 3. Zmiana aktualnego gracza na tej samej planszy -> cache miss
    engine.current_player = 'O'
    mcts._evaluate(engine)
    assert uniform_model.call_count == 2
    assert len(mcts.nn_cache) == 2

    # 4. Trzeci unikalny stan przekracza max_cache_size=2 -> czyszczenie cache
    engine.make_move(7, 7)
    mcts._evaluate(engine)
    assert uniform_model.call_count == 3
    assert len(mcts.nn_cache) == 1


# ==========================================
# 4. PROBABILISTYKA, TEMPERATURA, SZUM I EARLY STOP
# ==========================================

def test_action_probs_distribution_and_temperature(engine: GomokuEngine, uniform_model: DummyModel):
    engine.make_move(7, 7)
    mcts = MCTS(uniform_model, num_simulations=20, c_puct=1.5)

    pi_stochastic = mcts.get_action_probs(engine, temperature=1.0, add_noise=False)
    assert pi_stochastic.shape == (225,)
    assert np.sum(pi_stochastic) == pytest.approx(1.0, rel=1e-5)
    assert pi_stochastic[7 * 15 + 7] == 0.0  # Zajęte pole

    pi_greedy = mcts.get_action_probs(engine, temperature=0.0, add_noise=False)
    assert np.sum(pi_greedy) == pytest.approx(1.0)
    assert np.count_nonzero(pi_greedy) == 1


def test_dirichlet_noise_changes_root_priors(engine: GomokuEngine, uniform_model: DummyModel):
    np.random.seed(42)
    mcts_clean = MCTS(uniform_model, num_simulations=1)
    mcts_noisy = MCTS(uniform_model, num_simulations=1)

    mcts_clean.get_action_probs(engine, temperature=1.0, add_noise=False)
    mcts_noisy.get_action_probs(engine, temperature=1.0, add_noise=True, dirichlet_alpha=0.25, noise_eps=0.25)

    clean_priors = np.array([c.prior_prob for c in mcts_clean.root.children.values()])
    noisy_priors = np.array([c.prior_prob for c in mcts_noisy.root.children.values()])

    assert not np.allclose(clean_priors, noisy_priors)
    assert np.sum(noisy_priors) == pytest.approx(1.0, rel=1e-5)

    # Sprawdzenie gałęzi elif (dodawanie szumu do już rozwiniętego korzenia)
    priors_before = noisy_priors.copy()
    mcts_noisy.get_action_probs(engine, temperature=1.0, add_noise=True)
    priors_after = np.array([c.prior_prob for c in mcts_noisy.root.children.values()])
    assert not np.allclose(priors_before, priors_after)


def test_early_stopping_breaks_simulation_loop(engine: GomokuEngine):
    logits = torch.zeros(15 * 15, dtype=torch.float32)
    dominant_action = 7 * 15 + 7
    logits[dominant_action] = 25.0  # Prior ~1.0 wymusza każdą wizytę w jednym dziecku

    model = DummyModel(board_size=15, fixed_logits=logits, fixed_value=0.0)
    mcts = MCTS(model, num_simulations=50, c_puct=1.5)

    pi = mcts.get_action_probs(engine, temperature=0.0)
    assert int(np.argmax(pi)) == dominant_action
    # Pętla powinna przerwać się po 31 symulacjach (sim_idx=30: 31 - 0 > 19)
    assert mcts.root.visit_count < 50


def test_single_legal_move_skips_simulations():
    engine = GomokuEngine(board_size=5)
    # Zapełniamy wszystkie pola poza (4, 4) bez zwycięzcy
    layout = [
        ['X', 'O', 'X', 'O', 'X'],
        ['O', 'X', 'O', 'X', 'O'],
        ['X', 'O', 'X', 'O', 'X'],
        ['O', 'X', 'O', 'X', 'O'],
        ['X', 'O', 'X', 'O', '.'],
    ]
    engine.board = [row[:] for row in layout]
    engine.move_number = 24
    engine.current_player = 'X'

    model = DummyModel(board_size=5)
    mcts = MCTS(model, num_simulations=100)

    pi = mcts.get_action_probs(engine, temperature=0.0)
    assert int(np.argmax(pi)) == 4 * 5 + 4
    assert model.call_count == 1  # Tylko rozwinięcie korzenia, 0 symulacji
    assert mcts.root.visit_count == 0


# ==========================================
# 5. TESTY TAKTYCZNE (Integracja z silnikiem)
# ==========================================

def test_mcts_finds_immediate_win_with_uniform_model():
    engine = GomokuEngine(board_size=5)
    # X ma 4 w linii w wierszu 2 -> (2, 4) daje natychmiastową wygraną
    for col in range(4):
        engine.make_move(2, col)  # X
        engine.make_move(0, col)  # O

    model = DummyModel(board_size=5, fixed_value=0.0)
    mcts = MCTS(model, num_simulations=60, c_puct=1.5)

    pi = mcts.get_action_probs(engine, temperature=0.0)
    assert int(np.argmax(pi)) == 2 * 5 + 4


def test_mcts_blocks_immediate_loss_with_uniform_model():
    engine = GomokuEngine(board_size=5)
    # O ma 4 w linii w wierszu 2; X ma do wyboru tylko (2, 4) [blok -> remis] lub (4, 4) [przegrana]
    layout = [
        ['X', 'O', 'X', 'O', 'X'],
        ['O', 'X', 'O', 'X', 'O'],
        ['O', 'O', 'O', 'O', '.'],
        ['X', 'O', 'X', 'O', 'X'],
        ['O', 'X', 'O', 'X', '.'],
    ]
    engine.board = [row[:] for row in layout]
    engine.move_number = 23
    engine.current_player = 'X'

    model = DummyModel(board_size=5, fixed_value=0.0)
    mcts = MCTS(model, num_simulations=25, c_puct=1.5)

    pi = mcts.get_action_probs(engine, temperature=0.0)
    assert int(np.argmax(pi)) == 2 * 5 + 4