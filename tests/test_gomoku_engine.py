import pytest
from typing import List, Tuple
from gomoku_engine import GomokuEngine



@pytest.fixture
def engine() -> GomokuEngine:
    return GomokuEngine(board_size=15)


@pytest.fixture
def mini_engine() -> GomokuEngine:
    return GomokuEngine(board_size=3)


def test_initial_state(engine: GomokuEngine):
    assert engine.board_size == 15
    assert engine.current_player == 'X'
    assert engine.move_number == 0
    assert engine.winner is None
    assert engine.is_game_over is False
    assert len(engine.history) == 0
    assert all(cell == '.' for row in engine.board for cell in row)


def test_reset_game(engine: GomokuEngine):
    initial_id = engine.game_id
    engine.make_move(7, 7)
    engine.reset_game()

    assert engine.game_id != initial_id
    assert engine.move_number == 0
    assert engine.current_player == 'X'
    assert engine.board[7][7] == '.'
    assert len(engine.history) == 0


# ==========================================
# 2. WALIDACJA RUCHÓW (make_move)
# ==========================================

def test_valid_move_and_player_switch(engine: GomokuEngine):
    assert engine.make_move(7, 7) is True
    assert engine.board[7][7] == 'X'
    assert engine.move_number == 1
    assert engine.current_player == 'O'
    assert engine.history == [(1, 'X', 7, 7)]

    assert engine.make_move(7, 8) is True
    assert engine.board[7][8] == 'O'
    assert engine.move_number == 2
    assert engine.current_player == 'X'


@pytest.mark.parametrize("row, col", [
    (-1, 7),
    (7, -1),
    (15, 7),
    (7, 15),
    (100, 100),
])
def test_move_out_of_bounds(engine: GomokuEngine, row: int, col: int):
    assert engine.make_move(row, col) is False
    assert engine.move_number == 0
    assert engine.current_player == 'X'


def test_move_on_occupied_cell(engine: GomokuEngine):
    engine.make_move(7, 7)
    assert engine.make_move(7, 7) is False
    assert engine.move_number == 1
    assert engine.current_player == 'O'



def test_legal_moves_first_move_forced_center(engine: GomokuEngine):
    legal = engine.get_legal_moves()
    assert legal == [(7, 7)]


def test_legal_moves_radius_in_center(engine: GomokuEngine):
    engine.make_move(7, 7)
    legal = engine.get_legal_moves()

    # Kwadrat 5x5 (promień 2 wokół (7,7)) minus 1 zajęte pole w środku = 24 pola
    assert len(legal) == 24
    assert (7, 7) not in legal
    assert (5, 5) in legal
    assert (9, 9) in legal
    assert (4, 7) not in legal


def test_legal_moves_radius_clipped_at_corner(engine: GomokuEngine):
    engine.make_move(0, 0)
    legal = engine.get_legal_moves()

    assert len(legal) == 8
    assert (0, 0) not in legal
    assert (2, 2) in legal
    assert (3, 0) not in legal


@pytest.mark.parametrize("x_moves, winning_move", [
    ([(7, 0), (7, 1), (7, 2), (7, 3)], (7, 4)),
    ([(0, 7), (1, 7), (2, 7), (3, 7)], (4, 7)),
    ([(2, 2), (3, 3), (4, 4), (5, 5)], (6, 6)),
    ([(6, 2), (5, 3), (4, 4), (3, 5)], (2, 6)),
    ([(7, 5), (7, 6), (7, 8), (7, 9)], (7, 7)),
    ([(7, 4), (7, 5), (7, 6), (7, 8), (7, 9)], (7, 7)),
])
def test_win_conditions_all_directions(
        engine: GomokuEngine,
        x_moves: List[Tuple[int, int]],
        winning_move: Tuple[int, int]
):
    for idx, (r, c) in enumerate(x_moves):
        assert engine.make_move(r, c) is True
        assert engine.is_game_over is False
        assert engine.make_move(14, idx *2) is True

    win_r, win_c = winning_move
    assert engine.make_move(win_r, win_c) is True
    assert engine.is_game_over is True
    assert engine.winner == 'X'

    assert engine.make_move(0, 0) is False


def test_blocked_line_does_not_win(engine: GomokuEngine):
    # 4 kamienie X, piąty kamień to O, szósty to X (brak 5 w ciągłej linii)
    engine.board[7][0] = 'X'
    engine.board[7][1] = 'X'
    engine.board[7][2] = 'X'
    engine.board[7][3] = 'O'  # Blokada
    engine.board[7][4] = 'X'

    engine.make_move(7, 5)  # X dokłada kamień obok
    assert engine.is_game_over is False
    assert engine.winner is None


def test_draw_when_board_is_full(mini_engine: GomokuEngine):
    # Na planszy 3x3 niemożliwe jest ułożenie 5 kamieni w linii – zapełnienie daje remis
    moves = [(r, c) for r in range(3) for c in range(3)]
    for i, (r, c) in enumerate(moves):
        assert mini_engine.make_move(r, c) is True
        if i < len(moves) - 1:
            assert mini_engine.is_game_over is False

    assert mini_engine.is_game_over is True
    assert mini_engine.winner == 'Draw'
    assert mini_engine.move_number == 9


# ==========================================
# 5. SYMULACJA GRY I EKSPORT DANYCH
# ==========================================

def test_play_game_and_get_data(engine: GomokuEngine):
    # Sztuczni gracze: X układa pionową linię w kolumnie 0, O w kolumnie 1
    x_iter = iter([(0, 0), (1, 0), (2, 0), (3, 0), (4, 0)])
    o_iter = iter([(0, 1), (1, 1), (2, 1), (3, 1)])

    opening = [(7, 7), (7, 8)]
    engine.play_game(
        player_x_fn=lambda eng: next(x_iter),
        player_o_fn=lambda eng: next(o_iter),
        opening_moves=opening
    )

    assert engine.is_game_over is True
    assert engine.winner == 'X'
    assert engine.opening_state == "7,7;7,8"

    data = engine.get_data()
    assert len(data) == 11  # 2 ruchy otwarcia + 5 ruchów X + 4 ruchy O
    assert data[0]["move_x"] == 7 and data[0]["move_y"] == 7
    assert data[-1]["winner"] == 'X'
    assert data[-1]["opening_state"] == "7,7;7,8"