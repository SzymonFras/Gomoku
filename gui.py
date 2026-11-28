import numpy as np
import pygame
from gomoku_engine import GomokuEngine
from mcts import MCTS
from architecture import load_gomoku_model

WIDTH, BOARD_HEIGHT = 600, 600
PANEL_HEIGHT = 104
HEIGHT = BOARD_HEIGHT + PANEL_HEIGHT
BOARD_SIZE = 15
CELL_SIZE = WIDTH // BOARD_SIZE

BG_COLOR = (220, 179, 92)
PANEL_COLOR = (40, 40, 40)
PANEL_BORDER = (70, 70, 70)
LINE_COLOR = (0, 0, 0)
LAST_MOVE_COLOR = (220, 30, 30)

BTN_DEFAULT = (70, 110, 180)
BTN_ACTIVE = (46, 139, 87)
BTN_NEUTRAL = (75, 75, 75)
BTN_DISABLED = (58, 58, 58)

ROW1_Y = BOARD_HEIGHT + 10
NEW_GAME_BTN = pygame.Rect(12, ROW1_Y, 108, 34)
UNDO_BTN = pygame.Rect(128, ROW1_Y, 108, 34)
BLACK_BTN = pygame.Rect(248, ROW1_Y, 96, 34)
WHITE_BTN = pygame.Rect(350, ROW1_Y, 96, 34)

ROW2_Y = BOARD_HEIGHT + 58
SIM_MINUS_BTN = pygame.Rect(104, ROW2_Y, 32, 32)
SIM_PLUS_BTN = pygame.Rect(208, ROW2_Y, 32, 32)
CPUCT_MINUS_BTN = pygame.Rect(340, ROW2_Y, 32, 32)
CPUCT_PLUS_BTN = pygame.Rect(432, ROW2_Y, 32, 32)


def can_undo(engine: GomokuEngine, human_player: str) -> bool:
    return any(player == human_player for _, player, _, _ in engine.history)


def undo_last_human_turn(engine: GomokuEngine, mcts: MCTS, human_player: str) -> bool:
    if not can_undo(engine, human_player):
        return False

    while engine.history:
        _, player, r, c = engine.history.pop()
        engine.board[r][c] = '.'
        engine.move_number -= 1
        engine.winner = None
        engine.is_game_over = False
        engine.current_player = player
        if player == human_player:
            break

    mcts.update_with_move(-1)
    return True


def adjust_simulations(current: int, increase: bool) -> int:
    if increase:
        step = 50 if current < 200 else (100 if current < 1000 else 200)
        return min(3000, current + step)
    step = 50 if current <= 200 else (100 if current <= 1000 else 200)
    return max(50, current - step)


def adjust_cpuct(current: float, increase: bool) -> float:
    delta = 0.25 if increase else -0.25
    return round(min(5.0, max(0.25, current + delta)), 2)


def draw_button(screen, rect, text, font, bg_color, text_color=(255, 255, 255), border_color=None):
    pygame.draw.rect(screen, bg_color, rect, border_radius=6)
    if border_color is not None:
        pygame.draw.rect(screen, border_color, rect, 2, border_radius=6)
    surf = font.render(text, True, text_color)
    screen.blit(surf, surf.get_rect(center=rect.center))


def draw_board(
    screen,
    engine: GomokuEngine,
    human_player: str,
    num_simulations: int,
    c_puct: float,
):
    font_btn = pygame.font.SysFont(None, 22)
    font_val = pygame.font.SysFont(None, 24)

    screen.fill(BG_COLOR, pygame.Rect(0, 0, WIDTH, BOARD_HEIGHT))
    for i in range(BOARD_SIZE):
        pygame.draw.line(
            screen, LINE_COLOR,
            (i * CELL_SIZE + CELL_SIZE // 2, CELL_SIZE // 2),
            (i * CELL_SIZE + CELL_SIZE // 2, BOARD_HEIGHT - CELL_SIZE // 2), 2
        )
        pygame.draw.line(
            screen, LINE_COLOR,
            (CELL_SIZE // 2, i * CELL_SIZE + CELL_SIZE // 2),
            (WIDTH - CELL_SIZE // 2, i * CELL_SIZE + CELL_SIZE // 2), 2
        )

    for r in range(BOARD_SIZE):
        for c in range(BOARD_SIZE):
            stone = engine.board[r][c]
            center = (c * CELL_SIZE + CELL_SIZE // 2, r * CELL_SIZE + CELL_SIZE // 2)
            if stone == 'X':
                pygame.draw.circle(screen, (0, 0, 0), center, CELL_SIZE // 2 - 4)
            elif stone == 'O':
                pygame.draw.circle(screen, (255, 255, 255), center, CELL_SIZE // 2 - 4)

    if engine.history:
        _, _, last_r, last_c = engine.history[-1]
        last_center = (last_c * CELL_SIZE + CELL_SIZE // 2, last_r * CELL_SIZE + CELL_SIZE // 2)
        pygame.draw.circle(screen, LAST_MOVE_COLOR, last_center, 5)

    pygame.draw.rect(screen, PANEL_COLOR, pygame.Rect(0, BOARD_HEIGHT, WIDTH, PANEL_HEIGHT))
    pygame.draw.line(screen, PANEL_BORDER, (0, BOARD_HEIGHT), (WIDTH, BOARD_HEIGHT), 2)

    draw_button(screen, NEW_GAME_BTN, "Nowa gra (R)", font_btn, BTN_DEFAULT)

    undo_enabled = can_undo(engine, human_player) and (
        engine.current_player == human_player or engine.is_game_over
    )
    draw_button(
        screen,
        UNDO_BTN,
        "Cofnij (Z)",
        font_btn,
        BTN_DEFAULT if undo_enabled else BTN_DISABLED,
        (255, 255, 255) if undo_enabled else (140, 140, 140),
    )

    is_black = human_player == 'X'
    draw_button(
        screen, BLACK_BTN, "Czarne (X)", font_btn,
        BTN_ACTIVE if is_black else BTN_NEUTRAL,
        border_color=(220, 220, 220) if is_black else None,
    )
    draw_button(
        screen, WHITE_BTN, "Białe (O)", font_btn,
        BTN_ACTIVE if not is_black else BTN_NEUTRAL,
        border_color=(220, 220, 220) if not is_black else None,
    )

    if engine.is_game_over:
        status_text = f"Wygrana: {engine.winner}" if engine.winner != 'Draw' else "Remis!"
        status_color = (255, 215, 0)
    else:
        status_text = "Twoja tura" if engine.current_player == human_player else "AI myśli..."
        status_color = (235, 235, 235)

    status_surf = font_btn.render(status_text, True, status_color)
    screen.blit(status_surf, status_surf.get_rect(midright=(WIDTH - 14, ROW1_Y + 17)))

    sim_label = font_btn.render("Symulacje:", True, (210, 210, 210))
    screen.blit(sim_label, sim_label.get_rect(midleft=(14, ROW2_Y + 16)))
    draw_button(screen, SIM_MINUS_BTN, "-", font_val, BTN_NEUTRAL)
    draw_button(screen, SIM_PLUS_BTN, "+", font_val, BTN_NEUTRAL)
    sim_val = font_val.render(str(num_simulations), True, (255, 255, 255))
    screen.blit(sim_val, sim_val.get_rect(center=((SIM_MINUS_BTN.right + SIM_PLUS_BTN.left) // 2, ROW2_Y + 16)))

    cpuct_label = font_btn.render("c_puct:", True, (210, 210, 210))
    screen.blit(cpuct_label, cpuct_label.get_rect(midleft=(275, ROW2_Y + 16)))
    draw_button(screen, CPUCT_MINUS_BTN, "-", font_val, BTN_NEUTRAL)
    draw_button(screen, CPUCT_PLUS_BTN, "+", font_val, BTN_NEUTRAL)
    cpuct_val = font_val.render(f"{c_puct:.2f}", True, (255, 255, 255))
    screen.blit(cpuct_val, cpuct_val.get_rect(center=((CPUCT_MINUS_BTN.right + CPUCT_PLUS_BTN.left) // 2, ROW2_Y + 16)))

    move_surf = font_btn.render(f"Ruch: {engine.move_number}", True, (175, 175, 175))
    screen.blit(move_surf, move_surf.get_rect(midright=(WIDTH - 14, ROW2_Y + 16)))

    pygame.display.flip()


def play_with_gui(path: str, num_simulations: int = 1000, c_puct: float = 1.5, human_starts: bool = True):
    pygame.init()
    screen = pygame.display.set_mode((WIDTH, HEIGHT))
    pygame.display.set_caption("Gomoku: Human vs AI")
    clock = pygame.time.Clock()

    model = load_gomoku_model(path)
    current_sims = num_simulations
    current_cpuct = c_puct

    def reset_game(starts_as_human: bool):
        eng = GomokuEngine()
        tree = MCTS(model, num_simulations=current_sims, c_puct=current_cpuct)
        h_player = 'X' if starts_as_human else 'O'
        b_player = 'O' if starts_as_human else 'X'
        return eng, tree, h_player, b_player

    engine, mcts, human_player, bot_player = reset_game(human_starts)
    draw_board(screen, engine, human_player, current_sims, current_cpuct)

    running = True
    while running:
        if not engine.is_game_over and engine.current_player == bot_player:
            pygame.event.pump()
            pi = mcts.get_action_probs(engine, temperature=0.0)
            action = int(np.argmax(pi))
            r, c = action // engine.board_size, action % engine.board_size

            engine.make_move(r, c)
            mcts.update_with_move(action)
            pygame.event.clear(pygame.MOUSEBUTTONDOWN)

            draw_board(screen, engine, human_player, current_sims, current_cpuct)
            if engine.is_game_over:
                print(f"Game Finished! Winner: {engine.winner}")
            continue

        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
                break

            if event.type == pygame.KEYDOWN:
                if event.key in (pygame.K_z, pygame.K_BACKSPACE):
                    if undo_last_human_turn(engine, mcts, human_player):
                        draw_board(screen, engine, human_player, current_sims, current_cpuct)
                elif event.key == pygame.K_r:
                    engine, mcts, human_player, bot_player = reset_game(human_starts)
                    draw_board(screen, engine, human_player, current_sims, current_cpuct)

            if event.type == pygame.MOUSEBUTTONDOWN:
                pos = event.pos

                if NEW_GAME_BTN.collidepoint(pos):
                    engine, mcts, human_player, bot_player = reset_game(human_starts)
                    draw_board(screen, engine, human_player, current_sims, current_cpuct)
                    continue

                if UNDO_BTN.collidepoint(pos):
                    if undo_last_human_turn(engine, mcts, human_player):
                        draw_board(screen, engine, human_player, current_sims, current_cpuct)
                    continue

                if BLACK_BTN.collidepoint(pos):
                    human_starts = True
                    engine, mcts, human_player, bot_player = reset_game(human_starts)
                    draw_board(screen, engine, human_player, current_sims, current_cpuct)
                    continue

                if WHITE_BTN.collidepoint(pos):
                    human_starts = False
                    engine, mcts, human_player, bot_player = reset_game(human_starts)
                    draw_board(screen, engine, human_player, current_sims, current_cpuct)
                    continue

                if SIM_MINUS_BTN.collidepoint(pos):
                    current_sims = adjust_simulations(current_sims, increase=False)
                    mcts.num_simulations = current_sims
                    draw_board(screen, engine, human_player, current_sims, current_cpuct)
                    continue

                if SIM_PLUS_BTN.collidepoint(pos):
                    current_sims = adjust_simulations(current_sims, increase=True)
                    mcts.num_simulations = current_sims
                    draw_board(screen, engine, human_player, current_sims, current_cpuct)
                    continue

                if CPUCT_MINUS_BTN.collidepoint(pos):
                    current_cpuct = adjust_cpuct(current_cpuct, increase=False)
                    mcts.c_puct = current_cpuct
                    draw_board(screen, engine, human_player, current_sims, current_cpuct)
                    continue

                if CPUCT_PLUS_BTN.collidepoint(pos):
                    current_cpuct = adjust_cpuct(current_cpuct, increase=True)
                    mcts.c_puct = current_cpuct
                    draw_board(screen, engine, human_player, current_sims, current_cpuct)
                    continue

                if engine.is_game_over:
                    continue

                x, y = pos
                if y >= BOARD_HEIGHT:
                    continue

                col = x // CELL_SIZE
                row = y // CELL_SIZE
                if 0 <= row < engine.board_size and 0 <= col < engine.board_size and engine.board[row][col] == '.':
                    engine.make_move(row, col)
                    action = row * engine.board_size + col
                    mcts.update_with_move(action)
                    draw_board(screen, engine, human_player, current_sims, current_cpuct)
                    if engine.is_game_over:
                        print(f"Game Finished! Winner: {engine.winner}")

        clock.tick(60)

    pygame.quit()