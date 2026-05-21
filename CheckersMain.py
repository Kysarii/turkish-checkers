import os
import pygame as p
import tkinter as tk
from tkinter import filedialog

import CheckersEngine
import rl.checkpoint as rl_checkpoint
import rl.q_learning_agent as rl_q_agent
import rl.trainer as rl_trainer

BOARD_SIZE = 512
PANEL_WIDTH = 340
WIDTH = BOARD_SIZE + PANEL_WIDTH
HEIGHT = BOARD_SIZE
DIMENSION = 8
SQ_SIZE = BOARD_SIZE // DIMENSION
MAX_FPS = 500
MENU_FPS = 500
TRAINING_FPS = 500
AGENT_VS_MINIMAX_DEPTH = 2
AGENT_VS_MINIMAX_MAX_HALF_MOVES = 300
AGENT_VS_MINIMAX_MOVE_DELAY_MS = 350
IMAGES = {}
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CHECKPOINT_DIR = os.path.join(BASE_DIR, "checkpoints")

TRAINING_PRESETS = {
    "quick": {
        "name": "quick",
        "label": "Быстрое (200 эпизодов)",
        "episodes": 200,
        "learning_rate": 0.02,
        "discount_factor": 0.97,
        "epsilon": 0.06,
        "epsilon_decay": 0.9995,
        "min_epsilon": 0.015,
        "minimax_depth": 2,
        "max_half_moves": 220,
    },
    "balanced": {
        "name": "balanced",
        "label": "Сбалансированное (700 эпизодов)",
        "episodes": 700,
        "learning_rate": 0.02,
        "discount_factor": 0.97,
        "epsilon": 0.06,
        "epsilon_decay": 0.9995,
        "min_epsilon": 0.015,
        "minimax_depth": 2,
        "max_half_moves": 220,
    },
    "long": {
        "name": "long",
        "label": "Долгое (1500 эпизодов)",
        "episodes": 1500,
        "learning_rate": 0.10,
        "discount_factor": 0.97,
        "epsilon": 1.00,
        "epsilon_decay": 0.999,
        "min_epsilon": 0.02,
        "minimax_depth": 2,
        "max_half_moves": 300,

    },
}


'''
Загрузчик картинок
'''
def load_image():
    pieces = ["wp", "bp", "bQ", "wQ"]
    for piece in pieces:
        piece_path = os.path.join(BASE_DIR, "images", piece + ".png")
        IMAGES[piece] = p.transform.smoothscale(p.image.load(piece_path), (50, 50))


def ensure_checkpoint_dir():
    os.makedirs(CHECKPOINT_DIR, exist_ok=True)
    return CHECKPOINT_DIR


def option_to_key_codes(option_key):
    keypad_map = {
        "1": (p.K_1, p.K_KP1),
        "2": (p.K_2, p.K_KP2),
        "3": (p.K_3, p.K_KP3),
        "4": (p.K_4, p.K_KP4),
        "5": (p.K_5, p.K_KP5),
        "6": (p.K_6, p.K_KP6),
        "7": (p.K_7, p.K_KP7),
        "8": (p.K_8, p.K_KP8),
        "9": (p.K_9, p.K_KP9),
    }
    return keypad_map.get(option_key, ())


def draw_menu(screen, title, lines, footer):
    screen.fill(p.Color("white"))
    title_font = p.font.SysFont("Helvetica", 32, True, False)
    line_font = p.font.SysFont("Helvetica", 24, False, False)
    footer_font = p.font.SysFont("Helvetica", 20, False, False)

    title_surface = title_font.render(title, True, p.Color("black"))
    title_rect = title_surface.get_rect(center=(WIDTH // 2, HEIGHT // 6))
    screen.blit(title_surface, title_rect)

    top = HEIGHT // 3
    for line_index, line in enumerate(lines):
        line_surface = line_font.render(line, True, p.Color("black"))
        line_rect = line_surface.get_rect(center=(WIDTH // 2, top + line_index * 36))
        screen.blit(line_surface, line_rect)

    if footer:
        footer_surface = footer_font.render(footer, True, p.Color("gray25"))
        footer_rect = footer_surface.get_rect(center=(WIDTH // 2, HEIGHT - 30))
        screen.blit(footer_surface, footer_rect)

    p.display.flip()


def choose_from_menu(screen, clock, title, options, footer="ESC - назад"):
    while True:
        for e in p.event.get():
            if e.type == p.QUIT:
                return "quit"
            if e.type == p.KEYDOWN:
                if e.key == p.K_ESCAPE:
                    return None
                for option_key, _, option_value in options:
                    if e.key in option_to_key_codes(option_key):
                        return option_value

        lines = [f"{option_key}) {label}" for option_key, label, _ in options]
        draw_menu(screen, title, lines, footer)
        clock.tick(MENU_FPS)


def show_message(screen, clock, title, lines, timeout_ms=None):
    start_ticks = p.time.get_ticks()
    while True:
        for e in p.event.get():
            if e.type == p.QUIT:
                return False
            if e.type == p.KEYDOWN:
                return True

        footer = "Нажмите любую клавишу"
        if timeout_ms is not None:
            footer = "Ожидание..."
        draw_menu(screen, title, lines, footer)

        if timeout_ms is not None and p.time.get_ticks() - start_ticks >= timeout_ms:
            return True

        clock.tick(MENU_FPS)


def open_checkpoint_dialog(title):
    root = tk.Tk()
    root.withdraw()
    root.attributes("-topmost", True)
    selected_file = filedialog.askopenfilename(
        title=title,
        initialdir=ensure_checkpoint_dir(),
        filetypes=[("Q-learning checkpoints", "*.pkl"), ("Все файлы", "*.*")],
    )
    root.destroy()
    if selected_file:
        return selected_file


def choose_checkpoint_from_menu(screen, clock, title):
    checkpoint_files = rl_checkpoint.list_checkpoints(ensure_checkpoint_dir())
    if not checkpoint_files:
        show_message(
            screen,
            clock,
            "Checkpoint не найден",
            ["В папке checkpoints нет .pkl файлов."],
            timeout_ms=1800,
        )
        return None

    visible_files = checkpoint_files[:9]
    options = []
    for index, checkpoint_path in enumerate(visible_files, start=1):
        display_name = os.path.basename(checkpoint_path)
        options.append((str(index), display_name, checkpoint_path))

    return choose_from_menu(screen, clock, title, options)


def choose_checkpoint_path(screen, clock, title):
    selected_path = open_checkpoint_dialog(title)
    if selected_path:
        return selected_path
    return choose_checkpoint_from_menu(screen, clock, title)


def resolve_game_result(gs, valid_moves):
    if gs.is_draw():
        return "draw"
    if gs.black_pieces == 0:
        return "white"
    if gs.white_pieces == 0:
        return "black"
    if len(valid_moves) == 0:
        return "black" if gs.white_to_move else "white"
    return None


def format_result_text(result):
    if result == "black":
        return "Победили Черные"
    if result == "white":
        return "Победили Белые"
    return "Ничья"


def load_agent_from_checkpoint(screen, clock, checkpoint_path):
    try:
        agent, _ = rl_checkpoint.load_checkpoint(checkpoint_path)
        return agent, True
    except Exception as error:
        keep_running = show_message(screen, clock, "Ошибка загрузки", [str(error)])
        return None, keep_running


def choose_checkpoint_agent(screen, clock, title):
    checkpoint_path = choose_checkpoint_path(screen, clock, title)
    if checkpoint_path == "quit":
        return "quit", None
    if checkpoint_path is None:
        return "back", None

    agent, keep_running = load_agent_from_checkpoint(screen, clock, checkpoint_path)
    if agent is None:
        if keep_running:
            return "back", None
        return "stop", None
    return "ok", agent


def choose_learning_agent(screen, clock):
    source_choice = choose_from_menu(
        screen,
        clock,
        "Обучаемый агент",
        [
            ("1", "Новый агент", "new"),
            ("2", "Загрузить checkpoint и дообучать", "load"),
        ],
    )
    if source_choice == "quit":
        return "quit", None
    if source_choice is None:
        return "back", None
    if source_choice == "new":
        return "ok", rl_q_agent.QLearningAgent()

    return choose_checkpoint_agent(screen, clock, "Выберите checkpoint обучаемого агента")


def choose_training_opponent(screen, clock):
    opponent_choice = choose_from_menu(
        screen,
        clock,
        "Выберите соперника",
        [
            ("1", "Minimax", "minimax"),
            ("2", "Агент из checkpoint", "checkpoint"),
        ],
    )
    if opponent_choice == "quit":
        return "quit", None, None
    if opponent_choice is None:
        return "back", None, None
    if opponent_choice == "minimax":
        return "ok", opponent_choice, None

    status, opponent_agent = choose_checkpoint_agent(
        screen,
        clock,
        "Выберите checkpoint соперника",
    )
    if status != "ok":
        return status, None, None
    return "ok", opponent_choice, opponent_agent


def choose_training_preset(screen, clock):
    preset_choice = choose_from_menu(
        screen,
        clock,
        "Параметры обучения",
        [
            ("1", TRAINING_PRESETS["quick"]["label"], "quick"),
            ("2", TRAINING_PRESETS["balanced"]["label"], "balanced"),
            ("3", TRAINING_PRESETS["long"]["label"], "long"),
        ],
    )
    if preset_choice == "quit":
        return "quit", None
    if preset_choice is None:
        return "back", None
    return "ok", TRAINING_PRESETS[preset_choice]


def handle_play_mode(screen, clock, background):
    status, play_agent = choose_checkpoint_agent(screen, clock, "Выберите checkpoint для игры")
    if status in ("quit", "stop"):
        return False
    if status == "back":
        return True
    return run_human_vs_agent(screen, clock, background, play_agent)


def handle_agent_vs_minimax_mode(screen, clock, background):
    status, play_agent = choose_checkpoint_agent(screen, clock, "Agent vs Minimax")
    if status in ("quit", "stop"):
        return False
    if status == "back":
        return True
    return run_agent_vs_minimax(screen, clock, background, play_agent)


def handle_train_mode(screen, clock, background):
    status, learning_agent = choose_learning_agent(screen, clock)
    if status in ("quit", "stop"):
        return False
    if status == "back":
        return True

    status, opponent_choice, opponent_agent = choose_training_opponent(screen, clock)
    if status in ("quit", "stop"):
        return False
    if status == "back":
        return True

    status, training_preset = choose_training_preset(screen, clock)
    if status == "quit":
        return False
    if status == "back":
        return True

    return run_training_mode(
        screen,
        clock,
        background,
        learning_agent,
        opponent_choice,
        opponent_agent,
        training_preset,
    )

'''
Наш мейн драйвер
'''
def main():
    p.init()
    load_image()
    screen = p.display.set_mode((WIDTH, HEIGHT))
    clock = p.time.Clock()
    background = p.Surface((BOARD_SIZE, BOARD_SIZE))
    running = True
    ensure_checkpoint_dir()
    mode_handlers = {
        "play": handle_play_mode,
        "train": handle_train_mode,
        "agent_vs_minimax": handle_agent_vs_minimax_mode,
    }

    while running:
        mode = choose_from_menu(
            screen,
            clock,
            "Выберите режим",
            [
                ("1", "Сыграть против обученного агента", "play"),
                ("2", "Обучить агента (Q-learning)", "train"),
                ("3", "Agent vs Minimax", "agent_vs_minimax"),
            ],
            footer="ESC - выход",
        )

        if mode in (None, "quit"):
            break

        mode_handler = mode_handlers.get(mode)
        if mode_handler is None:
            continue
        running = mode_handler(screen, clock, background)

    p.quit()


def run_human_vs_agent(screen, clock, background, agent):
    gs = CheckersEngine.GameState()
    valid_moves = gs.get_valid_moves()
    move_made = False
    selected_sq = ()

    while True:
        for e in p.event.get():
            if e.type == p.QUIT:
                return False
            if e.type == p.KEYDOWN:
                if e.key == p.K_ESCAPE:
                    return True
                if e.key == p.K_z:
                    gs.undo_move()
                    gs.undo_move()
                    valid_moves = gs.get_valid_moves()
                    move_made = False
                    selected_sq = ()
                if e.key == p.K_r:
                    gs = CheckersEngine.GameState()
                    valid_moves = gs.get_valid_moves()
                    move_made = False
                    selected_sq = ()

            elif e.type == p.MOUSEBUTTONDOWN:
                if not gs.white_to_move:
                    continue
                result = resolve_game_result(gs, valid_moves)
                if result is not None:
                    continue

                location = p.mouse.get_pos()
                if location[0] >= BOARD_SIZE or location[1] >= BOARD_SIZE:
                    continue
                col = location[0] // SQ_SIZE
                row = location[1] // SQ_SIZE
                piece_color = gs.board[row][col][0]
                is_white_turn = gs.white_to_move
                if selected_sq == ():
                    if gs.board[row][col] != "--" and piece_color == "w" and is_white_turn:
                        selected_sq = (row, col)
                elif (
                    selected_sq == (row, col)
                    or gs.board[row][col] != "--"
                    and ((piece_color == "w" and is_white_turn) or (piece_color == "b" and not is_white_turn))
                ):
                    selected_sq = (row, col) if selected_sq != (row, col) else ()
                else:
                    for m in valid_moves:
                        if (
                            m.start_row == selected_sq[0]
                            and m.start_col == selected_sq[1]
                            and m.end_row == row
                            and m.end_col == col
                        ):
                            gs.make_move(m)
                            move_made = True
                            break
                    selected_sq = ()

        if move_made:
            valid_moves = gs.get_valid_moves()
            move_made = False

        result = resolve_game_result(gs, valid_moves)
        game_over = result is not None
        if not game_over and not gs.white_to_move:
            ai_move = agent.select_action(gs, valid_moves, training=False)
            if ai_move is not None:
                gs.make_move(ai_move)
                valid_moves = gs.get_valid_moves()
                move_made = False
            else:
                valid_moves = gs.get_valid_moves()
                result = resolve_game_result(gs, valid_moves)
                game_over = result is not None

        draw_GameState(background, gs, valid_moves, selected_sq)
        screen.fill(p.Color("white"))
        screen.blit(background, (0, 0))
        if game_over:
            draw_text(screen, f"{format_result_text(result)} (ESC - меню, R - заново)")

        clock.tick(MAX_FPS)
        p.display.flip()


def draw_agent_vs_minimax_status(screen, gs, result, half_moves):
    panel_rect = p.Rect(BOARD_SIZE, 0, PANEL_WIDTH, HEIGHT)
    p.draw.rect(screen, p.Color("white"), panel_rect)
    p.draw.rect(screen, p.Color("gray70"), panel_rect, 1)

    status_font = p.font.SysFont("Helvetica", 24, True, False)
    current_turn = "Minimax" if gs.white_to_move else "Q-agent"
    lines = [
        "Агент vs Minimax",
        "Белые: Minimax",
        "Черные: Q-agent",
        f"Глубина Minimax: {AGENT_VS_MINIMAX_DEPTH}",
        f"Полуходов: {half_moves}",
    ]

    if result is None:
        lines.append(f"Ход: {current_turn}")
    else:
        lines.append(format_result_text(result))

    lines.extend([
        "ESC - меню",
        "R - заново",
    ])

    for index, line in enumerate(lines):
        line_surface = status_font.render(line, True, p.Color("black"))
        screen.blit(line_surface, (BOARD_SIZE + 12, 12 + index * 34))


def run_agent_vs_minimax(screen, clock, background, agent):
    gs = CheckersEngine.GameState()
    valid_moves = gs.get_valid_moves()
    half_moves = 0
    result = None
    last_move_ticks = 0

    while True:
        for e in p.event.get():
            if e.type == p.QUIT:
                return False
            if e.type == p.KEYDOWN:
                if e.key == p.K_ESCAPE:
                    return True
                if e.key == p.K_r:
                    gs = CheckersEngine.GameState()
                    valid_moves = gs.get_valid_moves()
                    half_moves = 0
                    result = None
                    last_move_ticks = 0

        if result is None:
            result = resolve_game_result(gs, valid_moves)
            if result is None and half_moves >= AGENT_VS_MINIMAX_MAX_HALF_MOVES:
                result = "draw"

        current_ticks = p.time.get_ticks()
        if (
            result is None
            and current_ticks - last_move_ticks >= AGENT_VS_MINIMAX_MOVE_DELAY_MS
        ):
            if gs.white_to_move:
                selected_move = rl_trainer.choose_minimax_move(gs, AGENT_VS_MINIMAX_DEPTH)
            else:
                selected_move = agent.select_action(gs, valid_moves, training=False)

            if selected_move is None:
                result = resolve_game_result(gs, valid_moves)
            else:
                gs.make_move(selected_move)
                half_moves += 1
                valid_moves = gs.get_valid_moves()
                result = resolve_game_result(gs, valid_moves)
                if result is None and half_moves >= AGENT_VS_MINIMAX_MAX_HALF_MOVES:
                    result = "draw"
                last_move_ticks = current_ticks

        draw_GameState(background, gs, valid_moves, ())
        screen.fill(p.Color("white"))
        screen.blit(background, (0, 0))
        draw_agent_vs_minimax_status(screen, gs, result, half_moves)

        clock.tick(MAX_FPS)
        p.display.flip()


def draw_training_status(screen, info):
    panel_rect = p.Rect(BOARD_SIZE, 0, PANEL_WIDTH, HEIGHT)
    p.draw.rect(screen, p.Color("white"), panel_rect)
    p.draw.rect(screen, p.Color("gray70"), panel_rect, 1)

    status_font = p.font.SysFont("Helvetica", 24, True, False)
    lines = [
        f"Эпизод: {info['episode']}/{info['episodes_total']}",
        f"Полуходов: {info['half_moves']}",
        f"Epsilon: {info['epsilon']:.3f}",
        (
            "W/L/D: "
            f"{info['stats']['black_wins']}/"
            f"{info['stats']['white_wins']}/"
            f"{info['stats']['draws']}"
        ),
        "ESC - остановить",
        "обучение",
    ]

    for index, line in enumerate(lines):
        line_surface = status_font.render(line, True, p.Color("black"))
        screen.blit(line_surface, (BOARD_SIZE + 12, 12 + index * 34))


def run_training_mode(
    screen,
    clock,
    background,
    learning_agent,
    opponent_type,
    opponent_agent,
    training_preset,
):
    learning_agent.set_hyperparameters(
        training_preset["learning_rate"],
        training_preset["discount_factor"],
        training_preset["epsilon"],
        training_preset["epsilon_decay"],
        training_preset["min_epsilon"],
    )

    config = rl_trainer.TrainingConfig(
        episodes=training_preset["episodes"],
        minimax_depth=training_preset["minimax_depth"],
        max_half_moves=training_preset["max_half_moves"],
    )

    ui_state = {"requested_stop": False, "quit": False}

    def progress_callback(game_state, info):
        for event in p.event.get():
            if event.type == p.QUIT:
                ui_state["quit"] = True
                return True
            if event.type == p.KEYDOWN and event.key == p.K_ESCAPE:
                ui_state["requested_stop"] = True
                return True

        valid_moves = game_state.get_valid_moves()
        draw_GameState(background, game_state, valid_moves, ())
        screen.fill(p.Color("white"))
        screen.blit(background, (0, 0))
        draw_training_status(screen, info)
        p.display.flip()
        clock.tick(TRAINING_FPS)
        return False

    stats = rl_trainer.train_q_learning_agent(
        learning_agent=learning_agent,
        config=config,
        opponent_type=opponent_type,
        opponent_agent=opponent_agent,
        progress_callback=progress_callback,
    )

    if ui_state["quit"]:
        return False

    checkpoint_path = rl_checkpoint.build_checkpoint_path(ensure_checkpoint_dir(), prefix="q_agent")
    metadata = {
        "preset": training_preset["name"],
        "opponent_type": opponent_type,
        "episodes_completed": stats["episodes_completed"],
        "black_wins": stats["black_wins"],
        "white_wins": stats["white_wins"],
        "draws": stats["draws"],
    }
    rl_checkpoint.save_checkpoint(checkpoint_path, learning_agent, metadata=metadata)

    summary_lines = [
        f"Эпизодов выполнено: {stats['episodes_completed']}",
        f"W/L/D: {stats['black_wins']}/{stats['white_wins']}/{stats['draws']}",
        f"Сохранено: {os.path.basename(checkpoint_path)}",
    ]
    if stats["stopped_early"] or ui_state["requested_stop"]:
        summary_lines.insert(0, "Обучение остановлено пользователем.")

    keep_running = show_message(screen, clock, "Обучение завершено", summary_lines)
    return keep_running

def highlight_square(background, gs, valid_moves, selected_sq):
    if selected_sq != ():
        r, c = selected_sq
        if gs.board[r][c][0] == ("w" if gs.white_to_move else "b"):
            s = p.Surface((SQ_SIZE, SQ_SIZE))
            s.set_alpha(100)
            s.fill(p.Color("blue"))
            background.blit(s, (c*SQ_SIZE, r*SQ_SIZE))
            s.fill(p.Color("yellow"))
            for move in valid_moves:
                if move.start_row == r and move.start_col == c:
                    background.blit(s, (move.end_col*SQ_SIZE, move.end_row*SQ_SIZE))


'''
Модуль графики
'''
def draw_GameState(background, gs, valid_moves, selected_sq):
    draw_board(background)
    highlight_square(background, gs, valid_moves, selected_sq)
    draw_pieces(background, gs.board)

def draw_board(background):
    for r in range(DIMENSION):
        for c in range(DIMENSION):
            if (r+c)%2 == 0:
                p.draw.rect(background, "white", (r*SQ_SIZE, c*SQ_SIZE, SQ_SIZE, SQ_SIZE))
            else:
                p.draw.rect(background, "gray", (r*SQ_SIZE, c*SQ_SIZE, SQ_SIZE, SQ_SIZE))

def draw_pieces(background, board):
    for r in range(DIMENSION):
        for c in range(DIMENSION):
            piece = board[r][c]
            if piece != "--":
                img_rect = IMAGES[piece].get_rect()
                img_rect.center = (c*SQ_SIZE + SQ_SIZE//2, r*SQ_SIZE + SQ_SIZE//2)
                background.blit(IMAGES[piece], img_rect)

def draw_text(screen, text):
    font = p.font.SysFont("Helvetica", 32, True, False)
    text_object = font.render(text, 0, p.Color("Gray"))
    text_location = p.Rect(0, 0, WIDTH, HEIGHT).move(WIDTH/2 - text_object.get_width()/2, HEIGHT/2 - text_object.get_height()/2)
    screen.blit(text_object, text_location)
    text_object = font.render(text, 0, p.Color("Black"))
    screen.blit(text_object, text_location.move(2, 2))

if __name__ == "__main__":
    main()
