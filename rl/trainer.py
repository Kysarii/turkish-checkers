from copy import deepcopy
import random

import CheckersEngine
import minimax.algorithm as minimax_algorithm
import rl.q_learning_agent as q_learning_agent


POSITION_REWARD_WEIGHT = 0.05
POSITION_REWARD_LIMIT = 0.25
QUEEN_REWARD_WEIGHT = 0.75
PROMOTION_REWARD_WEIGHT = 0.10


class TrainingConfig:
    def __init__(self, episodes=300, minimax_depth=2, max_half_moves=250):
        self.episodes = episodes
        self.minimax_depth = minimax_depth
        self.max_half_moves = max_half_moves


def determine_winner(game_state):
    if game_state.is_draw():
        return "draw"

    if game_state.winner() is None:
        return None

    if game_state.black_pieces == 0:
        return "white"
    if game_state.white_pieces == 0:
        return "black"

    return "black" if game_state.white_to_move else "white"


def reward_for_black(result):
    if result == "black":
        return 1.0
    if result == "white":
        return -1.0
    return 0.0


def clamp_reward(value, min_value, max_value):
    return max(min_value, min(max_value, value))


def evaluate_position_for_black(game_state):
    score = game_state.black_pieces - game_state.white_pieces
    score += QUEEN_REWARD_WEIGHT * (game_state.black_queen - game_state.white_queen)

    promotion_score = 0.0
    for r in range(len(game_state.board)):
        for c in range(len(game_state.board[r])):
            piece = game_state.board[r][c]
            if piece == "bp":
                promotion_score += r / 7
            elif piece == "wp":
                promotion_score -= (7 - r) / 7

    return score + PROMOTION_REWARD_WEIGHT * promotion_score


def choose_minimax_move(game_state, depth):
    valid_moves = game_state.get_valid_moves()
    if not valid_moves:
        return None

    maximizing = not game_state.white_to_move
    best_score = float("-inf") if maximizing else float("inf")
    best_moves = []

    next_depth = max(0, depth - 1)
    for move in valid_moves:
        temp_state = deepcopy(game_state)
        temp_state.make_move(move)
        score, _ = minimax_algorithm.minimax(temp_state, next_depth, not temp_state.white_to_move)

        if maximizing:
            if score > best_score:
                best_score = score
                best_moves = [move]
            elif score == best_score:
                best_moves.append(move)
        else:
            if score < best_score:
                best_score = score
                best_moves = [move]
            elif score == best_score:
                best_moves.append(move)

    if not best_moves:
        return random.choice(valid_moves)
    return random.choice(best_moves)


def choose_opponent_move(game_state, opponent_type, minimax_depth=2, opponent_agent=None):
    valid_moves = game_state.get_valid_moves()
    if not valid_moves:
        return None

    if opponent_type == "minimax":
        return choose_minimax_move(game_state, minimax_depth)

    if opponent_type == "checkpoint":
        if opponent_agent is None:
            raise ValueError("Для opponent_type='checkpoint' требуется opponent_agent.")
        return opponent_agent.select_action(game_state, valid_moves, training=False)

    raise ValueError(f"Неизвестный тип оппонента: {opponent_type}")


def train_q_learning_agent(
    learning_agent,
    config,
    opponent_type="minimax",
    opponent_agent=None,
    progress_callback=None,
):
    stats = {
        "episodes_requested": config.episodes,
        "episodes_completed": 0,
        "black_wins": 0,
        "white_wins": 0,
        "draws": 0,
        "stopped_early": False,
    }

    for episode_index in range(1, config.episodes + 1):
        game_state = CheckersEngine.GameState()
        half_moves = 0
        episode_result = None

        while episode_result is None and half_moves < config.max_half_moves:
            if game_state.white_to_move:
                opponent_move = choose_opponent_move(
                    game_state,
                    opponent_type=opponent_type,
                    minimax_depth=config.minimax_depth,
                    opponent_agent=opponent_agent,
                )
                if opponent_move is None:
                    episode_result = determine_winner(game_state) or "black"
                    break

                game_state.make_move(opponent_move)
                half_moves += 1
                episode_result = determine_winner(game_state)

                if progress_callback:
                    should_stop = progress_callback(
                        game_state,
                        {
                            "mode": "step",
                            "episode": episode_index,
                            "episodes_total": config.episodes,
                            "half_moves": half_moves,
                            "epsilon": learning_agent.epsilon,
                            "result": episode_result,
                            "stats": stats.copy(),
                        },
                    )
                    if should_stop:
                        stats["stopped_early"] = True
                        return stats

                continue

            valid_moves = game_state.get_valid_moves()
            if not valid_moves:
                episode_result = determine_winner(game_state) or "white"
                break

            state_key = q_learning_agent.build_state_key(game_state)
            before_score = evaluate_position_for_black(game_state)
            selected_move = learning_agent.select_action(game_state, valid_moves, training=True)
            game_state.make_move(selected_move)
            half_moves += 1
            episode_result = determine_winner(game_state)

            done = episode_result is not None
            reward = 0.0
            next_state_key = None
            next_valid_moves = []

            if not done:
                opponent_move = choose_opponent_move(
                    game_state,
                    opponent_type=opponent_type,
                    minimax_depth=config.minimax_depth,
                    opponent_agent=opponent_agent,
                )
                if opponent_move is not None:
                    game_state.make_move(opponent_move)
                    half_moves += 1

                episode_result = determine_winner(game_state)
                done = episode_result is not None

            after_score = evaluate_position_for_black(game_state)
            position_reward = clamp_reward(
                POSITION_REWARD_WEIGHT * (after_score - before_score),
                -POSITION_REWARD_LIMIT,
                POSITION_REWARD_LIMIT,
            )

            if done:
                reward = reward_for_black(episode_result) + position_reward
            else:
                reward = position_reward
                next_state_key = q_learning_agent.build_state_key(game_state)
                next_valid_moves = game_state.get_valid_moves()

            learning_agent.update_q_value(
                state_key=state_key,
                action_move=selected_move,
                reward=reward,
                next_state_key=next_state_key,
                next_valid_moves=next_valid_moves,
                done=done,
            )

            if progress_callback:
                should_stop = progress_callback(
                    game_state,
                    {
                        "mode": "step",
                        "episode": episode_index,
                        "episodes_total": config.episodes,
                        "half_moves": half_moves,
                        "epsilon": learning_agent.epsilon,
                        "result": episode_result,
                        "stats": stats.copy(),
                    },
                )
                if should_stop:
                    stats["stopped_early"] = True
                    return stats

        if episode_result is None:
            episode_result = "draw"

        if episode_result == "black":
            stats["black_wins"] += 1
        elif episode_result == "white":
            stats["white_wins"] += 1
        else:
            stats["draws"] += 1

        learning_agent.decay_epsilon()
        stats["episodes_completed"] = episode_index

        if progress_callback:
            should_stop = progress_callback(
                game_state,
                {
                    "mode": "episode_end",
                    "episode": episode_index,
                    "episodes_total": config.episodes,
                    "half_moves": half_moves,
                    "epsilon": learning_agent.epsilon,
                    "result": episode_result,
                    "stats": stats.copy(),
                },
            )
            if should_stop:
                stats["stopped_early"] = True
                return stats

    return stats
