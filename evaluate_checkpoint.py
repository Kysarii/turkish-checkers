import argparse
import os
import random
import time

import CheckersEngine
import rl.checkpoint as checkpoint
import rl.trainer as trainer


def latest_checkpoint(checkpoint_dir):
    checkpoint_paths = [
        os.path.join(checkpoint_dir, file_name)
        for file_name in os.listdir(checkpoint_dir)
        if file_name.endswith(".pkl")
    ]
    if not checkpoint_paths:
        raise FileNotFoundError(f"No .pkl checkpoints found in {checkpoint_dir}")
    return max(checkpoint_paths, key=os.path.getmtime)


def resolve_result(game_state, valid_moves):
    if game_state.is_draw():
        return "draw"
    if game_state.black_pieces == 0:
        return "white"
    if game_state.white_pieces == 0:
        return "black"
    if len(valid_moves) == 0:
        return "black" if game_state.white_to_move else "white"
    return None


def play_game(agent, minimax_depth, seed, max_half_moves):
    random.seed(seed)
    agent._random.seed(seed)

    game_state = CheckersEngine.GameState()
    valid_moves = game_state.get_valid_moves()
    half_moves = 0
    result = None

    while result is None and half_moves < max_half_moves:
        if game_state.white_to_move:
            selected_move = trainer.choose_minimax_move(game_state, minimax_depth)
        else:
            selected_move = agent.select_action(game_state, valid_moves, training=False)

        if selected_move is None:
            result = resolve_result(game_state, valid_moves) or "draw"
            break

        game_state.make_move(selected_move)
        half_moves += 1
        valid_moves = game_state.get_valid_moves()
        result = resolve_result(game_state, valid_moves)

    return result or "draw", half_moves


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate a Q-learning checkpoint as black against white Minimax."
    )
    parser.add_argument(
        "checkpoint",
        nargs="?",
        help="Path to a .pkl checkpoint. Defaults to the latest file in checkpoints/.",
    )
    parser.add_argument("--depth", type=int, default=2, help="Minimax depth.")
    parser.add_argument("--games", type=int, default=10, help="Number of games.")
    parser.add_argument("--seed", type=int, default=5055, help="Base random seed.")
    parser.add_argument(
        "--max-half-moves",
        type=int,
        default=300,
        help="Draw limit per game.",
    )
    args = parser.parse_args()

    checkpoint_path = args.checkpoint or latest_checkpoint("checkpoints")
    agent, metadata = checkpoint.load_checkpoint(checkpoint_path)

    stats = {"black": 0, "white": 0, "draw": 0}
    half_moves_total = 0
    sequence = []
    started = time.time()

    for game_index in range(args.games):
        result, half_moves = play_game(
            agent,
            minimax_depth=args.depth,
            seed=args.seed + game_index,
            max_half_moves=args.max_half_moves,
        )
        stats[result] += 1
        half_moves_total += half_moves
        sequence.append(result[0].upper())

    print(f"checkpoint={checkpoint_path}")
    print(f"saved_at={metadata.get('saved_at')}")
    print(f"preset={metadata.get('preset')}")
    print(f"opponent_type={metadata.get('opponent_type')}")
    print(f"episodes_completed={metadata.get('episodes_completed')}")
    print(f"training_WLD={metadata.get('black_wins')}/{metadata.get('white_wins')}/{metadata.get('draws')}")
    print(f"depth={args.depth}")
    print(f"games={args.games}")
    print(f"black_wins={stats['black']}")
    print(f"white_wins={stats['white']}")
    print(f"draws={stats['draw']}")
    print(f"avg_half_moves={half_moves_total / args.games:.1f}")
    print(f"seconds={time.time() - started:.1f}")
    print("sequence=" + "".join(sequence))


if __name__ == "__main__":
    main()
