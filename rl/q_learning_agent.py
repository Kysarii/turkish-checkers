import random


def build_state_key(game_state):
    board_key = tuple(tuple(str(cell) for cell in row) for row in game_state.board)
    return board_key, bool(game_state.white_to_move)


def build_action_key(move):
    if hasattr(move, "to_action_key"):
        return move.to_action_key()

    captured = tuple((captured_r, captured_c, piece) for captured_r, captured_c, piece in move.captured)
    return move.start_row, move.start_col, move.end_row, move.end_col, captured


class QLearningAgent:
    def __init__(
        self,
        learning_rate=0.2,
        discount_factor=0.95,
        epsilon=1.0,
        epsilon_decay=0.995,
        min_epsilon=0.05,
        random_seed=None,
        q_table=None,
    ):
        self.alpha = float(learning_rate)
        self.gamma = float(discount_factor)
        self.epsilon = float(epsilon)
        self.epsilon_decay = float(epsilon_decay)
        self.min_epsilon = float(min_epsilon)
        self._random = random.Random(random_seed)
        self.q_table = q_table if q_table is not None else {}

    def _state_values(self, state_key):
        if state_key not in self.q_table:
            self.q_table[state_key] = {}
        return self.q_table[state_key]

    def get_q_value(self, state_key, action_key):
        return self.q_table.get(state_key, {}).get(action_key, 0.0)

    def _best_actions(self, state_key, valid_moves):
        best_actions = []
        best_value = float("-inf")
        for move in valid_moves:
            action_key = build_action_key(move)
            q_value = self.get_q_value(state_key, action_key)
            if q_value > best_value:
                best_value = q_value
                best_actions = [move]
            elif q_value == best_value:
                best_actions.append(move)
        return best_actions

    def select_action(self, game_state, valid_moves, training=True):
        if not valid_moves:
            return None

        state_key = build_state_key(game_state)
        if training and self._random.random() < self.epsilon:
            return self._random.choice(valid_moves)

        best_actions = self._best_actions(state_key, valid_moves)
        if not best_actions:
            return self._random.choice(valid_moves)
        return self._random.choice(best_actions)

    def update_q_value(self, state_key, action_move, reward, next_state_key, next_valid_moves, done):
        action_key = build_action_key(action_move)
        state_values = self._state_values(state_key)
        current_q = state_values.get(action_key, 0.0)

        future_q = 0.0
        if not done and next_state_key is not None and next_valid_moves:
            future_q = max(
                self.get_q_value(next_state_key, build_action_key(next_move))
                for next_move in next_valid_moves
            )

        target = reward + self.gamma * future_q
        updated_q = current_q + self.alpha * (target - current_q)
        state_values[action_key] = updated_q

    def decay_epsilon(self):
        self.epsilon = max(self.min_epsilon, self.epsilon * self.epsilon_decay)
        return self.epsilon

    def set_hyperparameters(self, learning_rate, discount_factor, epsilon, epsilon_decay, min_epsilon):
        self.alpha = float(learning_rate)
        self.gamma = float(discount_factor)
        self.epsilon = float(epsilon)
        self.epsilon_decay = float(epsilon_decay)
        self.min_epsilon = float(min_epsilon)

    def table_size(self):
        action_entries = sum(len(actions) for actions in self.q_table.values())
        return {"states": len(self.q_table), "actions": action_entries}

    def export_state(self):
        return {
            "alpha": self.alpha,
            "gamma": self.gamma,
            "epsilon": self.epsilon,
            "epsilon_decay": self.epsilon_decay,
            "min_epsilon": self.min_epsilon,
            "q_table": self.q_table,
        }

    @classmethod
    def from_state(cls, state_data):
        return cls(
            learning_rate=state_data.get("alpha", 0.2),
            discount_factor=state_data.get("gamma", 0.95),
            epsilon=state_data.get("epsilon", 1.0),
            epsilon_decay=state_data.get("epsilon_decay", 0.995),
            min_epsilon=state_data.get("min_epsilon", 0.05),
            q_table=state_data.get("q_table", {}),
        )
