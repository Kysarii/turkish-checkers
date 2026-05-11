import os
import pickle
from datetime import datetime

import rl.q_learning_agent as q_learning_agent

CHECKPOINT_VERSION = 1


def build_checkpoint_path(checkpoint_dir, prefix="q_agent"):
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    return os.path.join(checkpoint_dir, f"{prefix}_{timestamp}.pkl")


def list_checkpoints(checkpoint_dir):
    if not os.path.isdir(checkpoint_dir):
        return []

    checkpoint_paths = []
    for file_name in os.listdir(checkpoint_dir):
        if file_name.endswith(".pkl"):
            checkpoint_paths.append(os.path.join(checkpoint_dir, file_name))

    checkpoint_paths.sort(key=os.path.getmtime, reverse=True)
    return checkpoint_paths


def save_checkpoint(path, agent, metadata=None):
    target_dir = os.path.dirname(path)
    if target_dir:
        os.makedirs(target_dir, exist_ok=True)

    payload = {
        "version": CHECKPOINT_VERSION,
        "saved_at": datetime.now().isoformat(timespec="seconds"),
        "agent_state": agent.export_state(),
        "metadata": metadata or {},
    }

    with open(path, "wb") as checkpoint_file:
        pickle.dump(payload, checkpoint_file)

    return path


def load_checkpoint(path):
    with open(path, "rb") as checkpoint_file:
        payload = pickle.load(checkpoint_file)

    if not isinstance(payload, dict) or "agent_state" not in payload:
        raise ValueError("Некорректный формат checkpoint-файла.")

    agent = q_learning_agent.QLearningAgent.from_state(payload["agent_state"])
    metadata = payload.get("metadata", {})
    metadata["version"] = payload.get("version", CHECKPOINT_VERSION)
    metadata["saved_at"] = payload.get("saved_at")
    return agent, metadata
