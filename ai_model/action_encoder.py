
import torch

# WorldForge action representation
ACTION_MAP = {
    "W": [1.0, 0.0, 0.0, 0.0],  # Forward
    "A": [0.0, 1.0, 0.0, 0.0],  # Left
    "S": [0.0, 0.0, 1.0, 0.0],  # Backward
    "D": [0.0, 0.0, 0.0, 1.0]   # Right
}

ACTION_NAMES = {
    "W": "Forward",
    "A": "Left",
    "S": "Backward",
    "D": "Right"
}


def encode_action(action):
    """Convert a keyboard action into a one-hot vector."""
    if not isinstance(action, str):
        raise TypeError("Action must be a string.")

    action = action.strip().upper()

    if action not in ACTION_MAP:
        raise ValueError(f"Invalid action: {action}. Use W, A, S or D.")

    return torch.tensor(ACTION_MAP[action], dtype=torch.float32)


def encode_action_batch(actions):
    """Convert multiple keyboard actions into a batch tensor."""
    if not actions:
        raise ValueError("Action batch cannot be empty.")

    return torch.stack([encode_action(action) for action in actions])


if __name__ == "__main__":
    for key in ACTION_MAP:
        encoded = encode_action(key)
        print(f"{key} - {ACTION_NAMES[key]}: {encoded.tolist()}")

    batch = encode_action_batch(["W", "A", "S", "D"])

    print("\nBatch shape:", batch.shape)
    print("Data type:", batch.dtype)
    print("Action encoding test completed!")
