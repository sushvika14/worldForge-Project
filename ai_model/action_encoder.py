# WorldForge - Action Encoder

action_map = {
    "W": [1, 0, 0, 0],  # Forward
    "A": [0, 1, 0, 0],  # Left
    "S": [0, 0, 1, 0],  # Backward
    "D": [0, 0, 0, 1]   # Right
}

def encode_action(action):
    action = action.upper()

    if action in action_map:
        return action_map[action]
    else:
        return "Invalid action"


# Testing
print("W:", encode_action("W"))
print("A:", encode_action("A"))
print("S:", encode_action("S"))
print("D:", encode_action("D"))
print("Invalid:", encode_action("X"))