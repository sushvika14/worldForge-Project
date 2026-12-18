
import torch
import torch.nn as nn


class ActionModel(nn.Module):
    """
    Converts encoded keyboard actions into learned action embeddings.
    Input:  (batch_size, 4)
    Output: (batch_size, 16)
    """

    def __init__(self, input_dim=4, embedding_dim=16):
        super().__init__()

        self.embedding = nn.Sequential(
            nn.Linear(input_dim, 32),
            nn.ReLU(),
            nn.Linear(32, embedding_dim)
        )

    def forward(self, action):
        if action.ndim != 2 or action.shape[1] != 4:
            raise ValueError(
                "Expected action tensor with shape (batch_size, 4)"
            )

        return self.embedding(action.float())


if __name__ == "__main__":
    from action_encoder import encode_action_batch

    model = ActionModel()

    actions = encode_action_batch(["W", "A", "S", "D"])

    embeddings = model(actions)

    print("Input shape:", actions.shape)
    print("Embedding shape:", embeddings.shape)
    print("Embedding dtype:", embeddings.dtype)
    print("Action embedding test completed!")
