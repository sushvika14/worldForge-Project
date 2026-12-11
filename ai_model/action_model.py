import torch
import torch.nn as nn

# Define a simple neural network
class ActionModel(nn.Module):

    def __init__(self):
        super().__init__()

        self.network = nn.Sequential(
            nn.Linear(4, 8),
            nn.ReLU(),
            nn.Linear(8, 4)
        )

    def forward(self, x):
        return self.network(x)


# Create the model
model = ActionModel()

# Example: W action
action = torch.tensor([[1.0, 0.0, 0.0, 0.0]])

# Get model output
output = model(action)

print("Input Action:", action)
print("Model Output:", output)