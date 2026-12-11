import torch
import torch.nn as nn
import torch.optim as optim

from action_model import ActionModel

# Create the model
model = ActionModel()

# Training input: W, A, S, D
inputs = torch.tensor([
    [1.0, 0.0, 0.0, 0.0],
    [0.0, 1.0, 0.0, 0.0],
    [0.0, 0.0, 1.0, 0.0],
    [0.0, 0.0, 0.0, 1.0]
])

# Expected outputs (same action vectors)
targets = inputs.clone()

# Loss function and optimizer
criterion = nn.MSELoss()
optimizer = optim.Adam(model.parameters(), lr=0.01)

# Train the model
for epoch in range(200):

    predictions = model(inputs)

    loss = criterion(predictions, targets)

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    if (epoch + 1) % 50 == 0:
        print(f"Epoch {epoch + 1}, Loss: {loss.item():.4f}")

# Test the trained model
test_input = torch.tensor([[1.0, 0.0, 0.0, 0.0]])

with torch.no_grad():
    result = model(test_input)

print("\nW Action Prediction:", result)