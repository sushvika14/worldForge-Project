import torch
import torch.nn as nn


class WorldModel(nn.Module):

    def __init__(self):
        super().__init__()

        # Process the warehouse image
        self.image_encoder = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(16, 32, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
            nn.Flatten()
        )

        # Combine image features and action
        self.combined = nn.Sequential(
            nn.Linear(32 * 32 * 32 + 4, 128),
            nn.ReLU(),
            nn.Linear(128, 3 * 128 * 128),
            nn.Sigmoid()
        )

    def forward(self, image, action):

        image_features = self.image_encoder(image)

        combined_input = torch.cat(
            (image_features, action), dim=1
        )

        prediction = self.combined(combined_input)

        prediction = prediction.view(-1, 3, 128, 128)

        return prediction


# Test the model
model = WorldModel()

image = torch.rand(1, 3, 128, 128)
action = torch.tensor([[1.0, 0.0, 0.0, 0.0]])

output = model(image, action)

print("Input Image Shape:", image.shape)
print("Input Action Shape:", action.shape)
print("Predicted Frame Shape:", output.shape)