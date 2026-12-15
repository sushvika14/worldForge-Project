
import torch
import torch.nn as nn


class WorldModel(nn.Module):

    def __init__(self):
        super().__init__()

        # Image + 4 action channels
        self.encoder = nn.Sequential(
            nn.Conv2d(7, 32, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),

            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),

            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.ReLU()
        )

        # Decode features into the predicted frame
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(
                128, 64, kernel_size=4, stride=2, padding=1
            ),
            nn.ReLU(),

            nn.ConvTranspose2d(
                64, 32, kernel_size=4, stride=2, padding=1
            ),
            nn.ReLU(),

            nn.Conv2d(32, 3, kernel_size=3, padding=1),
            nn.Sigmoid()
        )

    def forward(self, image, action):

        batch_size, _, height, width = image.shape

        # Convert action into spatial feature maps
        action_map = action.view(batch_size, 4, 1, 1)

        action_map = action_map.expand(
            -1, -1, height, width
        )

        # Combine image and action
        combined_input = torch.cat(
            (image, action_map), dim=1
        )

        # Encode and decode
        features = self.encoder(combined_input)

        prediction = self.decoder(features)

        return prediction



if __name__ == "__main__":
    model = WorldModel()
    model.eval()

    image = torch.rand(1, 3, 128, 128)

    actions = {
        "W - Forward": [1., 0., 0., 0.],
        "A - Left":    [0., 1., 0., 0.],
        "S - Backward":[0., 0., 1., 0.],
        "D - Right":   [0., 0., 0., 1.]
    }

    predictions = {}

    with torch.no_grad():
        for name, values in actions.items():
            action = torch.tensor([values])
            output = model(image, action)

            predictions[name] = output

            print(f"\nAction: {name}")
            print("Output Shape:", output.shape)
            print("Minimum:", output.min().item())
            print("Maximum:", output.max().item())
            print("Mean:", output.mean().item())

    print("\nAction Consistency Test Completed!")

