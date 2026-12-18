
import torch
import torch.nn as nn

from action_model import ActionModel


class WorldModel(nn.Module):

    def __init__(self, embedding_dim=16):
        super().__init__()

        self.action_model = ActionModel(
            input_dim=4,
            embedding_dim=embedding_dim
        )

        # 3 RGB image channels + 16 action embedding channels
        self.encoder = nn.Sequential(
            nn.Conv2d(3 + embedding_dim, 32, 3, stride=2, padding=1),
            nn.ReLU(inplace=True),

            nn.Conv2d(32, 64, 3, stride=2, padding=1),
            nn.ReLU(inplace=True),

            nn.Conv2d(64, 128, 3, padding=1),
            nn.ReLU(inplace=True)
        )

        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(128, 64, 4, stride=2, padding=1),
            nn.ReLU(inplace=True),

            nn.ConvTranspose2d(64, 32, 4, stride=2, padding=1),
            nn.ReLU(inplace=True),

            nn.Conv2d(32, 3, 3, padding=1),
            nn.Sigmoid()
        )

    def forward(self, image, action):

        if image.ndim != 4 or image.shape[1] != 3:
            raise ValueError("Image must have shape (B, 3, H, W)")

        if action.ndim != 2 or action.shape != (image.shape[0], 4):
            raise ValueError("Action must have shape (B, 4)")

        if image.shape[2] % 4 != 0 or image.shape[3] % 4 != 0:
            raise ValueError("Image height and width must be divisible by 4")

        # Convert action into learned embedding
        action_embedding = self.action_model(action)

        # Expand embedding into spatial feature maps
        batch_size, _, height, width = image.shape

        action_map = action_embedding[:, :, None, None]
        action_map = action_map.expand(-1, -1, height, width)

        # Combine image and action information
        combined_input = torch.cat(
            [image, action_map], dim=1
        )

        features = self.encoder(combined_input)
        prediction = self.decoder(features)

        return prediction


if __name__ == "__main__":

    model = WorldModel()
    model.eval()

    image = torch.rand(4, 3, 64, 64)

    actions = torch.tensor([
        [1., 0., 0., 0.],
        [0., 1., 0., 0.],
        [0., 0., 1., 0.],
        [0., 0., 0., 1.]
    ])

    with torch.no_grad():
        output = model(image, actions)

    print("Input image shape:", image.shape)
    print("Input action shape:", actions.shape)
    print("Predicted frame shape:", output.shape)
    print("Output range:", output.min().item(), output.max().item())
    print("World Model integration test passed!")
