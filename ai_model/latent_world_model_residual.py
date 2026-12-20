
import torch
import torch.nn as nn


class ResidualLatentWorldModel(nn.Module):

    def __init__(self, latent_dim=128, action_dim=4, hidden_dim=256):
        super().__init__()

        self.action_encoder = nn.Sequential(
            nn.Linear(action_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 64),
            nn.ReLU()
        )

        self.transition_model = nn.Sequential(
            nn.Linear(latent_dim + 64, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, latent_dim)
        )

    def forward(self, current_latent, action):

        action_embedding = self.action_encoder(action.float())

        combined = torch.cat(
            [current_latent, action_embedding],
            dim=1
        )

        latent_change = self.transition_model(combined)

        predicted_next_latent = current_latent + latent_change

        return predicted_next_latent
