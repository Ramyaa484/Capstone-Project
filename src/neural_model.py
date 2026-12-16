import torch
from torch import nn


class CancellationMLP(nn.Module):

    def __init__(self, input_dim):
        super().__init__()

        self.network = nn.Sequential(
            nn.Linear(input_dim, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),

            nn.Linear(64, 32),
            nn.BatchNorm1d(32),
            nn.ReLU(),

            nn.Linear(32, 1)
        )

        # He (Kaiming) initialisation
        for layer in self.modules():
            if isinstance(layer, nn.Linear):
                nn.init.kaiming_normal_(
                    layer.weight,
                    mode="fan_in",
                    nonlinearity="relu"
                )

                nn.init.zeros_(layer.bias)

    def forward(self, x):
        return self.network(x).squeeze(-1)

def calculate_parameter_count(input_dim):

    linear_parameters = (
        input_dim * 64 + 64
        + 64 * 32 + 32
        + 32 * 1 + 1
    )

    batchnorm_parameters = (
        2 * 64 + 2 * 32
    )

    return linear_parameters + batchnorm_parameters