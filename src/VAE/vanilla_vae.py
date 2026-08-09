import torch
from torch import nn
from src.VAE.types_ import *
from src.VAE.base import BaseVAE


class VanillaVAE(BaseVAE):
    def __init__(self,
                 dim_x: int,  # dimension of input
                 dim_z: int,  # dimension of hidden variable
                 hidden_dims: List = None) -> None:
        super(VanillaVAE, self).__init__()

        self.dim_z = dim_z

        if hidden_dims is None:
            hidden_dims = [32, 64, 128, 256, 512]

        # Build Encoder
        modules = []
        for i in range(len(hidden_dims)):
            if i == 0:
                modules.append(
                    nn.Sequential(
                        nn.Linear(dim_x, hidden_dims[i]),
                        nn.BatchNorm1d(hidden_dims[i]),
                        nn.LeakyReLU()
                    )
                )
            else:
                modules.append(
                    nn.Sequential(
                        nn.Linear(hidden_dims[i - 1], hidden_dims[i]),
                        nn.BatchNorm1d(hidden_dims[i]),
                        nn.LeakyReLU()
                    )
                )

        self.encoder = nn.Sequential(*modules)
        self.fc_mu = nn.Linear(hidden_dims[-1], self.dim_z)
        self.fc_var = nn.Linear(hidden_dims[-1], self.dim_z)

        # Build Decoder
        modules = []
        self.decoder_input = nn.Linear(self.dim_z, hidden_dims[-1])

        hidden_dims.reverse()

        for i in range(len(hidden_dims) - 1):
            modules.append(
                nn.Sequential(
                    nn.Linear(hidden_dims[i], hidden_dims[i + 1]),
                    nn.BatchNorm1d(hidden_dims[i + 1]),
                    nn.LeakyReLU()
                )
            )

        self.decoder = nn.Sequential(*modules)

        self.final_layer = nn.Sequential(
            nn.Linear(hidden_dims[-1], dim_x),
            nn.Tanh()
        )

    def encode(self, input: Tensor) -> List[Tensor]:
        result = self.encoder(input)
        mu = self.fc_mu(result)
        log_var = self.fc_var(result)

        return [mu, log_var]

    def decode(self, z: Tensor) -> Tensor:
        result = self.decoder_input(z)
        result = self.decoder(result)
        result = self.final_layer(result)

        return result

    def reparameterize(self, mu: Tensor, logvar: Tensor) -> Tensor:
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        z = eps * std + mu
        return z

    def forward(self, input: Tensor, **kwargs) -> List[Tensor]:
        mu, log_var = self.encode(input)
        z = self.reparameterize(mu, log_var)
        x_recon = self.decode(z)
        return [x_recon, mu, log_var, z]

