import torch.nn as nn
import torch

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class CSA(nn.Module):
    def __init__(self, encoder, decoder):
        nn.Module.__init__(self)

        self.encoder = encoder
        self.decoder = decoder

    def forward(self, x, a=None):
        x = x.to(device)
        r = self.encoder(x)
        if a is not None:
            r0 = r[a.squeeze() == 0]
            r1 = r[a.squeeze() == 1]
        else:
            r0 = r
            r1 = r
        t = self.decoder(r0=r0, r1=r1)
        return t, r0, r1
