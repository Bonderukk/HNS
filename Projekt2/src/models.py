"""Neurónové modely v PyTorch: MLP, 1D-CNN, LSTM (dvojtriedne) a autoenkóder (jednotriedny)."""
import torch
import torch.nn as nn


class MLP(nn.Module):
    def __init__(self, n_in=140, n_out=2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_in, 128), nn.BatchNorm1d(128), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(128, 64), nn.BatchNorm1d(64), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(64, n_out))

    def forward(self, x):  # x: (B, 140)
        return self.net(x)


def conv_block(c_in, c_out, k):
    return nn.Sequential(nn.Conv1d(c_in, c_out, k, padding=k // 2), nn.BatchNorm1d(c_out), nn.ReLU())


class CNN1D(nn.Module):
    """3 konvolučné bloky + global average pooling. Posledná konvolúcia (self.features[-1]) slúži pre Grad-CAM."""

    def __init__(self, n_out=2):
        super().__init__()
        self.features = nn.Sequential(
            conv_block(1, 32, 7), nn.MaxPool1d(2),    # 140 -> 70
            conv_block(32, 64, 5), nn.MaxPool1d(2),   # 70 -> 35
            conv_block(64, 128, 3))                   # 35
        self.head = nn.Sequential(nn.AdaptiveAvgPool1d(1), nn.Flatten(), nn.Dropout(0.3), nn.Linear(128, n_out))

    def forward(self, x):  # x: (B, 140)
        return self.head(self.features(x.unsqueeze(1)))


class LSTMNet(nn.Module):
    """2-vrstvová LSTM, signál je postupnosť 140 krokov s 1 príznakom; klasifikuje sa z posledného stavu."""

    def __init__(self, hidden=64, n_out=2):
        super().__init__()
        self.lstm = nn.LSTM(1, hidden, num_layers=2, batch_first=True, dropout=0.2)
        self.head = nn.Sequential(nn.Dropout(0.3), nn.Linear(hidden, n_out))

    def forward(self, x):
        out, _ = self.lstm(x.unsqueeze(-1))
        return self.head(out[:, -1])


class Autoencoder(nn.Module):
    """Plne prepojený autoenkóder 140-64-32-8-32-64-140, učený len na normálnych úderoch."""

    def __init__(self, n_in=140, latent=8):
        super().__init__()
        self.encoder = nn.Sequential(nn.Linear(n_in, 64), nn.ReLU(), nn.Linear(64, 32), nn.ReLU(),
                                     nn.Linear(32, latent), nn.ReLU())
        self.decoder = nn.Sequential(nn.Linear(latent, 32), nn.ReLU(), nn.Linear(32, 64), nn.ReLU(),
                                     nn.Linear(64, n_in))

    def forward(self, x):
        return self.decoder(self.encoder(x))


NETS = {"MLP": MLP, "CNN1D": CNN1D, "LSTM": LSTMNet, "Autoencoder": Autoencoder}


def n_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
