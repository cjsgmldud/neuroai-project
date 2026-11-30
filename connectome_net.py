import numpy as np
import torch
import torch.nn as nn
from build_connectome import load_connectome


def preprocess(obs):
    """Camera image (120 x 160 x 3, uint8) -> (3, 40, 80) uint8: crop top third, downsample by 2."""
    img = obs[40:, :, :][::2, ::2, :]
    return np.ascontiguousarray(img.transpose(2, 0, 1))


def shuffle_partners(W, rng):
    """Control: keep each connection's presynaptic neuron and weight, randomize its postsynaptic partner."""
    pre, post = np.nonzero(W)
    w = W[pre, post]
    Ws = np.zeros_like(W)
    np.add.at(Ws, (pre, rng.permutation(post)), w)
    return Ws


def scale(W):
    """One global gain per layer: average total input per postsynaptic neuron = 1."""
    W = torch.as_tensor(W, dtype=torch.float32)
    total_in = W.sum(0)
    return W / total_in[total_in > 0].mean()


class ConnectomeQNet(nn.Module):
    def __init__(self, n_actions=5, orn_noise=0.1, kc_active=0.10, shuffle=False, seed=0, glom_act="sigmoid"):
        super().__init__()
        c = load_connectome()
        W_orn_pn, W_pn_kc, W_kc_mbon = c["W_orn_pn"], c["W_pn_kc"], c["W_kc_mbon"]
        if shuffle:
            rng = np.random.default_rng(seed)
            W_orn_pn = shuffle_partners(W_orn_pn, rng)
            W_pn_kc = shuffle_partners(W_pn_kc, rng)
        n_glom = len(c["glom_types"])

        # Trained: CNN encoder -> 51 glomerulus inputs (non-negative, like odor-evoked input)
        self.cnn = nn.Sequential(
            nn.Conv2d(3, 16, 5, stride=2, padding=2), nn.ReLU(),   # 40x80 -> 20x40
            nn.Conv2d(16, 32, 3, stride=2, padding=1), nn.ReLU(),  # -> 10x20
            nn.Conv2d(32, 32, 3, stride=2, padding=1), nn.ReLU(),  # -> 5x10
            nn.Flatten(),
            nn.Linear(32 * 5 * 10, n_glom), 
            nn.Sigmoid() if glom_act == "sigmoid" else nn.ReLU(),
        )
        # Fixed: connectome weights (buffers are not trained)
        self.register_buffer("orn_glom", torch.as_tensor(c["orn_glom"], dtype=torch.long))
        self.register_buffer("W_orn_pn", scale(W_orn_pn))
        self.register_buffer("W_pn_kc", scale(W_pn_kc))
        # Trained: KC -> MBON, only where the connectome has a connection
        W3 = scale(W_kc_mbon)
        self.register_buffer("mask_kc_mbon", (W3 > 0).float())
        self.W_kc_mbon = nn.Parameter(W3.clone())
        # Trained: readout, 50 MBONs -> one Q-value per steering action
        self.readout = nn.Sequential(nn.LayerNorm(W3.shape[1]),
                                     nn.Linear(W3.shape[1], n_actions))
        self.orn_noise = orn_noise
        self.k = int(W3.shape[0] * kc_active) + 1

    def forward(self, x, return_layers=False):
        x = x.float() / 255.0
        glom = self.cnn(x)                                   # (batch, 51)
        orn = glom[:, self.orn_glom]                         # each ORN gets its glomerulus' value
        orn = torch.relu(orn + self.orn_noise * torch.randn_like(orn))
        pn = orn @ self.W_orn_pn                             # fixed, no gain or bias
        kc_in = pn @ self.W_pn_kc                            # fixed
        threshold = torch.topk(kc_in, self.k, dim=1).values[:, -1:]
        kc = torch.relu(kc_in - threshold)                   # APL-like: top 10% of KCs active
        mbon = torch.relu(kc @ (self.W_kc_mbon * self.mask_kc_mbon))
        q = self.readout(mbon)
        if return_layers:
            return q, {"glom": glom, "orn": orn, "pn": pn, "kc": kc, "mbon": mbon}
        return q