"""Aim 2 network: the connectome network with a FIXED opponent MBON readout.

Feedback 12/1: if the readout learns at the same time as KC -> MBON, the two learners can fight
and nothing is learned. So in the Aim 2 model only KC -> MBON learns; everything else is fixed.

Fixed readout (no learning):
  The 50 MBONs are split once (seeded) into 2 groups per steering action:
    approach group M+_a  (output "do action a")
    avoid group    M-_a  (output "don't do action a")
  Drive for action a:  Q(s, a) = gain * (mean M+_a - mean M-_a)
  gain is set once before training so that the average MBON activity * gain = 1.
"""
import numpy as np
import torch
import torch.nn as nn
from connectome_net import ConnectomeQNet


class OpponentReadout(nn.Module):
    def __init__(self, n_mbon, n_actions, seed=0):
        super().__init__()
        perm = np.random.default_rng(seed).permutation(n_mbon)
        groups = np.array_split(perm, 2 * n_actions)
        plus = torch.zeros(n_actions, n_mbon)
        minus = torch.zeros(n_actions, n_mbon)
        for a in range(n_actions):
            plus[a, groups[2 * a]] = 1.0
            minus[a, groups[2 * a + 1]] = 1.0
        self.register_buffer("plus", plus)        # (actions, MBONs): approach group of each action
        self.register_buffer("minus", minus)      # (actions, MBONs): avoid group of each action
        R = plus / plus.sum(1, keepdim=True) - minus / minus.sum(1, keepdim=True)
        self.register_buffer("R", R)
        self.register_buffer("gain", torch.tensor(1.0))

    def forward(self, mbon):
        return self.gain * mbon @ self.R.T


class DopamineQNet(ConnectomeQNet):
    """CNN (frozen) -> connectome -> KC -> MBON (learned) -> fixed opponent readout."""

    def __init__(self, n_actions=5, kc_active=0.10, shuffle=False, seed=0, glom_act="sigmoid",
                 readout_seed=0, train_kc_mbon_by_gradient=False):
        super().__init__(n_actions=n_actions, kc_active=kc_active, shuffle=shuffle, seed=seed, glom_act=glom_act)
        self.readout = OpponentReadout(self.W_kc_mbon.shape[1], n_actions, readout_seed)
        for p in self.cnn.parameters():
            p.requires_grad_(False)
        self.W_kc_mbon.requires_grad_(train_kc_mbon_by_gradient)
