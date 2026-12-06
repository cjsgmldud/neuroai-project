"""One network for every condition of the final project, switched by a config.

  camera -> CNN (shared, pretrained on a neutral task, FROZEN) -> 51 glomeruli
         -> ORNs (copy + noise) -> [LN: divisive normalization at ORN terminals]
         -> PNs -> KCs -> [APL: none | top-k | connectome-wired]
         -> MBONs -> readout (fixed opponent rule, or trained in the all-trainable model)

Biological models ("layers": "connectome"): ORN->PN and PN->KC are fixed hemibrain weights,
KC->MBON is the ONLY thing that learns (by gradients or by the dopamine rule), readout fixed.
All-trainable model ("layers": "dense"): same layer sizes, dense trainable weights, trained readout.

Everything the model needs at run time (connectome weights, calibrated constants) is stored in
its state_dict, so a checkpoint plus config.json rebuilds the exact model anywhere, including on
the Duckiebot (see export_model.py).
"""
import copy
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from build_connectome import load_connectome, DIR as CONNECTOME_DIR
from connectome_net import scale, shuffle_partners
from dopamine_net import OpponentReadout

N_GLOM = 51

DEFAULTS = dict(
    n_actions=5,
    orn_noise=0.1,
    layers="connectome",      # "connectome" (fixed hemibrain ORN->PN, PN->KC) | "dense" (all trainable)
    trainable="kc_mbon",      # "kc_mbon" (only KC->MBON learns) | "all"
    readout="opponent",       # "opponent" (fixed approach/avoid rule) | "trained"
    apl="none",               # "none" | "topk" (k-winners-take-all) | "connectome" (hemibrain KC<->APL weights)
    kc_active=0.10,           # target fraction of active KCs for both APL versions
    kc_class_scale=False,     # one gain per KC class (alpha/beta, alpha'/beta', gamma) for PN->KC excitation and
                              # APL->KC inhibition, so every class reaches the same sparsity (connectome APL only)
    ln=False,                 # LN divisive normalization at ORN -> PN (Olsen et al., 2010)
    ln_n=1.5,                 # exponent of the normalization equation
    ln_m=1.0,                 # strength of lateral (population) suppression; 0 = no LN effect
    shuffle=False,            # control: shuffled ORN->PN and PN->KC partners
    seed=0,
    readout_seed=0,
)

PRESETS = {
    "baseline":      {},
    "apl_topk":      {"apl": "topk"},
    "apl_conn":      {"apl": "connectome"},
    "ln":            {"ln": True},
    "ln_apl_topk":   {"ln": True, "apl": "topk"},
    "ln_apl_conn":   {"ln": True, "apl": "connectome"},
    "apl_conn_ct":    {"apl": "connectome", "kc_class_scale": True},
    "ln_apl_conn_ct": {"ln": True, "apl": "connectome", "kc_class_scale": True},
    "all_trainable": {"layers": "dense", "trainable": "all", "readout": "trained"},
}


def make_config(preset="baseline", **overrides):
    cfg = copy.deepcopy(DEFAULTS)
    cfg.update(PRESETS[preset])
    cfg.update({k: v for k, v in overrides.items() if v is not None})
    return cfg


def make_cnn(n_glom=N_GLOM):
    """Same CNN as connectome_net.ConnectomeQNet (sigmoid glomeruli, 0-1 like MNIST pixels)."""
    return nn.Sequential(
        nn.Conv2d(3, 16, 5, stride=2, padding=2), nn.ReLU(),   # 40x80 -> 20x40
        nn.Conv2d(16, 32, 3, stride=2, padding=1), nn.ReLU(),  # -> 10x20
        nn.Conv2d(32, 32, 3, stride=2, padding=1), nn.ReLU(),  # -> 5x10
        nn.Flatten(),
        nn.Linear(32 * 5 * 10, n_glom), nn.Sigmoid(),
    )


KC_CLASSES = ["KCab", "KCa'b'", "KCg"]


def kc_classes(kc_types):
    """Hemibrain KC type (e.g. KCab-m, KCa'b'-ap1, KCg-d) -> class index 0 = alpha/beta, 1 = alpha'/beta',
    2 = gamma, 3 = other."""
    out = []
    for t in kc_types:
        t = str(t)
        out.append(1 if t.startswith("KCa'b'") else 0 if t.startswith("KCab") else 2 if t.startswith(("KCg", "KCy")) else 3)
    return np.array(out, dtype=np.int64)


def scale_per_class(W, cls):
    """Like scale(), but the gain is computed per postsynaptic class: within each class, the average total
    input per neuron is 1. One common gain per cell type (feedback: per-cell-type scale factors)."""
    W = torch.as_tensor(W, dtype=torch.float32).clone()
    for c in np.unique(cls):
        cols = torch.as_tensor(cls == c)
        total_in = W[:, cols].sum(0)
        if (total_in > 0).any():
            W[:, cols] /= total_in[total_in > 0].mean()
    return W


def load_apl(kc_ids, d=CONNECTOME_DIR):
    """Per-KC synapse counts KC->APL and APL->KC, in the model's KC order (summed over APL neurons)."""
    out = []
    for name, kc_col in [("KC_APL", "bodyId_pre"), ("APL_KC", "bodyId_post")]:
        try:
            conn = pd.read_csv(f"{d}/{name}_connections.csv")
        except FileNotFoundError:
            raise SystemExit(f"{d}/{name}_connections.csv not found. Run download_apl.py first (conn environment).")
        per_kc = conn.groupby(kc_col).weight.sum()
        out.append(np.array([per_kc.get(b, 0.0) for b in kc_ids], dtype=np.float32))
    return out


class BioQNet(nn.Module):
    def __init__(self, cfg, connectome_dir=CONNECTOME_DIR):
        super().__init__()
        self.cfg = cfg = {**DEFAULTS, **cfg}
        c = load_connectome(connectome_dir)
        W_orn_pn, W_pn_kc, W_kc_mbon = c["W_orn_pn"], c["W_pn_kc"], c["W_kc_mbon"]
        if cfg["shuffle"]:
            rng = np.random.default_rng(cfg["seed"])
            W_orn_pn = shuffle_partners(W_orn_pn, rng)
            W_pn_kc = shuffle_partners(W_pn_kc, rng)
        n_orn, n_pn = W_orn_pn.shape
        n_kc, n_mbon = W_kc_mbon.shape
        self.sizes = dict(orn=n_orn, pn=n_pn, kc=n_kc, mbon=n_mbon)

        # Shared encoder: always frozen (loaded from runs/encoder/encoder.pt by the training script)
        self.cnn = make_cnn(len(c["glom_types"]))
        for p in self.cnn.parameters():
            p.requires_grad_(False)

        orn_glom = torch.as_tensor(c["orn_glom"], dtype=torch.long)
        self.register_buffer("orn_glom", orn_glom)
        G = torch.zeros(n_orn, N_GLOM)
        G[torch.arange(n_orn), orn_glom] = 1.0
        self.register_buffer("glom_avg", G / G.sum(0).clamp_min(1))   # ORNs -> mean per glomerulus

        torch.manual_seed(cfg["seed"])
        if cfg["layers"] == "connectome":
            self.register_buffer("W_orn_pn", scale(W_orn_pn))
            if cfg["kc_class_scale"]:
                cls = kc_classes(c["kc"].type.values)
                self.register_buffer("kc_class", torch.as_tensor(cls))
                self.register_buffer("W_pn_kc", scale_per_class(W_pn_kc, cls))
            else:
                self.register_buffer("W_pn_kc", scale(W_pn_kc))
            W3 = scale(W_kc_mbon)
            self.register_buffer("mask_kc_mbon", (W3 > 0).float())
            self.W_kc_mbon = nn.Parameter(W3.clone())
        else:   # all-trainable: same sizes, dense weights, standard initialization
            self.orn_pn = nn.Linear(n_orn, n_pn)
            self.pn_kc = nn.Linear(n_pn, n_kc)
            self.kc_mbon = nn.Linear(n_kc, n_mbon)

        # LN constants (sigma calibrated on real frames, see calibrate)
        self.register_buffer("ln_sigma", torch.tensor(1.0))
        # APL
        self.k = int(n_kc * cfg["kc_active"]) + 1
        if cfg["apl"] == "connectome":
            kc_to_apl, apl_to_kc = load_apl(c["kc"].bodyId.values, connectome_dir)
            self.n_kc_without_apl = int((apl_to_kc == 0).sum())
            self.register_buffer("w_kc_apl", torch.as_tensor(kc_to_apl / max(kc_to_apl.sum(), 1e-8)))
            self.register_buffer("w_apl_kc", torch.as_tensor(apl_to_kc / max(apl_to_kc[apl_to_kc > 0].mean(), 1e-8)))
            self.register_buffer("apl_gain", torch.tensor(1.0))      # calibrated: KC sparsity -> kc_active
            if cfg["kc_class_scale"]:
                if cfg["layers"] != "connectome":
                    raise ValueError("kc_class_scale needs the connectome layers")
                # inhibition onto KC i = apl_gain * apl_kc_gain[class of i] * (APL->KC synapses of i) * APL activity
                self.register_buffer("apl_kc_gain", torch.ones(n_kc))

        if cfg["readout"] == "opponent":
            self.readout = OpponentReadout(n_mbon, cfg["n_actions"], cfg["readout_seed"])
        else:
            self.readout = nn.Sequential(nn.LayerNorm(n_mbon), nn.Linear(n_mbon, cfg["n_actions"]))

    # ---------- parameters that learn ----------
    def trainable_parameters(self):
        if self.cfg["trainable"] == "kc_mbon":
            return [self.W_kc_mbon]
        return [p for n, p in self.named_parameters() if not n.startswith("cnn.")]

    def kc_mbon_weight(self):
        if self.cfg["layers"] == "connectome":
            return self.W_kc_mbon * self.mask_kc_mbon
        return None

    # ---------- forward ----------
    def ln_normalize(self, orn):
        """Olsen et al. 2010, applied presynaptically: each glomerulus' ORN output is scaled so that
        y_g = x_g^n / (x_g^n + sigma^n + (m * mean_x)^n), where x_g is the glomerulus' ORN activity and
        mean_x the population activity (lateral inhibition grows with total ORN input)."""
        n, m = self.cfg["ln_n"], self.cfg["ln_m"]
        x = orn @ self.glom_avg                                   # (batch, 51)
        total = x.mean(1, keepdim=True)
        y = x ** n / (x ** n + self.ln_sigma ** n + (m * total) ** n + 1e-12)
        gain = y / x.clamp_min(1e-6)
        return orn * gain[:, self.orn_glom]

    def apl_inhibit(self, kc_in):
        mode = self.cfg["apl"]
        if mode == "topk":
            threshold = torch.topk(kc_in, self.k, dim=1).values[:, -1:]
            return torch.relu(kc_in - threshold)
        if mode == "connectome":
            # pseudo-feedforward APL: driven by total KC input weighted by KC->APL synapses,
            # each KC inhibited in proportion to its own APL->KC synapses
            apl = kc_in @ self.w_kc_apl                           # (batch,)
            w = self.w_apl_kc * self.apl_kc_gain if self.cfg["kc_class_scale"] else self.w_apl_kc
            return torch.relu(kc_in - self.apl_gain * w * apl[:, None])
        return torch.relu(kc_in)

    def encode(self, x):
        """Camera input (uint8) -> 51 glomerulus values. The CNN is frozen, so the same image always gives
        the same values: the training script stores these in its replay buffer instead of images."""
        return self.cnn(x.float() / 255.0)

    def forward(self, x, return_layers=False, noise=True):
        return self.forward_from_glom(self.encode(x), return_layers, noise)

    def forward_from_glom(self, glom, return_layers=False, noise=True):
        """Everything after the encoder: ORN noise, LN, connectome, APL, KC -> MBON, readout."""
        orn = glom[:, self.orn_glom]
        if noise and self.cfg["orn_noise"] > 0:
            orn = orn + self.cfg["orn_noise"] * torch.randn_like(orn)
        orn = torch.relu(orn)
        if self.cfg["ln"]:
            orn = self.ln_normalize(orn)
        if self.cfg["layers"] == "connectome":
            pn = orn @ self.W_orn_pn
            kc_in = pn @ self.W_pn_kc
            kc = self.apl_inhibit(kc_in)
            mbon = torch.relu(kc @ self.kc_mbon_weight())
        else:
            pn = torch.relu(self.orn_pn(orn))
            kc_in = self.pn_kc(pn)
            kc = self.apl_inhibit(kc_in)
            mbon = torch.relu(self.kc_mbon(kc))
        q = self.readout(mbon)
        if return_layers:
            return q, {"glom": glom, "orn": orn, "pn": pn, "kc": kc, "mbon": mbon}
        return q

    # ---------- calibration (once, before training; values are saved with the model) ----------
    @torch.no_grad()
    def calibrate(self, frames, log=print):
        """frames: uint8 tensor (N, 3, 40, 80) from random driving. Sets, in this order:
        LN sigma = median glomerulus activity; APL gain so the mean active-KC fraction = kc_active;
        opponent readout gain so the mean MBON activity x gain = 1."""
        torch.manual_seed(0)
        info = {}
        if self.cfg["ln"]:
            self.ln_sigma.fill_(1.0)
            orn = torch.relu(self.cnn(frames.float() / 255.0)[:, self.orn_glom])
            self.ln_sigma.fill_(float((orn @ self.glom_avg).median()))
            info["ln_sigma"] = float(self.ln_sigma)
        if self.cfg["apl"] == "connectome" and self.cfg["kc_class_scale"]:
            # one APL gain per KC class, each set so that class has the target fraction of active KCs
            self.apl_gain.fill_(1.0)
            for ci in torch.unique(self.kc_class).tolist():
                g = self._bisect(lambda v: self._class_fraction(frames, ci, v))
                self.apl_kc_gain[self.kc_class == ci] = g
                name = KC_CLASSES[ci] if ci < len(KC_CLASSES) else "other"
                info[f"apl_gain_{name}"] = g
            _, L = self(frames, return_layers=True)
            on = (L["kc"] > 0).float().mean(0)
            info["kc_fraction_by_class"] = {(KC_CLASSES[ci] if ci < len(KC_CLASSES) else "other"):
                                            round(float(on[self.kc_class == ci].mean()), 3)
                                            for ci in torch.unique(self.kc_class).tolist()}
            info["kc_without_apl_input"] = self.n_kc_without_apl
        elif self.cfg["apl"] == "connectome":
            target = self.cfg["kc_active"]
            lo, hi = 0.0, 1.0
            while self._kc_fraction(frames, hi) > target and hi < 1e6:
                hi *= 2
            for _ in range(40):                                   # bisection on the gain
                mid = (lo + hi) / 2
                if self._kc_fraction(frames, mid) > target:
                    lo = mid
                else:
                    hi = mid
            self.apl_gain.fill_(hi)
            info["apl_gain"] = float(hi)
            info["kc_without_apl_input"] = self.n_kc_without_apl
        _, L = self(frames, return_layers=True)
        info["kc_fraction_active"] = float((L["kc"] > 0).float().mean())
        if self.cfg["readout"] == "opponent":
            self.readout.gain.fill_(1.0 / max(float(L["mbon"].mean()), 1e-8))
            info["readout_gain"] = float(self.readout.gain)
        log(f"Calibration: {info}")
        return info

    def _bisect(self, frac_at, iters=40):
        """Smallest gain whose active fraction is <= kc_active (fraction decreases with gain)."""
        target, lo, hi = self.cfg["kc_active"], 0.0, 1.0
        while frac_at(hi) > target and hi < 1e6:
            hi *= 2
        for _ in range(iters):
            mid = (lo + hi) / 2
            if frac_at(mid) > target:
                lo = mid
            else:
                hi = mid
        return hi

    def _class_fraction(self, frames, ci, gain):
        mask = self.kc_class == ci
        self.apl_kc_gain[mask] = gain
        torch.manual_seed(0)
        _, L = self(frames, return_layers=True)
        return float((L["kc"][:, mask] > 0).float().mean())

    def _kc_fraction(self, frames, gain):
        self.apl_gain.fill_(gain)
        _, L = self(frames, return_layers=True)
        return float((L["kc"] > 0).float().mean())


def build(cfg, state_dict=None, connectome_dir=CONNECTOME_DIR):
    net = BioQNet(cfg, connectome_dir)
    if state_dict is not None:
        net.load_state_dict(state_dict)
    return net
