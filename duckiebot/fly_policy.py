"""Run a trained fly-connectome policy with NumPy only (no PyTorch, no connectome files needed).

Made for the Duckiebot: everything the model needs (encoder, connectome weights, learned KC->MBON,
calibrated constants) is inside one .npz file written by export_model.py.

  from fly_policy import FlyPolicy
  policy = FlyPolicy("policy.npz")
  steer, info = policy.act(rgb_image)          # any size RGB uint8 image, e.g. 640 x 480 from the robot
  v, omega = policy.SPEED, steer                # forward speed (m/s) and turn rate (rad/s)

Steering values are the same 5 levels used in the simulator (rad/s), at forward speed 0.2 m/s.
"""
import json
import numpy as np

SPEED = 0.2
STEERS = [-2.0, -1.0, 0.0, 1.0, 2.0]


def _resize_area(img, w, h):
    """Area-average resize without OpenCV (used only if cv2 is missing). Assumes downscaling by an integer factor."""
    H, W = img.shape[:2]
    fy, fx = H // h, W // w
    img = img[:h * fy, :w * fx].astype(np.float32)
    return img.reshape(h, fy, w, fx, -1).mean((1, 3)).astype(np.uint8)


def to_model_input(rgb):
    """Any-size RGB uint8 image -> (3, 40, 80) uint8, exactly as in training (160 x 120, crop top third, every 2nd pixel)."""
    if rgb.shape[:2] != (120, 160):
        try:
            import cv2
            rgb = cv2.resize(rgb, (160, 120), interpolation=cv2.INTER_AREA)
        except ImportError:
            rgb = _resize_area(rgb, 160, 120)
    img = rgb[40:, :, :][::2, ::2, :]
    return np.ascontiguousarray(img.transpose(2, 0, 1))


def _conv2d(x, w, b, stride, pad):
    """x (C, H, W), w (O, C, k, k) -> (O, H', W'), same as torch.nn.Conv2d."""
    C, H, W = x.shape
    O, _, k, _ = w.shape
    x = np.pad(x, ((0, 0), (pad, pad), (pad, pad)))
    Ho = (H + 2 * pad - k) // stride + 1
    Wo = (W + 2 * pad - k) // stride + 1
    s = x.strides
    cols = np.lib.stride_tricks.as_strided(
        x, shape=(C, k, k, Ho, Wo), strides=(s[0], s[1], s[2], s[1] * stride, s[2] * stride))
    out = np.tensordot(w, cols, axes=([1, 2, 3], [0, 1, 2]))      # (O, Ho, Wo)
    return out + b[:, None, None]


def _relu(x):
    return np.maximum(x, 0.0)


class FlyPolicy:
    SPEED = SPEED
    STEERS = STEERS

    def __init__(self, path, noise=True, seed=0):
        d = np.load(path)
        self.cfg = json.loads(str(d["__config__"]))
        self.w = {k: d[k].astype(np.float32) for k in d.files if not k.startswith("__")}
        self.noise = noise and self.cfg["orn_noise"] > 0
        self.rng = np.random.default_rng(seed)
        self.orn_glom = self.w["orn_glom"].astype(np.int64)
        if self.cfg["layers"] == "connectome":
            self.W_kc_mbon_eff = self.w["W_kc_mbon"] * self.w["mask_kc_mbon"]
        self.k = int(self.cfg["n_kc"] * self.cfg["kc_active"]) + 1          # same as bio_net.BioQNet.k

    def _cnn(self, x):
        w = self.w
        x = x.astype(np.float32) / 255.0
        x = _relu(_conv2d(x, w["cnn.0.weight"], w["cnn.0.bias"], 2, 2))
        x = _relu(_conv2d(x, w["cnn.2.weight"], w["cnn.2.bias"], 2, 1))
        x = _relu(_conv2d(x, w["cnn.4.weight"], w["cnn.4.bias"], 2, 1))
        x = x.reshape(-1) @ w["cnn.7.weight"].T + w["cnn.7.bias"]
        return 1.0 / (1.0 + np.exp(-x))

    def q_values(self, model_input, return_layers=False):
        cfg, w = self.cfg, self.w
        glom = self._cnn(model_input)
        orn = glom[self.orn_glom]
        if self.noise:
            orn = orn + cfg["orn_noise"] * self.rng.standard_normal(orn.shape).astype(np.float32)
        orn = _relu(orn)
        if cfg["ln"]:
            n, m = cfg["ln_n"], cfg["ln_m"]
            x = orn @ w["glom_avg"]
            total = x.mean()
            y = x ** n / (x ** n + float(w["ln_sigma"]) ** n + (m * total) ** n + 1e-12)
            orn = orn * (y / np.maximum(x, 1e-6))[self.orn_glom]
        if cfg["layers"] == "connectome":
            pn = orn @ w["W_orn_pn"]
            kc_in = pn @ w["W_pn_kc"]
        else:
            pn = _relu(orn @ w["orn_pn.weight"].T + w["orn_pn.bias"])
            kc_in = pn @ w["pn_kc.weight"].T + w["pn_kc.bias"]
        if cfg["apl"] == "topk":
            kc = _relu(kc_in - np.partition(kc_in, -self.k)[-self.k])
        elif cfg["apl"] == "connectome":
            w_inh = w["w_apl_kc"] * w["apl_kc_gain"] if "apl_kc_gain" in w else w["w_apl_kc"]   # per-KC-class gains
            kc = _relu(kc_in - float(w["apl_gain"]) * w_inh * float(kc_in @ w["w_kc_apl"]))
        else:
            kc = _relu(kc_in)
        if cfg["layers"] == "connectome":
            mbon = _relu(kc @ self.W_kc_mbon_eff)
        else:
            mbon = _relu(kc @ w["kc_mbon.weight"].T + w["kc_mbon.bias"])
        if cfg["readout"] == "opponent":
            q = float(w["readout.gain"]) * (mbon @ w["readout.R"].T)
        else:
            z = (mbon - mbon.mean()) / np.sqrt(mbon.var() + 1e-5) * w["readout.0.weight"] + w["readout.0.bias"]
            q = z @ w["readout.1.weight"].T + w["readout.1.bias"]
        if return_layers:
            return q, {"glom": glom, "orn": orn, "pn": pn, "kc": kc, "mbon": mbon}
        return q

    def act(self, rgb):
        """RGB uint8 camera image -> steering (rad/s) and details."""
        q = self.q_values(to_model_input(rgb))
        a = int(np.argmax(q))
        return STEERS[a], {"action": a, "q": q}
