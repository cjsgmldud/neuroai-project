"""Offline tests (no simulator, no real connectome needed): a small fake connectome is generated.

  python tests/test_models.py

Checks for every model preset: builds, calibrates (LN sigma, APL gain -> 10% KCs, readout gain),
only the intended weights are trainable, gradients reach them, checkpoint round-trip, and the
NumPy export (duckiebot/fly_policy.py) gives the same Q-values as PyTorch.
"""
import os, sys, json, tempfile
import numpy as np
import pandas as pd
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "duckiebot"))
from bio_net import BioQNet, make_config, PRESETS  # noqa: E402
from fly_policy import FlyPolicy  # noqa: E402


def make_mock_connectome(d, seed=0):
    rng = np.random.default_rng(seed)
    orn = pd.DataFrame({"bodyId": np.arange(1000, 1000 + 51 * 3), "type": [f"ORN_G{i // 3:02d}" for i in range(51 * 3)]})
    pn = pd.DataFrame({"bodyId": np.arange(2000, 2030), "type": [f"G{i:02d}_adPN" for i in range(30)]})
    kc = pd.DataFrame({"bodyId": np.arange(3000, 3300), "type": ["KCab-m", "KCa'b'-ap1", "KCg-m"] * 100})
    mbon = pd.DataFrame({"bodyId": np.arange(4000, 4020), "type": [f"MBON{i:02d}" for i in range(20)]})
    for df, name in [(orn, "ORN"), (pn, "PN"), (kc, "KC"), (mbon, "MBON")]:
        df.assign(instance=df.type).to_csv(f"{d}/{name}.csv", index=False)
    rows = [(o, pn.bodyId[i // 3 % 30], int(rng.integers(5, 40))) for i, o in enumerate(orn.bodyId)]
    rows += [(o, pn.bodyId[rng.integers(30)], int(rng.integers(5, 15))) for o in orn.bodyId]
    pd.DataFrame(rows, columns=["bodyId_pre", "bodyId_post", "weight"]).to_csv(f"{d}/ORN_PN_connections.csv", index=False)
    rows = [(p, k, int(rng.integers(5, 30))) for k in kc.bodyId for p in rng.choice(pn.bodyId, 5, replace=False)]
    pd.DataFrame(rows, columns=["bodyId_pre", "bodyId_post", "weight"]).to_csv(f"{d}/PN_KC_connections.csv", index=False)
    rows = [(k, m, int(rng.integers(5, 20))) for k in kc.bodyId for m in rng.choice(mbon.bodyId, 4, replace=False)]
    pd.DataFrame(rows, columns=["bodyId_pre", "bodyId_post", "weight"]).to_csv(f"{d}/KC_MBON_connections.csv", index=False)
    pd.DataFrame({"bodyId": [5000], "type": ["APL"], "instance": ["APL_R"]}).to_csv(f"{d}/APL.csv", index=False)
    pd.DataFrame({"bodyId_pre": kc.bodyId, "bodyId_post": 5000, "weight": rng.integers(1, 30, 300)}).to_csv(f"{d}/KC_APL_connections.csv", index=False)
    apl_w = rng.integers(1, 30, 300) * np.tile([1, 2, 1], 100)
    pd.DataFrame({"bodyId_pre": 5000, "bodyId_post": kc.bodyId, "weight": apl_w}).to_csv(f"{d}/APL_KC_connections.csv", index=False)


def main():
    torch.manual_seed(0)
    with tempfile.TemporaryDirectory() as d:
        make_mock_connectome(d)
        frames = torch.as_tensor((np.random.default_rng(1).random((64, 3, 10, 20)).repeat(4, 2).repeat(4, 3) * 255).astype(np.uint8))
        for preset in PRESETS:
            cfg = make_config(preset)
            net = BioQNet(cfg, connectome_dir=d)
            info = net.calibrate(frames, log=lambda *_: None)
            params = net.trainable_parameters()
            names = {n for n, p in net.named_parameters() if any(p is q for q in params)}
            if cfg["trainable"] == "kc_mbon":
                assert names == {"W_kc_mbon"}, names
            else:
                assert not any(n.startswith("cnn.") for n in names) and len(names) > 3, names
            assert not any(p.requires_grad for p in net.cnn.parameters())
            # gradients reach the trainable weights
            net.zero_grad()
            q = net(frames[:8])
            q.sum().backward()
            assert all(p.grad is not None and p.grad.abs().sum() > 0 for p in params), preset
            # KC sparsity
            with torch.no_grad():
                _, L = net(frames, return_layers=True)
            frac = (L["kc"] > 0).float().mean().item()
            if cfg["apl"] != "none":
                assert abs(frac - cfg["kc_active"]) < 0.03, (preset, frac)
            if cfg["kc_class_scale"]:                   # every KC class at the target sparsity
                on = (L["kc"] > 0).float().mean(0)
                for ci in torch.unique(net.kc_class).tolist():
                    assert abs(float(on[net.kc_class == ci].mean()) - cfg["kc_active"]) < 0.04, (preset, ci)
            # replay-buffer path (stored glomerulus values) == full forward from the image
            with torch.no_grad():
                assert torch.allclose(net(frames, noise=False),
                                      net.forward_from_glom(net.encode(frames), noise=False), atol=1e-6), preset
            # checkpoint round-trip
            net2 = BioQNet(cfg, connectome_dir=d)
            net2.load_state_dict(net.state_dict())
            with torch.no_grad():
                assert torch.allclose(net(frames, noise=False), net2(frames, noise=False))
            # NumPy export matches PyTorch
            path = os.path.join(d, f"{preset}.npz")
            arrays = {k: v.detach().numpy() for k, v in net.state_dict().items()}
            np.savez(path, __config__=json.dumps(dict(net.cfg, n_kc=net.sizes["kc"])), **arrays)
            pol = FlyPolicy(path, noise=False)
            with torch.no_grad():
                qt = net(frames, noise=False).numpy()
            qn = np.stack([pol.q_values(f.numpy()) for f in frames])
            rel = np.abs(qn - qt).max() / (np.abs(qt).max() + 1e-8)
            assert rel < 1e-4, (preset, rel)
            print(f"OK  {preset:14s} trainable {sum(p.numel() for p in params):7d} | KCs active {100 * frac:5.1f}% "
                  f"| numpy vs torch {rel:.1e} | {info}")
    print("All tests passed.")


if __name__ == "__main__":
    main()
