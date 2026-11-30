import os
import numpy as np
import pandas as pd

DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "connectome")


def weight_matrix(conn, pre_ids, post_ids):
    """W[i, j] = number of synapses from pre neuron i to post neuron j."""
    pre_index = {b: i for i, b in enumerate(pre_ids)}
    post_index = {b: j for j, b in enumerate(post_ids)}
    c = conn[conn.bodyId_pre.isin(list(pre_index)) & conn.bodyId_post.isin(list(post_index))]
    W = np.zeros((len(pre_ids), len(post_ids)), dtype=np.float32)
    W[c.bodyId_pre.map(pre_index).values, c.bodyId_post.map(post_index).values] = c.weight.values
    return W


def load_connectome(d=DIR):
    orn = pd.read_csv(f"{d}/ORN.csv")
    pn = pd.read_csv(f"{d}/PN.csv")
    kc = pd.read_csv(f"{d}/KC.csv")
    mbon = pd.read_csv(f"{d}/MBON.csv")
    orn_pn = pd.read_csv(f"{d}/ORN_PN_connections.csv")
    pn_kc = pd.read_csv(f"{d}/PN_KC_connections.csv")
    kc_mbon = pd.read_csv(f"{d}/KC_MBON_connections.csv")

    # Slide 17 filtering: keep neurons on the full ORN -> PN -> KC -> MBON path
    pn_keep = set(orn_pn.bodyId_post) & set(pn_kc.bodyId_pre)       # PNs with ORN input AND KC output
    orn_keep = set(orn_pn[orn_pn.bodyId_post.isin(pn_keep)].bodyId_pre)
    kc_keep = set(pn_kc[pn_kc.bodyId_pre.isin(pn_keep)].bodyId_post)
    mbon_keep = set(kc_mbon[kc_mbon.bodyId_pre.isin(kc_keep)].bodyId_post)

    # Order each group by type, then body ID
    orn = orn[orn.bodyId.isin(orn_keep)].sort_values(["type", "bodyId"]).reset_index(drop=True)
    pn = pn[pn.bodyId.isin(pn_keep)].sort_values(["type", "bodyId"]).reset_index(drop=True)
    kc = kc[kc.bodyId.isin(kc_keep)].sort_values(["type", "bodyId"]).reset_index(drop=True)
    mbon = mbon[mbon.bodyId.isin(mbon_keep)].sort_values(["type", "bodyId"]).reset_index(drop=True)

    # Each ORN's glomerulus (ORN type) index, 0-50: used to map 51 CNN features to ORNs
    glom_types = sorted(orn.type.unique())
    orn_glom = orn.type.map({t: i for i, t in enumerate(glom_types)}).values

    return {
        "orn": orn, "pn": pn, "kc": kc, "mbon": mbon,
        "glom_types": glom_types, "orn_glom": orn_glom,
        "W_orn_pn": weight_matrix(orn_pn, orn.bodyId, pn.bodyId),
        "W_pn_kc": weight_matrix(pn_kc, pn.bodyId, kc.bodyId),
        "W_kc_mbon": weight_matrix(kc_mbon, kc.bodyId, mbon.bodyId),
    }


if __name__ == "__main__":
    c = load_connectome()
    print(f"ORNs:  {len(c['orn'])} neurons, {c['orn'].type.nunique()} types   (slide 17: 2492, 51)")
    print(f"PNs:   {len(c['pn'])} neurons, {c['pn'].type.nunique()} types   (slide 17: 111, 57)")
    print(f"KCs:   {len(c['kc'])} neurons   (slide 17: 1742)")
    print(f"MBONs: {len(c['mbon'])} neurons, {c['mbon'].type.nunique()} types   (slide 17: 50, 35)")
    fan_in = (c["W_pn_kc"] > 0).sum(axis=0)
    print(f"PNs per KC: {fan_in.mean():.1f} +/- {fan_in.std():.1f}   (slide 17: 5.3 +/- 2.2)")
    for name in ["W_orn_pn", "W_pn_kc", "W_kc_mbon"]:
        W = c[name]
        print(f"{name}: shape {W.shape}, {int((W > 0).sum())} connections, {int(W.sum())} synapses")