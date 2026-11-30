import os
from neuprint import Client, NeuronCriteria as NC, fetch_neurons, fetch_adjacencies

SAVE_DIR = "connectome"
os.makedirs(SAVE_DIR, exist_ok=True)

c = Client("neuprint.janelia.org", dataset="hemibrain:v1.2.1",
           token=os.environ["NEUPRINT_APPLICATION_CREDENTIALS"])

# 1. Neuron lists (type-name patterns follow the lecture tutorial)
groups = {
    "ORN":  NC(type="ORN_.*", regex=True),
    "PN":   NC(type=".*_.*PN.*", regex=True),
    "KC":   NC(type="KC.*", regex=True),
    "MBON": NC(type="MBON.*", regex=True),
}
neurons = {}
for name, criteria in groups.items():
    df, _ = fetch_neurons(criteria)
    df = df[["bodyId", "type", "instance"]]
    df.to_csv(f"{SAVE_DIR}/{name}.csv", index=False)
    neurons[name] = df
    print(f"{name}: {len(df)} neurons, {df.type.nunique()} types")

# 2. Feedforward connections (>= 5 synapses, summed over brain regions)
def download_connections(pre, post):
    _, conn = fetch_adjacencies(NC(bodyId=list(neurons[pre].bodyId)),
                                NC(bodyId=list(neurons[post].bodyId)),
                                min_total_weight=5)
    conn = conn.groupby(["bodyId_pre", "bodyId_post"], as_index=False).weight.sum()
    conn.to_csv(f"{SAVE_DIR}/{pre}_{post}_connections.csv", index=False)
    print(f"{pre} -> {post}: {len(conn)} pairs, {conn.weight.sum()} synapses")

for pre, post in [("ORN", "PN"), ("PN", "KC"), ("KC", "MBON")]:
    download_connections(pre, post)