"""Download the APL neuron and its connections with Kenyon cells (for the connectome-wired APL model).

Run once, in the environment that has neuprint-python and your token (the `conn` environment):
  conda activate conn
  python download_apl.py

Writes, next to the other connectome files:
  connectome/APL.csv                   the APL neuron(s)
  connectome/KC_APL_connections.csv    KC -> APL synapses (how strongly each KC excites APL)
  connectome/APL_KC_connections.csv    APL -> KC synapses (how strongly APL inhibits each KC)
All synapses are kept (min 1), since APL-KC synapses are spread thinly over the whole mushroom body.
"""
import os
from neuprint import Client, NeuronCriteria as NC, fetch_neurons, fetch_adjacencies
import pandas as pd

SAVE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "connectome")
c = Client("neuprint.janelia.org", dataset="hemibrain:v1.2.1",
           token=os.environ["NEUPRINT_APPLICATION_CREDENTIALS"])

apl, _ = fetch_neurons(NC(type="APL.*", regex=True))
apl = apl[["bodyId", "type", "instance"]]
apl.to_csv(f"{SAVE_DIR}/APL.csv", index=False)
print(f"APL: {len(apl)} neuron(s): {list(apl.instance)}")

kc = pd.read_csv(f"{SAVE_DIR}/KC.csv")
for pre, post, name in [(kc.bodyId, apl.bodyId, "KC_APL"), (apl.bodyId, kc.bodyId, "APL_KC")]:
    _, conn = fetch_adjacencies(NC(bodyId=list(pre)), NC(bodyId=list(post)), min_total_weight=1)
    conn = conn.groupby(["bodyId_pre", "bodyId_post"], as_index=False).weight.sum()
    conn.to_csv(f"{SAVE_DIR}/{name}_connections.csv", index=False)
    print(f"{name}: {len(conn)} pairs, {conn.weight.sum()} synapses")
