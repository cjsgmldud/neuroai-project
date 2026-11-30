# Fly olfactory connectome as a lane-following controller (BCS499 NeuroAI)

Yejin Kim, Heeyoung Chun

Question: do biologically inspired changes to the fly olfactory connectome
(ORN -> PN -> KC -> MBON, hemibrain v1.2.1) improve its performance on a
simple lane-following task in the Duckietown simulator?

- **Aim 1** (Yejin): inhibition — LN divisive normalization at ORN -> PN, APL feedback on KCs
- **Aim 2** (Heeyoung): dopamine learning rule — KC -> MBON weights trained by a TD-error (DAN) rule instead of gradients
- **Aim 3** (Yejin): comparison with an all-trainable model

Proposal: [docs/Proposal_Presentation.pdf](docs/Proposal_Presentation.pdf)

## Files

| File | Purpose |
|---|---|
| `build_connectome.py` | Loads neuPrint CSVs from `connectome/`, filters to the ORN -> PN -> KC -> MBON path, builds weight matrices |
| `connectome_net.py` | `ConnectomeQNet` and `preprocess` (not yet in repo) |
| `train_connectome.py` | DQN training (baseline, gradient-trained readout). `--shuffle` for the shuffled-connectome control |
| `check_net.py` | Activation statistics per layer and estimated training speed |
| `test_sim.py` | Simulator speed test and live rule-based driving demo |

## Usage

```bash
python build_connectome.py          # check neuron counts against the proposal
python check_net.py                 # sanity-check the network and timing
python train_connectome.py          # baseline
python train_connectome.py --shuffle
```

Outputs go to `runs/<name>/` (ignored by git).
