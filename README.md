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
| `download_connectome.py` | Downloads ORN/PN/KC/MBON neurons and connections (>= 5 synapses) from neuPrint into `connectome/` (needs `NEUPRINT_APPLICATION_CREDENTIALS`) |
| `build_connectome.py` | Loads neuPrint CSVs from `connectome/`, filters to the ORN -> PN -> KC -> MBON path, builds weight matrices |
| `connectome_net.py` | `ConnectomeQNet`: CNN -> 51 glomeruli -> ORN -> PN -> KC (top-10%) -> MBON -> readout; `preprocess` |
| `train_connectome.py` | DQN training (baseline, gradient-trained readout). `--shuffle` for the shuffled-connectome control |
| `train_dopamine.py` | **Aim 2**: KC -> MBON learned by a dopamine (TD-error, three-factor) rule; CNN and readout still trained by gradient. `--dan compartment` or `--dan global`, `--eta`, `--lam` |
| `make_report.py` | Builds `runs/report.html` comparing every run (tables and plots) |
| `trace_compare.py` | Model comparison: (1) architecture of each model, (2) driving traces on the map, one trial across training, learning curves, (3) statistics (success rate, lane deviation, heading SD; 95% CI; paired tests vs baseline). Writes `runs/trace_comparison/index.html`. Needs `scipy` |
| `check_net.py` | Activation statistics per layer and estimated training speed |
| `plot_training.py` | Training/evaluation curves with convergence point |
| `reevaluate_checkpoints.py` | Re-tests every checkpoint on 20 new starting positions |
| `record_stages.py` | Pre/mid/post-training driving videos |
| `test_sim.py` | Simulator speed test and live rule-based driving demo |

## Usage

```bash
python download_connectome.py     # once, writes connectome/*.csv
python build_connectome.py          # check neuron counts against the proposal
python check_net.py                 # sanity-check the network and timing
python train_connectome.py          # baseline
python train_connectome.py --shuffle
python train_dopamine.py          # Aim 2, writes runs/dopamine_compartment/
python train_dopamine.py --dan global
python make_report.py             # open runs/report.html
python trace_compare.py --models "Baseline=connectome" "+Dopamine=dopamine_compartment" "Shuffled=shuffled"
python plot_training.py --run connectome
python reevaluate_checkpoints.py --runs connectome
python record_stages.py --run connectome
```

Outputs go to `runs/<name>/`. Logs (`*.csv`, `summary.txt`, `config.txt`) are tracked by git so results can be shared; checkpoints and videos are not.
