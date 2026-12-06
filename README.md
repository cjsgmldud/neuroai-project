# Fly olfactory connectome as a lane-following controller (BCS499 NeuroAI)

Yejin Kim, Heeyoung Chun

Question: do biologically inspired changes to the fly olfactory connectome
(ORN -> PN -> KC -> MBON, hemibrain v1.2.1) improve its performance on a
simple lane-following task in the Duckietown simulator?

- **Aim 1** (Yejin): inhibition — LN divisive normalization at ORN -> PN, APL feedback on KCs
- **Aim 2** (Heeyoung): dopamine learning rule — KC -> MBON weights trained by a TD-error (DAN) rule instead of gradients
- **Aim 3** (Yejin): comparison with an all-trainable model

Proposal: [docs/Proposal_Presentation.pdf](docs/Proposal_Presentation.pdf)

## Final comparison (new pipeline)

All models share one frozen CNN encoder (trained once on a neutral task), the fixed hemibrain
ORN -> PN -> KC wiring, a fixed opponent MBON readout, the same task, budget and test starts.
They differ only in what each aim changes:

| Model (`--model`) | APL (KC inhibition) | LN (AL normalization) | KC -> MBON learning | Trained |
|---|---|---|---|---|
| `baseline` | none | no | gradient | KC -> MBON only |
| `apl_topk` (Aim 1) | top 10% (k-winners-take-all) | no | gradient | KC -> MBON only |
| `apl_conn` (Aim 1) | hemibrain KC <-> APL weights, gain set for 10% active | no | gradient | KC -> MBON only |
| `ln` (Aim 1) | none | divisive normalization (Olsen 2010) | gradient | KC -> MBON only |
| `ln_apl_topk`, `ln_apl_conn` (Aim 1) | as above | yes | gradient | KC -> MBON only |
| `apl_conn_ct`, `ln_apl_conn_ct` (Aim 1) | hemibrain APL, one gain per KC class (αβ, α'β', γ), each class 10% active | no / yes | gradient | KC -> MBON only |
| `baseline --rule dopamine` (Aim 2) | none | no | dopamine rule | KC -> MBON only |
| `all_trainable` (Aim 3) | none | no | gradient | all layers (dense), readout |

| File | Purpose |
|---|---|
| `common.py` | Task settings shared by everything (speed, steering levels, reward, seeds, simulator with the robot's fisheye lens) |
| `pretrain_encoder.py` | Trains the shared CNN to predict lane distance/heading from images (domain randomization on); writes `runs/encoder/encoder.pt` |
| `download_apl.py` | Downloads APL and KC <-> APL synapses (run once in the `conn` environment) |
| `bio_net.py` | `BioQNet`: every model above, built from a config (`PRESETS`), with calibration of LN sigma, APL gain and readout gain |
| `train.py` | Trains one model (`--model`, `--rule gradient|dopamine`, `--seed`); writes `runs/<model>_s<seed>/` |
| `run_experiments.py` | Trains a list of models in sequence; `--part 1/2` and `--part 2/2` split them across two computers |
| `evaluate_models.py` | Final test: same 20 held-out starts for all; success, steps, lane deviation, heading SD, KC sparsity, convergence, 95% CIs, paired vs baseline |
| `export_model.py` | Exports a trained model for the Duckiebot (`policy.npz`, NumPy only) and checks it matches PyTorch |
| `duckiebot/` | `fly_policy.py` (NumPy policy), `fly_policy_node.py` (ROS node: camera -> driving command), `offline_check.py` (run policies on a recorded robot video) |
| `plot_round_overview.py` | One-slide overview of a round: test results with 95% CIs and learning curves (`--tag g99`) |
| `tests/test_models.py` | Offline tests with a fake connectome (no simulator needed) |

Order:

```
conda activate conn && python download_apl.py           # once (for the apl_conn models)
conda activate dt
python tests/test_models.py                             # quick check, no simulator
python pretrain_encoder.py                              # ~40k frames; check val R2 at the end
python run_experiments.py --part 1/2 --parallel 3       # computer 1, 3 trainings at once (or: python train.py --model ...)
python run_experiments.py --part 2/2 --parallel 3       # computer 2
python evaluate_models.py                               # -> runs/comparison/
python export_model.py --run apl_topk_s0                # -> runs/apl_topk_s0/export/policy.npz
python duckiebot/offline_check.py --video robot_lane.mp4 --policies runs/*/export/policy.npz
```

Runs need the same `runs/encoder/encoder.pt` on both computers (copy it; `*.pt` files are not in git).

## Files (earlier work)

| File | Purpose |
|---|---|
| `download_connectome.py` | Downloads ORN/PN/KC/MBON neurons and connections (>= 5 synapses) from neuPrint into `connectome/` (needs `NEUPRINT_APPLICATION_CREDENTIALS`) |
| `build_connectome.py` | Loads neuPrint CSVs from `connectome/`, filters to the ORN -> PN -> KC -> MBON path, builds weight matrices |
| `connectome_net.py` | `ConnectomeQNet`: CNN -> 51 glomeruli -> ORN -> PN -> KC (top-10%) -> MBON -> readout; `preprocess` |
| `train_connectome.py` | DQN training (baseline, gradient-trained readout). `--shuffle` for the shuffled-connectome control |
| `train_dopamine.py` | **Aim 2**: KC -> MBON learned by a dopamine rule; frozen CNN and fixed opponent readout, so only KC -> MBON learns. `--rule gradient` = same model trained by gradients (control) |
| `dopamine_net.py` | Aim 2 network: `ConnectomeQNet` with a fixed opponent MBON readout |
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
python train_dopamine.py                    # Aim 2 (needs the baseline run for its CNN), writes runs/dopamine/
python train_dopamine.py --rule gradient    # control: same model, gradient-trained KC -> MBON
python train_dopamine.py --kappa 0 --no_homeostasis --name dopamine_ablation   # depression only
python make_report.py             # open runs/report.html
python trace_compare.py --models "Baseline=connectome" "+Dopamine=dopamine" "Dopamine ctrl: gradient=dopamine_ctrl_gradient" "Shuffled=shuffled"
python plot_training.py --run connectome
python reevaluate_checkpoints.py --runs connectome
python record_stages.py --run connectome
```

Outputs go to `runs/<name>/`. Logs (`*.csv`, `summary.txt`, `config.txt`) are tracked by git so results can be shared; checkpoints and videos are not.

## Aim 2 design (revised after the 12/1 feedback)

- **Only KC -> MBON learns.** If the readout learned at the same time, the two learners could fight.
  So the CNN is frozen (copied from the trained baseline run) and MBON -> action is a fixed rule.
- **Fixed opponent readout.** The 50 MBONs are split once into an approach group (M+) and an
  avoid group (M-) for each of the 5 steering actions. Drive for action a = mean M+_a - mean M-_a.
- **Dopamine = TD error.** delta = 0.1·r + gamma * max Q(s') - Q(s, a), clipped to +-1. The reward is
  scaled by `--reward_scale` 0.1 so returns (~1) fit the range of the fixed readout's Q values; otherwise
  delta is often clipped and leaving the road looks no worse than a small error. Logs keep the raw reward.
  A KC eligibility trace with a time constant in seconds (`--tau`, default 0.5 s) links KC activity
  to dopamine that arrives later.
- **Depression-based compartments.** Reward (delta > 0) acts on the avoid groups, punishment (delta < 0)
  on the approach groups. In the targeted compartment, KCs active with dopamine are depressed and silent
  KCs are slightly potentiated (`--kappa`). A rewarded action therefore loses avoid drive, and a
  punished action loses approach drive.
- **No collapse to 0.** With depression alone the weights drift to 0. Silent-KC potentiation plus
  per-MBON homeostatic scaling (total KC input of each MBON kept constant) prevents this.
  `--kappa 0 --no_homeostasis` is the ablation.
- **Control.** `--rule gradient` keeps everything identical except the learning rule, so the comparison
  isolates dopamine vs. gradient learning. `--kc_active` (e.g. 0.15) supports the APL top-k comparison.
