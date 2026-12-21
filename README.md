# Optical Digital Twin with Sparse-Telemetry Graph Meta-Learning

Physics-validated Eclipse Ditto digital twin for ROADM soft-failure localization and proactive SDN rerouting. Includes the closed-form optical propagation simulator (GN/EGN nonlinear interference, EDFA ASE/saturation, and super-Gaussian WSS narrowing), GNpy v3.0.1 cross-validation, shortcut-edge GAT + FOMAML training/evaluation, real-testbed transfer (NICT and Ericsson SPO 1400), and the live Eclipse Ditto closed-loop SDN controller.

## Repository Layout

- `data_generation/` — Optical propagation simulator (`optical_sim.py`) and Topology Zoo multi-task generator (`generate_tasks.py`).
- `models/` — Canonical configuration (`config.py`), shortcut-edge temporal GAT + FOMAML architecture (`gnn_maml.py`), and Eclipse Ditto JSON Thing models.
- `training/` — Meta-training (`train_maml.py`), synthetic evaluation (`eval_maml.py`), NICT testbed transfer (`eval_nict.py`), and Ericsson SPO 1400 transfer (`eval_ericsson.py`).
- `sdn/` — Closed-loop Eclipse Ditto synchronization (`ditto_sync.py`), MC-dropout diagnostic engine (`diagnostics.py`), What-If path sandbox (`whatif.py`), SDN controller (`controller.py`), telemetry streams (`telemetry.py`), and orchestrator (`orchestrator.py`).
- `mirror-models/` — Eclipse Ditto component mirrors (EDFA, WSS, OPM, transponder).
- `scripts/` — GNpy benchmarking (`bench_gnpy.py`), baselines (`eval_baselines.py`, `train_erm.py`), uncertainty calibration (`eval_uncertainty.py`), live SDN evaluation (`eval_sdn.py`), sensitivity sweep (`sweep_maml.py`), plotting (`plot_paper_figs.py`, `plot_all_figs.py`), and shell runners (`run_pipeline.sh`, `run_transfer_and_sweep.sh`, `run_gate_ablation.sh`, `run_shortcut_ablation.sh`).
- `data/` — Topology Zoo `.graphml` topologies and the public Ericsson SPO 1400 soft-failure trace (`SoftFailure_dataset.csv`).
- `docker-compose.yml` & `ditto-config/` — Containerized Eclipse Ditto, MongoDB, Mosquitto MQTT, and Nginx stack.

## Datasets

- **Included in repo:** Topology Zoo topologies (`data/topology_zoo/`) and the public Ericsson SPO 1400 commercial DWDM trace (`data/SoftFailure_dataset.csv`).
- **Third-party (not distributed here):** The NICT ROADM laboratory dataset is subject to the dataset owners' permissions (NICT). If you have access to it, place it at `data/NICT_dataset_organized` (or set `NICT_DIR=/path/to/NICT_dataset_organized`). When absent, the pipeline scripts automatically skip the NICT stage and run all Topology Zoo, GNpy, Ericsson, uncertainty, and live Ditto SDN stages.

## Quick Start

> **Python version:** Use **Python 3.11 or 3.12** if running the native `gnpy` (v3.0.1) benchmark (`gnpy` 3.0.1 requires `>=3.11, <3.13`). All other simulation, training, transfer, and Eclipse Ditto SDN modules also run on Python 3.13+.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Start the Eclipse Ditto stack for live SDN closed-loop runs:

```bash
docker compose up -d
```

Run the full experiment pipeline:

```bash
bash scripts/run_pipeline.sh
```
