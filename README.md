# Drift-Aware Split Inference

Course project for ECE 6930 (AIoT), Clemson University, Fall 2026.
A Raspberry Pi 5 runs the first *k* blocks of ResNet-18 and sends 8-bit activations over Ethernet to a laptop, which finishes the inference. Online controllers pick *k* ∈ {0, …, 5} before every image while the bandwidth or the Pi's CPU load changes underneath them.

**Main finding, in one line:** a learner that uses context recovers in a few requests when it can see the change, and never when it can't; forgetting always recovers, and always pays for it.

---

## 1. What this repo does

- Splits ResNet-18 (ImageNet weights) at six points between the Pi and the laptop.
- Shapes the link (`tc netem`) and loads the Pi's cores on a timed schedule, so conditions change mid-run.
- Runs seven controllers plus fixed-split baselines against those changes and logs every request.
- Turns the logs into the tables and figures in the paper.

## 2. Hardware and software

- **Edge device:** Raspberry Pi 5 (4 cores, 2.4 GHz), hostname `grocery-scanner`.
- **Server:** ThinkPad E16 laptop (Ryzen 7, Fedora), in performance power mode while profiling and running.
- **Link:** one direct Ethernet cable; addresses and port in `config.py`.
- **Python:** TODO version; `pip install -r requirements.txt` (TODO: confirm the file exists and lists torch, torchvision, pyzmq, numpy, pandas, matplotlib, Pillow).
- **Data:** Imagenette validation set (500 images used, same order every run). Not in the repo; TODO: where to download it and the path the client expects (`data/…`).
- **Permissions:** `shape.py` needs `sudo` for `tc` and turns off the NIC's segmentation offloads.

## 3. Repository layout

| Folder | What's in it |
|---|---|
| `runtime/` | `pi_client.py` (runs on the Pi, picks a split, logs each request), the laptop server, shared code |
| `bandits/` | `fixed.py`, `formula.py` (latency-model planner), `linucb.py` (LinUCB, discounted, sliding window), `device.py` (slowdown and thermal-rule controllers), `registry.py` |
| `experiments/` | `run_queue.py`, `shape.py`, `load.py`, `calibrate_load.py`, `simulate.py`, `smoke_device.py`, `demo.py`, `overnight.sh`, `configs.py`, `traces/` |
| `profiling/` | `profile_stages.py`, `latency_model.py`, `model.py`, `results/` |
| `analysis/` | `analyze.py`, `metrics.py` |

## 4. Reproducing the results

1. **Profile both machines** (from the repo root, venv active):
   `python profiling/profile_stages.py` on each, then
   `python profiling/latency_model.py --server <laptop-hostname>`
2. **Start the laptop server:** TODO exact command (`python -m runtime.laptop_server`?)
3. **Run the experiments on the Pi**, inside `tmux`:
   - `python -m experiments.run_queue --experiment e1 --runs 1`
   - `python -m experiments.run_queue --experiment e2 --runs 3` (same for `e3`)
   - `python -m experiments.calibrate_load`, then `--experiment e4` and `e5`
   - or `bash experiments/overnight.sh` for E3–E5 with the smoke test and calibration gate
   - `--dry-run` prints the plan without running anything
4. **Analyze** (laptop): `python -m analysis.analyze` → `analysis/out/`
5. **No hardware?** `python -m experiments.simulate --experiment e2 --runs 3` runs the controllers against the latency model.
6. **Live demo:** `python -m experiments.demo` (add `--controller swlinucb` or `--act load`).
7. **Raw Logs from runs done:** committed under `experiments/logs/`


## 5. Experiments

| Exp. | Change at 120 s | Best split | Length | Runs |
|---|---|---|---|---|
| E1 | none (50 Mbit/s) | 0 | 120 s | 13 |
| E2 | 50 → 2 Mbit/s | 0 → 5 | 300 s | 39 + 17 |
| E3 | 2 → 50 Mbit/s | 5 → 0 | 300 s | 18 |
| E4 | 4 busy cores on (2.16 Mbit/s) | 5 → 0 | 240 s | 27 |
| E5 | 4 busy cores off (2.16 Mbit/s) | 0 → 5 | 240 s | 27 |

141 valid runs (one excluded for more than 1% failed requests). See the paper, Section V.

## 6. Controllers

- Fixed splits 0–5 (baselines; the best per phase is the oracle)
- Formula planner, and formula planner with slowdown
- LinUCB, with context [1/β̂, 1], and LinUCB with slowdown [1/β̂, ŝ, 1]
- Discounted LinUCB (γ = 0.99) and sliding-window LinUCB (W = 100)
- Thermal rule: LinUCB with a temperature override (63.6 °C on / 62.1 °C off)
- No-context versions of the three LinUCB variants (E1–E2 only)

Settings shared by all learners: α = 0.5, λ = 1, reward −min(latency, 500 ms)/100 ms, seeded random tie-breaking.

## 7. Results at a glance

- Steady link: forgetting costs 5–6 ms per image (26–31% over the oracle).
- Visible change (E2, E4): context-aware controllers recover in 0–10 requests.
- Invisible change (E3, E5): they never recover; only discounted and sliding-window LinUCB recover in every run, within 23 s.
- CPU temperature mostly tracks the controller's own split, not the load.

## 8. Limitations

- One hardware pair; only splits 0 and 5 ever win on it.
- Wired link shaped with `tc netem`; real Wi-Fi jitter not tested.
- α not tuned; three seeds per controller (one in E1).
- E2's second session came from a queue meant for E3 (kept as a repeat; see paper).

## 9. AI use statement and details of assistance

**AI USE STATEMENT:** I, Drew Cope, acknowlege that I used AI-assisted code generation to assist me in parts of this project. No integral code to this project was AI-generated, such as evaluated controllers and client operation code, but some generative assistance was used for including, but not limited to: measurements, viewing logs in an organized way, network shaping and argument parsing assistance, smoke tests to catch unintended errors, placing loads on the Pi, calibrating loads for thermal testing, and profiling stages of the model. None of the essential contributions were AI generated, but were solely contributed by the author.

Full list of programs written with AI assistance. Most of these files were files to help with visualizing the data generated by handwritten controller and client code:
- `bandits/device.py`
- `bandits/formula.py`
- `bandits/registry.py`
- `experiments/calibrate_load.py`
- `experiments/demo.py`
- `experiments/load.py`
- `experiments/overnight.sh`
- `experiments/run_queue.py`
- `experiments/shape.py`
- `experiments/simulate.py`
- `experiments/smoke_device.py`
- `profiling/latency_model.py`
- `profiling/model.py`
- `profiling/profile_stages.py`


## 10. References

- L. Li, W. Chu, J. Langford and R. E. Schapire, "A contextual-bandit approach to personalized news article recommendation," WWW 2010 (LinUCB)
- Y. Russac, C. Vernade and O. Cappé, "Weighted linear bandits for non-stationary environments," NeurIPS 2019 (discounted LinUCB)
- W. C. Cheung, D. Simchi-Levi and R. Zhu, "Learning to optimize under non-stationarity," AISTATS 2019 (sliding-window LinUCB)
- A. Garivier and E. Moulines, "On upper-confidence bound policies for switching bandit problems," ALT 2011
- Y. Kang et al., "Neurosurgeon," ASPLOS 2017; L. Zhang, L. Chen and J. Xu, "Autodidactic Neurosurgeon," WWW 2021
- TODO: full list = the paper's references

## 11. Acknowledgment

Prof. Lan (Emily) Zhang, ECE 6930. All rights reserved, course project.
