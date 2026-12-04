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
- **Python:** Python 3.14.10; `pip install -r requirements.txt` 
- **Data:** Imagenette validation set (500 images used, same order every run). Not in the repo; download it as below.
 
### Getting the Imagenette images
 
Run from the repo root on the Pi (needed to run experiments) and on the laptop (only needed for profiling's split-0 size):
 
```bash
mkdir -p data
cd data
wget https://s3.amazonaws.com/fast-ai-imageclas/imagenette2-320.tgz
tar -xzf imagenette2-320.tgz                                           # creates data/imagenette2-320/{train,val}
rm imagenette2-320.tgz
cd ..
ls data/imagenette2-320/val | wc -l                                    # should print 10 (one folder per class)
```
 
The client reads the 500 image paths, in order, from `experiments/test_stream.txt` (paths like `val/n03888257/n03888257_7960.JPEG`, relative to `data/imagenette2-320/`). Keep `data/` out of git (it should be in `.gitignore`).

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

0. **Set up venv:** 'source .venv/bin/activate' and `pip install -r requirements.txt` on both machines.
1. **Profile both machines** (from the repo root, venv active):
   `python profiling/profile_stages.py` on each, then
   `python profiling/latency_model.py --server <laptop-hostname>`
2. **Start the laptop server:** `python -m runtime.laptop_server`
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

**AI USE STATEMENT:** I, Drew Cope, acknowlege that I used AI-assisted code generation to assist me in parts of this project. No integral code to this project was AI-generated, such as evaluated controllers and client operation code, but some generative assistance was used for including, but not limited to: measurements, viewing logs in an organized way, network shaping and argument parsing assistance, smoke tests to catch unintended errors, placing loads on the Pi, calibrating loads for thermal testing, and profiling stages of the model. None of the essential contributions were AI generated, but were solely contributed by the author. All AI-assisted code was reviewed and modified by the author when necessary to ensure functionality and correctness.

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

1. Y. Kang, J. Hauswald, C. Gao, A. Rovinski, T. Mudge, J. Mars and L. Tang, "Neurosurgeon: Collaborative intelligence between the cloud and mobile edge," ASPLOS 2017.
2. L. Zhang, L. Chen and J. Xu, "Autodidactic Neurosurgeon: Collaborative deep inference for mobile edge intelligence via online learning," The Web Conference (WWW) 2021.
3. A. Garivier and E. Moulines, "On upper-confidence bound policies for switching bandit problems," ALT 2011.
4. W. C. Cheung, D. Simchi-Levi and R. Zhu, "Learning to optimize under non-stationarity," AISTATS 2019. (sliding-window LinUCB)
5. Y. Russac, C. Vernade and O. Cappé, "Weighted linear bandits for non-stationary environments," NeurIPS 2019. (discounted LinUCB)
6. E. Li, Z. Zhou and X. Chen, "Edge intelligence: On-demand deep learning model co-inference with device-edge synergy," ACM SIGCOMM Workshop on Mobile Edge Communications (MECOMM) 2018.
7. E. Li, L. Zeng, Z. Zhou and X. Chen, "Edge AI: On-demand accelerating deep neural network inference via edge computing," IEEE Transactions on Wireless Communications, 2020.
8. C. Hu, W. Bao, D. Wang and F. Liu, "Dynamic adaptive DNN surgery for inference acceleration on the edge," IEEE INFOCOM 2019.
9. S. Laskaridis, S. I. Venieris, M. Almeida, I. Leontiadis and N. D. Lane, "SPINN: Synergistic progressive inference of neural networks over device and cloud," ACM MobiCom 2020.
10. Y. Matsubara, M. Levorato and F. Restuccia, "Split computing and early exiting for deep learning applications: Survey and research challenges," ACM Computing Surveys, 2022.
11. A. Masud, N. Foley, P. D. Rajarajan and P. Lama, "Where to split? A Pareto-front analysis of DNN partitioning for edge inference," arXiv:2601.08025, 2026.
12. L. Li, W. Chu, J. Langford and R. E. Schapire, "A contextual-bandit approach to personalized news article recommendation," WWW 2010. (LinUCB)
13. W. Chu, L. Li, L. Reyzin and R. E. Schapire, "Contextual bandits with linear payoff functions," AISTATS 2011.
14. F. Liu, J. Lee and N. Shroff, "A change-detection based framework for piecewise-stationary multi-armed bandit problem," AAAI 2018. (CUSUM-UCB)
15. R. Bhardwaj et al., "Ekya: Continuous learning of video analytics models on edge compute servers," USENIX NSDI 2022.
16. Linux Wireless, "Minstrel rate control algorithm," mac80211 documentation. https://wireless.wiki.kernel.org/en/developers/documentation/mac80211/ratecontrol/minstrel (accessed Dec. 3, 2026).
17. N. Cardwell, Y. Cheng, S. Hassas Yeganeh, I. Swett and V. Jacobson, "BBR congestion control," IETF Internet-Draft draft-cardwell-iccrg-bbr-congestion-control-02, Mar. 2022.
18. K. He, X. Zhang, S. Ren and J. Sun, "Deep residual learning for image recognition," CVPR 2016. (ResNet-18)
19. J. Deng, W. Dong, R. Socher, L.-J. Li, K. Li and L. Fei-Fei, "ImageNet: A large-scale hierarchical image database," CVPR 2009.
20. J. Howard, "Imagenette," GitHub repository. https://github.com/fastai/imagenette (accessed Dec. 3, 2026).
## 11. Acknowledgment

Prof. Lan (Emily) Zhang, ECE 4930. All rights reserved, course project.
