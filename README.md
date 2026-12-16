# Explainable and Prescriptive Stochastic Digital Twin for Bearing Maintenance

**Course:** AAI/CPE/EE 551 Engineering Programming: Python, Stevens Institute of Technology

**Team:** Abhishek Prithvi Teja Angadala, Virajkumar Bhingradiya

## What it does

Motor bearings wear out. Repair one too late and the machine fails. Repair it too early and money is wasted. This program is a digital twin: a software copy of a bearing that follows its health from sensor readings and recommends what to do next. It

1. diagnoses bearing faults from vibration and motor current recordings,
2. tracks a bearing's hidden health state with a hidden Markov model (HMM) and raises alerts,
3. estimates remaining useful life (RUL),
4. chooses between continue, inspect and repair, and plans repairs for a fleet with limited technicians.

It is meant for maintenance engineers and for students of predictive maintenance. The twin replays recorded measurements and is not connected to a live machine. Results on recorded data and results from the simulator are reported separately, and simulated costs are assumptions, not real savings.

## Project Video

The link will be added here once the video is uploaded.

## How to run the program

You need **Python 3.11 or 3.12** and about 2 GB of free disk space for the libraries. Every command is typed in a terminal (PowerShell on Windows, Terminal on macOS or Linux).

**Step 1. Check your Python version.**

```
python --version
```

It should print `Python 3.11.x` or `Python 3.12.x`. If not, install one from [python.org/downloads](https://www.python.org/downloads/) and tick "Add python.exe to PATH" in the Windows installer. On macOS and Linux, use `python3` instead of `python` in steps 1 and 3.

**Step 2. Download the repository and go into its folder.**

```
git clone https://github.com/virajbhingradiya/DigitalTwin.git
cd DigitalTwin
```

Without git: on the GitHub page choose **Code > Download ZIP**, unzip it, and `cd` into the unzipped folder (the one that contains `main.ipynb`).

**Step 3. Create a virtual environment and turn it on.**

Windows PowerShell:

```powershell
python -m venv .venv
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

macOS or Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

The prompt now starts with `(.venv)`. Run the `activate` line again in every new terminal. If you later see `ModuleNotFoundError`, the environment is not turned on.

**Step 4. Install the libraries.** This can take several minutes.

```
python -m pip install -r requirements.txt
```

On macOS, XGBoost also needs the OpenMP library: `brew install libomp`.

**Step 5. Run the main notebook.**

```
python -m notebook main.ipynb
```

A browser tab opens. Choose **Run > Run All Cells**. It finishes in about a minute and needs no download, because its data is in `data/`. You should see:

* a table of classifier scores, a confusion matrix and a feature importance chart,
* the twin's one-line health summaries, ending with `critical`, then `first warning: 66.3 hours before the end of the run`,
* a health chart for a real bearing, a cost chart of the repair policies, and a fleet repair plan.

To stop the notebook, go back to the terminal and press `Ctrl+C`.

**Step 6. Run the full experiments.** The first command downloads the one dataset that is not in the repository (CWRU, about 13 MB). The second takes about 8 minutes and writes every result to `outputs/`.

```
python run.py --download
python run.py
```

If the CWRU website is down, skip the download and run `python run.py --only paderborn health rul robustness maintenance scheduling`.

**Step 7. Open the dashboard** (after step 6).

```
python -m streamlit run dashboard.py
```

It opens at http://localhost:8501. If it asks for an email address, press Enter to skip. Press `Ctrl+C` in the terminal to stop it.

**Step 8. Run the tests.** They take under a minute and need no data.

```
python -m pytest
```

The last line should say `65 passed`.

### Trying your own inputs

`run.py` takes options, for example a larger fleet with more technicians, or only some experiments:

```
python run.py --only scheduling --fleet 20 --technicians 3
python run.py --only health rul
python run.py --offline --quick
```

`--offline` runs only the simulated experiments and `--quick` is a fast smoke run. `python run.py --help` lists every option. `python run.py --build-paderborn` rebuilds the Paderborn feature table from the raw archives (2.4 GB download), which is not needed to run the program.

## Results

These are from `python run.py` with seed 42 on Python 3.11. On Python 3.12 most numbers were the same, but some XGBoost and logistic regression scores moved by up to 0.05 because of newer library versions. Every number is in `outputs/` after a run, and `outputs/run_config.json` records the package versions.

**Recorded data**

| Experiment | Setup | Result |
| --- | --- | --- |
| Fault diagnosis, Paderborn (E1-2, E12) | Healthy, outer race or inner race damage. 15 bearings, 1,200 recordings of 4 s, 5 folds that each hold out one whole bearing per class | See the table below |
| Feature importance, Paderborn (E13) | SHAP on the fused XGBoost, held-out bearings | Top features: `vib_spectral_centroid`, `vib_rms`, `vib_std`. `outputs/paderborn_shap.csv` also has the spread over folds |
| Calibration, Paderborn (E14) | Isotonic calibration, training bearings kept apart in the inner folds | Brier score on fused features: logistic regression 0.72 to 0.62, XGBoost 0.77 to 0.70, random forest 0.73 to 0.77 (worse). Guessing equal probabilities scores 0.67, so most of these probabilities should not be trusted on a new bearing |
| Operating-condition shift, Paderborn | Random forest, one of the 4 conditions missing from training | Macro-F1 falls from 0.46 to 0.24 at low speed and from 0.62 to 0.20 at low torque. It does not fall for the other two conditions |
| Fault diagnosis, CWRU vibration (extra check) | 4 classes, 10 features per 2048-sample window, each recording split 70/30 in time before windowing | Macro-F1: random forest 1.000, XGBoost 0.852 (see Limitations) |
| Fault diagnosis, AI4I process data (extra check) | Binary machine failure, stratified 70/30 split | Macro-F1: random forest 0.838, XGBoost 0.844. XGBoost finds 77% of failures at a 1.6% false positive rate |
| Calibration, AI4I | Isotonic calibration on the AI4I classifiers | XGBoost Brier score 0.018 to 0.014, but fault recall falls from 77% to 63% |
| Health twin, NASA IMS (E3-5) | HMM fit on IMS test 1 (4 bearings), replayed on test 2 bearing 1 (independent run, outer race failure) | First warning 66.3 h and first critical alert 46.5 h before the end of the run, no false alarms in the healthy reference. The simpler AR residual alarm fires earlier, at 97.2 h |
| Filtering ablation (E5) | Same HMM, belief from the latest reading only | Mean predictive log score 0.63 with filtering, -0.33 without (higher is better). Online adaptation does not help here (0.62) |
| RUL, FEMTO PRONOSTIA (E6-7) | 17 bearings, 4-fold cross-validation holding out whole bearings | MAE (mean ± std over folds): LSTM 1.32 ± 0.26 h, GRU 1.33 ± 0.19 h, ridge 1.56 ± 0.07 h, median baseline 1.62 ± 0.07 h. The LSTM beats the median baseline on 10 of 17 bearings |
| Latency (E11) | One twin update | About 0.5 ms on average and about 1 ms at most, varying from run to run |
| Robustness (E8) | Noise and missing values on diagnosis, noise/bias/drift on the twin | Random forest macro-F1 falls from 0.84 to 0.67 with noise of 0.5 standard deviations. Noise of 0.2 on the health indicator makes the twin raise a false critical alert near the start of the run. Full table in `outputs/robustness.csv` |

**Paderborn diagnosis on unseen bearings**

Macro-F1 per recording, mean ± std over 5 folds. Guessing scores about 0.33. In brackets: bearings classified correctly out of 15.

| Model | Vibration | Motor current | Fused |
| --- | --- | --- | --- |
| Logistic regression | 0.37 ± 0.26 (4) | 0.28 ± 0.11 (5) | 0.43 ± 0.19 (8) |
| Random forest | 0.54 ± 0.36 (9) | 0.42 ± 0.20 (8) | 0.48 ± 0.31 (7) |
| XGBoost | 0.50 ± 0.30 (10) | 0.46 ± 0.29 (8) | 0.52 ± 0.27 (7) |
| LSTM | 0.42 ± 0.30 (7) | 0.42 ± 0.29 (9) | 0.52 ± 0.22 (7) |
| GRU | 0.42 ± 0.25 (6) | 0.37 ± 0.32 (7) | 0.55 ± 0.25 (8) |

* Most models do better than guessing, but not well. The spread between folds is larger than the gaps between models, so this does not show that fusing vibration and current helps.
* An earlier version also used each window's mean, which is the sensor's DC offset. SHAP ranked it first. It most likely marks the measuring session rather than the fault, so it was removed after that first run. With it, the vibration random forest scores 0.65 (12 of 15 bearings) instead of 0.54 (9 of 15). Both versions are in `outputs/paderborn_metrics.csv`.

**Simulated (assumed costs and transitions, see `outputs/sim_assumptions.json`)**

| Experiment | Result |
| --- | --- |
| Policy comparison, 200 episodes x 200 steps (E9, E15) | Mean cost: reactive 276.6, threshold 133.2, belief MDP 108.2, oracle benchmark 96.0. Belief MDP has 0.005 failures per episode against 3.44 for reactive |
| Twin ablation in the loop (E10) | Belief MDP cost rises from 108.2 to 139.5 without filtering |
| Fleet scheduling, 12 machines, 2 technicians, 6 periods (E16) | Expected cost 134.22 for both MILP and greedy, 938.05 with no repairs. Greedy already finds a plan as cheap as the MILP in this case |

## How it works

```
data.py ─ features.py ─ models.py          diagnosis, SHAP, calibration, RUL
                    └── forecasting.py ─── twin.py (DigitalTwin)  belief b_t, forecast b_t A^h
                                               │
                     simulation.py ◄─ action ─ policies.py ─ scheduler.py
                     (hidden state) ─ reading ─► twin
main.ipynb walks through all of it, run.py runs the experiments, dashboard.py shows outputs/
```

* `DigitalTwin.update(z)` runs one forward-filter step of the HMM: predict with the transition matrix, then weight by the Gaussian likelihood of the reading. `forecast(h)` returns b_t A^h. With `forgetting` set, the transition matrix adapts online from expected transition counts.
* The IMS HMM is left-to-right (health only moves forward), fit by Baum-Welch on the log of RMS relative to each run's first 20% (taken as healthy).
* `MaintenanceEnvironment.step(action)` keeps the true state private. Policies only receive the twin's belief, except the oracle, which is a benchmark.
* `value_iteration` solves the fully observed MDP (continue, inspect, repair). `BeliefMDPPolicy` uses those Q-values with the belief (QMDP) and inspects when no state has 60% probability.
* `schedule_milp` uses `scipy.optimize.milp` to choose which machines to repair in which period, with at most K repairs per period.

## Python features used

| Feature | Where |
| --- | --- |
| Classes and how they relate | `DigitalTwin` holds an `Equipment` record. `ReactivePolicy`, `ThresholdPolicy`, `BeliefMDPPolicy` and `OraclePolicy` inherit from `MaintenancePolicy`. `run_episode` connects twin, policy and `MaintenanceEnvironment` |
| Functions | `split_by_bearing` (`data.py`), `SignalProcessor.extract` (`features.py`), `forecast` (`forecasting.py`) and others |
| Libraries | NumPy, pandas, SciPy, scikit-learn, XGBoost, PyTorch, hmmlearn, Matplotlib, Streamlit |
| Exceptions and pytest | Missing files, bad signals, invalid horizons and wrong settings raise clear errors. The tests are in `tests/` |
| Data I/O | Reads CSV, zip and MATLAB files, writes CSV and JSON |
| Operator overloading | `DigitalTwin.__str__` gives a one-line health summary, `DigitalTwin.__len__` the number of readings |
| Generator | `replay_observations` in `twin.py` |
| Decorator | `timed` in `twin.py` measures every update |
| `collections.deque` | `DigitalTwin.recent`, a sliding window of the latest readings |
| Lambda with `sorted` | `schedule_greedy` in `scheduler.py` ranks machines by risk |
| Comprehensions | Throughout, for example `extract_all` in `features.py` |
| `__name__` | `run.py` |

## Datasets

| Dataset | Used for | Source |
| --- | --- | --- |
| NASA IMS bearings, run-to-failure | Health indicator, AR residuals, HMM twin | [NASA](https://data.nasa.gov/dataset/ims-bearings); per-snapshot features from [this repository](https://github.com/bhavjeetsinghh/ims-bearing-label-free-early-warning) |
| FEMTO-ST PRONOSTIA (IEEE PHM 2012) | RUL | Per-snapshot features from [this repository](https://github.com/bhavjeetsinghh/bearing-early-warning-transfer) |
| Paderborn University Bearing DataCenter (CC BY-NC 4.0) | Main fault diagnosis: vibration, motor current and fused | [Paderborn](https://mb.uni-paderborn.de/en/kat/research/bearing-datacenter), bearings K001-K005, KA04, KA15, KA16, KA22, KA30, KI04, KI14, KI16, KI18, KI21 |
| Case Western Reserve University bearings | Extra check: vibration features, 4-class diagnosis | [CWRU](https://engineering.case.edu/bearingdatacenter) files 97, 105, 118, 130 |
| AI4I 2020 predictive maintenance | Extra check: process-data diagnosis, SHAP, calibration | [UCI](https://archive.ics.uci.edu/dataset/601) |

The Paderborn damaged bearings are the ones with real damage from accelerated life tests, not the artificially damaged ones. `data/paderborn/paderborn_features.csv.gz` holds 10 features per 0.25 s window for the vibration channel and both motor current channels.

## Data handling choices

* Paderborn is split by physical bearing before anything is fit. Vibration, current and fused models use the same folds, and scores are per recording (window probabilities averaged), then per bearing.
* Paderborn channels are looked up by name in each file, not by position.
* IMS feature files hold one row per snapshot and channel. Each series is built for one bearing channel in time order, so channels and bearings are never mixed.
* The last two IMS test 2 snapshots read about 0.002 (sensor dropout) and are removed. Any reading under 10% of its channel median is dropped.
* The CWRU normal recording is sampled at 48 kHz and the fault recordings at 12 kHz (checked from the 30 Hz shaft peak). The normal file is resampled to 12 kHz, so frequency features cannot reveal the class through the sampling rate.
* FEMTO uses both the learning set and the full test set (17 complete runs). RUL is the time to the recorded end of each run.
* Scalers are fit on training data only, and every split keeps whole bearings or whole time ranges apart.

## Limitations

* Paderborn has only 5 bearings per class here, so one misclassified bearing moves a fold's score a lot. Bearings K002, KA30 and KI04 are mostly or always misclassified by every vibration model (at most 24% of recordings correct). KI04 and KI14 are labelled inner race, but their data sheets also list small secondary dents on the outer race.
* CWRU has one recording per fault class, so the diagnosis test set comes from the same bearings, later in time. The near-perfect CWRU score is not evidence of generalization to new bearings.
* IMS has few independent runs, so the twin is evaluated on one held-out bearing. There is no independent fault-onset time: alarms are timed against the end of the run, and false alarms are counted only in the assumed-healthy first 20%.
* HMM states are named by vibration level, not validated physical stages. The worst-state probability is not a failure probability.
* Maintenance costs, transitions and repair effects in the simulator are assumptions, so policy costs show how policies compare under those assumptions only.

## Project layout and ownership

| Path | Owner | Contents |
| --- | --- | --- |
| `src/data.py` | Abhishek | Download and load Paderborn, IMS, FEMTO, CWRU, AI4I |
| `src/features.py` | Abhishek | `SignalProcessor.extract()`, health indicator, AR residuals |
| `src/models.py` | Abhishek | Logistic regression, RF, XGBoost, LSTM/GRU, calibration, SHAP, RUL |
| `src/forecasting.py` | Abhishek | HMM fit, forward filter, Markov forecast |
| `main.ipynb` | Abhishek | Main notebook: the whole program in one walkthrough |
| `notebooks/Digital_Twin.ipynb` | Abhishek | Original exploration notebook (includes extra DoWhy and NSGA-II studies) |
| `dashboard.py` | Abhishek | Streamlit dashboard |
| `src/twin.py` | Virajkumar | `Equipment`, `DigitalTwin`, `replay_observations` generator, `timed` decorator |
| `src/simulation.py` | Virajkumar | `MaintenanceEnvironment`, closed loop |
| `src/policies.py` | Virajkumar | Value iteration, `MaintenancePolicy` classes |
| `src/scheduler.py` | Virajkumar | MILP and greedy fleet scheduling |
| `run.py` | Virajkumar | Experiment CLI |
| `tests/` | Each owner | Tests for their own modules |

## References

1. S. Ma, K. A. Flanigan, M. Berges, "State-of-the-art review: the use of digital twins to support AI-guided predictive maintenance," arXiv:2406.13117, 2024.
2. C. Lessmeier et al., "Condition monitoring of bearing damage in electromechanical drive systems by using motor current signals," PHM Society European Conference, 2016.
3. NASA Prognostics Center of Excellence, "IMS Bearings Dataset."
4. P. Nectoux et al., "PRONOSTIA: an experimental platform for bearings accelerated degradation tests," IEEE PHM, 2012.
5. L. Breiman, "Random forests," Machine Learning 45, 2001.
6. T. Chen, C. Guestrin, "XGBoost: a scalable tree boosting system," KDD, 2016.
7. S. Hochreiter, J. Schmidhuber, "Long short-term memory," Neural Computation, 1997.
8. K. Cho et al., "Learning phrase representations using RNN encoder-decoder," EMNLP, 2014.
9. S. M. Lundberg, S.-I. Lee, "A unified approach to interpreting model predictions," NeurIPS, 2017.
10. L. R. Rabiner, "A tutorial on hidden Markov models and selected applications in speech recognition," Proc. IEEE, 1989.
