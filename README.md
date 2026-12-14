# Identical Accuracy Is Not Evidence: audit code

Code for the article *"Identical Accuracy Is Not Evidence: Auditing Data Structure and
Explanation Consistency in Lung-Disease Risk Models"* (A. Rahman and A. Setiawan,
Journal of Applied Computer Science and Technology, JACOST).

The repository reproduces **every table and figure** of the revised manuscript from two
public datasets, plus the simulation study added during peer review.

## What the code does

| Step | Script / function | Manuscript |
|---|---|---|
| 1. Feature-combination audit | `audit_core.audit` | Table 2, marginal rates (Sec. 3.4) |
| 2. Random 80:20 split, 10 model seeds, paired bootstrap (2,000) | `run_audit.py` | Table 3, Figs. 2-3 |
| 3. Held-out combinations (leave-one-combination-out if U <= 20, otherwise GroupKFold(10)), 10 seeds, cluster bootstrap (2,000) | `run_audit.py` | Tables 4-5, Fig. 4 |
| 4. Exact Shapley values, **interventional and conditional**, full background, 10 repetitions with column shuffling | `audit_core.shapley_importance` | Tables 6-8, Fig. 5 |
| 5. Agreement (Spearman with exact permutation p, TVD, relative TVD), estimator gap, off-support mass | `audit_core.agreement_table` | Table 8 |
| 6. Provisional gates G1-G4 | `audit_core.evaluate_gates` | Table 9 |
| Figures 2-5 (panels (a) Kaggle, (b) BRFSS) | `make_paper_figures.py` | Figs. 2-5 |
| 7. Simulation study (7 coverages x 4 signal strengths x 2 label mechanisms x 3 replicates = 168 datasets) | `simulate.py` | Sec. 3.6, Fig. 6, Table 10 |

**One definition of every model is used in all analyses** (`audit_core.make_models`).
The DNN is a scikit-learn MLP (64-32-16 ReLU, Adam 1e-3, batch 64, <= 100 epochs, early
stopping with patience 10 on a 20% validation split). A Keras version with dropout 0.2 is
available with `--dnn keras`; whichever is chosen is then used everywhere.

## Reproduce

```bash
pip install -r requirements.txt
# 1. data
python prepare_brfss.py --out data/brfss_2024_100k.csv
#    + download the Kaggle CSV to data/dataset_paru_paru.csv (see "Data" below)
# 2. main analyses
python run_audit.py --config kaggle.json --out results/kaggle --seeds 10 --boot 2000
python run_audit.py --config brfss.json  --out results/brfss  --seeds 10 --boot 2000
# 3. simulation
python simulate.py --out results/simulation --reps 3 --n 6000
# 4. manuscript figures
python make_paper_figures.py --kaggle results/kaggle --brfss results/brfss --out results/paper_figures
```

`results.zip` contains the outputs used in the revised manuscript (run on Google Colab,
CPU only, December 2026); `unzip results.zip` restores the `results/` folder
(see `results/*/run_info.json`). The four `figure*.png` files are Figures 2-5 of the article.

Or open `run_on_colab.ipynb` in Google Colab and run all cells.

Approximate run times on a CPU-only Colab instance: Kaggle about 10 min, BRFSS about
15-20 min (10 seeds), simulation about 60 min (results are already included in results/simulation). Long steps are cached in
`results/*/cache`, so an interrupted run resumes where it stopped.

## Data

Neither dataset is redistributed here.

* **Kaggle**: download "Dataset Predic Terkena Penyakit Paru-Paru" (andot03bsrc, 2022) from
  https://www.kaggle.com/datasets/andot03bsrc/dataset-predic-terkena-penyakit-paruparu
  and save it as `data/dataset_paru_paru.csv`.
* **BRFSS 2024**: created by `python prepare_brfss.py --out data/brfss_2024_100k.csv`
  (public CDC data, read from the Parquet mirror `hesscl/quackrfss` on Hugging Face).

Configuration files: `kaggle.json`, `brfss.json`.

## Definitions worth knowing

* **Coverage** = U / min(2^k, N), U = observed feature combinations.
* **Lookup rule** = training P(Yes) of the row's combination; for an unseen combination,
  the unweighted mean of P(Yes) over all training combinations at the minimum Hamming distance.
* **Macro-averaged accuracy** = unweighted mean over combinations of the within-combination
  accuracy (pooled held-out predictions).
* **Interventional Shapley**: v_x(S) = E_b[f(x_S, b_notS)], b from the frequency-weighted training combinations.
* **Conditional Shapley** (on-support): v_x(S) = E[f(C) | C_S = x_S], C from the training combinations;
  the model is only evaluated on combinations that occur in the data.
* **Off-support mass**: Shapley-weighted share of interventional evaluations on combinations
  that never occur in training.
* **Estimator gap**: relative TVD between a model's interventional and conditional importance vectors.

All explained points and the whole background are used (no subsampling): because features are
binary, each model is evaluated once on the 2^k grid and Shapley values are exact table look-ups.

## Licence and citation

Code: MIT (see `LICENSE`). Please cite the article (see `CITATION.cff`).

## Gate thresholds

`audit_core.DEFAULT_GATES` holds the provisional thresholds of Table 10. The G2 coverage
threshold is 25%, the Youden-optimal value found in the simulation (it was 10% in the first
submission). G4 is split into G4a and G4b, both calibrated in the simulation against
attribution error relative to the true risk function (mean relative TVD between the models'
attributions and those of the true function > 0.20; 0.10 and 0.30 as sensitivity analyses):
G4a requires agreement between model families under the conditional estimator (relative TVD
<= 0.15) and G4b agreement under the interventional estimator (relative TVD <= 0.30). The
off-support mass (whether a G4b failure stems from extrapolation) and the estimator gap are
reported but not gated. See `results/simulation/simulation_calibration.csv` and
`results/simulation/simulation_epsilon_sensitivity.csv` (second review round, December 2026).
