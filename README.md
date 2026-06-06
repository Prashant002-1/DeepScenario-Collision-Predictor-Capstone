# Cheap Triage Under Distribution Shift

This project studies whether cheap pre-execution features can rank expensive simulation jobs before they run. The empirical setting is autonomous-driving simulation, but the method is broader: queue triage when labels are rare, evaluation is expensive, and training data does not perfectly match deployment data.

I used DeepScenario, a public autonomous-driving simulation dataset with 33,366 cleaned scenarios and a 3.14% collision rate. The model only sees initialization-time features from the scenario XML. It does not use runtime trajectories.

Full report: [Final_Project_Report.pdf](Final_Project_Report.pdf)

## The Question

Many systems have the same operating shape:

- a large queue of candidate items
- expensive downstream evaluation
- a small fraction of truly important cases
- a fixed budget per cycle

The practical question is not "can we classify every scenario correctly?" It is "if we can only run the top 20% of the queue, how many failures do we catch?"

That framing changes the metric, the validation design, and the interpretation of the model.

## Methodology

The project uses a ranking pipeline:

1. Parse `.deepscenario` XML files and extract initialization-only features.
2. Join each scenario to collision labels from the dataset attribute CSVs.
3. Clean physically unstable features and keep an auditable feature table.
4. Train baseline, linear, tree, and boosted models under identical splits.
5. Evaluate models by Recall@K and Precision@K at fixed queue budgets.
6. Stress-test transfer with progressively harder validation splits.

The important part is the validation design. I separated four kinds of generalization instead of reporting one aggregate score:

| Tier | Split | What It Tests |
|---|---|---|
| 1 | Scenario-grouped CV | Source-domain fit |
| 2 | Leave-one-road-out | Environment shift |
| 3 | Random to greedy, greedy to random | Strategy transfer within similar regimes |
| Final | Random + greedy to RL | Cross-regime transfer |

When the RL gap appeared, I ran a target-injection sweep. The sweep moved 0%, 5%, 10%, 20%, 30%, and 50% of RL-labeled rows into training. A smooth climb would mean the gap is mostly data quantity. A fast plateau would mean the gap is structural.

## Results

| Setting | Recall@20 | What It Shows |
|---|---:|---|
| In-domain CV | 0.869 | Initialization features carry real signal inside the same generation regime. |
| Leave-one-road-out | 0.803 | Road and weather shift are not the bottleneck. |
| Within-regime strategy transfer | 0.835 | Random and greedy scenarios transfer cleanly. |
| RL holdout | 0.492 | Cross-regime transfer loses about 38 points. |

![Recall@20 across validation tiers](figures/fig1_generalization_bar_chart.png)

The best learned model, XGBoost without resampling, recovered 49.2% of RL collisions in the top 20% of the ranked queue. That is 2.67x random ranking and 1.30x a distance-only heuristic. It is useful for triage, but it misses the original 0.60 target.

The mixed-training experiment showed a fast plateau. Adding 5% RL-labeled data captured most of the available gain. Adding 50% still capped Recall@20 at 0.571.

![Mixed-training sweep](figures/fig3_injection_curve.png)

The failure was not model choice. Training collisions were mostly static-NPC failures. RL collisions were mostly moving-actor pursuit failures. Pedestrian risk transferred well, but NPC-vehicle risk did not.

![RL holdout by collision type](figures/fig6_collision_type.png)

## Main Takeaway

Cheap screening works when the generation process is stable. It degrades sharply when the target process creates a different failure mechanism.

The useful output is not just the predictor. It is the diagnostic workflow:

- use Recall@K because the operator has a fixed budget
- validate by source of shift, not one aggregate split
- inspect subgroup transfer before trusting the overall number
- run a small target-label injection sweep before scaling data collection
- treat a plateau as evidence that the current feature set has hit its limit

## Repository Layout

```text
notebooks/
  01_setup_and_extract.ipynb   download data, parse XML, extract features
  02_eda.ipynb                 exploratory analysis
  03_data_cleanup.ipynb        cleanup and final feature table
  04_modeling.ipynb            model comparison, validation tiers, RL holdout
  05_mixed_training.ipynb      RL target-injection sweep

data/
  features_cleaned.csv         cleaned modeling table

figures/                       report and README figures
output/                        metrics and holdout predictions
extract_features.py            standalone XML feature extractor
requirements.txt               Python dependencies
Final_Project_Report.pdf       full report
```

## Reproduce

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
jupyter lab
```

Run the notebooks in order. Notebook 1 downloads the DeepScenario archive from Zenodo. Notebooks 4 and 5 can be inspected directly with the committed `data/features_cleaned.csv`.

The main result files are:

- `output/model_metrics.csv`
- `output/mixed_training_metrics.csv`
- `output/rl_holdout_predictions.csv`

## Data

Dataset: DeepScenario, Lu, Q.; Yue, T.; Ali, S. "DeepScenario: An Open Driving Scenario Dataset for Autonomous Driving Testing." MSR 2023. Zenodo DOI: `10.5281/zenodo.7714194`.

The raw dataset is not committed. The cleaned CSV is a derived artifact created by the extraction and cleanup notebooks.

## Author

Prashant Shah
