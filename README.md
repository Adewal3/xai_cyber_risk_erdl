# Explainable Risk Decision Layer (ERDL)

Code accompanying the MIT thesis *An Explainable AI Framework for Dynamic Cyber Risk Assessment in
Financial Sector Hybrid Cloud Environments* (Adewale Olore, Miva Open University, 2026). It
implements the six-component ERDL architecture, evaluated on the CICIDS2017 intrusion detection
dataset.

## Component-to-code map

| ERDL Component | Module |
|---|---|
| 1. Multi-Source Data Ingestion and Preprocessing | `src/data_preprocessing.py` |
| 2. XGBoost Threat Classification Engine | `src/classification.py` |
| 3. XAI Explanation Module (SHAP / LIME) | `src/explainability.py` |
| 4. Dynamic Risk Scoring and Recommendation Module | `src/risk_scoring.py` |
| 5. Human Validation and Analyst Review Layer | `src/human_validation.py` |
| 6. Governance, Audit, and Continuous Learning Module | `src/governance.py` |

`notebooks/00_pipeline_overview.ipynb` runs all six components in sequence and contains the saved
outputs reported in the thesis.

## Setup (Apple Silicon Mac)

```bash
# 1. Install Miniforge (ARM64-native conda) if you don't already have a native Python
#    https://github.com/conda-forge/miniforge

# 2. Create and activate an environment
conda create -n erdl python=3.10 -y
conda activate erdl

# 3. Install dependencies
cd xai_cyber_risk_erdl
pip install -r requirements.txt

# 4. Register the environment as a Jupyter kernel
python -m ipykernel install --user --name erdl --display-name "Python (ERDL)"
```

If `pip install shap` tries to build from source and fails, run `xcode-select --install`
first (installs Apple's command-line build tools), then retry.

## Getting the dataset

1. Download CICIDS2017 from the Canadian Institute for Cybersecurity:
   https://www.unb.ca/cic/datasets/ids-2017.html
2. Use the pre-processed CSV version (`MachineLearningCSV.zip`), not the raw pcap files.
3. Unzip the 8 daily CSV files into `data/raw/`. Expected filenames look like
   `Monday-WorkingHours.pcap_ISCX.csv`, `Tuesday-WorkingHours.pcap_ISCX.csv`, and so on.
4. Nothing in `data/raw/` or `data/processed/` is version-controlled (see `.gitignore`). The
   dataset is large and should be obtained from the official source.

Dataset reference: Sharafaldin, I., Lashkari, A. H., and Ghorbani, A. A. (2018). Toward generating
a new intrusion detection dataset and intrusion traffic characterization. *Proceedings of the 4th
International Conference on Information Systems Security and Privacy (ICISSP)*, 108-116.

## Running the pipeline

```bash
conda activate erdl
jupyter lab notebooks/00_pipeline_overview.ipynb
```

Run the cells from top to bottom. Points to be aware of:

- **Training sample.** After SMOTE, the balanced training set is about 25 million rows. The
  notebook trains XGBoost on a 10% stratified sample of it (`USE_SAMPLE = True`,
  `SAMPLE_FRACTION = 0.1`) to fit laptop memory. Set `USE_SAMPLE = False` to train on the full set.
  The test set is never sampled or oversampled.
- **Manual review step.** The analyst review cell uses `real_analyst_decision`, which pauses and
  waits for keyboard input (accept / override / escalate, plus optional notes) for each selected
  instance. "Run All" will appear to stop at this cell until you respond.
- **Hardware.** The reported run used a MacBook Air M1 with 16 GB RAM. Loading, cleaning and SMOTE
  are the most memory-intensive steps.
- **Outputs.** Figures are written to `outputs/figures/` and the audit log to
  `outputs/audit_logs/`. Neither is version-controlled; the notebook keeps the saved outputs
  reported in the thesis.

## Design decisions

- **Random seed**: 42, fixed everywhere for reproducibility.
- **Risk score formula**: `Risk = Threat Probability x Asset Criticality x Vulnerability Exposure`,
  each normalised to [0,1]. Bands: Low below 0.25, Medium 0.25 to below 0.50, High 0.50 to
  below 0.75, Critical 0.75 and above.
- **Asset criticality and vulnerability exposure**: CICIDS2017 does not record which assets matter
  more, so these values are assigned through a simple documented rule (see `ASSET_CRITICALITY_MAP`
  in `src/risk_scoring.py`). They are illustrative and should be adapted to a specific
  institution's asset inventory.
- **Recommendation mapping**: 5 representative SHAP-feature-to-control pairs. The mapping is deliberately scoped to a small, defensible set
  rather than a fully generalised engine.
- **SHAP computation**: uses `TreeExplainer`. Global summary plots are computed on a
  representative subsample (default 3,000 rows) rather than the full test set, to keep
  computation tractable on a laptop.

## Notes

- Hyperparameters, the SMOTE strategy, and the asset criticality scheme reflect the configuration
  used in the thesis. Treat them as a reference baseline, not a production setting.
- `src/human_validation.py` includes a simulated analyst mode for running the pipeline end to end
  without a live reviewer. Simulated decisions demonstrate the workflow only. The reported review
  results come from a manual review pass using `real_analyst_decision`.
- Preprocessing raises a clear error if `data/raw/` is empty.

## Licence

Released under the MIT Licence. See `LICENSE`.
