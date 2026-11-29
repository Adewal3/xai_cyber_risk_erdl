# Explainable Risk Decision Layer (ERDL)

Implementation scaffold for the dissertation *An Explainable AI Framework for Dynamic Cyber Risk
Assessment in Financial Sector Hybrid Cloud Environments* (Chapters 1-3). This code implements the
six-component ERDL architecture described in Chapter 3 of the thesis.

## Component-to-code map

| Chapter 3 Component | Module |
|---|---|
| 1. Multi-Source Data Ingestion and Preprocessing | `src/data_preprocessing.py` |
| 2. XGBoost Threat Classification Engine | `src/classification.py` |
| 3. XAI Explanation Module (SHAP / LIME) | `src/explainability.py` |
| 4. Dynamic Risk Scoring and Recommendation Module | `src/risk_scoring.py` |
| 5. Human Validation and Analyst Review Layer | `src/human_validation.py` |
| 6. Governance, Audit, and Continuous Learning Module | `src/governance.py` |

`notebooks/00_pipeline_overview.ipynb` runs all six components in sequence and is the notebook to
walk through when writing Chapter 4.

## Setup (Apple Silicon Mac)

```bash
# 1. Install Miniforge (ARM64-native conda) if you don't already have a native Python
#    https://github.com/conda-forge/miniforge

# 2. Create and activate an environment
conda create -n erdl python=3.11 -y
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

1. Register and download CICIDS2017 from the Canadian Institute for Cybersecurity:
   https://www.unb.ca/cic/datasets/ids-2017.html
2. Use the pre-cleaned CSV version (`MachineLearningCSV.zip`), not the raw pcap files.
3. Unzip the 8 daily CSV files into `data/raw/`. Expected filenames look like:
   `Monday-WorkingHours.pcap_ISCX.csv`, `Tuesday-WorkingHours.pcap_ISCX.csv`, etc.
4. Nothing in `data/raw/` or `data/processed/` is version-controlled (see `.gitignore`); the
   dataset is large and CICIDS2017's licence requires researchers to download it directly rather
   than redistribute it.

## Design decisions locked in from Chapter 3

- **Random seed**: 42, fixed everywhere for reproducibility (per the non-functional requirements
  in section 3.2.2).
- **Risk score formula**: `Risk = Threat Probability x Asset Criticality x Vulnerability Exposure`,
  each normalised to [0,1]. Bands: Low 0-0.25, Medium 0.26-0.50, High 0.51-0.75, Critical 0.76-1.00.
- **Asset criticality / vulnerability exposure**: CICIDS2017 has no notion of "which asset is more
  important," so these are assigned via a simple, documented rule (see `src/risk_scoring.py`,
  `ASSET_CRITICALITY_MAP`). Adjust this table and cite your justification in Chapter 4.
- **Recommendation mapping**: matches Table 3.2 in the thesis exactly (5 representative
  SHAP-feature-to-control pairs). Extend cautiously; the thesis explicitly scopes this to a small,
  defensible set rather than a fully generalised engine.
- **SHAP computation**: uses `TreeExplainer`, and global summary plots are computed on a
  representative subsample (default 3,000 rows) rather than the full test set, for tractability on
  a laptop. This is stated explicitly in `src/explainability.py` and should be stated in Chapter 4
  as a deliberate, defensible design choice.

## Notes

- This is a scaffold with working logic, not a finished, tuned pipeline. Hyperparameters,
  the exact SMOTE strategy, and the asset-criticality scheme are all things you and your supervisor
  should review and adjust before treating results as final.
- Every module raises clear errors if `data/raw/` is empty, so you'll know immediately if the
  dataset isn't in place.
