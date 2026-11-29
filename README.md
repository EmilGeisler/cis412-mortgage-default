# Predicting Mortgage Default — CIS 412 Team Project

Predicts on approval day whether a U.S. mortgage will default (90+ days late, foreclosure or loss sale)
within its first five years, using 240,000 Freddie Mac loans originated 2009–2020.

**Final model:** logistic regression without class weights — test ROC-AUC 0.787, 38.9% of all defaults
found in the riskiest 10% of loans, and predicted probabilities that match the actual default rates.

## Files

| Path | What it is |
|---|---|
| `Default_Machine_Learning_Freddi_Mac_v3.py` | Full analysis: cleaning, information gain, decision tree, logistic regression, random forest, gradient boosting, imbalanced data, evaluation, expected value, stress test |
| `Build_Dataset_From_Freddie_Mac.py` | Builds the dataset from the raw Freddie Mac sample files (`raw/sample_YYYY/`): joins origination and monthly performance data, and writes the cleaner target without COVID forbearance (`target_excl_forbearance.csv`) |
| `data_merged.csv` | One row per loan (not in the repository) |
| `results/` | Charts (PNG) and tables (CSV) created by the analysis |
| `model/final_model.json` | The final model as a plain formula — used by the app |
| `model/final_logistic_regression.joblib` | The same model as a scikit-learn object |
| `app/streamlit_app.py` | Streamlit app: score a new application |
| `app/requirements.txt` | Packages the app needs |

## Run the analysis

```bash
uv add pandas numpy matplotlib scikit-learn imbalanced-learn joblib
uv run python Default_Machine_Learning_Freddi_Mac_v3.py
```

`data_merged.csv` must be in the same folder as the script. Runtime: about 2–4 minutes.

**Robustness check (Section 20b):** if `target_excl_forbearance.csv` is in the same folder, the script also
trains the same models on a cleaner target that does not count approved COVID forbearance or disaster
delinquencies as default (test ROC-AUC 0.799; stress test predicted 1.37% vs actual 1.52%). Create the file
with `Build_Dataset_From_Freddie_Mac.py` from the raw Freddie Mac sample files (free registration at
freddiemac.com). Without the file, Section 20b is skipped.

## Run the app locally

```bash
uv add streamlit
uv run streamlit run app/streamlit_app.py
```

## Deploy on Streamlit Community Cloud

1. Put this folder in a GitHub repository (the `.gitignore` keeps the data file, the virtual environment
   and course documents out). `model/` and `results/` must be included.
2. Go to share.streamlit.io, sign in with GitHub and create a new app.
3. Choose the repository and branch, and set the main file path to `app/streamlit_app.py`.
4. Deploy. Community Cloud installs the packages from `app/requirements.txt`.

*Course project — not for real lending decisions.*
