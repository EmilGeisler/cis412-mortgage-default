# =========================================================
# MORTGAGE DEFAULT PREDICTION — VERSION 4 (CIS 412 style)
# Freddie Mac loans 2009–2020
# ---------------------------------------------------------
# Input : data_merged.csv in the SAME FOLDER as this script (one row per loan, 240,000 loans)
#         target_excl_forbearance.csv (same folder) — the final target, made by
#         Build_Dataset_From_Freddie_Mac.py from the raw Freddie Mac files
# Output: results/ inside that folder (charts as PNG + tables as CSV)
#         model/final_logistic_regression.joblib (the final model as a scikit-learn object)
#         model/final_model.json (the same model as a plain formula — used by the Streamlit app)
# App   : app/streamlit_app.py  (run:  uv run streamlit run app/streamlit_app.py)
#
# Goal: predict on approval day whether a mortgage will default.
# Default = 90+ days late, foreclosed, or loss sale within 60 months of origination.
#   A 90+ days late month does NOT count when Freddie Mac marks it as an approved forbearance
#   plan (Borrower Assistance Status = F) or a disaster delinquency (Delinquency Due to
#   Disaster = Y). Foreclosures and loss sales always count.
#   Why: in 2020–2021 millions of borrowers paused payments with their lender's approval
#   (COVID forbearance). Freddie Mac reports them as 90+ days late, but most never lost the
#   lender any money. In version 3 these pauses were 63% of all "defaults" and could not be
#   predicted from approval-day data. The original target is kept for comparison (Section 20b).
#
# FINAL MODEL: logistic regression WITHOUT class weights.
#   Why: in version 2 it ranked loans as well as gradient boosting (ROC-AUC 0.787 vs 0.787),
#   it can be explained with odds ratios, and without class weights its predicted
#   probabilities match the real default rates, so they can be used for decisions
#   (expected value threshold) and shown in the app.
#   The decision tree is kept for its readable rules; random forest and gradient boosting
#   are kept as benchmarks.
#
# What is new in version 4 (compared with version 3):
#   - The target does not count approved COVID forbearance / disaster delinquencies as default
#     (default rate 2.69% -> 1.19%); everything else (inputs, methods, settings) is unchanged
#   - Section 20 shows how much of each year's original defaults were forbearance
#   - Section 20b compares the original and the final target on the same loans and split
#   - 2,284 loans from 2020 are no longer in Freddie Mac's current sample files, so they have
#     no forbearance flags and are left out (204,284 loans used instead of 206,568)
#
# What was new in version 3 (compared with version 2):
#   - Logistic regression is the final model; its C (regularization) is chosen with a
#     fitting graph on holdout data
#   - Imbalanced data test is run on the final model and also shows the average
#     predicted probability (what class weights and resampling do to probabilities)
#   - Calibration check: predicted vs actual default rate by risk decile
#   - Data overview: meaning, type, missing values and use of every column (Section 3b)
#   - Training vs test: ROC-AUC, accuracy, precision, recall, F1 and confusion matrices (Section 14b)
#   - Odds ratios in everyday units (per 10 credit score points, per 5 points DTI, ...)
#   - Expected value: both "flag the riskiest X%" and a probability threshold derived
#     from the cost-benefit numbers
#   - Stress test and pre-COVID label check run on the final model
#   - The final model is saved for the Streamlit app
#
# Course concepts used:
#   entropy and information gain, decision tree (criterion='entropy'), logistic regression,
#   odds and odds ratios, regularization, fitting graphs, holdout evaluation,
#   cross-validation, imbalanced data (class weights, under-/oversampling, SMOTE),
#   ensemble methods (bagging, random forest, boosting), confusion matrix, ROC/AUC,
#   lift, cumulative response, expected value.
#
# Packages: pandas, numpy, matplotlib, scikit-learn, imbalanced-learn, joblib
#   uv project (PyCharm terminal):  uv add pandas numpy matplotlib scikit-learn imbalanced-learn joblib
#   Spyder / Anaconda console:      pip install imbalanced-learn
#
# Run everything: run the file. In Spyder or PyCharm scientific mode you can also run
# one section at a time (the "# %%" lines mark the sections).
# Runtime: about 2–4 minutes.
# =========================================================


# %% Section 0 — Setup

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.tree import DecisionTreeClassifier, plot_tree, export_text
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.pipeline import make_pipeline
from sklearn.metrics import roc_auc_score, roc_curve, recall_score, precision_score
import joblib

# Project folder = the folder this script is saved in ("./").
# __file__ is the script's own path; if it is not available (e.g. code pasted into a
# console), the current working directory is used instead.
try:
    project = os.path.dirname(os.path.abspath(__file__))
except NameError:
    project = os.getcwd()
data_file = os.path.join(project, 'data_merged.csv')
target_file = os.path.join(project, 'target_excl_forbearance.csv')
results = os.path.join(project, 'results')
os.makedirs(results, exist_ok=True)

pd.set_option('display.width', 200)
pd.set_option('display.max_columns', 20)


def save_and_show(name):
    """Save the current chart as a PNG in the results folder, then display it."""
    plt.tight_layout()
    plt.savefig(os.path.join(results, name), dpi=150)
    plt.show()


def save_table(table, name, **kwargs):
    """Save a table as CSV in the results folder."""
    table.to_csv(os.path.join(results, name), **kwargs)


# %% Section 1 — Load the master file and the final target
# data_merged.csv: one row per loan — origination variables + outcome (default, default_month,
#   actual_loss), where default counts every 90+ days late month (the ORIGINAL target).
# target_excl_forbearance.csv: the FINAL target for the same loans, built from Freddie Mac's
#   monthly files, where approved forbearance / disaster delinquencies do not count.

data = pd.read_csv(data_file, low_memory=False,
                   dtype={'loan_id': str, 'msa': str, 'zip3': str, 'pre_harp_id': str})
file_columns = data.shape[1]
file_loans = len(data)
print('Shape of data_merged.csv:', data.shape)                   # should be (240000, 35)

final_target = pd.read_csv(target_file, dtype={'loan_id': str}).set_index('loan_id')
in_target_file = data['loan_id'].isin(final_target.index)
print('Loans not in the current Freddie Mac sample files (no forbearance flags, left out):',
      int((~in_target_file).sum()), '| by year:', data.loc[~in_target_file, 'vintage'].value_counts().to_dict())
not_in_sample = int((~in_target_file).sum())
data = data[in_target_file].reset_index(drop=True)
data['default_original'] = data['default']
data['default_month_original'] = data['default_month']
data['default'] = data['loan_id'].map(final_target['default_excl_forbearance']).astype(int)
data['default_month'] = data['loan_id'].map(final_target['default_month_excl_forbearance'])
print('Original target identical in both files (%):',
      round((data['default_original'] == data['loan_id'].map(final_target['default'])).mean() * 100, 3))

print('Loans:', len(data))
print('Original defaults (forbearance counted):', int(data['default_original'].sum()),
      '| rate:', round(data['default_original'].mean() * 100, 3), '%')
print('Total defaults:', int(data['default'].sum()))
print('Overall default rate:', round(data['default'].mean() * 100, 3), '%')

per_year = data.groupby('vintage').agg(loans=('loan_id', 'count'), defaults=('default', 'sum'),
                                       defaults_original=('default_original', 'sum'))
per_year['default_rate_%'] = per_year['defaults'] / per_year['loans'] * 100
per_year['default_rate_original_%'] = per_year['defaults_original'] / per_year['loans'] * 100
print(per_year.round(3))
save_table(per_year.round(3), '01_default_rate_by_year.csv')


# %% Section 2 — When do loans default?

defaults = data[data['default'] == 1]
loan_year = pd.cut(defaults['default_month'], bins=[-1, 12, 24, 36, 48, 60],
                   labels=['Year 1', 'Year 2', 'Year 3', 'Year 4', 'Year 5'])
counts = loan_year.value_counts().sort_index()
timing = pd.DataFrame({'Defaults': counts,
                       '% of all defaults': (counts / counts.sum() * 100).round(2)})
print(timing)
save_table(timing, '02_defaults_by_loan_year.csv')

per_month = defaults['default_month'].value_counts().sort_index().reindex(range(0, 61), fill_value=0)
cumulative = per_month.cumsum() / len(data) * 100
plt.figure(figsize=(9, 4))
plt.plot(cumulative.index, cumulative.values)
plt.xlabel('Months since origination')
plt.ylabel('% of all loans defaulted')
plt.title('Cumulative default rate, loans originated 2009–2020')
plt.grid(True)
save_and_show('02_cumulative_default_rate.png')


# %% Section 3 — Clean the data
# Remove HARP loans, placeholder codes -> missing, consistent number of borrowers,
# drop unusable columns (ZIP/metro for fairness, IDs, dates, one-value, >50% missing).

clean = data.copy()
for col in clean.select_dtypes(include=['object', 'string']).columns:
    clean[col] = clean[col].str.strip()

harp_removed = int((clean['harp'] == 'Y').sum())
clean = clean[clean['harp'] != 'Y'].copy()

number_codes = {'credit_score': [9999], 'vantage_score': [9999], 'mi_pct': [999],
                'cltv': [999], 'ltv': [999], 'dti': [999], 'num_units': [99],
                'num_borrowers': [99], 'valuation_method': [7]}
for col, codes in number_codes.items():
    clean[col] = clean[col].replace(codes, np.nan)

text_codes = {'first_time_buyer': ['9'], 'occupancy': ['9'], 'channel': ['9'],
              'loan_purpose': ['9'], 'property_type': ['99'], 'special_program': ['9']}
for col, codes in text_codes.items():
    clean[col] = clean[col].replace(codes, np.nan)

clean['multiple_borrowers'] = (clean['num_borrowers'] >= 2).astype(float)
clean.loc[clean['num_borrowers'].isna(), 'multiple_borrowers'] = np.nan
clean = clean.drop(columns=['num_borrowers'])

keep_always = ['loan_id', 'vintage', 'default', 'default_month', 'actual_loss',
               'default_original', 'default_month_original']
drop_always = ['zip3', 'msa', 'pre_harp_id', 'harp', 'maturity_date', 'first_payment_date']
one_value = [c for c in clean.columns if c not in keep_always and clean[c].nunique(dropna=True) <= 1]
mostly_missing = [c for c in clean.columns if c not in keep_always and clean[c].isna().mean() > 0.5]
to_drop = sorted(set(drop_always + one_value + mostly_missing))
clean = clean.drop(columns=to_drop)

clean['high_dti'] = (clean['dti'] > 43).astype(float).where(clean['dti'].notna())
clean['low_equity'] = (clean['ltv'] > 95).astype(float).where(clean['ltv'].notna())

print('HARP loans removed:', harp_removed)
print('Columns dropped:', to_drop)
print('Shape after cleaning:', clean.shape)
print('Default rate after cleaning:', round(clean['default'].mean() * 100, 3), '%')


# %% Section 3b — Data overview and data quality
# One row per original column: what it means, its type, how many values are blank or
# placeholder codes (e.g. 9999 = credit score not available), and what we did with it.
# Missing shares are measured on the loans we keep (HARP loans removed).

descriptions = {
    'credit_score': 'Borrower credit score at origination', 'first_payment_date': 'First payment date (YYYYMM)',
    'first_time_buyer': 'First-time homebuyer (Y/N)', 'maturity_date': 'Maturity date (YYYYMM)',
    'msa': 'Metropolitan area code', 'mi_pct': 'Mortgage insurance coverage (%)',
    'num_units': 'Number of housing units (1-4)', 'occupancy': 'Primary home, second home or investment',
    'cltv': 'Combined loan-to-value incl. other loans (%)', 'dti': 'Debt-to-income ratio (%)',
    'orig_upb': 'Loan amount ($)', 'ltv': 'Loan-to-value (%)', 'orig_rate': 'Interest rate (%)',
    'channel': 'Retail, broker or correspondent', 'prepay_penalty': 'Prepayment penalty (Y/N)',
    'amort_type': 'Amortization type (fixed rate)', 'state': 'Property state', 'property_type': 'Single-family, condo, PUD, ...',
    'zip3': 'First 3 digits of ZIP code', 'loan_id': 'Loan ID', 'loan_purpose': 'Purchase or refinance',
    'loan_term': 'Loan term (months)', 'num_borrowers': 'Number of borrowers', 'seller_name': 'Lender that sold the loan',
    'super_conforming': 'Super-conforming (high-cost area) loan', 'pre_harp_id': 'Earlier loan ID for HARP loans',
    'special_program': 'Affordable-housing program indicator', 'harp': 'HARP refinance (Y/N)',
    'valuation_method': 'How the home value was set', 'interest_only': 'Interest-only loan (Y/N)',
    'vantage_score': 'Alternative credit score', 'vintage': 'Origination year',
    'default': 'TARGET: default within 60 months, forbearance not counted (1/0)',
    'default_month': 'Month of default (payment history)',
    'default_original': 'Original target: every 90+ days late month counts (1/0)',
    'default_month_original': 'Month of default, original target',
    'actual_loss': 'Loss on the loan, $ (payment history)'}
reasons = {'zip3': 'Dropped: can stand in for race (fairness)', 'msa': 'Dropped: can stand in for race (fairness)',
           'loan_id': 'ID only', 'pre_harp_id': 'Dropped: ID', 'harp': 'Used to remove HARP loans',
           'maturity_date': 'Dropped: date (loan term kept)', 'first_payment_date': 'Dropped: date (loan term kept)',
           'num_borrowers': 'Input, as multiple_borrowers (1 vs 2+)', 'vintage': 'Used for the split and stress test only',
           'default': 'Target', 'default_month': 'Used only to build the target', 'actual_loss': 'Used only to build the target',
           'default_original': 'Comparison only (Section 20b)', 'default_month_original': 'Comparison only (Section 20)'}
kept_loans = data['harp'].astype(str).str.strip() != 'Y'
all_codes = {**number_codes, **text_codes}
rows = []
for col in data.columns:
    raw = data.loc[kept_loans, col]
    raw_stripped = raw.str.strip() if raw.dtype == object or str(raw.dtype).startswith('str') else raw
    blank = raw_stripped.isna() | (raw_stripped.astype(str) == '')
    placeholder = raw_stripped.isin(all_codes.get(col, [])) & ~blank
    if col in reasons:
        role = reasons[col]
    elif col in mostly_missing:
        role = 'Dropped: more than 50% missing'
    elif col in one_value:
        role = 'Dropped: only one value'
    else:
        role = 'Input'
    rows.append({'Column': col, 'Meaning': descriptions.get(col, ''),
                 'Type': 'Number' if pd.api.types.is_numeric_dtype(data[col]) else 'Category',
                 'Distinct values': int(raw_stripped.nunique(dropna=True)),
                 'Blank (%)': blank.mean() * 100, 'Placeholder code (%)': placeholder.mean() * 100,
                 'Missing in total (%)': (blank | placeholder).mean() * 100, 'Use': role})
for col, meaning in [('multiple_borrowers', 'NEW: 2 or more borrowers (1/0)'),
                     ('high_dti', 'NEW: debt-to-income above 43% (1/0)'),
                     ('low_equity', 'NEW: loan-to-value above 95% (1/0)')]:
    rows.append({'Column': col, 'Meaning': meaning, 'Type': 'Number', 'Distinct values': int(clean[col].nunique()),
                 'Blank (%)': np.nan, 'Placeholder code (%)': np.nan,
                 'Missing in total (%)': clean[col].isna().mean() * 100, 'Use': 'Input (feature engineering)'})
data_overview = pd.DataFrame(rows)
print('Loans:', len(data), '| columns in data_merged.csv:', file_columns, '| HARP loans removed:', harp_removed,
      '| loans kept:', len(clean), '| defaults kept:', int(clean['default'].sum()))
print(data_overview.round(2).to_string(index=False))
save_table(data_overview.round(3), '03b_data_overview.csv', index=False)

structure = pd.Series({'Loans in the file': file_loans, 'Columns in the file': file_columns,
                       'Loans not in the current Freddie Mac sample (left out)': not_in_sample,
                       'HARP loans removed': harp_removed, 'Loans used': len(clean),
                       'Defaults among loans used': int(clean['default'].sum()),
                       'Default rate (%)': round(clean['default'].mean() * 100, 2),
                       'Defaults among loans used, original target': int(clean['default_original'].sum()),
                       'Default rate, original target (%)': round(clean['default_original'].mean() * 100, 2),
                       'Number columns used as inputs': int((data_overview['Use'].isin(['Input', 'Input (feature engineering)'])
                                                            & (data_overview['Type'] == 'Number')).sum()),
                       'Category columns used as inputs': int((data_overview['Use'].isin(['Input', 'Input (feature engineering)'])
                                                              & (data_overview['Type'] == 'Category')).sum())},
                      name='Value')
print(structure.to_string())
save_table(structure, '03b_data_structure.csv')

chart = data_overview[(data_overview['Missing in total (%)'] >= 0.005)                       # leave out ~0%
                      & ~data_overview['Column'].str.startswith('default')].sort_values('Missing in total (%)')
used = chart['Use'].str.startswith('Input')
plt.figure(figsize=(9, 0.38 * len(chart) + 1.2))
bars = plt.barh(chart['Column'], chart['Missing in total (%)'], color=np.where(used, '#257de0', '#a0a0a0'))
for bar, value in zip(bars, chart['Missing in total (%)']):
    plt.text(bar.get_width() + 0.8, bar.get_y() + bar.get_height() / 2,
             f'{value:.1f}%' if value >= 0.1 else f'{value:.2f}%', va='center', fontsize=8)
plt.xlabel('% of loans with a blank or placeholder value (HARP loans removed)')
plt.title('Missing values by column — blue: model input, gray: not used as input')
plt.xlim(0, 110)
save_and_show('03b_missing_values.png')


# %% Section 4 — Explore: default rate by group

ranges = {'credit_score': [300, 620, 660, 700, 740, 780, 850],
          'ltv': [0, 60, 80, 90, 95, 100, 1000],
          'dti': [0, 20, 30, 36, 43, 50, 100]}
titles = {'credit_score': 'Credit score', 'ltv': 'Loan-to-value (%)', 'dti': 'Debt-to-income (%)'}

fig, axes = plt.subplots(1, 3, figsize=(16, 4))
for ax, (col, bins) in zip(axes, ranges.items()):
    table = clean.groupby(pd.cut(clean[col], bins=bins), observed=True)['default'].agg(['count', 'mean'])
    table['default_rate_%'] = table['mean'] * 100
    print(f'\n{titles[col]}:')
    print(table[['count', 'default_rate_%']].round(2))
    ax.bar(table.index.astype(str), table['default_rate_%'])
    ax.set_title(f'Default rate by {titles[col]}')
    ax.set_ylabel('Default rate (%)')
    ax.tick_params(axis='x', rotation=45)
save_and_show('04_default_rate_by_risk_measure.png')


# %% Section 5 — Information gain of each attribute
# Entropy measures how mixed a group is (0 = all the same outcome).
# Information gain = entropy of all loans - weighted entropy after splitting on the attribute.
# Numeric attributes are split into 5 equal-sized groups (quintiles); missing = its own group.
# The higher the information gain, the more the attribute separates defaults from non-defaults.

def entropy_of_rate(p):
    """Entropy (in bits) of a group where a share p of loans default."""
    if p == 0 or p == 1:
        return 0.0
    return -(p * np.log2(p) + (1 - p) * np.log2(1 - p))


def information_gain(table, col, target='default'):
    x = table[col]
    if pd.api.types.is_numeric_dtype(x) and x.nunique() > 10:
        groups = pd.qcut(x, q=5, duplicates='drop').astype(str)
    else:
        groups = x.astype(str)
    parent = entropy_of_rate(table[target].mean())
    children = table.groupby(groups)[target].agg(['mean', 'count'])
    weighted = sum(row['count'] / len(table) * entropy_of_rate(row['mean'])
                   for _, row in children.iterrows())
    return parent - weighted


not_inputs = ['loan_id', 'vintage', 'default', 'default_month', 'actual_loss', 'default_original', 'default_month_original']
attributes = [c for c in clean.columns if c not in not_inputs]

parent_entropy = entropy_of_rate(clean['default'].mean())
ig = pd.Series({col: information_gain(clean, col) for col in attributes}).sort_values(ascending=False)
ig_table = pd.DataFrame({'information_gain_bits': ig.round(5),
                         '%_of_starting_entropy': (ig / parent_entropy * 100).round(2)})
print('Starting entropy (all loans):', round(parent_entropy, 5), 'bits')
print(ig_table)
save_table(ig_table, '05_information_gain.csv')

plt.figure(figsize=(8, 6))
ig.sort_values().plot(kind='barh')
plt.xlabel('Information gain (bits)')
plt.title('Information gain of each attribute for predicting default')
save_and_show('05_information_gain.png')


# %% Section 6 — Prepare the inputs for the models
# - Small states (< 0.5% of loans) and sellers (< 1%) grouped into OTHER
# - Category attributes turned into 0/1 columns (one-hot encoding), e.g. state=FL
# - Missing numbers filled with the training median (done after the split)

df = clean.copy()
for col, min_share in [('state', 0.005), ('seller_name', 0.01)]:
    share = df[col].value_counts(normalize=True)
    df[col] = df[col].where(df[col].isin(share[share >= min_share].index), 'OTHER')

num_cols = [c for c in attributes if pd.api.types.is_numeric_dtype(df[c])]
cat_cols = [c for c in attributes if c not in num_cols]
dummies = pd.get_dummies(df[cat_cols].fillna('Unknown'), prefix=cat_cols, prefix_sep='=', dtype=int)
X_all = pd.concat([df[num_cols], dummies], axis=1)
y_all = df['default'].astype(int)

print('Number attributes:', num_cols)
print('Category attributes:', cat_cols)
print('Total input columns after one-hot encoding:', X_all.shape[1])


def fill_missing(train_X, test_X):
    """Fill missing numbers with the TRAINING median (no information from the test set)."""
    medians = train_X.median()
    return train_X.fillna(medians), test_X.fillna(medians)


def top_share_flags(proba, share):
    """True for the riskiest `share` of loans (e.g. 0.10 = riskiest 10%)."""
    n = int(round(len(proba) * share))
    flags = np.zeros(len(proba), dtype=bool)
    flags[np.argsort(-proba, kind='stable')[:n]] = True
    return flags


def lift_table(y, proba):
    rank = pd.Series(proba, index=y.index).rank(method='first', ascending=False)
    decile = pd.qcut(rank, 10, labels=[f'D{i}' for i in range(1, 11)])
    t = pd.DataFrame({'default': y, 'decile': decile}) \
          .groupby('decile', observed=True)['default'].agg(loans='count', defaults='sum')
    t['default_rate_%'] = t['defaults'] / t['loans'] * 100
    t['%_of_all_defaults'] = t['defaults'] / t['defaults'].sum() * 100
    t['cumulative_%_of_defaults'] = t['%_of_all_defaults'].cumsum()
    t['lift'] = (t['defaults'] / t['loans']) / y.mean()
    return t


# %% Section 7 — Main split: random 80/20, stratified by year and default

strata = df['vintage'].astype(str) + '_' + y_all.astype(str)
idx_train, idx_test = train_test_split(df.index, test_size=0.2, random_state=42, stratify=strata)
X_train, X_test = fill_missing(X_all.loc[idx_train], X_all.loc[idx_test])
y_train, y_test = y_all.loc[idx_train], y_all.loc[idx_test]

print('Training loans:', len(X_train), '| default rate:', round(y_train.mean() * 100, 3), '%')
print('Test loans:    ', len(X_test), '| default rate:', round(y_test.mean() * 100, 3), '%')


# %% Section 8 — Fitting graph: choosing the tree depth
# The training loans are split again: 75% to grow trees, 25% holdout to check them.
# A deeper tree always fits the training data better, but past a point it starts
# memorizing noise (overfitting) and the holdout score stops improving or drops.
# The depth with the best HOLDOUT ROC-AUC is kept.

X_fit, X_hold, y_fit, y_hold = train_test_split(X_train, y_train, test_size=0.25,
                                                random_state=42, stratify=y_train)
depths = range(1, 16)
fit_auc, hold_auc = [], []
for d in depths:
    tree_d = DecisionTreeClassifier(criterion='entropy', max_depth=d,
                                    min_samples_leaf=50, random_state=42)
    tree_d.fit(X_fit, y_fit)
    fit_auc.append(roc_auc_score(y_fit, tree_d.predict_proba(X_fit)[:, 1]))
    hold_auc.append(roc_auc_score(y_hold, tree_d.predict_proba(X_hold)[:, 1]))

fitting = pd.DataFrame({'depth': list(depths), 'training_AUC': fit_auc, 'holdout_AUC': hold_auc})
best_depth = int(fitting.loc[fitting['holdout_AUC'].idxmax(), 'depth'])
print(fitting.round(4).to_string(index=False))
print('Best depth (highest holdout ROC-AUC):', best_depth)
save_table(fitting.round(4), '08_fitting_graph.csv', index=False)

plt.figure(figsize=(8, 4))
plt.plot(fitting['depth'], fitting['training_AUC'], marker='o', label='Training data')
plt.plot(fitting['depth'], fitting['holdout_AUC'], marker='o', label='Holdout data')
plt.axvline(best_depth, color='red', linestyle='--', label=f'Chosen depth ({best_depth})')
plt.xlabel('Tree depth')
plt.ylabel('ROC-AUC')
plt.title('Fitting graph — decision tree (entropy)')
plt.legend()
plt.grid(True)
save_and_show('08_fitting_graph.png')


# %% Section 9 — Final decision tree: train and evaluate on the test set
# Trained on all training loans with the chosen depth.
# Policy: flag the riskiest 10% of loans (a realistic lender rule).

tree = DecisionTreeClassifier(criterion='entropy', max_depth=best_depth,
                              min_samples_leaf=50, random_state=42)
tree.fit(X_train, y_train)
tree_proba = tree.predict_proba(X_test)[:, 1]
tree_auc = roc_auc_score(y_test, tree_proba)
print('Decision tree — test ROC-AUC:', round(tree_auc, 4))

flags = top_share_flags(tree_proba, 0.10)
confusion = pd.crosstab(pd.Series(y_test.values, name='Actual'),
                        pd.Series(np.where(flags, 'Flagged (risky)', 'Not flagged'), name='Model'))
confusion.index = ['No default', 'Default']
print('\nConfusion matrix — flagging the riskiest 10%:')
print(confusion)
caught = int((flags & (y_test.values == 1)).sum())
print('Defaults caught:', caught, 'of', int(y_test.sum()),
      f'({caught / y_test.sum() * 100:.2f}%)')
print('Precision (share of flagged loans that defaulted):',
      f'{y_test.values[flags].mean() * 100:.2f}%')
save_table(confusion, '09_confusion_matrix_top10.csv')


# %% Section 10 — Read the tree: rules and most important attributes
# The chart shows the first 3 levels of the tree. Each box shows the rule,
# the share of loans and the share that defaulted (value = [no default, default]).

plt.figure(figsize=(24, 10))
plot_tree(tree, max_depth=3, feature_names=list(X_train.columns),
          class_names=['No default', 'Default'], filled=True, proportion=True,
          impurity=True, fontsize=8)
plt.title('Decision tree — first 3 levels')
save_and_show('10_decision_tree_top3.png')

rules = export_text(tree, feature_names=list(X_train.columns), max_depth=3)
print(rules)
with open(os.path.join(results, '10_decision_tree_rules.txt'), 'w') as f:
    f.write(rules)

# Importance = total entropy reduction from each attribute's splits
importance = pd.Series(tree.feature_importances_, index=X_train.columns)
importance = importance.groupby(lambda name: name.split('=')[0]).sum().sort_values(ascending=False)
print('\nAttribute importance in the tree (share of total entropy reduction):')
print((importance * 100).round(2).head(15))
save_table((importance * 100).round(2), '10_tree_attribute_importance.csv')

plt.figure(figsize=(8, 6))
(importance.head(15) * 100).sort_values().plot(kind='barh')
plt.xlabel('% of total entropy reduction')
plt.title('Most important attributes in the decision tree')
save_and_show('10_tree_attribute_importance.png')


# %% Section 11 — Final model: logistic regression, choosing C with a fitting graph
# Logistic regression models the log-odds of default as a weighted sum of the attributes:
#     log( p / (1 - p) ) = b0 + b1*x1 + b2*x2 + ...
#   p / (1 - p) is the ODDS of default; each coefficient b says how much the log-odds change
#   when that attribute goes up by one unit (Section 16 turns this into odds ratios).
# The inputs are standardized first (as in Lab 3), so the regularization treats all
# attributes alike.
# C controls regularization (complexity control): a small C pushes the coefficients towards 0
# (simpler model, may underfit); a large C lets them fit the training data freely.
# NO class weights: Section 13 shows they do not improve the ranking (ROC-AUC) but make the
# predicted probabilities far too high.

def make_logit(C, class_weight=None):
    """Standardize the inputs, then fit a logistic regression."""
    return make_pipeline(StandardScaler(),
                         LogisticRegression(C=C, class_weight=class_weight, max_iter=5000))


C_values = [0.0001, 0.001, 0.01, 0.1, 1, 10]
rows = []
for C in C_values:
    m = make_logit(C).fit(X_fit, y_fit)
    rows.append({'C': C,
                 'training_AUC': roc_auc_score(y_fit, m.predict_proba(X_fit)[:, 1]),
                 'holdout_AUC': roc_auc_score(y_hold, m.predict_proba(X_hold)[:, 1])})
logit_fitting = pd.DataFrame(rows)
best_C = float(logit_fitting.loc[logit_fitting['holdout_AUC'].idxmax(), 'C'])
logit_hold_auc = float(logit_fitting['holdout_AUC'].max())
print(logit_fitting.round(4).to_string(index=False))
print('Chosen C (highest holdout ROC-AUC):', best_C)
save_table(logit_fitting.round(4), '11_logit_fitting_graph.csv', index=False)

plt.figure(figsize=(8, 4))
plt.semilogx(logit_fitting['C'], logit_fitting['training_AUC'], marker='o', label='Training data')
plt.semilogx(logit_fitting['C'], logit_fitting['holdout_AUC'], marker='o', label='Holdout data')
plt.axvline(best_C, color='red', linestyle='--', label=f'Chosen C = {best_C:g}')
plt.xlabel('C (log scale)  —  left: strong regularization, right: weak')
plt.ylabel('ROC-AUC')
plt.title('Fitting graph — logistic regression')
plt.legend()
plt.grid(True)
save_and_show('11_logit_fitting_graph.png')

BOOST_SETTINGS = dict(learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=100,
                      l2_regularization=1.0, early_stopping=False, random_state=42)


def make_model(kind):
    """Return a new, untrained model. kind = 'logit', 'tree', 'forest' or 'boost'."""
    if kind == 'logit':
        return make_logit(best_C)
    if kind == 'tree':
        return DecisionTreeClassifier(criterion='entropy', max_depth=best_depth,
                                      min_samples_leaf=50, random_state=42)
    if kind == 'forest':
        return RandomForestClassifier(n_estimators=300, min_samples_leaf=100, max_features='sqrt',
                                      n_jobs=-1, random_state=42)
    if kind == 'boost':
        return HistGradientBoostingClassifier(max_iter=best_trees, **BOOST_SETTINGS)


def top_share_caught(y, proba, share):
    """% of all defaults found among the riskiest `share` of loans."""
    return y.values[top_share_flags(proba, share)].sum() / y.sum() * 100


# %% Section 12 — Benchmarks: random forest (bagging) and gradient boosting
# Bagging / random forest: many trees, each grown on a bootstrap sample of the loans and
#   a random subset of attributes at every split; their predictions are averaged.
#   Main effect: lower VARIANCE.
# Boosting: small trees are grown one after another; each new tree focuses on the loans
#   the previous trees predicted badly. Main effect: lower BIAS.
# Fitting graph for boosting: we keep the number of trees with the best HOLDOUT ROC-AUC.

tree_hold_auc = float(fitting.loc[fitting['depth'] == best_depth, 'holdout_AUC'].iloc[0])

forest_h = make_model('forest').fit(X_fit, y_fit)
forest_hold_auc = roc_auc_score(y_hold, forest_h.predict_proba(X_hold)[:, 1])
print('Random forest (300 trees) — holdout ROC-AUC:', round(forest_hold_auc, 4))

boost_h = HistGradientBoostingClassifier(max_iter=1000, **BOOST_SETTINGS).fit(X_fit, y_fit)
checkpoints = [10, 25, 50, 100, 150, 200, 300, 400, 500, 600, 700, 800, 1000]
rows = []
stages = zip(boost_h.staged_predict_proba(X_fit), boost_h.staged_predict_proba(X_hold))
for n_trees, (p_fit, p_hold) in enumerate(stages, start=1):
    if n_trees in checkpoints:
        rows.append({'trees': n_trees,
                     'training_AUC': roc_auc_score(y_fit, p_fit[:, 1]),
                     'holdout_AUC': roc_auc_score(y_hold, p_hold[:, 1])})
boost_fitting = pd.DataFrame(rows)
best_trees = int(boost_fitting.loc[boost_fitting['holdout_AUC'].idxmax(), 'trees'])
boost_hold_auc = float(boost_fitting['holdout_AUC'].max())
print(boost_fitting.round(4).to_string(index=False))
print('Best number of boosting trees (highest holdout ROC-AUC):', best_trees)
save_table(boost_fitting.round(4), '12_boosting_fitting_graph.csv', index=False)

plt.figure(figsize=(8, 4))
plt.plot(boost_fitting['trees'], boost_fitting['training_AUC'], marker='o', label='Training data')
plt.plot(boost_fitting['trees'], boost_fitting['holdout_AUC'], marker='o', label='Holdout data')
plt.axvline(best_trees, color='red', linestyle='--', label=f'Chosen ({best_trees} trees)')
plt.xlabel('Number of boosting trees')
plt.ylabel('ROC-AUC')
plt.title('Fitting graph — gradient boosting')
plt.legend()
plt.grid(True)
save_and_show('12_boosting_fitting_graph.png')


# %% Section 13 — Imbalanced data: class weights and resampling on the final model
# Only about 2.7% of loans default. The methods from Lab 5 / lecture 6:
#   - Class weights          : each default counts about 36x as much while training
#   - Random under-sampling  : drop random non-defaults until the training data is 50/50
#   - Random oversampling    : copy random defaults until the training data is 50/50
#   - SMOTE                  : create synthetic defaults between a default and its nearest
#                              default neighbours, until 50/50
# 5-fold cross-validation on the training loans. In every fold the resampling is done on
# the training part ONLY; the validation part keeps the real default rate.
#
# The inputs are converted to float first: with 0/1 integer columns SMOTE's synthetic values
# (e.g. state=FL = 0.4) are cut back to 0, leaving most synthetic defaults with no state.
# Even with floats SMOTE is a poor fit for 0/1 category columns: it creates loans with "half"
# categories that no real loan has (in version 2, gradient boosting learned to spot these
# synthetic rows). SMOTENC is the SMOTE version for category attributes.
#
# How to read the table:
#   ROC-AUC = how well the model RANKS loans from risky to safe (all thresholds at once).
#   Average predicted probability: should be close to the real default rate (about 2.7%).
#   Recall / precision are measured at the standard threshold of 0.5.
#   Class weights and resampling make the model believe defaults are common, so all
#   probabilities move up (more loans pass 0.5: higher recall, very low precision).
#   The ranking — and so ROC-AUC — hardly changes.

try:
    from imblearn.under_sampling import RandomUnderSampler
    from imblearn.over_sampling import RandomOverSampler, SMOTE
    have_imblearn = True
except ImportError:
    have_imblearn = False
    print('imbalanced-learn is not installed (uv add imbalanced-learn  /  pip install imbalanced-learn).')
    print('This section is skipped; the rest of the script still works.')

if have_imblearn:
    methods = {'No resampling (final model)': None,
               'Class weights (balanced)': 'class_weights',
               'Random under-sampling': RandomUnderSampler(random_state=0),
               'Random oversampling': RandomOverSampler(random_state=0),
               'SMOTE': SMOTE(k_neighbors=5, random_state=0)}
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    X_cv = X_train.astype(float)
    rows = []
    for name, sampler in methods.items():
        aucs, mean_probs, recalls, precisions = [], [], [], []
        for fit_rows, val_rows in cv.split(X_cv, y_train):
            X_a, y_a = X_cv.iloc[fit_rows], y_train.iloc[fit_rows]
            X_b, y_b = X_cv.iloc[val_rows], y_train.iloc[val_rows]
            if sampler == 'class_weights':
                model = make_logit(best_C, class_weight='balanced')
            else:
                model = make_logit(best_C)
                if sampler is not None:
                    X_a, y_a = sampler.fit_resample(X_a, y_a)      # training part only
            model.fit(X_a, y_a)
            p = model.predict_proba(X_b)[:, 1]
            aucs.append(roc_auc_score(y_b, p))
            mean_probs.append(p.mean())
            recalls.append(recall_score(y_b, p >= 0.5, zero_division=0))
            precisions.append(precision_score(y_b, p >= 0.5, zero_division=0))
        rows.append({'Method': name,
                     'ROC-AUC (mean)': np.mean(aucs), 'ROC-AUC (std)': np.std(aucs),
                     'Average predicted probability (%)': np.mean(mean_probs) * 100,
                     'Recall at 0.5': np.mean(recalls), 'Precision at 0.5': np.mean(precisions)})
    imbalance = pd.DataFrame(rows).set_index('Method')
    print('Real default rate in the training loans:', round(y_train.mean() * 100, 2), '%')
    print('5-fold cross-validation (logistic regression):')
    print(imbalance.round(4))
    save_table(imbalance.round(4), '13_imbalanced_data_comparison.csv')

    fig, axes = plt.subplots(1, 2, figsize=(13, 4), sharey=True)
    axes[0].errorbar(imbalance['ROC-AUC (mean)'], range(len(imbalance)),
                     xerr=imbalance['ROC-AUC (std)'], fmt='o', capsize=4)
    axes[0].set_xlabel('ROC-AUC (mean ± 1 std over 5 folds)')
    axes[0].set_title('Ranking quality')
    axes[0].grid(True, axis='x')
    axes[1].barh(range(len(imbalance)), imbalance['Average predicted probability (%)'])
    axes[1].axvline(y_train.mean() * 100, color='red', linestyle='--', label='Real default rate')
    axes[1].set_xlabel('Average predicted probability of default (%)')
    axes[1].set_title('Are the probabilities realistic?')
    axes[1].legend()
    axes[0].set_yticks(range(len(imbalance)))
    axes[0].set_yticklabels(imbalance.index)
    axes[0].invert_yaxis()
    save_and_show('13_imbalanced_data_comparison.png')


# %% Section 14 — Model comparison on the test set
# All choices (tree depth, C, number of boosting trees) were made on holdout data.
# The test set is used only here, so its scores are an honest estimate for new loans.
# The final model is logistic regression: its holdout ROC-AUC is within noise of the best
# benchmark, and it gives explainable odds ratios and realistic probabilities.

FINAL = 'logit'
names = {'logit': f'Logistic regression (C={best_C:g}) — FINAL',
         'tree': f'Decision tree (depth {best_depth})',
         'forest': 'Random forest (300 trees)',
         'boost': f'Gradient boosting ({best_trees} trees)'}
holdout_scores = {'logit': logit_hold_auc, 'tree': tree_hold_auc,
                  'forest': forest_hold_auc, 'boost': boost_hold_auc}

final_models = {'tree': tree}                    # the tree from Section 9 (already trained)
for kind in ['logit', 'forest', 'boost']:
    final_models[kind] = make_model(kind).fit(X_train, y_train)
final_models = {k: final_models[k] for k in ['logit', 'tree', 'forest', 'boost']}
test_proba = {kind: m.predict_proba(X_test)[:, 1] for kind, m in final_models.items()}
final_model, final_proba = final_models[FINAL], test_proba[FINAL]

comparison = pd.DataFrame({
    'Holdout ROC-AUC': [holdout_scores[k] for k in test_proba],
    'Test ROC-AUC': [roc_auc_score(y_test, p) for p in test_proba.values()],
    'Defaults caught in riskiest 10% (%)': [top_share_caught(y_test, p, 0.10) for p in test_proba.values()],
    'Defaults caught in riskiest 20% (%)': [top_share_caught(y_test, p, 0.20) for p in test_proba.values()],
    'Average predicted probability (%)': [p.mean() * 100 for p in test_proba.values()],
}, index=[names[k] for k in test_proba])
print('Real default rate in the test loans:', round(y_test.mean() * 100, 2), '%')
print(comparison.round(4))
save_table(comparison.round(4), '14_model_comparison.csv')

plt.figure(figsize=(6.5, 5.5))
for kind, p in test_proba.items():
    fpr, tpr, _ = roc_curve(y_test, p)
    plt.plot(fpr, tpr, linewidth=3 if kind == FINAL else 1.2,
             label=f'{names[kind]} (AUC {roc_auc_score(y_test, p):.3f})')
plt.plot([0, 1], [0, 1], 'k--', label='Random (AUC 0.500)')
plt.xlabel('Good loans wrongly flagged (false positive rate)')
plt.ylabel('Defaults caught (true positive rate)')
plt.title('ROC curves — main test set')
plt.legend(fontsize=8)
save_and_show('14_roc_curves.png')


# %% Section 14b — Training vs test performance: accuracy, precision and recall
# The same metrics on the loans the models were trained on and on the unseen test loans.
#   - A large gap between training and test = overfitting (the model memorized noise).
#   - Accuracy, precision and recall need a cut-off. We use the expected value cut-off from
#     Section 18: flag a loan when p > 1% / (20% + 1%) = 4.76% (loss 20%, profit 1%).
#   - Quiz trap: "always predict no default" already reaches about 97% accuracy and catches
#     no defaults at all. With 2.7% defaults, accuracy alone says almost nothing.

EV_CUTOFF = 0.01 / (0.20 + 0.01)
train_proba = {kind: m.predict_proba(X_train)[:, 1] for kind, m in final_models.items()}


def classification_metrics(y, proba, cutoff):
    pred = (proba > cutoff).astype(int)
    tp = int(((pred == 1) & (y == 1)).sum())
    fp = int(((pred == 1) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum())
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    return {'ROC-AUC': roc_auc_score(y, proba) if proba.std() > 0 else 0.5,
            'Accuracy': (pred == y).mean(), 'Precision': precision, 'Recall': recall,
            'F1': 2 * precision * recall / (precision + recall) if precision + recall else 0.0,
            'Loans flagged (%)': pred.mean() * 100}


rows = []
for kind in test_proba:
    for split, y_split, p in [('Training', y_train.values, train_proba[kind]), ('Test', y_test.values, test_proba[kind])]:
        rows.append({'Model': names[kind], 'Data': split, 'Cut-off': f'p > {EV_CUTOFF:.2%}',
                     **classification_metrics(y_split, p, EV_CUTOFF)})
for split, y_split in [('Training', y_train.values), ('Test', y_test.values)]:
    rows.append({'Model': 'Baseline: always predict "no default"', 'Data': split, 'Cut-off': '-',
                 **classification_metrics(y_split, np.zeros(len(y_split)), 0.5)})
rows.append({'Model': names['logit'], 'Data': 'Test', 'Cut-off': 'p > 50% (default setting)',
             **classification_metrics(y_test.values, test_proba['logit'], 0.5)})
train_test = pd.DataFrame(rows)
print(train_test.round(3).to_string(index=False))
save_table(train_test.round(4), '14b_training_vs_test_metrics.csv', index=False)

gap = train_test[train_test['Cut-off'].str.startswith('p > 4')].pivot(index='Model', columns='Data', values='ROC-AUC')
gap['Gap (training - test)'] = gap['Training'] - gap['Test']
print('\nROC-AUC on training vs test data:')
print(gap.round(4))

plot_gap = gap.loc[[names[k] for k in test_proba]]
plt.figure(figsize=(8, 3.6))
for i, (model_name, row) in enumerate(plot_gap.iterrows()):
    plt.plot([row['Test'], row['Training']], [i, i], color='#a0a0a0', linewidth=2, zorder=1)
    plt.scatter(row['Training'], i, color='#8fc1f5', s=80, zorder=2, label='Training data' if i == 0 else None)
    plt.scatter(row['Test'], i, color='#1559a8', s=80, zorder=2, label='Test data' if i == 0 else None)
    plt.text(max(row['Training'], row['Test']) + 0.006, i, f"gap {row['Gap (training - test)']:+.3f}",
             va='center', fontsize=8)
plt.yticks(range(len(plot_gap)), plot_gap.index, fontsize=8)
plt.gca().invert_yaxis()
plt.xlabel('ROC-AUC')
plt.title('Training vs test ROC-AUC — a large gap means overfitting')
plt.legend(loc='lower left', fontsize=8)
plt.grid(True, axis='x')
save_and_show('14b_training_vs_test_auc.png')

fig, axes = plt.subplots(1, 2, figsize=(10, 4))
for ax, (split, y_split, p) in zip(axes, [('Training', y_train.values, train_proba['logit']),
                                          ('Test', y_test.values, test_proba['logit'])]):
    pred = (p > EV_CUTOFF).astype(int)
    matrix = np.array([[((y_split == 0) & (pred == 0)).sum(), ((y_split == 0) & (pred == 1)).sum()],
                       [((y_split == 1) & (pred == 0)).sum(), ((y_split == 1) & (pred == 1)).sum()]])
    ax.imshow(matrix / matrix.sum(axis=1, keepdims=True), cmap='Blues', vmin=0, vmax=1)
    for r in range(2):
        for c in range(2):
            share = matrix[r, c] / matrix[r].sum()
            ax.text(c, r, f'{matrix[r, c]:,}\n({share:.0%} of row)', ha='center', va='center',
                    color='white' if share > 0.5 else 'black', fontsize=10)
    ax.set_xticks([0, 1], ['Not flagged', 'Flagged (risky)'])
    ax.set_yticks([0, 1], ['No default', 'Default'])
    ax.set_xlabel('Model decision')
    ax.set_ylabel('Actual outcome')
    ax.set_title(f'{split} loans')
fig.suptitle(f'Confusion matrix — logistic regression, flag when p > {EV_CUTOFF:.2%}')
save_and_show('14b_confusion_matrix_train_test.png')


# %% Section 15 — Calibration: can we trust the predicted probabilities?
# Test loans are sorted into 10 equal groups by predicted probability. In each group the
# AVERAGE predicted probability is compared with the ACTUAL share that defaulted.
# Points on the diagonal = the probabilities mean what they say. This is what makes the
# expected value threshold in Section 18 possible.

cal = pd.DataFrame({'predicted': final_proba, 'actual': y_test.values})
cal['decile'] = pd.qcut(pd.Series(final_proba).rank(method='first'), 10,
                        labels=[f'D{i}' for i in range(10, 0, -1)])   # D1 = riskiest
calibration = cal.groupby('decile', observed=True).agg(loans=('actual', 'size'),
                                                       predicted_default_rate_pct=('predicted', 'mean'),
                                                       actual_default_rate_pct=('actual', 'mean'))
calibration[['predicted_default_rate_pct', 'actual_default_rate_pct']] *= 100
calibration = calibration.sort_index(key=lambda s: s.str[1:].astype(int))
print(calibration.round(2))
save_table(calibration.round(3), '15_calibration.csv')

plt.figure(figsize=(5.5, 5))
top = max(calibration['predicted_default_rate_pct'].max(), calibration['actual_default_rate_pct'].max()) * 1.1
plt.plot([0, top], [0, top], 'k--', label='Perfect calibration')
plt.plot(calibration['predicted_default_rate_pct'], calibration['actual_default_rate_pct'],
         marker='o', label='Logistic regression (deciles)')
plt.xlabel('Predicted default rate (%)')
plt.ylabel('Actual default rate (%)')
plt.title('Calibration — test set')
plt.legend()
plt.grid(True)
save_and_show('15_calibration.png')


# %% Section 16 — Interpreting the final model: odds ratios
# Odds = p / (1 - p). An ODDS RATIO says by how much the odds of default are MULTIPLIED when
# one attribute changes and all other attributes stay the same:
#   odds ratio 0.85 -> odds 15% lower; 1.20 -> odds 20% higher; 1.00 -> no effect.
# The model was fitted on standardized inputs, so each coefficient is first converted back
# to original units (coefficient / standard deviation), then to the change we care about:
#   odds ratio = exp(coefficient per unit x size of the change)
# Reading tips (quiz traps):
#   - An odds ratio multiplies the ODDS, not the probability. With a default rate of about
#     3% the two are close, but not the same.
#   - LTV and CLTV are almost the same number for most loans (correlated attributes), so
#     read them together (row "LTV and CLTV both +5 points").
#   - DTI has a slope (per point) AND an extra jump above 43% (the high_dti flag); LTV has a
#     slope AND a jump above 95% (the low_equity flag).
#   - Category attributes are compared with their most common category (the reference).
#     Small categories give unreliable odds ratios — check 'Training loans in category'.

scaler = final_model.named_steps['standardscaler']
logreg = final_model.named_steps['logisticregression']
coef = pd.Series(logreg.coef_[0] / scaler.scale_, index=X_train.columns)   # per 1 original unit

numeric_changes = [('credit_score', 10, '+10 credit score points'),
                   ('dti', 5, '+5 points debt-to-income ratio (%)'),
                   ('high_dti', 1, 'Debt-to-income above 43% (extra jump)'),
                   ('ltv', 5, '+5 points loan-to-value (%)'),
                   ('cltv', 5, '+5 points combined loan-to-value (%)'),
                   ('low_equity', 1, 'Loan-to-value above 95% (extra jump)'),
                   ('orig_rate', 0.25, '+0.25 points interest rate'),
                   ('mi_pct', 5, '+5 points mortgage insurance coverage (%)'),
                   ('orig_upb', 50000, '+$50,000 loan amount'),
                   ('loan_term', 60, '+60 months loan term'),
                   ('num_units', 1, '+1 housing unit'),
                   ('multiple_borrowers', 1, 'Two or more borrowers (vs one)')]
rows = [{'Group': 'Numbers', 'Change': label, 'Odds ratio': np.exp(coef[col] * size)}
        for col, size, label in numeric_changes if col in coef]
if 'ltv' in coef and 'cltv' in coef:
    rows.append({'Group': 'Numbers', 'Change': 'LTV and CLTV both +5 points',
                 'Odds ratio': np.exp((coef['ltv'] + coef['cltv']) * 5)})

readable = {'occupancy': {'P': 'Primary home', 'I': 'Investment property', 'S': 'Second home'},
            'loan_purpose': {'P': 'Purchase', 'C': 'Cash-out refinance', 'N': 'No cash-out refinance'},
            'channel': {'R': 'Retail', 'B': 'Broker', 'C': 'Correspondent', 'T': 'Third party (not specified)'},
            'property_type': {'SF': 'Single-family', 'PU': 'Planned unit development', 'CO': 'Condo',
                              'MH': 'Manufactured housing', 'CP': 'Co-op'},
            'first_time_buyer': {'Y': 'First-time buyer', 'N': 'Not first-time buyer'},
            'super_conforming': {'Y': 'Super-conforming (large) loan', 'N': 'Regular loan'}}
train_categories = df.loc[idx_train, cat_cols].fillna('Unknown')
state_rows = []
for col in cat_cols:
    reference = train_categories[col].value_counts().idxmax()
    for value in sorted(train_categories[col].unique()):
        if value == reference or f'{col}={value}' not in coef:
            continue
        odds_ratio = np.exp(coef[f'{col}={value}'] - coef[f'{col}={reference}'])
        n_loans = int((train_categories[col] == value).sum())
        if col in readable:
            names_map = readable[col]
            rows.append({'Group': col, 'Change': f'{names_map.get(value, value)} (vs {names_map.get(reference, reference)})',
                         'Odds ratio': odds_ratio, 'Training loans in category': n_loans})
        else:                                   # state and seller: many categories -> CSV only
            state_rows.append({'Attribute': col, 'Category': value, 'Reference': reference,
                               'Odds ratio': odds_ratio, 'Training loans in category': n_loans})

odds_table = pd.DataFrame(rows)
odds_table['Change in odds (%)'] = (odds_table['Odds ratio'] - 1) * 100
print(odds_table.round(3).to_string(index=False))
save_table(odds_table.round(4), '16_odds_ratios.csv', index=False)
other_odds = pd.DataFrame(state_rows).sort_values(['Attribute', 'Odds ratio'])
save_table(other_odds.round(4), '16_odds_ratios_state_and_seller.csv', index=False)

# Categories with fewer than 100 training loans are left out of the chart: their odds ratios
# rest on very few loans (e.g. 'Unknown' first-time buyer status) and are not reliable.
MIN_LOANS = 100
plot_table = odds_table[odds_table['Training loans in category'].isna()
                        | (odds_table['Training loans in category'] >= MIN_LOANS)].sort_values('Odds ratio')
plt.figure(figsize=(9, 7))
colors = ['#257de0' if v < 1 else '#ec4647' for v in plot_table['Odds ratio']]   # blue = lower risk, red = higher
plt.barh(plot_table['Change'], plot_table['Odds ratio'] - 1, left=1, color=colors)
plt.axvline(1, color='black', linewidth=1)
plt.xscale('log')
ticks = [0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.1, 1.2, 1.3, 1.4, 1.5]
plt.gca().xaxis.set_minor_locator(plt.NullLocator())
plt.xticks(ticks, [f'{t:g}' for t in ticks])
plt.xlabel('Odds ratio (log scale) — below 1: lower risk, above 1: higher risk')
plt.title('What drives default risk? Odds ratios from the final model')
plt.grid(True, axis='x')
save_and_show('16_odds_ratios.png')


# %% Section 17 — Lift by decile and cumulative response curve
# Test loans sorted from riskiest (D1) to safest (D10) by predicted probability.

lift = lift_table(y_test, final_proba)
lift_tree = lift_table(y_test, tree_proba)
print('Overall test default rate:', round(y_test.mean() * 100, 3), '%')
print('Lift by decile — final model:')
print(lift.round(2))
save_table(lift.round(2), '17_lift_by_decile_final_model.csv')
save_table(lift_tree.round(2), '17_lift_by_decile_tree.csv')

plt.figure(figsize=(9, 4))
plt.bar(lift.index.astype(str), lift['default_rate_%'])
plt.axhline(y_test.mean() * 100, color='red', linestyle='--', label='Average default rate')
plt.xlabel('Risk decile (D1 = riskiest 10% of loans)')
plt.ylabel('Default rate (%)')
plt.title('Default rate by predicted risk decile — logistic regression')
plt.legend()
save_and_show('17_lift_by_decile.png')

plt.figure(figsize=(6, 5))
share_flagged = np.arange(0, 11) * 10
for kind in ['logit', 'tree']:
    t = lift_table(y_test, test_proba[kind])
    plt.plot(share_flagged, [0] + list(t['cumulative_%_of_defaults']), marker='o', label=names[kind])
plt.plot([0, 100], [0, 100], 'k--', label='Random')
plt.xlabel('% of loans flagged (riskiest first)')
plt.ylabel('% of all defaults caught')
plt.title('Cumulative response curve — test set')
plt.legend(fontsize=8)
plt.grid(True)
save_and_show('17_cumulative_response.png')


# %% Section 18 — Expected value: is the model worth using?
# Benefit of flagging a loan that would default : loss avoided = loan amount x LOSS RATE
# Cost of flagging a loan that would NOT default: profit lost  = loan amount x PROFIT_RATE
# ASSUMPTIONS (state them in the report): loss rate 10% / 20% / 30%, profit 1% of the loan.
#
# Policy A — flag a fixed share of the riskiest loans (5%, 10%, 20%).
# Policy B — flag a loan when its expected value of flagging is positive:
#     p x loss rate x amount  >  (1 - p) x profit rate x amount
#     <=>  p  >  profit rate / (loss rate + profit rate)
#   e.g. loss 20%, profit 1%: flag when p > 0.01 / 0.21 = 4.8%.
#   This only works because the probabilities are calibrated (Section 15); with class
#   weights the model would flag far too many loans.

PROFIT_RATE = 0.01
LOSS_RATES = [0.10, 0.20, 0.30]
y = y_test.values
upb = df.loc[idx_test, 'orig_upb'].values


def policy_result(flags, loss_rate):
    caught, good = flags & (y == 1), flags & (y == 0)
    avoided = (upb[caught] * loss_rate).sum()
    lost = (upb[good] * PROFIT_RATE).sum()
    return {'Loans flagged (%)': flags.mean() * 100,
            'Defaults caught': int(caught.sum()),
            'Defaults caught (% of all)': caught.sum() / y.sum() * 100,
            'Good loans flagged': int(good.sum()),
            'Losses avoided ($M)': avoided / 1e6, 'Profit lost ($M)': lost / 1e6,
            'Expected value ($M)': (avoided - lost) / 1e6}


rows = []
for kind in ['logit', 'tree']:
    for share in [0.05, 0.10, 0.20]:
        for loss_rate in LOSS_RATES:
            rows.append({'Model': names[kind], 'Policy': f'Flag riskiest {int(share * 100)}%',
                         'Loss rate': f'{int(loss_rate * 100)}%',
                         **policy_result(top_share_flags(test_proba[kind], share), loss_rate)})
ev_share = pd.DataFrame(rows)
print('Policy A — flag a fixed share of loans:')
print(ev_share.round(2).to_string(index=False))
save_table(ev_share.round(3), '18_expected_value_flag_share.csv', index=False)

rows = []
for loss_rate in LOSS_RATES:
    threshold = PROFIT_RATE / (loss_rate + PROFIT_RATE)
    rows.append({'Loss rate': f'{int(loss_rate * 100)}%', 'Flag when p >': f'{threshold * 100:.2f}%',
                 **policy_result(final_proba > threshold, loss_rate)})
ev_threshold = pd.DataFrame(rows)
print('\nPolicy B — expected value threshold (final model):')
print(ev_threshold.round(2).to_string(index=False))
save_table(ev_threshold.round(3), '18_expected_value_threshold.csv', index=False)

threshold_20 = PROFIT_RATE / (0.20 + PROFIT_RATE)
flags_20 = final_proba > threshold_20
confusion_ev = pd.crosstab(pd.Series(np.where(y == 1, 'Default', 'No default'), name='Actual'),
                           pd.Series(np.where(flags_20, 'Flagged (risky)', 'Not flagged'), name='Model'))
print(f'\nConfusion matrix — flag when p > {threshold_20 * 100:.2f}% (loss rate 20%):')
print(confusion_ev)
save_table(confusion_ev, '18_confusion_matrix_ev_threshold.csv')


# %% Section 18b — Reality check of the loss assumption: what did defaults actually cost?
# The expected value above assumes a loss of 10%, 20% or 30% of the loan amount on every
# default (scenarios from the proposal). Freddie Mac's actual_loss shows what happened.
# Freddie Mac: actual loss is a positive value; gains are negative. Losses are only recorded
# when a loan is disposed of (foreclosure, short sale, REO); most 90+ days late loans cure.
# Only losses within the 60-month window are in the data, so this is a lower bound,
# especially for newer loans. Loans from 2009–2014 have had the most time to be resolved.

defaulted = df.index[y_all == 1]
loss_pct = (data.loc[defaulted, 'actual_loss'] / df.loc[defaulted, 'orig_upb'] * 100)
groups = {'2009–2014': df.loc[defaulted, 'vintage'] <= 2014, '2015–2020': df.loc[defaulted, 'vintage'] >= 2015,
          'All years': pd.Series(True, index=defaulted)}
rows = []
for name, mask in groups.items():
    lp = loss_pct[mask]
    rows.append({'Loans originated': name, 'Defaults': int(mask.sum()),
                 'Defaults with a recorded loss (%)': (lp > 0).mean() * 100,
                 'Loss when a loss is recorded, median (% of loan)': lp[lp > 0].median(),
                 'Loss when a loss is recorded, mean (% of loan)': lp[lp > 0].mean(),
                 'Average loss per default (% of loan)': lp.mean()})
realized_loss = pd.DataFrame(rows)
print(realized_loss.round(2).to_string(index=False))
save_table(realized_loss.round(3), '18b_realized_loss.csv', index=False)
# Reading: if the average loss per default is close to 10%, the 10% scenario is the most
# realistic one; 20% and 30% fit only defaults that end in a foreclosure-type sale.

# %% Section 19 — Stress test: time split (train 2009–2016, test 2017–2020)
# Same settings, trained only on older loans and tested on newer ones whose 5-year window
# includes COVID. Besides the ranking (ROC-AUC) we check whether the probabilities still
# match reality when the economy changes.

old = df.index[df['vintage'] <= 2016]
new = df.index[df['vintage'] >= 2017]
Xs_train, Xs_test = fill_missing(X_all.loc[old], X_all.loc[new])
ys_train, ys_test = y_all.loc[old], y_all.loc[new]

rows = []
for kind in ['logit', 'tree']:
    p = make_model(kind).fit(Xs_train, ys_train).predict_proba(Xs_test)[:, 1]
    rows.append({'Model': names[kind], 'ROC-AUC': roc_auc_score(ys_test, p),
                 'Defaults caught in riskiest 10% (%)': top_share_caught(ys_test, p, 0.10),
                 'Average predicted probability (%)': p.mean() * 100,
                 'Actual default rate (%)': ys_test.mean() * 100})
    if kind == 'logit':
        save_table(lift_table(ys_test, p).round(2), '19_stress_lift_by_decile.csv')
stress = pd.DataFrame(rows).set_index('Model')
print('Stress test — training default rate:', round(ys_train.mean() * 100, 3), '%')
print(stress.round(3))
save_table(stress.round(3), '19_stress_test.csv')


# %% Section 20 — COVID forbearance: how much did it change the target?
# In spring 2020 many borrowers paused payments with their lender's approval (COVID
# forbearance). Freddie Mac reports them as 90+ days late, so under the ORIGINAL target they
# were "defaults". The final target does not count those months (Section 1).
# Table: per origination year, the default rate under both targets and how many of the
# original defaults fall in April 2020 – December 2021.

first_pay = data.loc[df.index, 'first_payment_date']
month_index = (first_pay // 100) * 12 + (first_pay % 100 - 1) + df['default_month_original']
covid_window = (month_index >= 2020 * 12 + 3) & (month_index <= 2021 * 12 + 11)    # Apr 2020 – Dec 2021
orig_default = df['default_original'] == 1
covid_table = pd.DataFrame({'loans': df.groupby('vintage').size(),
                            'defaults_original': df.groupby('vintage')['default_original'].sum(),
                            'original_defaults_Apr2020_Dec2021': (covid_window & orig_default).groupby(df['vintage']).sum(),
                            'defaults_final': df.groupby('vintage')['default'].sum()})
covid_table['default_rate_original_%'] = covid_table['defaults_original'] / covid_table['loans'] * 100
covid_table['default_rate_final_%'] = covid_table['defaults_final'] / covid_table['loans'] * 100
covid_table['%_of_original_defaults_in_COVID_window'] = (covid_table['original_defaults_Apr2020_Dec2021']
                                                         / covid_table['defaults_original'] * 100)
print(covid_table.round(2))
covid_share = (covid_window & orig_default).sum() / orig_default.sum() * 100
print('Share of ORIGINAL defaults dated Apr 2020 – Dec 2021:', round(covid_share, 1), '%')
print('Default rate — original target:', round(df['default_original'].mean() * 100, 2),
      '% | final target:', round(df['default'].mean() * 100, 2), '%')
save_table(covid_table.round(2), '20_covid_window_by_year.csv')

plt.figure(figsize=(9, 4.5))
xpos = np.arange(len(covid_table))
plt.bar(xpos - 0.2, covid_table['default_rate_original_%'], width=0.4, color='#a0a0a0',
        label='Original target (forbearance counts)')
plt.bar(xpos + 0.2, covid_table['default_rate_final_%'], width=0.4, color='#257de0',
        label='Final target (forbearance not counted)')
plt.xticks(xpos, covid_table.index)
plt.ylabel('Default rate (%)')
plt.title('Default rate by origination year — original vs final target')
plt.legend()
save_and_show('20_default_rate_by_year_both_targets.png')

# Check: loans from 2009–2014 only — their 5-year window ended before COVID
pre = df.index[df['vintage'] <= 2014]
strata_pre = df.loc[pre, 'vintage'].astype(str) + '_' + y_all.loc[pre].astype(str)
pre_train, pre_test = train_test_split(pre, test_size=0.2, random_state=42, stratify=strata_pre)
Xp_train, Xp_test = fill_missing(X_all.loc[pre_train], X_all.loc[pre_test])
yp_train, yp_test = y_all.loc[pre_train], y_all.loc[pre_test]
pre_auc = {}
for kind in ['logit', 'tree']:
    p = make_model(kind).fit(Xp_train, yp_train).predict_proba(Xp_test)[:, 1]
    pre_auc[kind] = roc_auc_score(yp_test, p)
    print(f'Pre-COVID loans only (2009–2014) — {names[kind]}: ROC-AUC {pre_auc[kind]:.4f}')
print('Pre-COVID loans:', len(pre), '| defaults:', int(y_all.loc[pre].sum()),
      '| default rate:', round(y_all.loc[pre].mean() * 100, 3), '%')


# %% Section 20b — Comparison: the ORIGINAL target (forbearance counted as default)
# The same models, inputs, settings and train/test split, trained once on each target.
# This shows what the choice of target does. Note: compare ROC-AUC only between models
# scored on the same target — the two targets ask two different questions.

y_orig = df['default_original'].astype(int)
rows = []
for target_name, y_t in [('Original target', y_orig), ('Final target', y_all)]:
    for kind in ['logit', 'tree', 'boost']:
        p = make_model(kind).fit(X_train, y_t.loc[idx_train]).predict_proba(X_test)[:, 1]
        rows.append({'Target': target_name, 'Model': names[kind],
                     'Test ROC-AUC': roc_auc_score(y_t.loc[idx_test], p),
                     'Defaults caught in riskiest 10% (%)': top_share_caught(y_t.loc[idx_test], p, 0.10),
                     'Average predicted probability (%)': p.mean() * 100,
                     'Actual default rate (%)': y_t.loc[idx_test].mean() * 100})
for target_name, y_t in [('Original target', y_orig), ('Final target', y_all)]:
    p = make_model('logit').fit(Xs_train, y_t.loc[old]).predict_proba(Xs_test)[:, 1]
    rows.append({'Target': target_name, 'Model': 'Stress test (train ≤2016, test ≥2017) — ' + names['logit'],
                 'Test ROC-AUC': roc_auc_score(y_t.loc[new], p),
                 'Defaults caught in riskiest 10% (%)': top_share_caught(y_t.loc[new], p, 0.10),
                 'Average predicted probability (%)': p.mean() * 100,
                 'Actual default rate (%)': y_t.loc[new].mean() * 100})
target_compare = pd.DataFrame(rows)
print(target_compare.round(3).to_string(index=False))
save_table(target_compare.round(4), '20b_target_comparison.csv', index=False)
# Reading: with the original target the model ranks worse and, in the stress test, predicts far
# too few defaults for 2017–2020 loans — because most of those "defaults" were approved payment
# pauses that approval-day data cannot predict. The final target removes that label noise.


# %% Section 21 — Save the final model for the Streamlit app
# Everything the app needs to turn a new loan application into a prediction:
# the fitted model (scaler + logistic regression), the input columns in the right order,
# the training medians for missing numbers, the category values seen in training, and the
# probability cut-offs of the test-set risk deciles (D1 = riskiest 10%).
# Note: the app must use the same scikit-learn version as the one that saved the model.

import sklearn

model_dir = os.path.join(project, 'model')
os.makedirs(model_dir, exist_ok=True)
decile_cutoffs = np.quantile(final_proba, np.linspace(0.9, 0.1, 9))     # D1 starts above the 90th percentile
app_bundle = {
    'model': final_model,
    'columns': list(X_train.columns),
    'num_cols': num_cols,
    'cat_cols': cat_cols,
    'train_medians': X_all.loc[idx_train].median(),
    'categories': {col: sorted(train_categories[col].unique()) for col in cat_cols},
    'decile_cutoffs': decile_cutoffs,
    'average_default_rate': float(y_train.mean()),
    'ev_assumptions': {'profit_rate': PROFIT_RATE, 'loss_rates': LOSS_RATES},
    'C': best_C,
    'test_auc': float(roc_auc_score(y_test, final_proba)),
    'sklearn_version': sklearn.__version__,
}
model_path = os.path.join(model_dir, 'final_logistic_regression.joblib')
joblib.dump(app_bundle, model_path)
print('Final model saved to:', model_path)

# The same model written out as a plain formula (JSON). A logistic regression is just
#     z = intercept + sum( coef x (x - mean) / scale )      p = 1 / (1 + exp(-z))
# so the Streamlit app only needs these numbers — no scikit-learn, no version problems.
import json

train_numbers = df.loc[idx_train, num_cols]
model_json = {
    'target': 'Default within 60 months: 90+ days late, foreclosure or loss sale; '
              'approved forbearance and disaster delinquencies do not count',
    'description': 'Logistic regression, 5-year mortgage default. '
                   'z = intercept + sum(coefs * (x - means) / scales); p = 1 / (1 + exp(-z))',
    'intercept': float(logreg.intercept_[0]),
    'columns': list(X_train.columns),
    'means': scaler.mean_.tolist(),
    'scales': scaler.scale_.tolist(),
    'coefs': logreg.coef_[0].tolist(),
    'num_cols': num_cols,
    'cat_cols': cat_cols,
    'categories': {col: [str(v) for v in sorted(train_categories[col].unique())] for col in cat_cols},
    'train_medians': {col: float(train_numbers[col].median()) for col in num_cols},
    'typical_ranges': {col: [float(train_numbers[col].quantile(0.01)), float(train_numbers[col].quantile(0.99))]
                       for col in num_cols},
    'decile_cutoffs': [float(c) for c in decile_cutoffs],
    'average_default_rate': float(y_train.mean()),
    'profit_rate': PROFIT_RATE,
    'loss_rates': LOSS_RATES,
    'C': best_C,
    'test_auc': float(roc_auc_score(y_test, final_proba)),
    'test_top10_caught_pct': float(top_share_caught(y_test, final_proba, 0.10)),
    'training_loans': int(len(X_train)),
    'test_loans': int(len(X_test)),
}
json_path = os.path.join(model_dir, 'final_model.json')
with open(json_path, 'w') as f:
    json.dump(model_json, f, indent=1)
print('Model formula saved to:', json_path)


# %% Section 22 — Summary for the report

ev_a = ev_share[(ev_share['Model'] == names['logit']) & (ev_share['Policy'] == 'Flag riskiest 10%')
                & (ev_share['Loss rate'] == '20%')].iloc[0]
ev_b = ev_threshold[ev_threshold['Loss rate'] == '20%'].iloc[0]
summary = pd.Series({
    'Final model': names['logit'],
    'Test ROC-AUC': round(roc_auc_score(y_test, final_proba), 3),
    'Best benchmark test ROC-AUC (gradient boosting)': round(roc_auc_score(y_test, test_proba['boost']), 3),
    'Decision tree test ROC-AUC': round(roc_auc_score(y_test, tree_proba), 3),
    '% of defaults in riskiest 10%': round(top_share_caught(y_test, final_proba, 0.10), 1),
    '% of defaults in riskiest 20%': round(top_share_caught(y_test, final_proba, 0.20), 1),
    'Average predicted vs actual default rate (%)': f'{final_proba.mean() * 100:.2f} vs {y_test.mean() * 100:.2f}',
    'EV, flag riskiest 10%, loss 20% ($M)': round(ev_a['Expected value ($M)'], 2),
    f'EV, flag when p > {threshold_20 * 100:.1f}%, loss 20% ($M)': round(ev_b['Expected value ($M)'], 2),
    'Loans flagged by that threshold (%)': round(ev_b['Loans flagged (%)'], 1),
    'Stress test ROC-AUC (train ≤2016, test ≥2017)': round(stress.loc[names['logit'], 'ROC-AUC'], 3),
    'Stress test predicted vs actual (%)': f"{stress.loc[names['logit'], 'Average predicted probability (%)']:.2f} vs {stress.loc[names['logit'], 'Actual default rate (%)']:.2f}",
    'Pre-COVID ROC-AUC (2009–2014 only)': round(pre_auc['logit'], 3),
    'Default rate (%)': round(y_all.mean() * 100, 2),
}, name='Value')
tc = target_compare.set_index(['Target', 'Model'])
stress_name = 'Stress test (train ≤2016, test ≥2017) — ' + names['logit']
summary['Original target — default rate (%)'] = round(y_orig.mean() * 100, 2)
summary['Original target — test ROC-AUC (same model)'] = round(tc.loc[('Original target', names['logit']), 'Test ROC-AUC'], 3)
summary['Original target — stress test predicted vs actual (%)'] = (
    f"{tc.loc[('Original target', stress_name), 'Average predicted probability (%)']:.2f} vs "
    f"{tc.loc[('Original target', stress_name), 'Actual default rate (%)']:.2f}")
print(summary.to_string())
save_table(summary, '22_summary.csv')

print('\nAll charts and tables saved in:', results)
