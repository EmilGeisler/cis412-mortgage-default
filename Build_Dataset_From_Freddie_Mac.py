# =========================================================
# MORTGAGE DEFAULT PREDICTION — DATA INTEGRATION (CIS 412 style)
# Builds data_merged.csv from the raw Freddie Mac Single-Family Loan-Level Dataset
# ---------------------------------------------------------
# Input : raw/sample_YYYY/sample_orig_YYYY.txt   (one row per loan, 50,000 loans per year)
#         raw/sample_YYYY/sample_perf_YYYY.txt   (one row per loan per month: payment history)
#         for YYYY = 2009 ... 2020, downloaded from Freddie Mac's SFLLD page ("sample" files)
# Output: data_merged_rebuilt.csv          one row per loan: origination data + default label
#         target_excl_forbearance.csv      the final target: default label (and month) without COVID forbearance
#         results/00_integration_check.csv agreement with the team's data_merged.csv
#
# What "integration" means here:
#   The performance file has one row per loan per month. We summarize each loan's monthly
#   history into ONE outcome and join it to the loan's origination record (loan_id is the key).
#
# Default (the target) = within the first 60 months of the loan (loan age 0-60), the first month
#   - the loan is 90+ days late (delinquency status 3 or more, or "RA" = REO acquisition), or
#   - the loan ends in a foreclosure-type disposal (zero balance code 02 third-party sale,
#     03 short sale / charge-off, 09 REO disposition, 15 note sale).
# default_month = loan age (months) at that first month.
#
# Alternative target without COVID forbearance:
#   the same rule, but a 90+ days late month does NOT count when the loan was in forbearance
#   (borrower assistance status code "F") or the delinquency was due to a disaster ("Y").
#   Disposals (foreclosure, short sale, ...) always count.
#
# Run everything: run the file (about 1-2 minutes). Only pandas and numpy are needed.
# =========================================================


# %% Section 0 — Setup

import os
import numpy as np
import pandas as pd

try:
    project = os.path.dirname(os.path.abspath(__file__))
except NameError:
    project = os.getcwd()
raw_dir = os.path.join(project, 'raw')
results = os.path.join(project, 'results')
os.makedirs(results, exist_ok=True)
YEARS = range(2009, 2021)
WINDOW = 60                      # months after origination
SAMPLE_PER_YEAR = 20_000         # loans per year in the team's dataset

# Origination file layout (Freddie Mac SFLLD), in file order
ORIG_COLUMNS = ['credit_score', 'first_payment_date', 'first_time_buyer', 'maturity_date', 'msa', 'mi_pct',
                'num_units', 'occupancy', 'cltv', 'dti', 'orig_upb', 'ltv', 'orig_rate', 'channel',
                'prepay_penalty', 'amort_type', 'state', 'property_type', 'zip3', 'loan_id', 'loan_purpose',
                'loan_term', 'num_borrowers', 'seller_name', 'super_conforming', 'pre_harp_id',
                'special_program', 'harp', 'valuation_method', 'interest_only', 'vantage_score']

# Performance file: only the columns we need (position in the file -> name)
PERF_COLUMNS = {0: 'loan_id', 3: 'delinquency', 4: 'loan_age', 8: 'zero_balance_code',
                21: 'actual_loss', 28: 'disaster', 29: 'assistance'}
DISPOSAL_CODES = ['02', '03', '09', '15']


# %% Section 1 — Read the origination files (one row per loan)

orig_parts = []
for year in YEARS:
    path = os.path.join(raw_dir, f'sample_{year}', f'sample_orig_{year}.txt')
    part = pd.read_csv(path, sep='|', header=None, names=ORIG_COLUMNS, dtype=str)
    part['vintage'] = year
    orig_parts.append(part)
orig = pd.concat(orig_parts, ignore_index=True)
print('Loans in the origination files:', len(orig), '| per year:', orig.groupby('vintage').size().iloc[0])


# %% Section 2 — Summarize each loan's monthly payment history into one outcome

outcomes = []
for year in YEARS:
    path = os.path.join(raw_dir, f'sample_{year}', f'sample_perf_{year}.txt')
    rows = 0
    for chunk in pd.read_csv(path, sep='|', header=None, usecols=list(PERF_COLUMNS), dtype=str, chunksize=1_000_000):
        chunk = chunk.rename(columns=PERF_COLUMNS)
        rows += len(chunk)
        chunk['loan_age'] = chunk['loan_age'].astype(int)
        chunk = chunk[chunk['loan_age'] <= WINDOW]
        late_90 = (pd.to_numeric(chunk['delinquency'], errors='coerce') >= 3) | (chunk['delinquency'] == 'RA')
        disposal = chunk['zero_balance_code'].isin(DISPOSAL_CODES)
        forbearance = (chunk['assistance'] == 'F') | (chunk['disaster'] == 'Y')
        chunk = chunk.assign(event=late_90 | disposal,
                             event_excl_forbearance=(late_90 & ~forbearance) | disposal,
                             in_forbearance=forbearance,
                             actual_loss=pd.to_numeric(chunk['actual_loss'], errors='coerce'))
        summary = chunk.groupby('loan_id').size().to_frame('months_observed')
        summary['default_month'] = chunk[chunk['event']].groupby('loan_id')['loan_age'].min()
        summary['default_month_excl_forbearance'] = chunk[chunk['event_excl_forbearance']].groupby('loan_id')['loan_age'].min()
        summary['ever_forbearance'] = chunk.groupby('loan_id')['in_forbearance'].any()
        summary['actual_loss'] = chunk.groupby('loan_id')['actual_loss'].sum(min_count=1)
        outcomes.append(summary)
    print(f'{year}: {rows:,} monthly rows read', flush=True)

out = pd.concat(outcomes)
# A loan can be split across two chunks: combine its pieces
out = out.groupby(level=0).agg({'default_month': 'min', 'default_month_excl_forbearance': 'min',
                                'ever_forbearance': 'any', 'actual_loss': lambda s: s.sum(min_count=1),
                                'months_observed': 'sum'})
out['default'] = out['default_month'].notna().astype(int)
out['default_excl_forbearance'] = out['default_month_excl_forbearance'].notna().astype(int)
out['actual_loss'] = out['actual_loss'].fillna(0.0).where(out['default'] == 1, 0.0)
print('Loans with payment history:', len(out))


# %% Section 3 — Join outcome to origination data (integration) and choose the loans

merged = orig.merge(out, left_on='loan_id', right_index=True, how='left')
# Loans with no monthly rows yet (mostly late-2020 loans): no default observed
no_history = merged['months_observed'].isna()
merged.loc[no_history, ['default', 'default_excl_forbearance']] = 0
merged.loc[no_history, 'ever_forbearance'] = False
merged.loc[no_history, 'actual_loss'] = 0.0
merged[['default', 'default_excl_forbearance']] = merged[['default', 'default_excl_forbearance']].astype(int)
merged['ever_forbearance'] = merged['ever_forbearance'].astype(bool)
print('Loans without any payment history (treated as no default):', int(no_history.sum()))

team_file = os.path.join(project, 'data_merged.csv')
if os.path.exists(team_file):
    # Use exactly the same 20,000 loans per year as the team's dataset
    team = pd.read_csv(team_file, low_memory=False, dtype={'loan_id': str})
    rebuilt = merged[merged['loan_id'].isin(team['loan_id'])].copy()
    missing = team.loc[~team['loan_id'].isin(merged['loan_id'])]
    print('Loans selected (same loan IDs as data_merged.csv):', len(rebuilt), 'of', len(team))
    print('Not in the current sample files:', len(missing), '| by year:', missing['vintage'].value_counts().to_dict())
    team = team[team['loan_id'].isin(rebuilt['loan_id'])]
else:
    # No team file: draw 20,000 random loans per year (stratified by year)
    rebuilt = merged.groupby('vintage', group_keys=False).sample(n=SAMPLE_PER_YEAR, random_state=42)
    team = None
    print('Loans selected (random 20,000 per year):', len(rebuilt))

columns = ORIG_COLUMNS + ['vintage', 'default', 'default_month', 'actual_loss']
rebuilt[columns].to_csv(os.path.join(project, 'data_merged_rebuilt.csv'), index=False)
rebuilt[['loan_id', 'default', 'default_month', 'default_excl_forbearance', 'default_month_excl_forbearance',
         'ever_forbearance']].to_csv(
    os.path.join(project, 'target_excl_forbearance.csv'), index=False)


# %% Section 4 — Check: does the rebuilt data match the team's data_merged.csv?

if team is not None:
    t = team.set_index('loan_id')
    r = rebuilt.set_index('loan_id').loc[t.index]
    both_default = (t['default'] == 1) & (r['default'] == 1)
    check = pd.Series({
        'Loans in data_merged.csv': len(missing) + len(t),
        'Loans compared (also in current sample files)': len(t),
        'Default label identical (%)': (t['default'] == r['default']).mean() * 100,
        'Defaults in data_merged.csv': int(t['default'].sum()),
        'Defaults rebuilt': int(r['default'].sum()),
        'default_month identical among defaults (%)': (t.loc[both_default, 'default_month'] == r.loc[both_default, 'default_month']).mean() * 100,
        'actual_loss identical within $1 (%)': ((t['actual_loss'] - r['actual_loss']).abs() <= 1).mean() * 100,
        'Credit score identical (%)': (pd.to_numeric(t['credit_score']) == pd.to_numeric(r['credit_score'])).mean() * 100,
    }, name='Value')
    print(check.round(3).to_string())
    check.round(3).to_csv(os.path.join(results, '00_integration_check.csv'))


# %% Section 5 — How much does COVID forbearance change the target?

kept = rebuilt[rebuilt['harp'].fillna('').str.strip() != 'Y']          # same loans the models use
by_year = kept.groupby('vintage').agg(loans=('loan_id', 'size'),
                                      default_rate_pct=('default', 'mean'),
                                      default_rate_excl_forbearance_pct=('default_excl_forbearance', 'mean'),
                                      ever_in_forbearance_pct=('ever_forbearance', 'mean'))
by_year[['default_rate_pct', 'default_rate_excl_forbearance_pct', 'ever_in_forbearance_pct']] *= 100
print(by_year.round(2))
print('All years — default rate: %.2f%% | without forbearance delinquencies: %.2f%%'
      % (kept['default'].mean() * 100, kept['default_excl_forbearance'].mean() * 100))
by_year.round(3).to_csv(os.path.join(results, '00_target_excl_forbearance_by_year.csv'))
print('\nFiles written: data_merged_rebuilt.csv, target_excl_forbearance.csv, results/00_*.csv')
