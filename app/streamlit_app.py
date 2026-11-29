"""
Mortgage Default Risk — Streamlit app (CIS 412 team project)

Scores a new mortgage application with the final model from
Default_Machine_Learning_Freddi_Mac_v3.py: a logistic regression trained on
Freddie Mac loans originated 2009–2020.

The model is read from model/final_model.json as a plain formula:
    z = intercept + sum( coef * (x - mean) / scale )
    p = 1 / (1 + exp(-z))          (probability of default within 5 years)
so the app only needs streamlit, pandas and numpy.

Run locally from the project folder:   uv run streamlit run app/streamlit_app.py
"""

import json
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

APP_DIR = Path(__file__).resolve().parent
PROJECT_DIR = APP_DIR.parent
MODEL_FILE = PROJECT_DIR / 'model' / 'final_model.json'
RESULTS_DIR = PROJECT_DIR / 'results'

RAISES, LOWERS = '#ec4647', '#257de0'          # diverging pair: raises / lowers risk

st.set_page_config(page_title='Mortgage Default Risk', page_icon='🏠', layout='wide')


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------

@st.cache_data
def load_model():
    with open(MODEL_FILE) as f:
        m = json.load(f)
    for key in ['means', 'scales', 'coefs']:
        m[key] = np.array(m[key])
    return m


def build_input_vector(m, applicant):
    """Turn an application (dict of raw values) into the model's input columns."""
    x = dict.fromkeys(m['columns'], 0.0)
    for col in ['credit_score', 'mi_pct', 'num_units', 'cltv', 'dti', 'orig_upb', 'ltv', 'orig_rate', 'loan_term']:
        x[col] = float(applicant[col])
    # Derived attributes, built exactly as in the analysis script
    x['multiple_borrowers'] = 1.0 if applicant['num_borrowers'] >= 2 else 0.0
    x['high_dti'] = 1.0 if applicant['dti'] > 43 else 0.0
    x['low_equity'] = 1.0 if applicant['ltv'] > 95 else 0.0
    # Category attributes -> 0/1 columns. Small states/lenders were grouped into OTHER.
    for col in m['cat_cols']:
        value = str(applicant[col])
        if value not in m['categories'][col]:
            value = 'OTHER' if 'OTHER' in m['categories'][col] else value
        if f'{col}={value}' in x:
            x[f'{col}={value}'] = 1.0
    return np.array([x[c] for c in m['columns']])


def predict(m, x):
    """Probability of default and each column's contribution to the log-odds."""
    parts = m['coefs'] * (x - m['means']) / m['scales']
    z = m['intercept'] + parts.sum()
    return 1.0 / (1.0 + np.exp(-z)), parts


def risk_decile(m, p):
    """D1 = riskiest 10% of test-set loans ... D10 = safest 10%."""
    return 1 + sum(cut > p for cut in m['decile_cutoffs'])


FACTOR = {'credit_score': 'Credit score', 'dti': 'Debt-to-income', 'high_dti': 'Debt-to-income',
          'ltv': 'Equity (LTV / CLTV)', 'cltv': 'Equity (LTV / CLTV)', 'low_equity': 'Equity (LTV / CLTV)',
          'mi_pct': 'Mortgage insurance', 'orig_rate': 'Interest rate', 'orig_upb': 'Loan amount',
          'loan_term': 'Loan term', 'num_units': 'Number of units', 'multiple_borrowers': 'Number of borrowers',
          'first_time_buyer': 'First-time buyer', 'occupancy': 'Occupancy', 'channel': 'Channel',
          'state': 'State', 'property_type': 'Property type', 'loan_purpose': 'Loan purpose',
          'seller_name': 'Lender', 'super_conforming': 'Super-conforming loan'}

LABELS = {'occupancy': {'P': 'Primary home', 'I': 'Investment property', 'S': 'Second home'},
          'loan_purpose': {'P': 'Purchase', 'C': 'Cash-out refinance', 'N': 'No cash-out refinance'},
          'channel': {'R': 'Retail', 'B': 'Broker', 'C': 'Correspondent', 'T': 'Third party (not specified)'},
          'property_type': {'SF': 'Single-family', 'PU': 'Planned unit development', 'CO': 'Condo',
                            'MH': 'Manufactured housing', 'CP': 'Co-op'},
          'first_time_buyer': {'N': 'No', 'Y': 'Yes'},
          'super_conforming': {'N': 'No', 'Y': 'Yes'}}

US_STATES = ['AK', 'AL', 'AR', 'AZ', 'CA', 'CO', 'CT', 'DC', 'DE', 'FL', 'GA', 'GU', 'HI', 'IA', 'ID', 'IL',
             'IN', 'KS', 'KY', 'LA', 'MA', 'MD', 'ME', 'MI', 'MN', 'MO', 'MS', 'MT', 'NC', 'ND', 'NE', 'NH',
             'NJ', 'NM', 'NV', 'NY', 'OH', 'OK', 'OR', 'PA', 'PR', 'RI', 'SC', 'SD', 'TN', 'TX', 'UT', 'VA',
             'VI', 'VT', 'WA', 'WI', 'WV', 'WY']


def typical_mi(ltv):
    """Median mortgage insurance coverage (%) in the training loans for this LTV band."""
    if ltv <= 80:
        return 0
    if ltv <= 85:
        return 12
    if ltv <= 90:
        return 25
    if ltv <= 95:
        return 30
    return 25


def choice(label, col, default, help=None, container=st):
    options = [v for v in LABELS[col] if v in model['categories'][col]]
    return container.selectbox(label, options, index=options.index(default),
                               format_func=lambda v: LABELS[col][v], help=help)


def read_csv(name, **kwargs):
    path = RESULTS_DIR / name
    return pd.read_csv(path, **kwargs) if path.exists() else None


def show_image(name, caption=None):
    path = RESULTS_DIR / name
    if path.exists():
        st.image(str(path), caption=caption, width='stretch')
    else:
        st.info(f'{name} not found — run the analysis script to create the results folder.')


if not MODEL_FILE.exists():
    st.error('model/final_model.json was not found. Run Default_Machine_Learning_Freddi_Mac_v3.py first.')
    st.stop()
model = load_model()
avg_rate = model['average_default_rate']


# ---------------------------------------------------------------------------
# Sidebar — business assumptions (expected value framework)
# ---------------------------------------------------------------------------

st.sidebar.header('Business assumptions')
loss_rate = st.sidebar.slider('Loss if the loan defaults (% of loan amount)', 5, 50, 20, step=1, format='%d%%',
                              help='Foreclosure costs, legal fees and the loss on the home sale. '
                                   'The analysis used 10%, 20% and 30% as scenarios.') / 100
profit_rate = st.sidebar.slider('Lifetime profit on a good loan (% of loan amount)', 0.25, 3.0, 1.0, step=0.25,
                                format='%.2f%%',
                                help='What the lender gives up by turning away a borrower who would have repaid.') / 100
threshold = profit_rate / (loss_rate + profit_rate)
st.sidebar.markdown(
    f'**Decision rule:** flag a loan when\n\n'
    f'p × {loss_rate:.0%} > (1 − p) × {profit_rate:.2%}\n\n'
    f'→ **p > {threshold:.2%}**')
st.sidebar.caption('Course project (CIS 412, ASU). Not for real lending decisions.')


# ---------------------------------------------------------------------------
# Page
# ---------------------------------------------------------------------------

st.title('🏠 Mortgage Default Risk')
st.write('Estimates the probability that a new mortgage becomes 90+ days late, is foreclosed or ends in a '
         'loss sale within its first five years — using only what is known on the day it is approved.')

tab_score, tab_performance, tab_about = st.tabs(['Score an application', 'Model performance', 'About the model'])

with tab_score:
    st.subheader('Application')
    col_borrower, col_loan, col_property = st.columns(3)

    with col_borrower:
        st.markdown('**Borrower**')
        credit_score = st.slider('Credit score', 300, 850, 740)
        dti = st.slider('Debt-to-income ratio (%)', 1, 65, 36,
                        help='Monthly debt payments incl. the new mortgage, divided by monthly income.')
        num_borrowers = st.radio('Number of borrowers', [1, 2], index=1, horizontal=True,
                                 format_func=lambda n: '1' if n == 1 else '2 or more')
        first_time_buyer = choice('First-time buyer', 'first_time_buyer', 'N')

    with col_loan:
        st.markdown('**Loan**')
        orig_upb = st.number_input('Loan amount ($)', 25_000, 1_500_000, 250_000, step=5_000)
        orig_rate = st.number_input('Interest rate (%)', 1.0, 10.0, 4.25, step=0.125, format='%.3f',
                                    help='Most training loans (2009–2020) had rates between 2.6% and 5.6%.')
        loan_term = st.selectbox('Loan term', [360, 300, 240, 180, 120], index=0,
                                 format_func=lambda months: f'{months // 12} years')
        loan_purpose = choice('Loan purpose', 'loan_purpose', 'P')

    with col_property:
        st.markdown('**Property and equity**')
        ltv = st.slider('Loan-to-value (%)', 5, 105, 80,
                        help='Loan amount divided by the value of the home.')
        occupancy = choice('Occupancy', 'occupancy', 'P')
        property_type = choice('Property type', 'property_type', 'SF')
        state = st.selectbox('State', US_STATES, index=US_STATES.index('CA'))

    with st.expander('More loan details (optional)'):
        c1, c2, c3 = st.columns(3)
        with c1:
            second_loan = st.checkbox('Second loan on the property (CLTV above LTV)')
            cltv = st.slider('Combined loan-to-value (%)', ltv, 130, min(ltv + 10, 130)) if second_loan else ltv
            num_units = st.selectbox('Number of housing units', [1, 2, 3, 4], index=0)
        with c2:
            use_typical_mi = st.checkbox(f'Typical mortgage insurance for this LTV ({typical_mi(ltv)}%)', value=True,
                                         help='Usually required when LTV is above 80%.')
            mi_pct = typical_mi(ltv) if use_typical_mi else st.slider('Mortgage insurance coverage (%)', 0, 40, typical_mi(ltv))
            channel = choice('Channel', 'channel', 'R')
        with c3:
            sellers = model['categories']['seller_name']
            seller_name = st.selectbox('Lender', sellers, index=sellers.index('OTHER') if 'OTHER' in sellers else 0,
                                       format_func=lambda s: 'Other / smaller lender' if s == 'OTHER' else s)
            super_conforming = choice('Super-conforming (high-cost area) loan', 'super_conforming', 'N')

    applicant = dict(credit_score=credit_score, dti=dti, num_borrowers=num_borrowers, first_time_buyer=first_time_buyer,
                     orig_upb=orig_upb, orig_rate=orig_rate, loan_term=loan_term, loan_purpose=loan_purpose,
                     ltv=ltv, cltv=cltv, mi_pct=mi_pct, num_units=num_units, occupancy=occupancy,
                     property_type=property_type, state=state, channel=channel, seller_name=seller_name,
                     super_conforming=super_conforming)

    x = build_input_vector(model, applicant)
    p, parts = predict(model, x)
    decile = risk_decile(model, p)
    ev_flag = p * loss_rate * orig_upb - (1 - p) * profit_rate * orig_upb

    # ---- Result ----------------------------------------------------------
    st.divider()
    st.subheader('Result')
    m1, m2, m3, m4 = st.columns(4)
    m1.metric('Probability of default (5 years)', f'{p:.2%}')
    m2.metric('Compared with an average loan', f'{p / avg_rate:.1f}×', help=f'Average default rate: {avg_rate:.2%}')
    m3.metric('Risk decile', f'D{decile} of 10',
              help='D1 = riskiest 10% of loans in the test set, D10 = safest 10%.')
    m4.metric('Expected value of flagging', f'{"−" if ev_flag < 0 else ""}${abs(ev_flag):,.0f}',
              help='p × loss − (1 − p) × profit, in dollars for this loan. Positive = flagging pays off.')

    if p > threshold:
        st.error(f'**Flag this loan** — decline, price for the higher risk, or send to manual review. '
                 f'p = {p:.2%} is above the break-even threshold of {threshold:.2%}.', icon='⚠️')
    else:
        st.success(f'**Approve at standard terms.** p = {p:.2%} is below the break-even threshold of {threshold:.2%}.',
                   icon='✅')

    ranges = model['typical_ranges']
    unusual = [FACTOR[c] for c, v in [('credit_score', credit_score), ('dti', dti), ('ltv', ltv), ('cltv', cltv),
                                      ('orig_rate', orig_rate), ('orig_upb', orig_upb)]
               if not ranges[c][0] <= v <= ranges[c][1]]
    if unusual:
        st.warning('Outside the range of 98% of the training loans: ' + ', '.join(unusual) +
                   '. The prediction is less reliable here.', icon='ℹ️')

    # ---- What drives this prediction --------------------------------------
    st.subheader('What drives this prediction?')
    st.caption('Each factor\'s effect on the odds of default, compared with an applicant who has the average '
               'value of every attribute in the training data (hover a bar to see the average). '
               '×2.00 doubles the odds; ×0.50 halves them.')

    groups = pd.Series(parts, index=[FACTOR[c.split('=')[0]] for c in model['columns']]).groupby(level=0).sum()
    shown_value = {'Credit score': credit_score, 'Debt-to-income': f'{dti}%', 'Equity (LTV / CLTV)': f'{ltv}% / {cltv}%',
                   'Mortgage insurance': f'{mi_pct}%', 'Interest rate': f'{orig_rate:.3f}%',
                   'Loan amount': f'${orig_upb:,.0f}', 'Loan term': f'{loan_term // 12} years',
                   'Number of units': num_units, 'Number of borrowers': '1' if num_borrowers == 1 else '2 or more',
                   'First-time buyer': LABELS['first_time_buyer'][first_time_buyer],
                   'Occupancy': LABELS['occupancy'][occupancy], 'Channel': LABELS['channel'][channel],
                   'State': state, 'Property type': LABELS['property_type'][property_type],
                   'Loan purpose': LABELS['loan_purpose'][loan_purpose],
                   'Lender': 'Other / smaller lender' if seller_name == 'OTHER' else seller_name,
                   'Super-conforming loan': LABELS['super_conforming'][super_conforming]}
    drivers = pd.DataFrame({'Factor': groups.index, 'Effect (log-odds)': groups.values})
    drivers['Your input'] = drivers['Factor'].map(shown_value).astype(str)
    mean_of = dict(zip(model['columns'], model['means']))
    average_value = {'Credit score': f"{mean_of['credit_score']:.0f}", 'Debt-to-income': f"{mean_of['dti']:.0f}%",
                     'Equity (LTV / CLTV)': f"{mean_of['ltv']:.0f}% / {mean_of['cltv']:.0f}%",
                     'Mortgage insurance': f"{mean_of['mi_pct']:.0f}%", 'Interest rate': f"{mean_of['orig_rate']:.2f}%",
                     'Loan amount': f"${mean_of['orig_upb']:,.0f}", 'Loan term': f"{mean_of['loan_term'] / 12:.0f} years",
                     'Number of units': f"{mean_of['num_units']:.2f}",
                     'Number of borrowers': f"{mean_of['multiple_borrowers']:.0%} have 2 or more"}
    drivers['Training average'] = drivers['Factor'].map(average_value).fillna('(category mix)')
    drivers['Odds multiplier'] = np.exp(drivers['Effect (log-odds)'])
    drivers['Direction'] = np.where(drivers['Effect (log-odds)'] > 0, 'Raises risk', 'Lowers risk')
    drivers['Label'] = '×' + drivers['Odds multiplier'].map('{:.2f}'.format)
    drivers['Size'] = drivers['Effect (log-odds)'].abs()
    drivers = drivers.sort_values('Size', ascending=False)
    top = drivers.head(8)

    limit = max(0.25, float(top['Size'].max()) * 1.25)
    base = alt.Chart(top).encode(
        y=alt.Y('Factor:N', sort=list(top['Factor']), title=None, axis=alt.Axis(labelLimit=220)),
        tooltip=[alt.Tooltip('Factor:N'), alt.Tooltip('Your input:N'), alt.Tooltip('Training average:N'),
                 alt.Tooltip('Odds multiplier:Q', format='.2f'), alt.Tooltip('Direction:N')])
    bars = base.mark_bar(cornerRadiusEnd=4, height=16).encode(
        x=alt.X('Effect (log-odds):Q', scale=alt.Scale(domain=[-limit, limit]),
                title='Effect on the odds of default (log scale)',
                axis=alt.Axis(labelExpr="'×' + format(exp(datum.value), '.2f')", tickCount=7)),
        color=alt.Color('Direction:N', scale=alt.Scale(domain=['Raises risk', 'Lowers risk'], range=[RAISES, LOWERS]),
                        legend=alt.Legend(orient='top', title=None)))
    labels_up = base.transform_filter(alt.datum['Effect (log-odds)'] > 0).mark_text(align='left', dx=4).encode(
        x='Effect (log-odds):Q', text='Label:N')
    labels_down = base.transform_filter(alt.datum['Effect (log-odds)'] <= 0).mark_text(align='right', dx=-4).encode(
        x='Effect (log-odds):Q', text='Label:N')
    zero = alt.Chart(pd.DataFrame({'x': [0]})).mark_rule(color='gray').encode(x='x:Q')
    st.altair_chart((bars + labels_up + labels_down + zero).properties(height=34 * len(top) + 40), width='stretch')

    with st.expander('All factors as a table'):
        st.dataframe(drivers[['Factor', 'Your input', 'Training average', 'Odds multiplier', 'Direction']], hide_index=True,
                     column_config={'Odds multiplier': st.column_config.NumberColumn(format='×%.2f')})


with tab_performance:
    st.subheader('How good is the model?')
    st.caption(f'Measured on {model["test_loans"]:,} test loans the model never saw during training '
               f'({model["training_loans"]:,} training loans).')
    k1, k2, k3 = st.columns(3)
    k1.metric('ROC-AUC (test set)', f'{model["test_auc"]:.3f}', help='0.5 = random guessing, 1.0 = perfect ranking.')
    k2.metric('Defaults found in the riskiest 10% of loans', f'{model["test_top10_caught_pct"]:.1f}%',
              help='A random 10% of loans would contain 10% of the defaults.')
    k3.metric('Average default rate', f'{avg_rate:.2%}')

    comparison = read_csv('14_model_comparison.csv', index_col=0)
    if comparison is not None:
        st.markdown('**Model comparison** — all settings chosen on holdout data, scored once on the test set')
        st.dataframe(comparison.round(3), width='stretch')
        st.caption('Logistic regression ranks loans as well as gradient boosting, and is chosen because its '
                   'odds ratios can be explained and its probabilities match the real default rates.')

    c1, c2 = st.columns(2)
    with c1:
        show_image('14_roc_curves.png')
        show_image('15_calibration.png', 'Predicted vs actual default rate by risk decile')
    with c2:
        show_image('17_cumulative_response.png')
        show_image('17_lift_by_decile.png')

    st.markdown('**Expected value on the test loans** (profit 1% of the loan amount on a good loan)')
    ev_threshold = read_csv('18_expected_value_threshold.csv')
    if ev_threshold is not None:
        st.dataframe(ev_threshold.round(2), hide_index=True, width='stretch')

    st.markdown('**What drives risk overall** — odds ratios from the final model')
    show_image('16_odds_ratios.png')

    st.markdown('**Imbalanced data** — class weights and resampling do not improve the ranking, '
                'but make the probabilities far too high')
    show_image('13_imbalanced_data_comparison.png')


with tab_about:
    st.subheader('Data')
    st.markdown(
        '- **Source:** Freddie Mac Single-Family Loan-Level Dataset — 20,000 randomly sampled loans per year, '
        'originated 2009–2020 (240,000 loans; HARP refinances removed; 204,284 loans used).\n'
        '- **Target:** 1 if the loan becomes 90+ days late, is foreclosed or ends in a loss sale within its first '
        '60 months, otherwise 0. A late month does not count when Freddie Mac marks it as an approved forbearance '
        'plan or a disaster delinquency (e.g. COVID payment pauses in 2020–2021). About 1.2% of loans default.\n'
        '- **Inputs:** only what is known on approval day — credit score, debt-to-income, loan-to-value, '
        'interest rate, loan amount and term, purpose, occupancy, property type, state, channel and lender. '
        'Payment history is used only to build the target.\n'
        '- **Fairness:** ZIP codes and metro areas are left out because they can stand in for race.')

    st.subheader('Model')
    st.markdown('Logistic regression (scikit-learn, L2 regularization, C chosen with a fitting graph on holdout data, '
                'no class weights):')
    st.latex(r'p(\text{default}) = \frac{1}{1 + e^{-z}}, \qquad '
             r'z = b_0 + \sum_i b_i \cdot \frac{x_i - \bar{x}_i}{s_i}')
    st.markdown('The inputs are standardized (minus the training mean, divided by the standard deviation). '
                'Each coefficient changes the log-odds; e^b is the odds ratio.')

    st.subheader('Limitations')
    st.markdown(
        '- **Definition of default:** approved COVID forbearance is not counted as default. If it were (the original '
        'target), 63% of the defaults would be payment pauses from April 2020 – December 2021 and the default rate '
        'would be 2.7% instead of 1.2%. A servicer that bears the cost of payment pauses may prefer that definition.\n'
        '- **Changing economy:** trained on 2009–2016 and tested on 2017–2020, the model still ranked loans well and '
        'predicted the default rate of the newer loans closely. The probabilities must still be monitored and '
        'recalibrated when conditions change.\n'
        '- **Expected value:** the loss and profit rates are assumptions (scenarios), not measured values.\n'
        '- **Interest rates** depend on the year the loan was made; rates far above the 2009–2020 range are outside '
        'what the model has seen.')
    stress = read_csv('19_stress_test.csv', index_col=0)
    if stress is not None:
        st.markdown('**Stress test** — trained on 2009–2016, tested on 2017–2020')
        st.dataframe(stress.round(3), width='stretch')
    covid = read_csv('20_covid_window_by_year.csv', index_col=0)
    if covid is not None:
        st.markdown('**Default rate by origination year — original target (forbearance counts) vs final target**')
        covid = covid.rename(columns={'loans': 'Loans', 'defaults_original': 'Defaults, original target',
                                      'original_defaults_Apr2020_Dec2021': 'Of which Apr 2020 – Dec 2021',
                                      'defaults_final': 'Defaults, final target',
                                      'default_rate_original_%': 'Default rate, original (%)',
                                      'default_rate_final_%': 'Default rate, final (%)',
                                      '%_of_original_defaults_in_COVID_window': '% of original defaults in that window'})
        covid.index.name = 'Origination year'
        st.dataframe(covid.round(1), width='stretch')
