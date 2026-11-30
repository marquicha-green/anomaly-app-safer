import time
import joblib
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title='Transaction Monitor', layout='wide')

st.write('Each new transaction is scored by Isolation Forest. '
         'If the score is above the cutoff, it goes to review.')

st.info(
    'Use this app to prioritize transactions for human review. '
    'A REVIEW result means a transaction is unusual, not that fraud is proven. '
    'Invalid transactions are not scored, and no results are shown if the approved model cannot load.'
)

# ---- load the approved trained model safely ----
try:
    bundle = joblib.load('model.joblib')
    model = bundle['model']
    history_scores = bundle['history_scores']
    features = bundle['features']
except Exception:
    st.error('The approved anomaly model could not be loaded.')
    st.info('No transactions were scored. Restore model.joblib and restart the app, or contact the app owner.')
    st.stop()


def score(amount, typical, last_hour, gap, age):
    """Turn one transaction into the five features and return its anomaly score."""
    row = pd.DataFrame([{
        'log_amount': np.log1p(amount),
        'amount_ratio': amount / typical,
        'transactions_last_hour': last_hour,
        'log_gap': np.log1p(gap),
        'log_age': np.log1p(age),
    }])[features]
    return -model.score_samples(row)[0]

def validate_transaction(amount, typical, last_hour, gap, age):
    """Check that a transaction has usable values before scoring it."""
    values = {
        'Amount': amount,
        'Customer typical amount': typical,
        'Transactions in the last hour': last_hour,
        'Minutes since previous transaction': gap,
        'Account age': age,
    }

    try:
        values = {name: float(value) for name, value in values.items()}
    except (TypeError, ValueError):
        return False, 'All transaction fields must contain numbers.'

    if not all(np.isfinite(value) for value in values.values()):
        return False, 'Transaction values must be real, finite numbers.'

    if values['Amount'] <= 0:
        return False, 'Amount must be greater than zero.'

    if values['Customer typical amount'] <= 0:
        return False, 'Customer typical amount must be greater than zero.'

    for name in ['Transactions in the last hour',
                 'Minutes since previous transaction',
                 'Account age']:
        if values[name] < 0:
            return False, f'{name} cannot be negative.'

    return True, ''

# ---- sidebar: the review budget ----
st.title('Transaction Monitor')
st.write('Each new transaction is scored by Isolation Forest. '
         'If the score is above the cutoff, it goes to review.')

pct = st.sidebar.slider('Send this share of transactions to review (%)', 1, 10, 4)
cutoff = np.percentile(history_scores, 100 - pct)
st.sidebar.write(f'Score cutoff: **{cutoff:.3f}**')
st.sidebar.caption('The cutoff is set from past transactions: '
                   'a transaction scoring above it is more unusual than the top '
                   f'{pct}% of history.')

tab1, tab2 = st.tabs(['Check one transaction', 'Live stream'])

# ---- tab 1: type in one transaction ----
with tab1:
    c1, c2 = st.columns(2)

    st.caption(
    'Enter transaction values below. Amount and typical amount must be greater than zero. '
    'The other values must be zero or greater. Invalid transactions will not be scored.'
)
    amount = c1.number_input('Amount ($)', value=60.0)
    typical = c1.number_input("Customer's typical amount ($)", value=50.0)
    last_hour = c1.number_input('Transactions in the last hour', value=1, step=1)
    gap = c2.number_input('Minutes since previous transaction', value=120.0)
    age = c2.number_input('Account age (days)', value=700, step=1)

    if st.button('Score this transaction'):
        valid, message = validate_transaction(amount, typical, last_hour, gap, age)

        if not valid:
            st.warning(f'This transaction was not scored. {message} Correct the value and try again.')
        else:
            s = score(amount, typical, last_hour, gap, age)

            if s > cutoff:
                st.error(f'REVIEW  (score {s:.3f}, cutoff {cutoff:.3f})')
            else:
                st.success(f'OK  (score {s:.3f}, cutoff {cutoff:.3f})')

            share = (history_scores < s).mean() * 100
            st.write(f'This is more unusual than {share:.0f}% of past transactions.')

# ---- tab 2: transactions arriving one by one ----
with tab2:
    st.write('Press the button. The app receives the new transactions one at a time '
             'and scores each one as it arrives.')
    speed = st.select_slider('Speed', options=['Slow', 'Medium', 'Fast'], value='Medium')
    pause = {'Slow': 0.5, 'Medium': 0.15, 'Fast': 0.02}[speed]

    if st.button('Start the stream'):
        try:
            stream = pd.read_csv('new_transactions.csv')
        except (FileNotFoundError, pd.errors.ParserError):
            st.error('The transaction stream could not be loaded. No transactions were scored. Check that new_transactions.csv is available and correctly formatted.')
            st.stop()

        required_columns = [
            'transaction_id',
            'amount',
            'customer_typical_amount',
            'transactions_last_hour',
            'minutes_since_previous',
            'account_age_days',
        ]

        missing_columns = [column for column in required_columns if column not in stream.columns]

        if missing_columns:
            st.error(f'The transaction stream was not started because required columns are missing: {", ".join(missing_columns)}.')
            st.stop()

        box = st.empty()
        counts = st.empty()
        st.subheader('Sent to review')
        table = st.empty()
        flagged = []
        invalid_count = 0

        for i, r in stream.iterrows():
            valid, message = validate_transaction(
                r['amount'],
                r['customer_typical_amount'],
                r['transactions_last_hour'],
                r['minutes_since_previous'],
                r['account_age_days'],
            )

            if not valid:
                invalid_count += 1
                box.warning(f"{r['transaction_id']}: not scored. {message}")
                counts.write(
                    f'Received **{i + 1}** of {len(stream)}. '
                    f'Sent to review: **{len(flagged)}**. '
                    f'Invalid and not scored: **{invalid_count}**'
                )
                time.sleep(pause)
                continue

            amount_value = float(r['amount'])
            typical_value = float(r['customer_typical_amount'])
            last_hour_value = float(r['transactions_last_hour'])
            gap_value = float(r['minutes_since_previous'])
            age_value = float(r['account_age_days'])

            s = score(
                amount_value,
                typical_value,
                last_hour_value,
                gap_value,
                age_value,
            )

            msg = f"{r['transaction_id']}: ${amount_value:.2f}  score {s:.3f}"

            if s > cutoff:
                flagged.append({
                    'id': r['transaction_id'],
                    'amount': amount_value,
                    'typical': typical_value,
                    'last_hour': last_hour_value,
                    'score': round(s, 3),
                })
                box.error(msg + '  ->  REVIEW')
            else:
                box.info(msg + '  ->  ok')

            counts.write(
                f'Received **{i + 1}** of {len(stream)}. '
                f'Sent to review: **{len(flagged)}**. '
                f'Invalid and not scored: **{invalid_count}**'
            )

            if flagged:
                table.dataframe(pd.DataFrame(flagged), hide_index=True)

            time.sleep(pause)

        st.success(
            f'Done. {len(flagged)} transactions were sent to review. '
            f'{invalid_count} invalid transactions were not scored.'
        )

        # if the file has an answer key, check how we did
        if 'needs_review' in stream.columns:
            answer = stream.set_index('transaction_id')['needs_review']
            hits = sum(answer[f['id']] for f in flagged)
            st.write(f'{hits} of the {len(flagged)} flagged transactions really needed '
                     f'review. In total, {answer.sum()} transactions needed review.')
