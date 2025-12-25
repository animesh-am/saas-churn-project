
"""
Generates synthetic, production-like SaaS telemetry:
- users.csv: user metadata and plan
- events.parquet: event-level logs (session_start, feature_used, error)
- payments.parquet: billing events (success/failure)
- labels.csv: churn label (1 = churned within label window), label_date
Usage:
    python generate_synthetic_saas.py --out data/raw --n_users 50000 --seed 42
"""
import argparse
import random
from datetime import datetime, timedelta
import numpy as np
import pandas as pd
from faker import Faker
from tqdm import tqdm


fake = Faker()

def create_users(n_users=10000, start_user_id=1, signup_start='2024-01-01', plans=None, seed=42):
    random.seed(seed)
    np.random.seed(seed)
    if plans is None:
        plans = [
            ('starter', 10.0),
            ('growth', 49.0),
            ('enterprise', 499.0)
        ]
    signup_start = pd.to_datetime(signup_start)
    users = []
    for uid in range(start_user_id, start_user_id + n_users):
        signup_days_ago = np.random.poisson(200)  # distribution of signup times
        signup_date = signup_start + pd.Timedelta(days=int(signup_days_ago))
        plan = random.choices([p[0] for p in plans], weights=[0.6, 0.33, 0.07])[0]
        monthly_price = next(p[1] for p in plans if p[0] == plan)
        # Simulate basic demographics
        country = random.choices(['US','IN','UK','DE','BR','CA','AU'], weights=[0.3,0.25,0.12,0.08,0.08,0.1,0.07])[0]
        org_size = random.choices(['solo','small','medium','large'], weights=[0.4,0.35,0.2,0.05])[0]
        users.append({
            'user_id': uid,
            'signup_date': signup_date,
            'plan': plan,
            'monthly_price': monthly_price,
            'country': country,
            'org_size': org_size,
            'created_at': signup_date
        })
    return pd.DataFrame(users)

def generate_sessions(users_df, events_per_user_mean=200, out_start='2024-01-01', out_end=None, seed=42):
    np.random.seed(seed)
    if out_end is None:
        out_end = pd.Timestamp(datetime.now())
    out_start = pd.to_datetime(out_start)
    events = []
    features = ['upload','download','create_project','share','analytics_view','api_call']
    event_types = ['session_start','feature_use','error']
    for _, u in tqdm(users_df.sample(frac=1.0).iterrows(), total=len(users_df), desc='gen events'):
        uid = int(u['user_id'])
        # activity intensity is a function of plan and org_size
        base_rate = {'starter':0.7, 'growth':1.7, 'enterprise':4.0}[u['plan']]
        size_factor = {'solo':0.6, 'small':1.0, 'medium':1.5, 'large':2.5}[u['org_size']]
        mean_events = int(events_per_user_mean * base_rate * size_factor / 2.0)
        n_events = max(5, np.random.poisson(mean_events))
        # generate event timestamps between signup and out_end
        signup = pd.to_datetime(u['signup_date'])
        start_time = max(out_start, signup)
        for i in range(n_events):
            # sample time uniformly (or use bursts)
            ts = start_time + pd.Timedelta(days=int(np.random.exponential(scale=60)))
            if ts > out_end:
                ts = out_end - pd.Timedelta(days=np.random.randint(0,30))
            etype = np.random.choice(event_types, p=[0.25,0.7,0.05])
            if etype == 'feature_use':
                feature = np.random.choice(features, p=[0.15,0.15,0.25,0.15,0.2,0.1])
                events.append({'user_id':uid, 'ts':ts, 'event_type':etype, 'feature':feature, 'details':None})
            elif etype == 'session_start':
                session_len = max(10, int(np.random.exponential(scale=20)))  # minutes
                events.append({'user_id':uid, 'ts':ts, 'event_type':etype, 'session_length_min':session_len, 'details':None})
            else:
                # errors sometimes happen; enterprise less likely
                events.append({'user_id':uid, 'ts':ts, 'event_type':etype, 'error_code':np.random.choice(['500','502','timeout','auth'], p=[0.4,0.2,0.2,0.2])})
    events_df = pd.DataFrame(events)
    events_df['ts'] = pd.to_datetime(events_df['ts'])
    return events_df.sort_values('ts').reset_index(drop=True)

def generate_payments(users_df, out_start='2024-01-01', out_end=None, seed=42):
    np.random.seed(seed+1)
    if out_end is None:
        out_end = pd.Timestamp(datetime.now())
    rows = []
    for _, u in users_df.iterrows():
        uid = int(u['user_id'])
        signup = pd.to_datetime(u['signup_date'])
        billing_start = max(pd.to_datetime(out_start), signup)
        months = max(1, int(((pd.to_datetime(out_end) - billing_start).days) / 28))
        for m in range(months):
            bill_date = billing_start + pd.DateOffset(days=30*m)
            # payment failures more likely for starters
            fail_prob = {'starter':0.06,'growth':0.03,'enterprise':0.01}[u['plan']]
            payment_failed = np.random.rand() < fail_prob
            rows.append({'user_id':uid, 'bill_date':bill_date, 'amount':u['monthly_price'], 'paid': not payment_failed})
    return pd.DataFrame(rows)

def label_churn(users_df, events_df, payments_df, observation_date=None, churn_window_days=30, inactivity_threshold_days=30, seed=42):
    """
    Define churn as: the user has no 'session_start' or 'feature_use' events in the
    churn_window_days AFTER the observation_date OR they had a recent payment failure 
    and no recovery.
    We'll pick observation_date as the last date in events minus some buffer.
    """
    if observation_date is None:
        observation_date = events_df['ts'].max() - pd.Timedelta(days=churn_window_days)
    obs_date = pd.to_datetime(observation_date)
    label_rows = []
    # last activity date per user
    last_activity = events_df.groupby('user_id')['ts'].max().to_dict()
    # last successful payment
    paid = payments_df[payments_df['paid']]
    last_paid = paid.groupby('user_id')['bill_date'].max().to_dict()
    for _, u in users_df.iterrows():
        uid = int(u['user_id'])
        la = last_activity.get(uid, pd.NaT)
        lp = last_paid.get(uid, pd.NaT)
        # user was active recently (before observation date)
        recently_active = False
        if pd.notnull(la):
            recently_active = la >= (obs_date - pd.Timedelta(days=60))

        # inactive during churn window
        inactive_now = True
        if pd.notnull(la) and la >= obs_date:
            inactive_now = False

        inactive = recently_active and inactive_now
        # payment issue heuristic
        payment_issue = False
        # find if user had failure in last 90 days and no succeeding payment in 30 days
        recent_failures = payments_df[(payments_df['user_id']==uid) & (pd.to_datetime(payments_df['bill_date']) >= obs_date - pd.Timedelta(days=90)) & (~payments_df['paid'])]
        if len(recent_failures)>0:
            # check for no paid after their last failure within 30 days
            last_fail_date = pd.to_datetime(recent_failures['bill_date']).max()
            paid_after = payments_df[(payments_df['user_id']==uid) & (pd.to_datetime(payments_df['bill_date']) > last_fail_date) & (payments_df['paid'])]
            if len(paid_after)==0:
                payment_issue = True
        churn = int(inactive or payment_issue)
        label_rows.append({
            'user_id':uid,
            'label_date':obs_date,
            'churn':churn,
            'last_activity':la,
            'last_paid':lp,
            'inactive_flag':inactive,
            'payment_issue_flag':payment_issue
        })
    return pd.DataFrame(label_rows)

def main(out_dir='data/raw', n_users=10000, seed=42):
    out_dir = out_dir.rstrip('/')
    users = create_users(n_users=n_users, seed=seed)
    events = generate_sessions(users, events_per_user_mean=160, seed=seed)
    payments = generate_payments(users, seed=seed)
    # choose observation date as events.max - 30 days
    observation_date = events['ts'].max() - pd.Timedelta(days=30)
    labels = label_churn(users, events, payments, observation_date=observation_date, churn_window_days=30)
    # write files
    users.to_csv(f'{out_dir}/users.csv', index=False)
    events.to_parquet(f'{out_dir}/events.parquet', index=False)
    payments.to_parquet(f'{out_dir}/payments.parquet', index=False)
    labels.to_csv(f'{out_dir}/labels.csv', index=False)
    print(f"Written: {out_dir}/users.csv, events.parquet, payments.parquet, labels.csv")
    print("Summary churn rate:", labels['churn'].mean())
    # quick head
    print(users.head().to_string())
    print(events.head().to_string())

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', default='data/raw', help='output dir')
    parser.add_argument('--n_users', type=int, default=10000)
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()
    import os
    os.makedirs(args.out, exist_ok=True)
    main(out_dir=args.out, n_users=args.n_users, seed=args.seed)
