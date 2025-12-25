
"""
Reads raw generated files, validates schema, performs basic checks and writes canonical processed files.
Usage:
    python ingest_and_validate.py --in data/raw --out data/processed
"""
import argparse
import pandas as pd
import os

def validate_users(df):
    assert 'user_id' in df.columns
    assert 'signup_date' in df.columns
    df['signup_date'] = pd.to_datetime(df['signup_date'])
    return df

def validate_events(df):
    assert 'user_id' in df.columns
    assert 'ts' in df.columns
    df['ts'] = pd.to_datetime(df['ts'])
    return df

def validate_payments(df):
    assert 'user_id' in df.columns
    assert 'bill_date' in df.columns
    df['bill_date'] = pd.to_datetime(df['bill_date'])
    return df

def validate_labels(df):
    assert 'user_id' in df.columns and 'churn' in df.columns
    df['label_date'] = pd.to_datetime(df['label_date'])
    return df

def main(in_dir='data/raw', out_dir='data/processed'):
    os.makedirs(out_dir, exist_ok=True)
    users = validate_users(pd.read_csv(f'{in_dir}/users.csv'))
    events = validate_events(pd.read_parquet(f'{in_dir}/events.parquet'))
    payments = validate_payments(pd.read_parquet(f'{in_dir}/payments.parquet'))
    labels = validate_labels(pd.read_csv(f'{in_dir}/labels.csv'))
    # Basic checks
    # 1. every label user in users
    missing = set(labels['user_id']).difference(set(users['user_id']))
    if missing:
        raise ValueError(f"Labels reference unknown users: {missing}")
    print("Basic checks passed.")
    users.to_parquet(f'{out_dir}/users.parquet', index=False)
    events.to_parquet(f'{out_dir}/events.parquet', index=False)
    payments.to_parquet(f'{out_dir}/payments.parquet', index=False)
    labels.to_parquet(f'{out_dir}/labels.parquet', index=False)
    print(f"Wrote processed parquet files to {out_dir}")

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--in', dest='in_dir', default='data/raw')
    parser.add_argument('--out', dest='out_dir', default='data/processed')
    args = parser.parse_args()
    main(args.in_dir, args.out_dir)
