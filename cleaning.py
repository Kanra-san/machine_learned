import pandas as pd


df = pd.read_csv("Dataset-Mental-Disorders.csv")
def clean(df):
    df.columns = df.columns.str.strip().str.lower().str.replace(" ", "_")
    df = df.map(lambda x: x.strip() if isinstance(x, str) else x)
    df.rename(columns={"patiant_number":"patient_number", "sleep_dissorder":"sleep_disorder", "optimisim": "optimism",
                       "anorxia":"anorexia"}, inplace=True)
    return df

def parse_map(df):
    score_cols = ['concentration', 'optimism', 'sexual_activity']
    for col in score_cols:
        if col in df.columns:
            df[col] = (df[col]
                       .astype(str)
                       .str.extract(r'(\d+)')[0]
                       .pipe(pd.to_numeric, errors='coerce'))
    df.replace({"YES": 1, "NO": 0, "YES ": 1, "NO ": 0}, inplace=True)
    freq_map = {"Seldom": 0, "Sometimes": 1, "Usually": 2, "Most-Often": 3, "Most-Often ": 3}
    for col in ['sadness', 'euphoric', 'exhausted', 'sleep_disorder']:
        df[col] = df[col].map(freq_map)
    return df

def check_missing(df):
    print(df.isna().sum())

df_clean = clean(df)
df_parsed = parse_map(df_clean)
print(df_parsed.head())

