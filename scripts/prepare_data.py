import os
import pandas as pd

URL = "https://raw.githubusercontent.com/justmarkham/pycon-2016-tutorial/master/data/sms.tsv"

# 1. extract: download the raw data (tab-separated: label <TAB> text)
df = pd.read_csv(URL, sep="	", header=None, names=["label", "text"])

# 2. prepare: remove empty rows + duplicates, spam/ham -> 1/0
df = df.dropna().drop_duplicates(subset="text")
df["label"] = df["label"].map({"spam": 1, "ham": 0})

# 3. save
os.makedirs("data", exist_ok=True)
df.to_csv("data/spam.csv", index=False)
print(f"Saved {len(df)} rows ({df['label'].sum()} spam) to data/spam.csv")