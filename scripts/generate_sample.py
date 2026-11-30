"""Generate synthetic_sample.csv for software tests."""
import numpy as np, pandas as pd, pathlib

rng = np.random.default_rng(42)
feat_names = [f"feature_{i:02d}" for i in range(20)]

benign = rng.normal(0.5, 0.1, (60, 20))
attack = rng.normal(1.5, 0.3, (40, 20))

df_b = pd.DataFrame(benign, columns=feat_names)
df_b["Label"] = "BENIGN"
df_b["source_file"] = "synthetic_sample.csv"

df_a = pd.DataFrame(attack, columns=feat_names)
df_a["Label"] = "DDoS"
df_a["source_file"] = "synthetic_sample.csv"

df = pd.concat([df_b, df_a], ignore_index=True).sample(frac=1, random_state=42).reset_index(drop=True)
df["Flow ID"] = [f"flow_{i}" for i in range(len(df))]
df["Source IP"] = "192.168.1.1"
df["Destination IP"] = "10.0.0.1"
df["Source Port"] = 12345
df["Destination Port"] = 80
df["Timestamp"] = "2017-07-05 09:00:00"

out = pathlib.Path(__file__).parent.parent / "data" / "samples" / "synthetic_sample.csv"
df.to_csv(out, index=False)
print(f"Written {len(df)} rows to {out}")
