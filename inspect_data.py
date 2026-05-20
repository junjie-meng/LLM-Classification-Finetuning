import pandas as pd

train = pd.read_csv("train.csv")
print(f"Train shape: {train.shape}")
print(f"Columns: {list(train.columns)}")
print(f"Label distribution:\n{train.label.value_counts()}")
print(f"Label % = {train.label.mean():.4f}")

print(f"\nFirst 2 rows:")
for i in range(2):
    print(f"--- Row {i} ---")
    for col in train.columns:
        val = str(train[col].iloc[i])
        print(f"  {col}: {val[:200]}{'...' if len(val)>200 else ''}")

print(f"\nLength stats:")
print(f"  prompt len:   mean={train.prompt.str.len().mean():.0f}, max={train.prompt.str.len().max()}")
print(f"  response len: mean={train.response.str.len().mean():.0f}, max={train.response.str.len().max()}")

test = pd.read_csv("test.csv")
print(f"\nTest shape: {test.shape}")
print(f"Columns: {list(test.columns)}")
