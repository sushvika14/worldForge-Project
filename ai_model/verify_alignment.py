import numpy as np
import pandas as pd

csv_path = "frame_action_alignment.csv"
npz_path = "../dataset/processed/alignment/temporal_training_pairs.npz"

df = pd.read_csv(csv_path)
data = np.load(npz_path)

actions = data["action_sequence"]
action_names = data["action_names"].tolist()

print("CSV rows:", len(df))
print("NPZ action sequences:", len(actions))
print("Action names:", action_names)
print("Action sequence shape:", actions.shape)

columns = [
    f"{action}_active"
    for action in action_names
]

csv_counts = df.loc[:len(actions)-1, columns].to_numpy()
npz_counts = actions.sum(axis=1)

print("\nCSV counts shape:", csv_counts.shape)
print("NPZ counts shape:", npz_counts.shape)

if csv_counts.shape == npz_counts.shape:
    matches = np.all(csv_counts == npz_counts, axis=1)
    print("\nMatching rows:", matches.sum(), "/", len(matches))
    print("Mismatched rows:", np.where(~matches)[0].tolist())

    if matches.all():
        print("\nSUCCESS: CSV and NPZ action counts match exactly.")
    else:
        print("\nWARNING: CSV and NPZ action counts do not fully match.")
else:
    print("\nERROR: Shape mismatch. Cannot compare.")