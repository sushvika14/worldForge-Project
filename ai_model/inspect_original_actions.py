
import zipfile
import numpy as np

zip_path = r"D:\WorldForge\dataset\original\MineRLNavigate-v0.zip"

episode = (
    "MineRLNavigate-v0/"
    "v3_absolute_grape_changeling-12_2293-4124/"
)

with zipfile.ZipFile(zip_path) as z:
    with z.open(episode + "rendered.npz") as f:
        data = np.load(f)

        print("First 20 forward actions:")
        print(data["action$forward"][:20])

        print("\nFirst 20 left actions:")
        print(data["action$left"][:20])

        print("\nFirst 20 right actions:")
        print(data["action$right"][:20])

        print("\nFirst 20 back actions:")
        print(data["action$back"][:20])
