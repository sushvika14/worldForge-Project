
import zipfile
import tempfile
import cv2
import os
import numpy as np

zip_path = r"D:\WorldForge\dataset\original\MineRLNavigate-v0.zip"
episode = "MineRLNavigate-v0/v3_absolute_grape_changeling-12_2293-4124/"

z = zipfile.ZipFile(zip_path)
temp = tempfile.NamedTemporaryFile(suffix=".mp4", delete=False)
temp.write(z.read(episode + "recording.mp4"))
temp.close()

cap = cv2.VideoCapture(temp.name)

errors = []

for i in range(184):
    cap.set(cv2.CAP_PROP_POS_FRAMES, i * 10)
    success, frame = cap.read()

    if not success:
        print("Could not read video frame:", i * 10)
        continue

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    rgb = rgb.astype(np.float32) / 255.0

    path = (
        r"D:\WorldForge\dataset\processed\preprocessed\frame_"
        + str(i).zfill(5) + ".npy"
    )

    old = np.load(path)
    errors.append(np.mean(np.abs(rgb - old)))

print("Compared frames:", len(errors))
print("Average MAE:", np.mean(errors))
print("Maximum MAE:", np.max(errors))
print("Minimum MAE:", np.min(errors))

cap.release()
os.unlink(temp.name)
z.close()
