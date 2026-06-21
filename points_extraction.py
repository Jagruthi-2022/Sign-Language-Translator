import cv2
import mediapipe as mp
import os
import pandas as pd
import numpy as np
from tqdm import tqdm

mp_hands = mp.solutions.hands
hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=2,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)
mp_draw = mp.solutions.drawing_utils

DATA_DIR = "Your-path\Data"
OUTPUT_CSV = "extracted_landmarks.csv"
data = []

for label in os.listdir(DATA_DIR):
    class_dir = os.path.join(DATA_DIR, label)
    if not os.path.isdir(class_dir):
        continue

    print(f"Processing class: {label}")
    for img_file in tqdm(os.listdir(class_dir)):
        img_path = os.path.join(class_dir, img_file)
        img = cv2.imread(img_path)
        if img is None:
            continue

        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        results = hands.process(img_rgb)

        # Skip image if no hands detected
        if not results.multi_hand_landmarks:
            continue

        hand1 = np.zeros(63)
        hand2 = np.zeros(63)

        for idx, hand_landmarks in enumerate(results.multi_hand_landmarks):
            lm_list = []
            for lm in hand_landmarks.landmark:
                lm_list.extend([lm.x, lm.y, lm.z])
            if idx == 0:
                hand1 = np.array(lm_list)
            elif idx == 1:
                hand2 = np.array(lm_list)

        combined = np.concatenate([hand1, hand2])
        combined = np.append(combined, label)
        data.append(combined)

# Create DataFrame
columns = []
for i in range(1, 22):
    columns += [f"h1_x{i}", f"h1_y{i}", f"h1_z{i}"]
for i in range(1, 22):
    columns += [f"h2_x{i}", f"h2_y{i}", f"h2_z{i}"]
columns.append("label")

df = pd.DataFrame(data, columns=columns)
df.to_csv(OUTPUT_CSV, index=False)
print(f"✅ Saved keypoints to {OUTPUT_CSV}, total samples: {len(df)}")
