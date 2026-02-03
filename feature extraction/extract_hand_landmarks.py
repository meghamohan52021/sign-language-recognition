"""
Part 2a: Feature Extraction using MediaPipe
"""

import os
import cv2
import csv
import mediapipe as mp

#CONFIG
DATASET_DIR = r"E:\ai2\CW2_dataset_final"
OUTPUT_CSV = "sign_features.csv"

VALID_CLASSES = list("ABCDEFGHIJ")

#MEDIAPIPE INIT
mp_hands = mp.solutions.hands

hand_detector = mp_hands.Hands(
    static_image_mode=True,
    max_num_hands=1,
    min_detection_confidence=0.5
)

#FEATURE EXTRACTION
def extract_hand_landmarks(image_path):
    #Extract 21 hand landmarks (x, y, z) using MediaPipe.
    image_bgr = cv2.imread(image_path)

    if image_bgr is None:
        return None

    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    results = hand_detector.process(image_rgb)

    if not results.multi_hand_landmarks:
        return None  #noise

    landmarks = results.multi_hand_landmarks[0]
    feature_vector = []

    #for consistent landmark order
    for lm in landmarks.landmark:
        feature_vector.extend([lm.x, lm.y, lm.z])

    return feature_vector

#MAIN WORKFLOW
def main():
    dataset = []
    total_images = 0
    discarded_images = 0

    for label in VALID_CLASSES:
        class_dir = os.path.join(DATASET_DIR, label)

        if not os.path.isdir(class_dir):
            continue

        for filename in os.listdir(class_dir):
            if not filename.lower().endswith(".jpg"):
                continue

            total_images += 1
            image_path = os.path.join(class_dir, filename)

            features = extract_hand_landmarks(image_path)

            if features is None:
                discarded_images += 1
                continue

            dataset.append(features + [label])

    print("Feature Extraction Results:")
    print(f"Total images processed : {total_images}")
    print(f"Discarded (noise)       : {discarded_images}")
    print(f"Valid samples           : {len(dataset)}")

    #SAVE DATA IN CSV
    header = []
    for i in range(21):  #0-wrist,20-pinkytip
        header.extend([
            f"{i}_x",
            f"{i}_y",
            f"{i}_z"
            ])
        
    header.append("label")

    with open(OUTPUT_CSV, mode="w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(dataset)

    print(f"\nSaved feature dataset as: {OUTPUT_CSV}")


if __name__ == "__main__":
    main()
