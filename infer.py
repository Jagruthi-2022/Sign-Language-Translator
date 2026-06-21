import cv2
import mediapipe as mp
import numpy as np
import joblib

# Load trained model
model = joblib.load("rf_model.pkl")

# Load MediaPipe
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=2,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)
mp_draw = mp.solutions.drawing_utils

# Labels (your class names)
labels = ["Help", "Hi", "Ok", "Stop", "Thank-You", "Yes"]

cap = cv2.VideoCapture(0)

while True:
    success, frame = cap.read()
    if not success:
        break

    img_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands.process(img_rgb)

    # Prepare empty arrays
    hand1 = np.zeros(63)
    hand2 = np.zeros(63)

    if results.multi_hand_landmarks:
        for idx, hand_landmarks in enumerate(results.multi_hand_landmarks):
            lm_list = []
            for lm in hand_landmarks.landmark:
                lm_list.extend([lm.x, lm.y, lm.z])

            if idx == 0:
                hand1 = np.array(lm_list)
            elif idx == 1:
                hand2 = np.array(lm_list)

            # Draw landmarks
            mp_draw.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)

        # Combine both hands
        combined = np.concatenate([hand1, hand2]).reshape(1, -1)

        # Predict sign
        prediction = model.predict(combined)[0]
        probas = model.predict_proba(combined)[0]
        confidence = np.max(probas) * 100

        # Display result
        cv2.putText(frame, f"{prediction} ({confidence:.1f}%)",
                    (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 0), 3)
    else:
        cv2.putText(frame, "No Hands Detected", (10, 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)

    cv2.imshow("Sign Language Detection", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
