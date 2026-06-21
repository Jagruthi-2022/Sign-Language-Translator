import cv2
from cvzone.HandTrackingModule import HandDetector
import numpy as np
import math
import time

cap = cv2.VideoCapture(0)
detector = HandDetector(detectionCon=0.8, maxHands=2)
offset = 200
offset1= 20
imgSize = 1000
folder = "Data/Yes"
counter = 0

while True:
    try:
        success, img = cap.read()
        # Disable drawing annotations on the source image so the displayed "Image" contains only the hand sign
        hands, img = detector.findHands(img, draw=False)

        # Initialize per-frame crop variables
        imgCrop = None
        imgWhite = None

        if hands:
            hand1 = hands[0]
            lmList1 = hand1.get("lmList", [])
            x, y, w, h = hand1["bbox"]
            cx, cy = hand1["center"]
            centerPoint1 = cx, cy
            handType1 = hand1.get("type", None)
            imgWhite = np.ones((imgSize, imgSize, 3), np.uint8) * 255

            # Safe crop bounds for first hand
            x1 = max(x - offset1, 0)
            y1 = max(y - offset1, 0)
            x2 = min(x + w + offset1, img.shape[1])
            y2 = min(y + h + offset1, img.shape[0])
            imgCrop = img[y1:y2, x1:x2]

            if imgCrop is not None and imgCrop.size != 0:
                aspectRatio = h / w if w != 0 else 1
                if aspectRatio > 1:
                    k = imgSize / h
                    wCal = math.ceil(k * w)
                    imgResize = cv2.resize(imgCrop, (wCal, imgSize))
                    wGap = math.ceil((imgSize - wCal) / 2)
                    imgWhite[:, wGap:wCal + wGap] = imgResize
                else:
                    k = imgSize / w if w != 0 else 1
                    hCal = math.ceil(k * h)
                    imgResize = cv2.resize(imgCrop, (imgSize, hCal))
                    hGap = math.ceil((imgSize - hCal) / 2)
                    imgWhite[hGap:hCal + hGap, :] = imgResize

            if len(hands) >= 2:
                hand2 = hands[1]
                lmList2 = hand2.get("lmList", [])
                x2b, y2b, w2b, h2b = hand2["bbox"]
                cx2, cy2 = hand2["center"]
                centerPoint2 = (cx2, cy2)

                # Combined bounding box of both hands
                left = min(x, x2b)
                top = min(y, y2b)
                right = max(x + w, x2b + w2b)
                bottom = max(y + h, y2b + h2b)

                # Expand and clamp
                left = max(left - offset, 0)
                top = max(top - offset, 0)
                right = min(right + offset, img.shape[1])
                bottom = min(bottom + offset, img.shape[0])

                imgCrop = img[top:bottom, left:right]

                if imgCrop is not None and imgCrop.size != 0:
                    # Compute aspect ratio based on combined bbox
                    aspectRatio = (bottom - top) / (right - left) if (right - left) != 0 else 1
                    if aspectRatio > 1:
                        k = imgSize / (bottom - top)
                        wCal = math.ceil(k * (right - left))
                        imgResize = cv2.resize(imgCrop, (wCal, imgSize))
                        wGap = math.ceil((imgSize - wCal) / 2)
                        imgWhite = np.ones((imgSize, imgSize, 3), np.uint8) * 255
                        imgWhite[:, wGap:wCal + wGap] = imgResize
                    else:
                        k = imgSize / (right - left) if (right - left) != 0 else 1
                        hCal = math.ceil(k * (bottom - top))
                        imgResize = cv2.resize(imgCrop, (imgSize, hCal))
                        hGap = math.ceil((imgSize - hCal) / 2)
                        imgWhite = np.ones((imgSize, imgSize, 3), np.uint8) * 255
                        imgWhite[hGap:hCal + hGap, :] = imgResize

            # Show crops
            if imgCrop is not None and imgCrop.size != 0:
                cv2.imshow("ImageCrop", imgCrop)
            if imgWhite is not None:
                cv2.imshow("ImageWhite", imgWhite)

        # Show only the cropped hand sign in the main 'Image' window (no lines/annotations)
        if imgWhite is not None:
            try:
                if imgWhite.shape[:2] != img.shape[:2]:
                    display_img = cv2.resize(imgWhite, (img.shape[1], img.shape[0]))
                else:
                    display_img = imgWhite
            except Exception:
                display_img = imgWhite
            cv2.imshow("Image", display_img)
        else:
            cv2.imshow("Image", np.ones_like(img) * 255)

        # Key handling (save / quit)
        key = cv2.waitKey(1) & 0xFF
        if key == ord("s") and counter < 3000:
            if imgWhite is not None:
                counter += 1
                cv2.imwrite(f'{folder}/Image_{time.time()}.jpg', imgWhite)
                print(counter)
            else:
                print("No cropped image available to save (press 's' when a hand is detected).")
        if key == ord('q'):
            break

    except Exception as a:
        print(f"An exception {a} occurred")