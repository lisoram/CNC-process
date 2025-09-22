# cv_feature_detector.py
import cv2
import numpy as np
import json
import sys

def detect_circles(img_gray, dp=1.2, minDist=20, param1=50, param2=30, minRadius=3, maxRadius=200):
    circles = cv2.HoughCircles(img_gray, cv2.HOUGH_GRADIENT, dp, minDist,
                               param1=param1, param2=param2,
                               minRadius=minRadius, maxRadius=maxRadius)
    out = []
    if circles is not None:
        circles = np.uint16(np.around(circles))
        for c in circles[0, :]:
            out.append({"cx": int(c[0]), "cy": int(c[1]), "r": int(c[2])})
    return out

def detect_slots(img_gray, min_area=100):
    # edge detect and find elongated contours
    edges = cv2.Canny(img_gray, 50, 150)
    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    slots = []
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < min_area:
            continue
        x,y,w,h = cv2.boundingRect(cnt)
        aspect = max(w/h, h/w)
        # slots are elongated rectangles: high aspect ratio or rectangular with two semicircle ends
        if aspect > 3 or (aspect > 1.5 and area/w/h > 0.6):
            slots.append({"x": int(x), "y": int(y), "w": int(w), "h": int(h), "area": int(area)})
    return slots

def process_image(path):
    im = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if im is None:
        raise ValueError("Cannot read image")
    # Preprocess: blur, adaptive threshold maybe
    blur = cv2.medianBlur(im, 5)
    circles = detect_circles(blur)
    slots = detect_slots(blur)
    return {"circles": circles, "slots": slots}

if __name__ == "__main__":
    path = sys.argv[1]
    res = process_image(path)
    print(json.dumps(res, indent=2))