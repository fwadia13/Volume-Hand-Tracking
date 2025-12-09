import cv2
import numpy as np
import time
import Handtracking as htm
import math
from pycaw.pycaw import AudioUtilities

wCam, hCam = 680, 420

cap = cv2.VideoCapture(0)
cap.set(3, wCam)
cap.set(4, hCam)
pTime = 0
detector = htm.HandDetector(detectionCon=0.8)


device = AudioUtilities.GetSpeakers()
volume = device.EndpointVolume
print(f"Audio output: {device.FriendlyName}")
#print(f"- Muted: {bool(volume.GetMute())}")
#print(f"- Volume level: {volume.GetMasterVolumeLevel()} dB")
volRange = volume.GetVolumeRange()
volume.SetMasterVolumeLevel(-60, None)
minVolume = volRange[0]
maxVolume = volRange[1]

vol=0
volBar = 150
volPerc = 0
while True:
    success, img = cap.read()
    img = detector.findHands(img)
    lmlist = detector.findPosition(img, draw=False)
    if len(lmlist) != 0:
        #print(lmlist[4], lmlist[8])

        x1,y1 = lmlist[4][1], lmlist[4][2]
        x2,y2 = lmlist[8][1], lmlist[8][2]
        cx, cy = (x1 + x2) // 2, (y1 + y2) // 2

        cv2.circle(img, (x1,y1), 15, (255, 0, 0), cv2.FILLED)
        cv2.circle(img, (x2,y2), 15, (255, 0, 0), cv2.FILLED)
        cv2.line(img, (x1,y1), (x2,y2), (255, 0, 0), 3)
        cv2.circle(img, (cx,cy), 15, (255, 0, 0), cv2.FILLED)

        length = math.hypot(x2-x1, y2-y1)
        #print(length)

        vol =np.interp(length, [18, 150], [minVolume, maxVolume])
        volBar = np.interp(length, [18, 150], [200, 150])
        volPerc = np.interp(length, [18, 150], [0, 100])
        print(vol)
        volume.SetMasterVolumeLevel(vol, None)
        if length < 50:
            cv2.circle(img, (cx,cy), 15, (0, 255, 0), cv2.FILLED)
    cv2.rectangle(img, (50, 150), (80, 200), (255, 0, 0), 3)
    cv2.rectangle(img, (50, int(volBar)), (80, 200), (255, 0, 0), cv2.FILLED)
    cv2.putText(img, f'{int(volPerc)}%', (40, 250), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 255), 4)

    cTime = time.time()
    fps = 1 / (cTime - pTime)
    pTime = cTime

    cv2.imshow('Image', img)
    k = cv2.waitKey(1)
    if k == ord('f'):
        break
