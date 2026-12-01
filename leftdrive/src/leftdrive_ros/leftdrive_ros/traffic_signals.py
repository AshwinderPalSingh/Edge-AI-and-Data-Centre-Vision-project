"""Camera evidence and shared geometry for the simulated three-aspect signal head."""
import cv2
import numpy as np


LAMP_HEIGHTS = {"red":3.18, "amber":2.79, "green":2.40}
STOP_SETBACK = 8.1


def signal_candidates(image):
    """Extract bright compact lamps. The driver assigns them to a mapped approach."""
    hsv=cv2.cvtColor(image[:265],cv2.COLOR_BGR2HSV)
    masks={
        "red":cv2.inRange(hsv,(0,195,182),(9,255,255)) | cv2.inRange(hsv,(171,195,182),(179,255,255)),
        "amber":cv2.inRange(hsv,(13,185,205),(39,255,255)),
        "green":cv2.inRange(hsv,(42,167,174),(101,255,255)),
    }
    candidates=[]
    for phase,mask in masks.items():
        contours,_=cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
        for contour in contours:
            x,y,w,h=cv2.boundingRect(contour)
            if not (3<=min(w,h) and max(w,h)<=36 and .58<w/h<1.72
                    and cv2.contourArea(contour)>=.34*w*h):
                continue
            candidates.append(dict(phase=phase,pixel=[x+w*.5,y+h*.5],box=[x,y,x+w,y+h]))
    return candidates


def match_signal(camera, candidates, local_head):
    """Select a phase only if the color and its vertical slot agree."""
    expected={phase:camera.pixel(local_head,height) for phase,height in LAMP_HEIGHTS.items()}
    red,green=expected["red"],expected["green"]
    if red is None or green is None:
        return None
    spacing=float(np.linalg.norm(green-red))*.5
    x_tolerance=max(6.,min(27.,spacing*1.25))
    y_tolerance=max(3.,min(17.,spacing*.55))
    matches=[]
    for candidate in candidates:
        point=expected[candidate["phase"]]
        if point is None:
            continue
        dx,dy=np.abs(np.asarray(candidate["pixel"])-point)
        if dx<=x_tolerance and dy<=y_tolerance:
            matches.append((dx/x_tolerance+dy/y_tolerance,candidate))
    if not matches or len({candidate["phase"] for _,candidate in matches})>1:
        return None
    return min(matches,key=lambda match:match[0])[1]
