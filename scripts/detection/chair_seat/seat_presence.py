"""Second check before a seat exit is raised (Chair-Analytics/seat_occupancy/presence.py): is any person still in a
wider area around the seat? near() and picture() vendored unchanged; the person detector (monitor_person_yolo26m,
1920 px, conf PERSON_CONF) is loaded once by detection_models.ChairSeatBackend."""
import cv2

from . import seat_config as K
from .seat_engine import iou


def near(seat, persons, taken=()):
    """Person boxes whose head lies in the area around the seat. A box that is another seat's sitter
    (`taken`) is that neighbour, not this candidate."""
    w, h = seat[2] - seat[0], seat[3] - seat[1]
    found = []
    for p in persons:
        hx = (p[0] + p[2]) / 2
        hy = p[1] + min(0.15 * (p[3] - p[1]), 0.4 * (p[2] - p[0]))
        if (seat[0] - K.AREA_SIDE * w <= hx <= seat[2] + K.AREA_SIDE * w and seat[1] - K.AREA_UP * h <= hy <= seat[3]
                and all(iou(p, q) < K.NEIGHBOUR_IOU for q in taken)):
            found.append(p)
    return found


def picture(frame, seat, found, title):
    img = frame.copy()
    for p in found:
        cv2.rectangle(img, (int(p[0]), int(p[1])), (int(p[2]), int(p[3])), (0, 255, 0), 1)
    cv2.rectangle(img, (seat[0], seat[1]), (seat[2], seat[3]), (0, 255, 255), 2)
    cv2.putText(img, title, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 255), 2)
    return img
