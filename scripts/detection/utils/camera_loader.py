"""
Camera Loader for CCTV Pipeline
=================================
Unified camera loading — replaces Excel-based approach.
Fetches pending executions → queries DB → returns camera list.

NOTE: This loader is used by DETECTION WORKERS and loads ONLY accessible cameras.
Vision classification scripts use get_hls_cameras() / get_rtsp_cameras() directly.
"""

import logging
import os
from datetime import date

from utils.db_client import get_hls_cameras_accessible, get_rtsp_cameras_accessible
from utils.api_client import get_pending_executions

logger = logging.getLogger(__name__)


# ================= ANALYTIC -> CLASSIFICATION MAPPING =================
# This ensures each script only processes relevant cameras, per the NTA SOP.
# Updated 2026-06-30 for the HLS exam (exam_id=27) DB classification values:
#   Computer Lab · Server Room · Entry · Outside Area · Parking Lot ·
#   Outdoor Scene · Uncertain · NULL
# RTSP values (Inside Classroom · Entry/Exit · Strong Room · Biometric) are kept
# in the lists too, so the same map works for both link types.
#
# Matching is case-insensitive SUBSTRING (see _camera_matches_script): each token
# below must be a substring of the camera's classification. e.g. token "entry"
# matches both "Entry" and "Entry/Exit"; "computer lab" matches "Computer Lab".
# "Uncertain"/"Uncertain/Obstructed" cameras are NOT routed to room-specific
# analytics — only the "all" scripts (tamper/inversion). Cameras with a blank /
# NULL classification fall through to True (processed by every analytic).
#
# SOP "Camera Type" → DB classification tokens:
#   Inside Lab     -> "computer lab", "inside classroom"
#   Server Room    -> "server room", "strong room"
#   Entry / Exit   -> "entry"                (matches "Entry" and "Entry/Exit")
#   Outside        -> "outside area", "outdoor scene", "parking lot"
SCRIPT_CLASSIFICATION_MAP = {
    # 1. Intruder detection in exam lab and server room -> Inside Lab / Server Room
    "intruder":        ["computer lab", "inside classroom", "server room", "strong room"],

    # 3. Crowd — >10 people at entry gate -> Outside / Entry Exit
    "crowd":           ["entry", "outside area", "outdoor scene", "parking lot"],
    "crowd_biometric": ["computer lab", "inside classroom", "biometric area"],

    # 4. Invigilator not moving in exam room -> Inside Lab
    "invigilator":     ["computer lab", "inside classroom"],

    # 5. Two or more people in close proximity -> Inside Lab
    "proximity":       ["computer lab", "inside classroom"],

    # 6. Server-room threshold -> Server Room
    "server":          ["server room", "strong room"],

    # 7. Mobile phone detection -> Inside Lab + Inside Server Room
    "phone":           ["computer lab", "inside classroom", "server room", "strong room"],

    # 8. Movement at entry / exit during examination -> Entry/Exit
    "entry_exit":      ["entry"],

    # 9. Camera feed is inverted -> Inside Lab / Server Room / Outside (all)
    "inversion":       ["all"],

    # 10. 0 candidates in a room -> Inside Lab
    "crowd_zero":      ["computer lab", "inside classroom"],

    # 11. Less than 5 candidates in a room -> Inside Lab
    "crowd_five":      ["computer lab", "inside classroom"],

    # 12. Blind spot detected inside lab -> Inside Lab
    "blind_spot":      ["computer lab", "inside classroom"],

    # Camera tampering -> all cameras
    "tamper":          ["all"],

    # Strong room / QP-box not visible -> Strong Room / Server Room
    "strongroom":      ["strong room", "server room"],
    "qp_box":          ["strong room", "server room"],

    # Broken / overturned / missing furniture -> Inside Lab
    "furniture":       ["computer lab", "inside classroom"],

    # 1-4 seated candidates AND invigilator standing still 7 min -> Inside Lab
    "crowd_five_invigilator": ["computer lab", "inside classroom"],

    # Monitor moved / lifted / carried away -> Computer Lab (rooms with monitors)
    "monitor_tamper":  ["computer lab"],

    # Dec 2026 (Tablet-Integration) - variants chosen per exam, same camera types as the detection they replace:
    # phone for tablet exams (phone_tablet_det.py) and the cubicle proximity system (proximity_cubicle_det.py)
    "phone_tablet":    ["computer lab", "inside classroom", "server room", "strong room"],
    "proximity_cubicle": ["computer lab", "inside classroom"],
    # Exam tablet left its desk (tablet_det.py) -> rooms where candidates sit with tablets
    "tablet":          ["computer lab", "inside classroom"],
    # Dec 2026: frisking at the gate - candidate on the podium / hand-held metal detector (frisk_det.py). The sheet
    # puts the frisking cameras under Entry/Exit or Outside (CCE 20-Dec-2026: 9 + 14 of them); matched against the
    # sheet's Camera Category even when the assignment names no camera types (CATEGORY_FIRST_SCRIPTS).
    "podium":          ["Entry/Exit", "Outside"],
    "hhmd":            ["Entry/Exit", "Outside"],
    # Dec 2026: Frequent Chair Exit / Missing Candidate - seated candidates leaving their seat (chair_seat_det.py)
    "chair_seat":      ["computer lab", "inside classroom"],
    "missing_candidate": ["computer lab", "inside classroom"],
}

# The "Camera Type" dropdown on the Add Script dialog offers the SOP group names
# above, which are NOT themselves DB classification values — "Inside Lab" is
# never written to camera_links_*, the cameras are labelled "Computer Lab" or
# "Inside Classroom". Expand a chosen group into the tokens it stands for so the
# substring match below can work; anything not listed here (e.g. "Biometric",
# "Strong Room", or a value typed by hand) is used as-is.
# Keep in sync with DEFAULT_CLASSIFICATIONS in
# cctv_frontend/src/components/ShiftScriptManager.jsx.
CLASSIFICATION_ALIASES = {
    "inside lab":    ["computer lab", "inside classroom", "inside lab"],
    "server room":   ["server room", "strong room"],
    "entry/exit":    ["entry"],          # matches "Entry" and "Entry/Exit"
    "entry exit":    ["entry"],
    "outside":       ["outside area", "outdoor scene", "parking lot", "outside lab", "outside"],
}

# The client's sheet gives every HLS camera a category (the "Camera Category" column). When the
# assignment names camera types, that category is the authority: the vision model labels night /
# infrared frames wrongly now and then (an office read as "Server Room", labs as "Uncertain"),
# and a wrong label sent whole analytics to the wrong cameras (14 Oct 2026: an "Outside Lab"
# camera got Server Room intruder detection). The vision label is only the fallback when the
# sheet category is blank or not one of these.
SHEET_CATEGORIES = {"inside lab", "outside lab", "server room", "entry/exit", "entry exit"}

# Analytics matched against the sheet's category whenever the camera has one, also with no camera types named on the
# assignment (then their SCRIPT_CLASSIFICATION_MAP default applies): the frisking cameras are told apart by the sheet,
# not by the vision label (Dec 2026, podium / hhmd). "Outside" counts as a sheet category for them.
CATEGORY_FIRST_SCRIPTS = {"podium", "hhmd"}
_CATEGORY_FIRST_CATEGORIES = SHEET_CATEGORIES | {"outside"}

# Analytics that run only on cameras whose NAME says what they watch, on top of the camera-type match. The frisking
# analytics (podium / hhmd): Entry/Exit and Outside hold ~250 cameras an exam (CCE 20-Dec-2026), of which ~24 film the
# frisking; the rest would cost the GPU ~10x for nothing. The sheet spells it every way: "FRISK", "FRISKNG", "Frisking",
# "FRSK Area", "FRIKSING", "Frishking" -> case-insensitive substrings "fris", "frsk", "friks" (FRISK_NAME_TOKENS,
# comma-separated; empty = no name filter).
FRISK_NAME_TOKENS = tuple(t.strip().lower() for t in os.environ.get("FRISK_NAME_TOKENS", "fris,frsk,friks").split(",")
                          if t.strip())
SCRIPT_NAME_TOKENS = {"podium": FRISK_NAME_TOKENS, "hhmd": FRISK_NAME_TOKENS}


def camera_name_matches(script_code, camera_name):
    """False when the analytic runs only on cameras named for it (SCRIPT_NAME_TOKENS) and this name has none."""
    tokens = SCRIPT_NAME_TOKENS.get(script_code)
    if not tokens:
        return True
    name = str(camera_name or "").lower()
    return any(t in name for t in tokens)


def _expand_classifications(values):
    """Lower-case the selected camera types and expand SOP group names."""
    expanded = []
    for value in values or []:
        token = str(value).strip().lower()
        if not token:
            continue
        expanded.extend(CLASSIFICATION_ALIASES.get(token, [token]))
    return expanded


def _text(row, key):
    """Read a DB column as a clean string, with SQL NULL becoming "".

    str(None) is "None" — a non-empty string that silently defeated the
    "blank classification is processed by every analytic" rule below and
    dropped every not-yet-classified camera from every script.
    """
    value = row.get(key)
    return "" if value is None else str(value).strip()


def _camera_matches_script(classification, script_code, custom_classifications=None):
    """Check if a camera's classification matches the requested script_code.

    If custom_classifications is provided (from DB assignment), use that instead
    of the hardcoded SCRIPT_CLASSIFICATION_MAP.
    """
    if not classification:
        return True  # Default to including if unknown

    # Use user-defined classifications if set
    allowed = custom_classifications if custom_classifications else SCRIPT_CLASSIFICATION_MAP.get(script_code, [])

    if not allowed:
        return True

    allowed_lower = _expand_classifications(allowed)
    if not allowed_lower:
        return True
    if "all" in allowed_lower or "all cameras" in allowed_lower:
        return True

    cls_lower = classification.lower()
    return any(scene in cls_lower for scene in allowed_lower)

def load_cameras_for_execution(execution: dict) -> list:
    """
    Given a pending execution dict, query the appropriate DB table
    and return a list of camera config dicts ready for workers.
    
    IMPORTANT: This function loads ONLY accessible cameras (status = 'Accessible').
    Vision classification scripts should use get_hls_cameras() / get_rtsp_cameras() directly.

    Each returned dict contains:
        - cctv_url:       str   (streaming URL)
        - camera_id:      str   (ch_code for HLS, device_id for RTSP)
        - classification: str   (e.g. 'Computer Lab', 'Entry/Exit')
        - link_type:      str   ('HLS' or 'RTSP')
        - script_code:    str   (e.g. 'crowd', 'server', 'entry_exit')
        - camera_name:    str
        - centre_name:    str
    """
    script_code = execution.get("script_code", "unknown")
    link_type   = execution.get("link_type", "").upper()
    exam_id     = execution.get("exam_id")
    shift_id    = execution.get("shift_id")
    custom_cls  = execution.get("camera_classifications") or (execution.get("execution_metadata") or {}).get("camera_classifications")

    today = date.today().isoformat()

    cameras = []

    if link_type == "HLS":
        rows = get_hls_cameras_accessible(exam_id, shift_id, today)
        for row in rows:
            ch_code = _text(row, "ch_code")
            classification = _text(row, "classification")
            category = _text(row, "camera_category")
            
            if not ch_code or not row.get("cctv_url"):
                continue
            
            # Camera types named on the assignment are matched against the sheet's category when it
            # has one (see SHEET_CATEGORIES); otherwise against the vision label, as before.
            if script_code in CATEGORY_FIRST_SCRIPTS and category.lower() in _CATEGORY_FIRST_CATEGORIES:
                match_label = category
            else:
                match_label = category if (custom_cls and category.lower() in SHEET_CATEGORIES) else classification
            if not _camera_matches_script(match_label, script_code, custom_cls):
                continue
            if not camera_name_matches(script_code, row.get("camera_name")):
                continue

            cameras.append({
                "cctv_url":       row["cctv_url"],
                "camera_id":      ch_code,
                "ch_no":          ch_code,   # Added to ensure workers get the channel code
                "camera_id_pk":   _text(row, "id"),   # DB primary key — always unique
                "classification": _text(row, "classification"),
                "link_type":      "HLS",
                "script_code":    script_code,
                "camera_name":    _text(row, "camera_name"),
                "centre_name":    _text(row, "centre_name"),
                "tc_code":        _text(row, "tc_code"),
                "exam_id":        exam_id,      # ← ADD exam_id to camera config
                "shift_id":       shift_id,     # ← ADD shift_id to camera config
            })

    elif link_type == "RTSP":
        rows = get_rtsp_cameras_accessible(exam_id)
        for row in rows:
            device_id = _text(row, "device_id")
            classification = _text(row, "classification")
            
            if not device_id or not row.get("cctv_url"):
                continue

            if not _camera_matches_script(classification, script_code, custom_cls):
                continue
            if not camera_name_matches(script_code, row.get("camera_name")):
                continue

            # id is PRIMARY KEY — guaranteed unique per row
            db_id     = _text(row, "id")
            
            raw_cam_no = row.get("camera_no")
            if raw_cam_no is None or str(raw_cam_no).strip().lower() in ("none", "null", ""):
                camera_no = "1"
            else:
                camera_no = str(raw_cam_no).strip()

            cameras.append({
                "cctv_url":       row["cctv_url"],
                "camera_id":      device_id,
                "camera_id_pk":   db_id,           # ← PRIMARY KEY (unique) — use for file naming
                "camera_no":      camera_no,
                "classification": _text(row, "classification"),
                "link_type":      "RTSP",
                "script_code":    script_code,
                "camera_name":    _text(row, "camera_name"),
                "centre_name":    _text(row, "centre_name"),
                "tc_code":        _text(row, "tc_code"),
                "exam_id":        exam_id,      # ← ADD exam_id to camera config
                "shift_id":       shift_id,     # ← ADD shift_id to camera config
            })
    else:
        logger.error(f"[CameraLoader] Unknown link_type: {link_type}")
        return []

    logger.info(
        f"[CameraLoader] Loaded {len(cameras)} ACCESSIBLE cameras "
        f"(script={script_code}, link_type={link_type}, "
        f"exam_id={exam_id}, shift_id={shift_id})"
    )
    return cameras


def load_all_pending_cameras(api_url: str = None, token: str = None) -> list:
    """
    Convenience: fetch all pending executions and load cameras for each.

    Returns list of (execution_dict, cameras_list) tuples.
    """
    executions = get_pending_executions(api_url, token)
    results = []

    for ex in executions:
        cameras = load_cameras_for_execution(ex)
        if cameras:
            results.append((ex, cameras))
            logger.info(
                f"[CameraLoader] Execution '{ex['script_code']}' → "
                f"{len(cameras)} cameras ({ex['link_type']})"
            )
        else:
            logger.warning(
                f"[CameraLoader] No cameras for execution "
                f"'{ex['script_code']}' (exam_id={ex['exam_id']})"
            )

    return results


# ============================================================
# 🧪  STANDALONE TEST
# ============================================================
if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)

    results = load_all_pending_cameras()
    for ex, cams in results:
        print(f"\n=== {ex['script_code']} ({ex['link_type']}) ===")
        for cam in cams[:3]:
            print(f"  camera_id={cam['camera_id']}  "
                  f"classification={cam['classification']}  "
                  f"url={str(cam['cctv_url'])[:50]}...")