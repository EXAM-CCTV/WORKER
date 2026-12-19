"""All thresholds in one place (PDF sections 4, 6 and 14). Times are seconds of video."""
SAMPLE_S = 1.0             # one frame per second per camera is sent to the detector

# detector
SIT_CONF = 0.40            # a "sitting" detection below this is ignored

# seat calibration (section 3)
CALIB_STEP_S = 5.0
CALIB_MIN_SHARE = 0.5      # a seat must have a sitter in this share of the calibration frames
CALIB_CLUSTER_IOU = 0.45

# seat matching (section 4), all normalised by the seat size, no fixed pixel margins
MIN_IOU = 0.25             # accept a match on overlap ...
MAX_CENTRE = 0.30          # ... or on box-centre distance (fraction of the seat diagonal)

# state engine (sections 6 and 14)
CONFIRM_EMPTY_S = 20.0     # continuously missing this long before 1 -> 0
CONFIRM_EMPTY_N = 10       # ... and at least this many sampled frames without a sitter
CONFIRM_RETURN_S = 5.0     # continuously sitting this long before 0 -> 1
CONFIRM_RETURN_N = 4
UNSURE_HOLDS = True        # a posture "unsure" box on the seat is not proof of an empty seat
MAX_GAP_S = 5.0            # a longer hole in the video drops any pending decision

# second check before an exit is raised (presence.py)
PERSON_CONF = 0.15         # person detector; low on purpose, partly hidden candidates score low
AREA_SIDE = 0.5            # wider area: this many seat widths to each side ...
AREA_UP = 0.3              # ... and this many seat heights above
NEIGHBOUR_IOU = 0.45       # a person box this close to another seat's sitter is the neighbour
PRESENT_SHARE = 0.2        # someone seen in this share of the missed frames: hold the alert

# seat vetting (vet.py): seats where the detector is unreliable are not watched
VET = True
EDGE_FRAC = 0.012          # a seat box touching the picture border (candidate cut off) is not watched
MIN_SEAT_H = 0.07          # a seat box shorter than this share of the picture height (far, tiny) is not watched

# third check before an exit (appearance): is the seat picture still the one of the sitter?
ALIKE = True
ALIKE_NCC = 0.70           # correlation of the seat picture with the last picture of the sitter at or above this = unchanged
ALIKE_SHARE = 0.5          # unchanged in this share of the missed frames: the candidate never left, hold the alert
