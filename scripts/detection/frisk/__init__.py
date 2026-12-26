"""Frisking-area analytics (Dec 2026), from the frisk_detect.py prototype (/root/cctv/frisk_detection), tuned on the
CCE 20-Dec-2026 Shift 1 frisking cameras: podium (a person standing on the frisking podium) and hhmd (a handheld metal
detector in a person's hand). One YOLOE open-vocabulary pass (text prompts, no training) serves both. The gate
red-light alarm is kept in core.py but switched off (FRISK_GATE_ALARM). Run by frisk_det.py."""
