"""Stands in for OpenCV. The file no_cv2 in $FAKE_STATE takes it away."""
import os

if os.path.exists(os.path.join(os.environ.get("FAKE_STATE", "/nonexistent"), "no_cv2")):
    raise ModuleNotFoundError("No module named 'cv2'")
