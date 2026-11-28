import numpy as np

# For general matrix (basis, occurrence)
BIN1 = np.array([76, 115, 176]) / 255
BIN0 = np.array([240, 240, 240]) / 255
SELECT_RECT = np.array([255, 0, 0]) / 255
SELECTED = np.array([255, 127, 15]) / 255
HIGHLIGHT = np.array([255, 0, 0]) / 255


# For data matrix with reconstruction
TP = np.array([255, 127, 15]) / 255
TN = np.array([0, 0, 0]) / 255
FP = np.array([255, 0, 0]) / 255
FN = np.array([0, 0, 0]) / 255


