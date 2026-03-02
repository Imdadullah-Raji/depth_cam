import cv2
import numpy as np
import glob
import os

# ==============================
# USER PARAMETERS
# ==============================

CHECKERBOARD = (8, 5)      # inner corners (cols, rows)
SQUARE_SIZE = 0.028        # meters
BASELINE_EXPECTED = 0.065   # 6.5 cm (for verification only)

# ==============================
# Prepare object points
# ==============================

objp = np.zeros((CHECKERBOARD[0] * CHECKERBOARD[1], 3), np.float32)
objp[:, :2] = np.mgrid[0:CHECKERBOARD[0],
                       0:CHECKERBOARD[1]].T.reshape(-1, 2)
objp *= SQUARE_SIZE

objpoints = []
imgpoints_left = []
imgpoints_right = []

# ==============================
# Load stereo images
# ==============================

left_images = sorted(glob.glob("stereo_calibration_photos_b/left_*.jpg"))
right_images = sorted(glob.glob("stereo_calibration_photos_b/right_*.jpg"))

print(f"Found {len(left_images)} left images")
print(f"Found {len(right_images)} right images")

for left_path, right_path in zip(left_images, right_images):

    imgL = cv2.imread(left_path)
    imgR = cv2.imread(right_path)

    grayL = cv2.cvtColor(imgL, cv2.COLOR_BGR2GRAY)
    grayR = cv2.cvtColor(imgR, cv2.COLOR_BGR2GRAY)

    retL, cornersL = cv2.findChessboardCorners(grayL, CHECKERBOARD, None)
    retR, cornersR = cv2.findChessboardCorners(grayR, CHECKERBOARD, None)

    if retL and retR:

        cornersL = cv2.cornerSubPix(
            grayL, cornersL, (11,11), (-1,-1),
            (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
        )

        cornersR = cv2.cornerSubPix(
            grayR, cornersR, (11,11), (-1,-1),
            (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
        )

        objpoints.append(objp)
        imgpoints_left.append(cornersL)
        imgpoints_right.append(cornersR)

    else:
        print(f"Chessboard NOT found in pair: {left_path}")

print(f"\nValid stereo pairs: {len(objpoints)}")

# ==============================
# Load intrinsics
# ==============================

dataL = np.load("camera_calibration1.npz")
dataR = np.load("camera_calibration2.npz")

mtxL = dataL["camera_matrix"]
distL = dataL["dist_coeffs"]

mtxR = dataR["camera_matrix"]
distR = dataR["dist_coeffs"]

# ==============================
# Stereo Calibration
# ==============================

image_size = grayL.shape[::-1]

flags = cv2.CALIB_FIX_INTRINSIC

criteria = (cv2.TERM_CRITERIA_EPS +
            cv2.TERM_CRITERIA_MAX_ITER, 100, 1e-5)

ret, mtxL, distL, mtxR, distR, R, T, E, F = cv2.stereoCalibrate(
    objpoints,
    imgpoints_left,
    imgpoints_right,
    mtxL,
    distL,
    mtxR,
    distR,
    image_size,
    criteria=criteria,
    flags=flags
)

# ==============================
# Results
# ==============================

print("\n=== Stereo Calibration Results ===")
print("Stereo RMS error:", ret)
print("\nRotation Matrix (R):\n", R)
print("\nTranslation Vector (T):\n", T)

baseline_estimated = np.linalg.norm(T)
print("\nEstimated Baseline (meters):", baseline_estimated)
print("Expected Baseline (meters):", BASELINE_EXPECTED)

# ==============================
# Save results
# ==============================

np.savez("stereo_calibration0.npz",
         R=R,
         T=T,
         E=E,
         F=F)

print("\nStereo calibration saved as stereo_calibration0.npz")
