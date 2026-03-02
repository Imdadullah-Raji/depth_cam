import cv2
import numpy as np
import glob
import os

# Checkerboard parameters
CHECKERBOARD = (8,5)        # inner corners (columns, rows)
SQUARE_SIZE = 0.028     # meters

# Prepare object points (0,0,0), (1,0,0) ... scaled by square size
objp = np.zeros((CHECKERBOARD[0]*CHECKERBOARD[1], 3), np.float32)
objp[:, :2] = np.mgrid[0:CHECKERBOARD[0],
                       0:CHECKERBOARD[1]].T.reshape(-1, 2)
objp *= SQUARE_SIZE

objpoints = []  # 3D points
imgpoints = []  # 2D points

images = glob.glob("calib_photos1/*.jpg")

if len(images) == 0:
    print("No images found!")
    exit()

print(f"Found {len(images)} images")

for fname in images:
    img = cv2.imread(fname)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    ret, corners = cv2.findChessboardCorners(
        gray, CHECKERBOARD,
        cv2.CALIB_CB_ADAPTIVE_THRESH +
        cv2.CALIB_CB_FAST_CHECK +
        cv2.CALIB_CB_NORMALIZE_IMAGE
    )

    if ret:
        corners2 = cv2.cornerSubPix(
            gray, corners, (11, 11), (-1, -1),
            criteria=(cv2.TERM_CRITERIA_EPS +
                      cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
        )

        objpoints.append(objp)
        imgpoints.append(corners2)

        ys = corners2[:,0,1]
        print("Mean Y location:", np.mean(ys))

        cv2.drawChessboardCorners(img, CHECKERBOARD, corners2, ret)
        cv2.imshow("Corners", img)
        cv2.waitKey(100)
    else:
        print(f"Chessboard not found in {fname}")

cv2.destroyAllWindows()

# Calibration
ret, mtx, dist, rvecs, tvecs = cv2.calibrateCamera(
    objpoints, imgpoints, gray.shape[::-1], None, None
)

print("\n=== Calibration Results ===")
print("RMS reprojection error:", ret)
print("Camera Matrix:\n", mtx)
print("Distortion Coefficients:\n", dist.ravel())

# Save calibration
np.savez("camera_calibration1.npz",
         camera_matrix=mtx,
         dist_coeffs=dist)

print("\nSaved as camera_calibration1.npz")
