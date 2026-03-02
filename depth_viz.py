import cv2
import numpy as np

# -----------------------------
# Load Stereo Calibration
# -----------------------------
stereo = np.load("stereo_calibration0.npz")
cam1 = np.load("camera_calibration1.npz")
cam2 = np.load("camera_calibration2.npz")

K1 = cam1['camera_matrix']
D1 = cam1['dist_coeffs']
K2 = cam2['camera_matrix']
D2 = cam2['dist_coeffs']
R = stereo["R"]
T = stereo["T"]

# -----------------------------
# Load images
# -----------------------------
imgL = cv2.imread("stereo_calibration_photos/left_015.jpg")
imgR = cv2.imread("stereo_calibration_photos/right_015.jpg")

#imgL = cv2.imread("left_raji.jpg")
#imgR = cv2.imread("right_raji.jpg")

h, w = imgL.shape[:2]

# -----------------------------
# Stereo Rectification
# -----------------------------
R1, R2, P1, P2, Q, roi1, roi2 = cv2.stereoRectify(
    K1, D1, K2, D2,
    (w, h),
    R, T,
    flags=cv2.CALIB_ZERO_DISPARITY,
    alpha=0
)

mapLx, mapLy = cv2.initUndistortRectifyMap(
    K1, D1, R1, P1, (w, h), cv2.CV_32FC1
)
mapRx, mapRy = cv2.initUndistortRectifyMap(
    K2, D2, R2, P2, (w, h), cv2.CV_32FC1
)

rectL = cv2.remap(imgL, mapLx, mapLy, cv2.INTER_LINEAR)
rectR = cv2.remap(imgR, mapRx, mapRy, cv2.INTER_LINEAR)

grayL = cv2.cvtColor(rectL, cv2.COLOR_BGR2GRAY)
grayR = cv2.cvtColor(rectR, cv2.COLOR_BGR2GRAY)

# -----------------------------
# Compute Disparity (SGBM)
# -----------------------------
stereo_matcher = cv2.StereoSGBM_create(
    minDisparity=0,
    numDisparities=16*8,  # multiple of 16
    blockSize=5,
    P1=8 * 3 * 5**2,
    P2=32 * 3 * 5**2,
    disp12MaxDiff=1,
    uniquenessRatio=10,
    speckleWindowSize=100,
    speckleRange=32
)

disparity = stereo_matcher.compute(grayL, grayR).astype(np.float32) / 16.0

# -----------------------------
# Reproject to 3D
# -----------------------------
points_3D = cv2.reprojectImageTo3D(disparity, Q)
depth_map = points_3D[:, :, 2]

# Remove invalid depth values
#depth_map[depth_map < 0] = 0

# Remove crazy far values
depth_map[depth_map > 8] = 8   # ignore >5 meters
depth_map[depth_map < 0] = 0

# Normalize ignoring NaN
#valid_depth = depth_map[np.isfinite(depth_map)]

# -----------------------------
# Visualization
# -----------------------------
disp_vis = cv2.normalize(disparity, None, 0, 255, cv2.NORM_MINMAX)
disp_vis = np.uint8(disp_vis)

# Normalize depth for visualization
depth_vis = cv2.normalize(depth_map, None, 0, 255, cv2.NORM_MINMAX)
depth_vis = np.uint8(depth_vis)
depth_colormap = cv2.applyColorMap(depth_vis, cv2.COLORMAP_JET)

# -----------------------------
# Mouse Click to Get Depth
# -----------------------------
def mouse_callback(event, x, y, flags, param):
    if event == cv2.EVENT_LBUTTONDOWN:
        print(f"Depth at ({x},{y}) = {depth_map[y, x]:.3f} meters")

cv2.namedWindow("Depth Map")
cv2.setMouseCallback("Depth Map", mouse_callback)

cv2.imshow("Rectified Left", rectL)
cv2.imshow("Disparity", disp_vis)
cv2.imshow("Depth Map", depth_colormap)

cv2.waitKey(0)
cv2.destroyAllWindows()
