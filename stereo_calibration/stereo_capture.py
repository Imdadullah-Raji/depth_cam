from picamera2 import Picamera2
import cv2
import os
import time

save_dir = "stereo_calibration_photos_b"
os.makedirs(save_dir, exist_ok=True)

camera1 = Picamera2(camera_num= 0)
camera2 = Picamera2(camera_num= 1)
camera1.configure(camera1.create_preview_configuration())
camera1.start()
camera2.start()

count = 0
print("Press 'c' to capture | 'q' to quit")

while True:
    frame1 = camera1.capture_array()
    frame2 = camera2.capture_array()
    frame1 = cv2.cvtColor(frame1, cv2.COLOR_RGB2BGR)
    frame2 = cv2.cvtColor(frame2, cv2.COLOR_RGB2BGR)
    #frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    cv2.imshow("Calibration Capture", frame1)
    key = cv2.waitKey(1) & 0xFF

    if key == ord('c'):
        cv2.imwrite(f"{save_dir}/left_{count:03d}.jpg", frame1)
        cv2.imwrite(f"{save_dir}/right_{count:03d}.jpg", frame2)
        print("Saved image", count)
        count += 1
        time.sleep(0.3)

    elif key == ord('q'):
        break

cv2.destroyAllWindows()

camera1.stop()
camera2.stop()
