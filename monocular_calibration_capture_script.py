from picamera2 import Picamera2
import cv2
import os
import time

save_dir = "calibration_photos2"
os.makedirs(save_dir, exist_ok=True)

picam2 = Picamera2()

# 1. Create a configuration specifically for the preview
config = picam2.create_video_configuration(
    main={"format": "RGB888", "size": (640, 480)}
)
picam2.configure(config)

# 2. Apply the "Greyworld" AWB mode to fix the pink tint
# This is crucial for NoIR sensors
picam2.set_controls({"AwbMode": 6}) # 6 is the enum for 'Greyworld'

picam2.start()

count = 0
print("Press 'c' to capture | 'q' to quit")

try:
    while True:
        # 3. Use capture_array but from the live stream
        frame = picam2.capture_array()
        
        # Picamera2 outputs RGB by default; OpenCV needs BGR
        frame_bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)

        cv2.imshow("Calibration Capture", frame_bgr)
        key = cv2.waitKey(1) & 0xFF

        if key == ord('c'):
            img_path = os.path.join(save_dir, f"calib_{count:03d}.jpg")
            cv2.imwrite(img_path, frame_bgr)
            print(f"Saved image {count}")
            count += 1
            time.sleep(0.3)

        elif key == ord('q'):
            break
finally:
    cv2.destroyAllWindows()
    picam2.stop()