from picamera2 import Picamera2
import cv2
import time

cam1 = Picamera2(camera_num=0)
cam2 = Picamera2(camera_num=1)

cam1.start()
cam2.start()

time.sleep(3)

frame1 = cam1.capture_array()
frame2= cam2.capture_array()
frame1 = cv2.cvtColor(frame1, cv2.COLOR_RGB2BGR)
frame2 = cv2.cvtColor(frame2, cv2.COLOR_RGB2BGR)



cv2.imwrite('left_raji.jpg', frame1 )
cv2.imwrite('right_raji.jpg', frame2)

cam1.stop()
cam2.stop()