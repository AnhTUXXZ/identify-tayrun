import cv2
import numpy as np
import math
from collections import deque

class VisionProcessor:
    def __init__(self):
        cascade_path = cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
        self.face_cascade = cv2.CascadeClassifier(cascade_path)
        self.history = deque(maxlen=20)
        self.jitter_history = deque([0]*20, maxlen=20)

    def get_standard_deviation(self, array):
        if len(array) == 0: return 0
        mean = sum(array) / len(array)
        variance = sum((x - mean) ** 2 for x in array) / len(array)
        return math.sqrt(variance)

    def draw_chart(self, frame, w, h, current_color_bgr):
        cx1, cy1 = w - 185, h - 135
        cx2, cy2 = w - 25, h - 25
        
        overlay = frame.copy()
        cv2.rectangle(overlay, (cx1, cy1), (cx2, cy2), (255, 255, 255), -1)
        cv2.addWeighted(overlay, 0.9, frame, 0.1, 0, frame)
        cv2.rectangle(frame, (cx1, cy1), (cx2, cy2), (220, 220, 220), 1)

        cv2.putText(frame, "BIEN DO RUNG", (cx1 + 10, cy1 + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (75, 85, 99), 1, cv2.LINE_AA)

        max_jitter = 8.0 
        pts = []
        cw, ch = cx2 - cx1, cy2 - cy1
        
        for i, val in enumerate(self.jitter_history):
            px = cx1 + 10 + int((i / 19) * (cw - 20))
            v = min(val, max_jitter)
            py = cy2 - 10 - int((v / max_jitter) * (ch - 40))
            pts.append((px, py))

        if len(pts) > 1:
            poly_pts = np.array([(pts[0][0], cy2 - 10)] + pts + [(pts[-1][0], cy2 - 10)], dtype=np.int32)
            overlay_fill = frame.copy()
            cv2.fillPoly(overlay_fill, [poly_pts], current_color_bgr)
            cv2.addWeighted(overlay_fill, 0.2, frame, 0.8, 0, frame)

            for i in range(1, len(pts)):
                cv2.line(frame, pts[i-1], pts[i], current_color_bgr, 2, cv2.LINE_AA)

    def process_frame(self, frame):
        h, w, _ = frame.shape
        
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        
        # ==========================================
        # 1. XỬ LÝ KHUÔN MẶT
        # ==========================================
        faces = self.face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(60, 60))
        
        lower_skin = np.array([0, 20, 70], dtype=np.uint8)
        upper_skin = np.array([20, 255, 255], dtype=np.uint8)
        skin_mask = cv2.inRange(hsv, lower_skin, upper_skin)
        
        for (fx, fy, fw, fh) in faces:
            # Loại trừ vùng mặt ra khỏi skin_mask để tránh nhầm lẫn màu da mặt với tay
            cv2.rectangle(skin_mask, (fx - 20, fy - 20), (fx + fw + 20, fy + fh + 20), 0, -1)
            
            cx, cy = fx + fw // 2, fy + fh // 2
            padX, padY = int(fw * 0.25), int(fh * 0.25)
            
            mask_face = np.zeros_like(frame)
            cv2.ellipse(mask_face, (cx, cy), (fw//2 + padX, fh//2 + padY), 0, 0, 360, (255, 255, 255), -1)
            blurred = cv2.GaussianBlur(frame, (51, 51), 25)
            frame = np.where(mask_face == np.array([255, 255, 255]), blurred, frame)
            
            cv2.rectangle(frame, (fx, fy), (fx + fw, fy + fh), (246, 130, 59), 4)

        # ==========================================
        # 2. XỬ LÝ BÀN TAY (CHỈ ĐO RUN TAY)
        # ==========================================
        skin_mask = cv2.erode(skin_mask, np.ones((3,3), np.uint8), iterations=2)
        skin_mask = cv2.dilate(skin_mask, np.ones((3,3), np.uint8), iterations=2)
        skin_mask = cv2.GaussianBlur(skin_mask, (5, 5), 100)
        
        contours, _ = cv2.findContours(skin_mask, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
        
        chart_color = (246, 130, 59)
        
        if contours:
            cnt = max(contours, key=cv2.contourArea)
            
            # Khởi động khi diện tích vùng da đủ lớn
            if cv2.contourArea(cnt) > 8000:
                hx, hy, hw, hh = cv2.boundingRect(cnt)
                cv2.rectangle(frame, (hx, hy), (hx + hw, hy + hh), (0, 255, 0), 4)
                
                M = cv2.moments(cnt)
                if M["m00"] != 0:
                    cx_hand = int(M["m10"] / M["m00"])
                    cy_hand = int(M["m01"] / M["m00"])
                    self.history.append((cx_hand, cy_hand))
                
                if len(self.history) == 20:
                    xs, ys = [p[0] for p in self.history], [p[1] for p in self.history]
                    jitter = self.get_standard_deviation(xs) + self.get_standard_deviation(ys)
                    self.jitter_history.append(jitter)

                    dx = self.history[-1][0] - self.history[0][0]
                    dy = self.history[-1][1] - self.history[0][1]
                    displacement = math.sqrt(dx*dx + dy*dy)
                    
                    if jitter > 4.5 and displacement < 50:
                        status, color, bg_color = "PHAT HIEN RUN TAY!", (255, 255, 255), (68, 68, 239)
                        chart_color = (68, 68, 239)
                    elif jitter <= 4.5:
                        status, color, bg_color = "TAY ON DINH", (255, 255, 255), (246, 130, 59)
                        chart_color = (246, 130, 59)
                    else:
                        status, color, bg_color = "DANG DI CHUYEN...", (55, 41, 31), (36, 191, 251)
                        chart_color = (36, 191, 251)
                    
                    cv2.rectangle(frame, (hx - 20, hy - 55), (hx + 260, hy - 15), bg_color, -1)
                    cv2.putText(frame, status, (hx - 10, hy - 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2, cv2.LINE_AA)

                # Cập nhật biểu đồ nếu nhận diện được bàn tay
                self.draw_chart(frame, w, h, chart_color)

        return frame