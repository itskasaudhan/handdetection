import cv2
import numpy as np
import mediapipe as mp
import math
from collections import deque


cam_width, cam_height = 1280, 720
brush_thickness = 8
eraser_thickness = 50

colors = {
    "Blue": (255, 0, 0),
    "Green": (0, 255, 0),
    "Red": (0, 0, 255),
    "Eraser": (0, 0, 0)
}
button_w, button_h = 180, 80


mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils

cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, cam_width)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, cam_height)


canvas = np.zeros((cam_height, cam_width, 3), dtype=np.uint8)


buttons = []
x_offset = 10
for name in ["Blue", "Green", "Red", "Eraser", "Clear"]:
    buttons.append((name, (x_offset, 10, x_offset + button_w, 10 + button_h)))
    x_offset += button_w + 10


prev_point = None


pts = deque(maxlen=512)

def draw_buttons(img):
    for name, (x1, y1, x2, y2) in buttons:
    
        if name == "Eraser":
            cv2.rectangle(img, (x1, y1), (x2, y2), (0,0,0), -1)
            cv2.putText(img, name, (x1+10, y1+50), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255,255,255), 2)
        elif name == "Clear":
            cv2.rectangle(img, (x1, y1), (x2, y2), (50,50,50), -1)
            cv2.putText(img, name, (x1+10, y1+50), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255,255,255), 2)
        else:
            
            col = colors.get(name, (200,200,200))
            cv2.rectangle(img, (x1, y1), (x2, y2), col, -1)
            
            cv2.putText(img, name, (x1+10, y1+50), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255,255,255), 2)

def inside_button(x, y):
    for name, (x1, y1, x2, y2) in buttons:
        if x1 <= x <= x2 and y1 <= y <= y2:
            return name
    return None


current_color = colors["Blue"]
is_eraser = False

with mp_hands.Hands(min_detection_confidence=0.7, min_tracking_confidence=0.5, max_num_hands=1) as hands:
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frame = cv2.flip(frame, 1)
        img_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        result = hands.process(img_rgb)
        draw_buttons(frame)

        if result.multi_hand_landmarks:
            hand = result.multi_hand_landmarks[0]
            lm = hand.landmark

            
            h, w, _ = frame.shape
            ix = int(lm[8].x * w)   
            iy = int(lm[8].y * h)
            mx = int(lm[12].x * w)  
            my = int(lm[12].y * h)

            
            cv2.circle(frame, (ix, iy), 8, (0, 0, 255), -1)

            
            hit = inside_button(ix, iy)
            if hit:
                
                x1, y1, x2, y2 = next(b[1] for b in buttons if b[0] == hit)
                cv2.rectangle(frame, (x1, y1), (x2, y2), (255,255,255), 3)

                
                dist = math.hypot(ix - mx, iy - my)
                if dist < 40:  
                    if hit == "Clear":
                        canvas[:] = 0  
                    elif hit == "Eraser":
                        is_eraser = True
                        current_color = colors["Eraser"]
                    else:
                        is_eraser = False
                        current_color = colors[hit]
                    
                    cv2.putText(frame, f"Selected: {hit}", (10, 120), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255,255,255), 2)
            else:
                
                finger_dist = math.hypot(ix - mx, iy - my)
                drawing = finger_dist > 40

                if drawing:
                    
                    if prev_point is None:
                        prev_point = (ix, iy)
                        pts.append(prev_point)
                    else:
                        
                        pts.append((ix, iy))
                        for i in range(1, len(pts)):
                            if pts[i-1] is None or pts[i] is None:
                                continue
                            p1 = pts[i-1]
                            p2 = pts[i]
                            if is_eraser:
                                cv2.line(canvas, p1, p2, (0,0,0), eraser_thickness)
                            else:
                                cv2.line(canvas, p1, p2, current_color, brush_thickness)
                        prev_point = (ix, iy)
                else:
                    
                    prev_point = None
                    pts.clear()

            mp_drawing.draw_landmarks(frame, hand, mp_hands.HAND_CONNECTIONS)

        
        gray_canvas = cv2.cvtColor(canvas, cv2.COLOR_BGR2GRAY)
        _, mask = cv2.threshold(gray_canvas, 10, 255, cv2.THRESH_BINARY)
        mask_inv = cv2.bitwise_not(mask)

        frame_bg = cv2.bitwise_and(frame, frame, mask=mask_inv)
        canvas_fg = cv2.bitwise_and(canvas, canvas, mask=mask)

        combined = cv2.add(frame_bg, canvas_fg)

        
        cv2.putText(combined, "Bring INDEX and MIDDLE together over buttons to select. Separate to draw.", (10, cam_height-20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,255), 1)

        cv2.imshow("Hand Board - Press 'q' to quit", combined)

        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        
        if key == ord('c'):
            canvas[:] = 0

cap.release()
cv2.destroyAllWindows()
