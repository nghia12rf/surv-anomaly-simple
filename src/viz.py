import cv2

def draw_box_and_id(frame, box, tid, speed=0.0):
    x,y,w,h = box
    cv2.rectangle(frame, (x,y), (x+w, y+h), (0,255,0), 2)
    cv2.putText(frame, f'ID{tid} v={speed:.1f}', (x, max(0, y-10)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255,255,255), 1)
