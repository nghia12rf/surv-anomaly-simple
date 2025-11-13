import argparse, cv2, numpy as np
from collections import deque
from tracker import CentroidTracker

from viz import draw_box_and_id

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--input', required=True, help='Path to input video')
    p.add_argument('--output', default='outputs/out.mp4', help='Path to save annotated video')
    p.add_argument('--show', action='store_true', help='Show window while processing')
    p.add_argument('--min_area', type=int, default=400, help='Min contour area')
    p.add_argument('--v_run', type=float, default=8.0, help='Run speed threshold (px/frame)')
    p.add_argument('--k_run', type=int, default=5, help='Consecutive frames above v_run to flag RUN')
    return p.parse_args()

def main():
    args = parse_args()
    cap = cv2.VideoCapture(args.input)
    assert cap.isOpened(), f'Cannot open video: {args.input}'
    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(args.output, fourcc, fps, (w,h))

    bg = cv2.createBackgroundSubtractorMOG2(history=300, varThreshold=16, detectShadows=True)
    tracker = CentroidTracker(max_dist=40, max_age=10)

    run_cnt = {}  # tid -> consecutive frames above speed threshold

    while True:
        ret, frame = cap.read()
        if not ret: break
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        fg = bg.apply(gray)
        fg = cv2.medianBlur(fg, 5)
        _, fg = cv2.threshold(fg, 200, 255, cv2.THRESH_BINARY)
        fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, np.ones((3,3), np.uint8), iterations=1)

        contours,_ = cv2.findContours(fg, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        bboxes = []
        for c in contours:
            x,y,wc,hc = cv2.boundingRect(c)
            if wc*hc < args.min_area: continue
            bboxes.append((x,y,wc,hc))

        tracks = tracker.update(bboxes)

        for tid, t in tracks.items():
            (x,y,wc,hc) = t['bbox']
            spd = t['speed']  # px/frame
            draw_box_and_id(frame, (x,y,wc,hc), tid, speed=spd)

            # --- RUN rule ---
            cnt = run_cnt.get(tid, 0)
            cnt = cnt + 1 if spd > args.v_run else max(0, cnt-1)
            run_cnt[tid] = cnt
            if cnt >= args.k_run:
                cv2.putText(frame, "RUN!", (x, max(0, y-10)), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,0,255), 2)

        out.write(frame)
        if args.show:
            cv2.imshow('anomaly_simple', frame)
            if cv2.waitKey(1) & 0xFF == 27: break

    cap.release(); out.release(); cv2.destroyAllWindows()
    print(f"Saved to {args.output}")

if __name__ == '__main__':
    main()
