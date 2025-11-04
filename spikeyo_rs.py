# spikeyolo_realsense_run69M.py
import os, time, math
import torch
import numpy as np
import cv2
import pyrealsense2 as rs

# ----- CONFIGURE -----
WEIGHTS = "69M_best.pt"      # your checkpoint filename (put it in the SpikeYOLO folder)
CONF_THRESH = 0.35
IOU_THRESH = 0.45
TH_A = 5.0   # >5m -> A (Slow)
TH_B = 2.0   # 2-5m -> B (Medium), <=2m -> C (Hard)
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
USE_RGB = False  # if detection fails to find boxes, try setting True to pass RGB to model
PRINT_EVERY = 1   # print every detection
# ---------------------

print("[INFO] device:", DEVICE)
print("[INFO] weights:", WEIGHTS)

# --- load model ---
from ultralytics import YOLO
model = YOLO(WEIGHTS)
model.to(DEVICE)
model.conf = CONF_THRESH
model.iou = IOU_THRESH

# --- RealSense setup ---
pipeline = rs.pipeline()
cfg = rs.config()
cfg.enable_stream(rs.stream.color, 640, 480, rs.format.bgr8, 30)
cfg.enable_stream(rs.stream.depth, 640, 480, rs.format.z16, 30)
profile = pipeline.start(cfg)
align = rs.align(rs.stream.color)
depth_sensor = profile.get_device().first_depth_sensor()
depth_scale = depth_sensor.get_depth_scale()
print("[INFO] RealSense started. Depth scale:", depth_scale)

def dist_to_letter(d):
    if d is None or (isinstance(d, float) and math.isnan(d)):
        return "A"
    if d > TH_A:
        return "A"
    elif d > TH_B:
        return "B"
    else:
        return "C"

try:
    print("[INFO] Running SpikeYOLO on RealSense. Press ESC to quit.")
    while True:
        frames = pipeline.wait_for_frames()
        frames = align.process(frames)
        color_f = frames.get_color_frame()
        depth_f = frames.get_depth_frame()
        if not color_f or not depth_f:
            continue

        color = np.asanyarray(color_f.get_data())   # BGR
        depth = np.asanyarray(depth_f.get_data())   # depth units
        disp = color.copy()

        # pass correct color ordering if needed
        model_img = cv2.cvtColor(color, cv2.COLOR_BGR2RGB) if USE_RGB else color

        # run model on this image
        results = model(model_img, device=DEVICE)  # returns Results or list
        res = results[0] if isinstance(results, (list, tuple)) else results

        # try to extract boxes
        detections = []
        if hasattr(res, "boxes") and res.boxes is not None:
            try:
                xyxy = res.boxes.xyxy.cpu().numpy()
                cls = res.boxes.cls.cpu().numpy().astype(int)
                conf = res.boxes.conf.cpu().numpy()
                for (x1,y1,x2,y2), c, cf in zip(xyxy, cls, conf):
                    if cf < CONF_THRESH: 
                        continue
                    detections.append((int(x1), int(y1), int(x2), int(y2), int(c), float(cf)))
            except Exception:
                try:
                    arr = res.boxes.xyxy.numpy()
                    detections = [(int(a[0]), int(a[1]), int(a[2]), int(a[3]), 0, 1.0) for a in arr]
                except Exception:
                    detections = []
        else:
            # fallback: try res.xyxy if present
            if hasattr(res, "xyxy"):
                try:
                    arr = res.xyxy.cpu().numpy()
                    for a in arr:
                        x1,y1,x2,y2,cf,cid = int(a[0]),int(a[1]),int(a[2]),int(a[3]), float(a[4]), int(a[5]) if len(a)>5 else 0
                        if cf < CONF_THRESH: continue
                        detections.append((x1,y1,x2,y2,cid,cf))
                except Exception:
                    detections = []

        # draw + depth sampling
        if not detections:
            cv2.putText(disp, "No detections", (10,30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,255,0), 2)
        else:
            for (x1,y1,x2,y2,cls_id,conf) in detections:
                cx = int((x1 + x2) / 2)
                cy = int((y1 + y2) / 2)
                cx = max(0, min(cx, disp.shape[1]-1))
                cy = max(0, min(cy, disp.shape[0]-1))
                try:
                    d_m = depth_f.get_distance(cx, cy)
                    if d_m == 0.0:
                        # fallback using raw depth array
                        val = depth[cy, cx]
                        d_m = float(val) * depth_scale if val != 0 else float('nan')
                except Exception:
                    val = depth[cy, cx]
                    d_m = float(val) * depth_scale if val != 0 else float('nan')

                letter = dist_to_letter(d_m)
                cv2.rectangle(disp, (x1,y1), (x2,y2), (0,255,0), 2)
                cv2.circle(disp, (cx, cy), 4, (0,0,255), -1)
                label_txt = f"id:{cls_id} conf:{conf:.2f}"
                dist_txt = f"{d_m:.2f} m" if (d_m is not None and not math.isnan(d_m)) else "N/A"
                cv2.putText(disp, label_txt, (x1, max(10,y1-10)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,0), 2)
                cv2.putText(disp, dist_txt + " " + letter, (x1, y2+20), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,0,255), 2)
                if PRINT_EVERY:
                    print(f"cls={cls_id} conf={conf:.2f} center=({cx},{cy}) dist={dist_txt} -> Brake {letter}")

        cv2.imshow("SpikeYOLO + RealSense", disp)
        if cv2.waitKey(1) & 0xFF == 27:
            break

finally:
    pipeline.stop()
    cv2.destroyAllWindows()
    print("[INFO] stopped")
