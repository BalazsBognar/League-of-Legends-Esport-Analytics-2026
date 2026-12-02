"""Live YOLOv8 + OCR + Role Re-ID wrapper around CompleteBroadcastPipeline from Image Recognition.ipynb."""
import glob
import json
import math
import os
import re
import shutil
import subprocess
import time
import urllib.request
from typing import Dict, Generator, List, Optional, Tuple

import cv2
import numpy as np
import pandas as pd
import pytesseract
from scipy.optimize import linear_sum_assignment
_yolo_cfg_dir = os.path.abspath(".yolo_config")
os.makedirs(_yolo_cfg_dir, exist_ok=True)
os.environ.setdefault("YOLO_CONFIG_DIR", _yolo_cfg_dir)

YOLO_CLASS_NAMES = {
    0: "minimap_blue",
    1: "minimap_red",
    2: "screen_hp_blue",
    3: "screen_hp_red",
}

TESSERACT_DEFAULT = r"C:\Program Files\Tesseract-OCR\tesseract.exe"


def _build_ir_namespace(nb_path: str = "Image Recognition.ipynb") -> dict:
    """Compile core CV/YOLO/OCR cells from Image Recognition.ipynb without skin-SIFT bloat."""
    from ultralytics import YOLO

    with open(nb_path, encoding="utf-8") as f:
        ir = json.load(f)

    ns = {
        "os": os,
        "glob": glob,
        "json": json,
        "math": math,
        "time": time,
        "re": re,
        "shutil": shutil,
        "subprocess": subprocess,
        "urllib": urllib,
        "cv2": cv2,
        "np": np,
        "pd": pd,
        "pytesseract": pytesseract,
        "linear_sum_assignment": linear_sum_assignment,
        "YOLO": YOLO,
        "TESSERACT_BIN": TESSERACT_DEFAULT,
    }
    pytesseract.pytesseract.tesseract_cmd = TESSERACT_DEFAULT

    cell_indices = [5, 7, 10, 12, 14, 17, 19, 22, 27, 29, 69, 76, 78, 80, 82, 84, 86]
    for idx in cell_indices:
        src = "".join(ir["cells"][idx]["source"])
        if idx == 17:
            src = src.replace(
                "load_champion_knowledge_base(TILES_DIR)",
                "load_champion_knowledge_base(TILES_DIR, include_skin_sift=False)",
            )
        # Skip pyplot/GridSpec side-effect imports if headless issues arise, or keep standard
        exec(src, ns)

    # Also compile _prep_classic_bin and detect_classic_playback_speed from Cell 116
    src116 = "".join(ir["cells"][116]["source"])
    # Execute only up to extract_single_classic_match definition safely without running run_classic_batch()
    src116_head = src116.split("def extract_single_classic_match")[0]
    exec(src116_head, ns)
    return ns


def get_available_yolo_weights() -> List[str]:
    """List trained YOLO weight files in priority order."""
    candidates = [
        "weights/yolov8n_v3_multimatch_1280px/best.pt",
        "weights/yolov8n_v2_highres_1280px/best.pt",
        "weights/yolov8n_v1_baseline_640px/best.pt",
        "runs/detect/train-11/weights/best.pt",
        "weights/yolo26n.pt",
        "yolov8n.pt",
    ]
    return [p for p in candidates if os.path.exists(p)]


def create_pipeline_instance(model_path: Optional[str] = None):
    """Instantiate CompleteBroadcastPipeline with the user's trained YOLO weights."""
    ns = _build_ir_namespace()
    weights = model_path or (get_available_yolo_weights()[0] if get_available_yolo_weights() else None)
    if weights is None:
        raise FileNotFoundError("No YOLO weights (.pt) found in weights/ or runs/.")
    pipeline = ns["CompleteBroadcastPipeline"](model_path=weights, playback_speed=1.0)
    pipeline._ir_ns = ns
    return pipeline


def _annotate_live_frames(
    frame_bgr: np.ndarray,
    raw_boxes: List[dict],
    state: dict,
    minimap_crop: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Draw live YOLO bounding boxes, Re-ID labels, camera viewport, and HUD overlay on frame & minimap."""
    full_vis = frame_bgr.copy()
    map_vis = minimap_crop.copy()

    # Map minimap entities to matched role/champ by nearest minimap coordinate
    entities = state.get("spatial_entities", [])
    v_box = state.get("viewport_bbox")
    hud_mode = state.get("hud_mode", "lck")

    if v_box is not None:
        vx1, vy1, vx2, vy2 = [int(v) for v in v_box]
        cv2.rectangle(map_vis, (vx1, vy1), (vx2, vy2), (255, 255, 0), 2)
        cv2.putText(map_vis, "CAM", (vx1 + 2, max(12, vy1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 0), 1)

    for b in raw_boxes:
        cls_id = b["cls_id"]
        conf = b["conf"]
        x1, y1, x2, y2 = b["xyxy"]
        cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0

        is_blue = cls_id in (0, 2)
        color = (255, 190, 50) if is_blue else (70, 70, 255)  # BGR: cyan-blue vs bright red

        if cls_id in (0, 1):
            mx1, my1, mx2, my2 = x1 - 1520, y1 - 680, x2 - 1520, y2 - 680
            mx, my = cx - 1520, cy - 680
            # Match closest entity
            role_lbl = ""
            best_d = 15.0
            for ent in entities:
                if ent.get("source") == "Minimap" and ent.get("team") == ("blue" if is_blue else "red"):
                    d = float(np.hypot(ent["minimap_pt"][0] - mx, ent["minimap_pt"][1] - my))
                    if d < best_d:
                        best_d = d
                        role_lbl = f"{ent.get('role', '').upper()} {ent.get('champ', '')}"

            cv2.rectangle(map_vis, (mx1, my1), (mx2, my2), color, 2)
            tag = f"{role_lbl} {conf:.2f}".strip() if role_lbl else f"{'B' if is_blue else 'R'} {conf:.2f}"
            cv2.putText(
                map_vis,
                tag[:18],
                (max(2, mx1 - 4), max(12, my1 - 3)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.36,
                color,
                1,
                cv2.LINE_AA,
            )
            cv2.rectangle(full_vis, (x1, y1), (x2, y2), color, 2)
        else:
            cv2.rectangle(full_vis, (x1, y1), (x2, y2), color, 2)
            label = f"{'BLUE_HP' if is_blue else 'RED_HP'} {conf:.2f}"
            cv2.putText(full_vis, label, (x1, max(16, y1 - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2, cv2.LINE_AA)

    # Draw Full-Screen HUD ROI detections (Top HUD, 10 Side-HUD Player Strips, Lower Scoreboard)
    top = state.get("top_hud", {})
    if hud_mode == "lck":
        # Top HUD boxes (x offset 380..1540)
        cv2.rectangle(full_vis, (895, 52), (1025, 118), (250, 204, 21), 2)  # Clock
        cv2.rectangle(full_vis, (725, 15), (835, 72), (56, 189, 248), 2)   # Blue Gold
        cv2.rectangle(full_vis, (1080, 15), (1190, 72), (248, 113, 113), 2)  # Red Gold
        ys_side = [140, 247, 354, 461, 568]
        bx_box = (4, 126)
        rx_box = (1794, 1916)
    else:
        cv2.rectangle(full_vis, (920, 62), (1000, 95), (250, 204, 21), 2)   # Clock
        cv2.rectangle(full_vis, (795, 10), (870, 44), (56, 189, 248), 2)    # Blue Gold
        cv2.rectangle(full_vis, (1082, 10), (1158, 44), (248, 113, 113), 2) # Red Gold
        cv2.rectangle(full_vis, (892, 12), (948, 52), (56, 189, 248), 1)    # Blue Kills
        cv2.rectangle(full_vis, (972, 12), (1028, 52), (248, 113, 113), 1)  # Red Kills
        ys_side = [147 + i * 103 for i in range(5)]
        bx_box = (4, 96)
        rx_box = (1824, 1916)

    # Side-HUD player detections (Level, HP%, Champion)
    spells_status = state.get("spells_status", {})
    roles_order = ["top", "jungle", "mid", "adc", "support"]
    for idx_r, r_name in enumerate(roles_order):
        y0 = ys_side[idx_r]
        # Blue side strip
        b_st = spells_status.get("blue", {}).get(r_name, {})
        b_txt = f"{r_name[:3].upper()} L{b_st.get('level', 1)} {b_st.get('hp_pct', 0):.0f}%"
        cv2.rectangle(full_vis, (bx_box[0], y0), (bx_box[1], y0 + 78), (255, 190, 50), 2)
        cv2.putText(full_vis, b_txt, (bx_box[1] + 6, y0 + 42), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 220, 120), 2, cv2.LINE_AA)
        # Red side strip
        r_st = spells_status.get("red", {}).get(r_name, {})
        r_txt = f"{r_name[:3].upper()} L{r_st.get('level', 1)} {r_st.get('hp_pct', 0):.0f}%"
        cv2.rectangle(full_vis, (rx_box[0], y0), (rx_box[1], y0 + 78), (70, 70, 255), 2)
        cv2.putText(full_vis, r_txt, (rx_box[0] - 135, y0 + 42), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (140, 140, 255), 2, cv2.LINE_AA)

    # Lower Scoreboard Inventory ROI highlight
    sb_vis = state.get("scoreboard_visible", False)
    sb_col = (52, 211, 153) if sb_vis else (120, 120, 120)
    cv2.rectangle(full_vis, (510, 810), (1410, 1076), sb_col, 2 if sb_vis else 1)
    n_items = sum(
        len(state.get("inventory", {}).get(t, {}).get(r, {}).get("items", []))
        for t in ("blue", "red")
        for r in roles_order
    )
    sb_lbl = f"SCOREBOARD: {'VISIBLE' if sb_vis else 'HIDDEN'} | Items={n_items}"
    cv2.putText(full_vis, sb_lbl, (518, 802), cv2.FONT_HERSHEY_SIMPLEX, 0.55, sb_col, 2, cv2.LINE_AA)

    # Minimap outer ROI indicator on full frame
    cv2.rectangle(full_vis, (1520, 680), (1918, 1078), (56, 189, 248), 2)

    # Top telemetry banner overlay on full frame
    status = str(state.get("tracking_status", "")).split(":")[0]
    banner = (
        f"[{hud_mode.upper()}] Time {top.get('match_time', '--:--')} | "
        f"Gold {top.get('blue_gold', '?')} vs {top.get('red_gold', '?')} | "
        f"Kills {top.get('blue_kills', '0')}-{top.get('red_kills', '0')} | "
        f"Twrs {top.get('blue_towers', '0')}-{top.get('red_towers', '0')} | "
        f"YOLO Boxes: {len(raw_boxes)} ({status})"
    )
    cv2.rectangle(full_vis, (0, 0), (1920, 38), (12, 17, 28), -1)
    cv2.putText(full_vis, banner, (14, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.68, (240, 248, 255), 2, cv2.LINE_AA)

    # Resize full frame for responsive Streamlit live display & convert BGR -> RGB
    full_rgb = cv2.cvtColor(cv2.resize(full_vis, (960, 540), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
    map_rgb = cv2.cvtColor(map_vis, cv2.COLOR_BGR2RGB)
    return full_rgb, map_rgb


def stream_video_yolo_analysis(
    pipeline,
    video_path: str,
    hud_mode_choice: str = "auto",
    sample_interval_sec: float = 1.0,
    max_seconds: Optional[float] = 45.0,
    conf_thresh: float = 0.35,
    playback_speed_override: Optional[float] = None,
) -> Generator[dict, None, None]:
    """
    Generator processing a video step-by-step with YOLOv8 + CompleteBroadcastPipeline OCR.
    Yields live annotated frames, raw YOLO box counts, and raw telemetry rows.
    """
    # Clear video context cache entry for fresh overrides cleanly
    pipeline.video_context_cache = {}

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video file: {video_path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    video_dur = total_frames / fps if fps > 0 else 0.0
    cap.release()

    scan_secs = [5.0, 20.0, 45.0] if video_dur > 60.0 else [min(1.0, video_dur * 0.2), min(3.0, video_dur * 0.5), min(5.0, max(0.5, video_dur * 0.8))]
    pipeline.resolve_clip_roster_and_templates(video_path, scan_seconds=scan_secs)

    if hud_mode_choice in ("lck", "classic"):
        pipeline.hud_mode = hud_mode_choice

    # Determine playback speed
    if playback_speed_override is not None and playback_speed_override > 0:
        speed = float(playback_speed_override)
    elif pipeline.hud_mode == "classic" and video_dur > 30.0 and hasattr(pipeline, "_ir_ns") and "detect_classic_playback_speed" in pipeline._ir_ns:
        speed = float(pipeline._ir_ns["detect_classic_playback_speed"](video_path))
    else:
        speed = 1.0
    pipeline.playback_speed = speed

    target_dur = min(video_dur, float(max_seconds)) if max_seconds and max_seconds > 0 else video_dur
    # For high-speed replay (e.g. 4x Classic), sample every 1/speed video second for ~1s game-time cadence if requested
    effective_step = float(sample_interval_sec) / speed if (playback_speed_override is None and speed > 1.0 and sample_interval_sec >= 1.0) else float(sample_interval_sec)
    timestamps = np.arange(0.0, max(effective_step, target_dur), effective_step)
    total_steps = len(timestamps)

    # Monkey-hook model.predict cleanly to capture raw boxes during process_frame without double inference
    raw_box_holder = {"boxes": []}
    orig_predict = pipeline.model.predict

    def hooked_predict(*args, **kwargs):
        res_list = orig_predict(*args, **kwargs)
        captured = []
        if res_list and len(res_list) > 0:
            for box in res_list[0].boxes:
                cls_id = int(box.cls[0].item())
                captured.append(
                    {
                        "cls_id": cls_id,
                        "label": YOLO_CLASS_NAMES.get(cls_id, f"cls_{cls_id}"),
                        "conf": float(box.conf[0].item()),
                        "xyxy": [int(v) for v in box.xyxy[0].tolist()],
                    }
                )
        raw_box_holder["boxes"] = captured
        return res_list

    pipeline.model.predict = hooked_predict
    cap_seq = cv2.VideoCapture(video_path)
    last_inv = None
    last_known_coords = {"blue": {}, "red": {}}
    match_name = os.path.splitext(os.path.basename(video_path))[0]

    try:
        for step_idx, v_sec in enumerate(timestamps, 1):
            cap_seq.set(cv2.CAP_PROP_POS_FRAMES, min(int(v_sec * fps), max(0, total_frames - 1)))
            ret, frame = cap_seq.read()
            if not ret or frame is None:
                continue

            if frame.shape[1] != 1920 or frame.shape[0] != 1080:
                frame = cv2.resize(frame, (1920, 1080), interpolation=cv2.INTER_LINEAR)

            raw_box_holder["boxes"] = []
            # Pass requested conf_thresh cleanly if non-default by temporarily wrapping predict kwargs
            def _predict_with_conf(*args, **kwargs):
                kwargs["conf"] = conf_thresh
                return hooked_predict(*args, **kwargs)
            pipeline.model.predict = _predict_with_conf

            state, minimap_crop = pipeline.process_frame(frame, video_sec=float(v_sec), last_inventory=last_inv)
            last_inv = state["inventory"]
            raw_boxes = list(raw_box_holder["boxes"])

            row = {
                "match_id": match_name,
                "video_sec": round(float(v_sec), 2),
                "detected_speed": speed,
                "hud_mode": state["hud_mode"],
                "is_replay": state.get("is_replay", False),
                "match_time": state["top_hud"]["match_time"],
                "blue_kills": state["top_hud"]["blue_kills"],
                "red_kills": state["top_hud"]["red_kills"],
                "blue_gold": state["top_hud"]["blue_gold"],
                "red_gold": state["top_hud"]["red_gold"],
                "blue_towers": state["top_hud"]["blue_towers"],
                "red_towers": state["top_hud"]["red_towers"],
                "scoreboard_visible": state["scoreboard_visible"],
                "blue_team_kda": state["lower_stats"]["blue_kda"],
                "blue_team_cs": state["lower_stats"]["blue_cs"],
                "red_team_cs": state["lower_stats"]["red_cs"],
                "red_team_kda": state["lower_stats"]["red_kda"],
                "tracking_status": state["tracking_status"],
                "active_entities_count": len(state["spatial_entities"]),
                "yolo_total_boxes": len(raw_boxes),
            }
            state["coord_status"] = {"blue": {}, "red": {}}
            for team in ["blue", "red"]:
                default_xy = (500.0, 500.0) if team == "blue" else (14300.0, 14300.0)
                for r in pipeline.ROLES:
                    coord = state["player_coords"][team][r]
                    hp_val = float(state["spells_status"][team][r]["hp_pct"])
                    if coord is not None:
                        last_known_coords[team][r] = (float(coord[0]), float(coord[1]))
                        c_status = "live"
                        disp_xy = last_known_coords[team][r]
                    elif hp_val <= 5.0:
                        c_status = "dead"
                        disp_xy = last_known_coords[team].get(r, default_xy)
                    else:
                        c_status = "last_seen"
                        disp_xy = last_known_coords[team].get(r, default_xy)
                    state["coord_status"][team][r] = c_status

                    row[f"{team}_{r}_champ"] = pipeline.roster[team].get(r, r)
                    row[f"{team}_{r}_trinket"] = state["inventory"][team][r]["trinket"] or ""
                    row[f"{team}_{r}_items"] = ";".join(state["inventory"][team][r]["items"])
                    row[f"{team}_{r}_x"] = float(coord[0]) if coord else float(disp_xy[0])
                    row[f"{team}_{r}_y"] = float(coord[1]) if coord else float(disp_xy[1])
                    row[f"{team}_{r}_coord_status"] = c_status
                    row[f"{team}_{r}_level"] = state["spells_status"][team][r]["level"]
                    row[f"{team}_{r}_hp_pct"] = hp_val
                    row[f"{team}_{r}_mana_pct"] = state["spells_status"][team][r]["mana_pct"]

            full_rgb, map_rgb = _annotate_live_frames(frame, raw_boxes, state, minimap_crop)

            yield {
                "step": step_idx,
                "total_steps": total_steps,
                "row": row,
                "raw_boxes": raw_boxes,
                "state": state,
                "full_rgb": full_rgb,
                "map_rgb": map_rgb,
                "roster": pipeline.roster,
                "hud_mode": pipeline.hud_mode,
                "speed": speed,
            }
    finally:
        pipeline.model.predict = orig_predict
        cap_seq.release()


MATCH_STREAM_MAP = {
    "LCK2026_01_GEN_vs_HLE_G4": "Streams/GEN vs HLE Game4.mp4",
    "LCK2026_02_GEN_vs_HLE_G3": "Streams/GEN vs HLE Game3.mp4",
    "LCK2026_03_GEN_vs_HLE_G2": "Streams/GEN vs HLE Game2.mp4",
    "LCK2026_04_GEN_vs_HLE_G1": "Streams/GEN vs HLE Game1.mp4",
    "LCK2026_05_T1_vs_HLE_G4": "Streams/HLE vs T1 Game4.mp4",
    "LCK2026_06_T1_vs_HLE_G3": "Streams/HLE vs T1 Game3.mp4",
    "LCK2026_07_T1_vs_HLE_G2": "Streams/HLE vs T1 Game2.mp4",
    "LCK2026_08_T1_vs_HLE_G1": "Streams/HLE vs T1 Game1.mp4",
}

MATCH_STREAM_OFFSETS = {
    "LCK2026_01_GEN_vs_HLE_G4": 147.0,
    "LCK2026_02_GEN_vs_HLE_G3": 143.0,
    "LCK2026_03_GEN_vs_HLE_G2": 161.0,
    "LCK2026_04_GEN_vs_HLE_G1": 138.0,
    "LCK2026_05_T1_vs_HLE_G4": 131.0,
    "LCK2026_06_T1_vs_HLE_G3": 164.3,
    "LCK2026_07_T1_vs_HLE_G2": 144.0,
    "LCK2026_08_T1_vs_HLE_G1": 145.0,
}


def resolve_local_stream_for_match(match_id: str) -> Optional[str]:
    """Return local broadcast MP4 path if available for the given match_id."""
    cand = MATCH_STREAM_MAP.get(str(match_id))
    if cand and os.path.exists(cand):
        return cand
    return None


def load_yolo_detector_only(model_path: Optional[str] = None):
    """Lightweight YOLOv8 loader for fast single-frame interactive scrubbing."""
    from ultralytics import YOLO

    weights = model_path or (get_available_yolo_weights()[0] if get_available_yolo_weights() else None)
    if weights is None:
        raise FileNotFoundError("No YOLO weights (.pt) found in weights/ or runs/.")
    return YOLO(weights)


def _detect_minimap_viewport_fast(minimap_bgr: np.ndarray) -> Optional[Tuple[int, int, int, int]]:
    """Fast white camera-box detection on the 400x400 minimap crop."""
    gray = cv2.cvtColor(minimap_bgr, cv2.COLOR_BGR2GRAY)
    _, mask = cv2.threshold(gray, 225, 255, cv2.THRESH_BINARY)
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    best = None
    best_area = 0
    for c in cnts:
        x, y, w, h = cv2.boundingRect(c)
        area = w * h
        if 35 <= w <= 220 and 25 <= h <= 180 and area > best_area:
            best_area = area
            best = (x, y, x + w, y + h)
    return best


def render_match_explorer_frame(
    video_path: str,
    row: pd.Series,
    max_dataset_video_sec: float,
    yolo_model=None,
    hud_mode: str = "lck",
    conf_thresh: float = 0.35,
) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    """Seek to the synchronized broadcast frame for Match Explorer and draw HUD + YOLOv8 overlays."""
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return None
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    video_dur = total_frames / fps if fps > 0 else 0.0
    if video_dur <= 0:
        cap.release()
        return None

    curr_vsec = float(row.get("video_sec", row.get("game_sec", 0.0)))
    mid_str = str(row.get("match_id", ""))
    if mid_str in MATCH_STREAM_OFFSETS:
        offset = MATCH_STREAM_OFFSETS[mid_str]
    else:
        offset = max(0.0, float(max_dataset_video_sec) - max(0.0, video_dur - 5.0))
    target_vsec = float(np.clip(curr_vsec - offset, 0.0, max(0.0, video_dur - 0.2)))

    cap.set(cv2.CAP_PROP_POS_FRAMES, min(int(target_vsec * fps), max(0, total_frames - 1)))
    ok, frame = cap.read()
    cap.release()
    if not ok or frame is None:
        return None

    if frame.shape[1] != 1920 or frame.shape[0] != 1080:
        frame = cv2.resize(frame, (1920, 1080), interpolation=cv2.INTER_LINEAR)

    raw_boxes = []
    if yolo_model is not None:
        res_list = yolo_model.predict(source=frame, conf=conf_thresh, imgsz=1280, verbose=False)
        if res_list and len(res_list) > 0:
            for box in res_list[0].boxes:
                cls_id = int(box.cls[0].item())
                raw_boxes.append(
                    {
                        "cls_id": cls_id,
                        "label": YOLO_CLASS_NAMES.get(cls_id, f"cls_{cls_id}"),
                        "conf": float(box.conf[0].item()),
                        "xyxy": [int(v) for v in box.xyxy[0].tolist()],
                    }
                )

    minimap_crop = frame[680:1080, 1520:1920].copy()
    v_box = _detect_minimap_viewport_fast(minimap_crop)

    sb_visible = False
    if hud_mode == "lck" and os.path.exists("lck_banner_template.png"):
        tmpl = cv2.imread("lck_banner_template.png", cv2.IMREAD_GRAYSCALE)
        roi_g = cv2.cvtColor(frame[795:865, 830:1090], cv2.COLOR_BGR2GRAY)
        if tmpl is not None and roi_g.shape[0] >= tmpl.shape[0] and roi_g.shape[1] >= tmpl.shape[1]:
            res_tm = cv2.matchTemplate(roi_g, tmpl, cv2.TM_CCOEFF_NORMED)
            sb_visible = bool(res_tm.max() > 0.55)

    gsec = float(row.get("game_sec", 0.0))
    m_time = f"{int(gsec // 60):02d}:{int(gsec % 60):02d}"
    bg_k = f"{float(row.get('totalGold_t100', 0.0)) / 1000.0:.1f}K"
    rg_k = f"{float(row.get('totalGold_t200', 0.0)) / 1000.0:.1f}K"

    roles_order = ["top", "jungle", "mid", "adc", "support"]
    spells_status = {"blue": {}, "red": {}}
    inventory = {"blue": {}, "red": {}}
    entities = []

    for side in ("blue", "red"):
        for r_name in roles_order:
            lvl = int(round(float(row.get(f"{side}_{r_name}_level_clean", row.get(f"{side}_{r_name}_level", 1)))))
            hp_v = float(row.get(f"{side}_{r_name}_hp_pct", 100.0))
            spells_status[side][r_name] = {"level": lvl, "hp_pct": hp_v}
            raw_it = str(row.get(f"{side}_{r_name}_items", "")) if pd.notna(row.get(f"{side}_{r_name}_items", "")) else ""
            it_list = [tok for tok in raw_it.split(";") if tok.strip()]
            inventory[side][r_name] = {"items": it_list}

            wx = row.get(f"{side}_{r_name}_x", np.nan)
            wy = row.get(f"{side}_{r_name}_y", np.nan)
            if pd.notna(wx) and pd.notna(wy) and str(row.get(f"{side}_{r_name}_coord_status", "live")) == "live":
                mx = float(wx) / 14820.0 * 400.0
                my = (1.0 - float(wy) / 14820.0) * 400.0
                entities.append(
                    {
                        "source": "Minimap",
                        "team": side,
                        "role": r_name,
                        "champ": str(row.get(f"{side}_{r_name}_champ", "")),
                        "minimap_pt": (mx, my),
                    }
                )

    has_screen_hp = any(b["cls_id"] in (2, 3) for b in raw_boxes)
    state = {
        "hud_mode": hud_mode,
        "viewport_bbox": v_box,
        "spatial_entities": entities,
        "scoreboard_visible": sb_visible,
        "spells_status": spells_status,
        "inventory": inventory,
        "tracking_status": "STATUS_2_SCREEN_FALLBACK" if has_screen_hp else "STATUS_1_MINIMAP",
        "top_hud": {
            "match_time": m_time,
            "blue_gold": bg_k,
            "red_gold": rg_k,
            "blue_kills": int(row.get("cum_CHAMPION_KILL_t100", 0)),
            "red_kills": int(row.get("cum_CHAMPION_KILL_t200", 0)),
            "blue_towers": int(row.get("cum_BUILDING_KILL_t100", 0)),
            "red_towers": int(row.get("cum_BUILDING_KILL_t200", 0)),
        },
    }
    return _annotate_live_frames(frame, raw_boxes, state, minimap_crop)
