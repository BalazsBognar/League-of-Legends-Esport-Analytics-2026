"""Animated GIF generators for Live YOLO detections & Summoner's Rift Win Probability replays."""
import io
import os
from typing import List, Optional

import cv2
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont

from app_modules.win_prob_engine import ROLES


def _load_rift_map(map_path: str = "summoners_rift_clean_map.png", size: int = 400) -> np.ndarray:
    """Load and resize the clean Summoner's Rift minimap RGB background."""
    if os.path.exists(map_path):
        bgr = cv2.imread(map_path)
        if bgr is not None:
            rgb = cv2.cvtColor(cv2.resize(bgr, (size, size), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
            return rgb
    return np.full((size, size, 3), 24, dtype=np.uint8)


def enrich_player_coords_for_display(df_match: pd.DataFrame) -> pd.DataFrame:
    """
    Preserve visual continuity on the tactical radar:
    - Marks each player per frame as 'live' (detected), 'last_seen' (alive HP>5% but occluded), or 'dead' (HP<=5%).
    - Fills missing alive coordinates via forward-fill -> back-fill -> base spawn fallback so alive players never vanish.
    """
    df_out = df_match.copy()
    for side in ["blue", "red"]:
        default_xy = (500.0, 500.0) if side == "blue" else (14300.0, 14300.0)
        for r in ROLES:
            cx_col = f"{side}_{r}_x"
            cy_col = f"{side}_{r}_y"
            hp_col = f"{side}_{r}_hp_pct"
            st_col = f"{side}_{r}_coord_status"
            if cx_col not in df_out.columns or cy_col not in df_out.columns:
                continue

            xs = pd.to_numeric(df_out[cx_col], errors="coerce")
            ys = pd.to_numeric(df_out[cy_col], errors="coerce")
            has_live = xs.notna() & ys.notna()

            if hp_col in df_out.columns:
                hps = pd.to_numeric(df_out[hp_col], errors="coerce").fillna(100.0)
                is_dead = hps <= 5.0
            else:
                is_dead = pd.Series(False, index=df_out.index)

            if st_col not in df_out.columns:
                statuses = np.where(has_live, "live", np.where(is_dead, "dead", "last_seen"))
                df_out[st_col] = statuses

            df_out[cx_col] = xs.ffill().bfill().fillna(default_xy[0])
            df_out[cy_col] = ys.ffill().bfill().fillna(default_xy[1])
    return df_out


def _draw_tactical_radar(
    rift_bg: np.ndarray,
    row: pd.Series,
    size: int = 400,
) -> np.ndarray:
    """Render all 10 players (live, last-seen occluded, dead) + team centroids on Summoner's Rift map."""
    canvas = rift_bg.copy()
    scale = size / 14820.0

    # Draw centroids (center of mass of 5 players)
    for tag, col, lbl in [("t100", (56, 189, 248), "B-CEN"), ("t200", (248, 113, 113), "R-CEN")]:
        cx = row.get(f"centroidX_{tag}", np.nan)
        cy = row.get(f"centroidY_{tag}", np.nan)
        if pd.notna(cx) and pd.notna(cy):
            px = int(np.clip(float(cx) * scale, 4, size - 5))
            py = int(np.clip(size - float(cy) * scale, 4, size - 5))
            cv2.drawMarker(canvas, (px, py), col, markerType=cv2.MARKER_DIAMOND, markerSize=14, thickness=2)
            cv2.putText(canvas, lbl, (px + 8, py + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.30, col, 1, cv2.LINE_AA)

    # Compact legend in top-left corner of radar
    cv2.rectangle(canvas, (4, 4), (242, 38), (10, 15, 25), -1)
    cv2.circle(canvas, (13, 14), 4, (37, 99, 235), -1)
    cv2.putText(canvas, "Live", (21, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.31, (226, 232, 240), 1, cv2.LINE_AA)
    cv2.circle(canvas, (56, 14), 4, (147, 197, 253), 1)
    cv2.putText(canvas, "Est", (64, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.31, (226, 232, 240), 1, cv2.LINE_AA)
    cv2.drawMarker(canvas, (94, 14), (180, 180, 180), markerType=cv2.MARKER_TILTED_CROSS, markerSize=6, thickness=1)
    cv2.putText(canvas, "Dead", (102, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.31, (226, 232, 240), 1, cv2.LINE_AA)
    cv2.drawMarker(canvas, (144, 14), (56, 189, 248), markerType=cv2.MARKER_DIAMOND, markerSize=7, thickness=2)
    cv2.putText(canvas, "Centroid", (154, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.31, (226, 232, 240), 1, cv2.LINE_AA)
    cv2.putText(canvas, "Blue=T100 | Red=T200", (10, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.30, (148, 163, 184), 1, cv2.LINE_AA)

    # Draw all 10 champions
    role_short = {"top": "TOP", "jungle": "JGL", "mid": "MID", "adc": "ADC", "support": "SUP"}
    for side, col, border in [("blue", (37, 99, 235), (147, 197, 253)), ("red", (220, 38, 38), (254, 202, 202))]:
        for r in ROLES:
            wx = row.get(f"{side}_{r}_x", np.nan)
            wy = row.get(f"{side}_{r}_y", np.nan)
            status = str(row.get(f"{side}_{r}_coord_status", "live"))
            if pd.notna(wx) and pd.notna(wy):
                px = int(np.clip(float(wx) * scale, 10, size - 11))
                py = int(np.clip(size - float(wy) * scale, 10, size - 11))
                if status == "dead":
                    cv2.drawMarker(canvas, (px, py), col, markerType=cv2.MARKER_TILTED_CROSS, markerSize=10, thickness=2)
                    cv2.putText(canvas, f"{role_short[r]}*", (px - 12, max(11, py - 10)), cv2.FONT_HERSHEY_SIMPLEX, 0.31, (160, 170, 185), 1, cv2.LINE_AA)
                elif status == "last_seen":
                    # Alive player occluded on minimap -> hollow ring with center dot at last-known position
                    cv2.circle(canvas, (px, py), 9, border, 2, cv2.LINE_AA)
                    cv2.circle(canvas, (px, py), 3, col, -1, cv2.LINE_AA)
                    cv2.putText(canvas, f"{role_short[r]}~", (px - 12, max(11, py - 12)), cv2.FONT_HERSHEY_SIMPLEX, 0.32, (226, 232, 240), 1, cv2.LINE_AA)
                else:
                    cv2.circle(canvas, (px, py), 9, col, -1, cv2.LINE_AA)
                    cv2.circle(canvas, (px, py), 9, border, 2, cv2.LINE_AA)
                    cv2.putText(
                        canvas,
                        role_short[r],
                        (px - 11, max(11, py - 12)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.34,
                        (255, 255, 255),
                        1,
                        cv2.LINE_AA,
                    )
    return canvas


def _draw_winprob_panel(
    df_sub: pd.DataFrame,
    probs_df: pd.DataFrame,
    curr_idx: int,
    width: int = 560,
    height: int = 200,
    selected_models: Optional[List[str]] = None,
) -> np.ndarray:
    """Fast pure-OpenCV win probability sparkline + legend panel up to curr_idx."""
    panel = np.full((height, width, 3), 17, dtype=np.uint8)
    pad_l, pad_r, pad_t, pad_b = 46, 18, 28, 28
    pw = width - pad_l - pad_r
    ph = height - pad_t - pad_b

    # Grid + 50% line
    for pct, col in [(0.25, (38, 46, 62)), (0.50, (110, 122, 145)), (0.75, (38, 46, 62))]:
        y = int(pad_t + (1.0 - pct) * ph)
        cv2.line(panel, (pad_l, y), (pad_l + pw, y), col, 1, cv2.LINE_AA)
        cv2.putText(panel, f"{int(pct*100)}%", (6, y + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (160, 175, 195), 1)

    cv2.rectangle(panel, (pad_l, pad_t), (pad_l + pw, pad_t + ph), (55, 65, 85), 1)
    n_total = max(2, len(df_sub))
    sl = slice(0, curr_idx + 1)
    xs = (pad_l + (np.arange(curr_idx + 1) / float(n_total - 1)) * pw).astype(int)

    styles = [
        ("LR_prob", "Logistic Regression", "LR", (148, 163, 184)),
        ("XGB_prob", "XGBoost (With Champs)", "XGB", (249, 115, 22)),
        ("LSTM_prob", "LSTM (Optimized)", "LSTM", (34, 197, 94)),
    ]
    x_legend = pad_l
    for col_name, full_name, lbl, col in styles:
        if col_name not in probs_df.columns:
            continue
        if selected_models is not None and full_name not in selected_models:
            continue
        vals = probs_df[col_name].values[sl]
        ys = (pad_t + (1.0 - np.clip(vals, 0.0, 1.0)) * ph).astype(int)
        pts = np.column_stack([xs, ys]).reshape((-1, 1, 2))
        if len(pts) >= 2:
            cv2.polylines(panel, [pts], False, col, 2, cv2.LINE_AA)
        cv2.circle(panel, (int(xs[-1]), int(ys[-1])), 4, col, -1, cv2.LINE_AA)
        txt = f"{lbl}: {vals[-1]*100:.1f}%"
        cv2.putText(panel, txt, (x_legend, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.45, col, 1, cv2.LINE_AA)
        x_legend += 135

    row = df_sub.iloc[curr_idx]
    sec = float(row.get("game_sec", curr_idx))
    g_b = float(row.get("totalGold_t100", 0)) / 1000.0
    g_r = float(row.get("totalGold_t200", 0)) / 1000.0
    k_b = int(row.get("cum_CHAMPION_KILL_t100", 0))
    k_r = int(row.get("cum_CHAMPION_KILL_t200", 0))
    footer = f"t={int(sec//60):02d}:{int(sec%60):02d}  |  Gold {g_b:.1f}k - {g_r:.1f}k  |  Kills {k_b} - {k_r}"
    cv2.putText(panel, footer, (pad_l, height - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (226, 232, 240), 1, cv2.LINE_AA)
    return panel


def build_yolo_replay_gif(
    frames_rgb: List[np.ndarray],
    minimaps_rgb: List[np.ndarray],
    df_clean: pd.DataFrame,
    probs_df: pd.DataFrame,
    fps: float = 4.0,
    max_frames: int = 80,
    selected_models: Optional[List[str]] = None,
) -> bytes:
    """Build an animated composite GIF showing YOLO detections, tactical radar, and live Win Probability."""
    n = min(len(frames_rgb), len(minimaps_rgb), len(df_clean), len(probs_df))
    if n == 0:
        raise ValueError("No frames available to render GIF.")

    indices = np.linspace(0, n - 1, min(n, max_frames), dtype=int)
    df_disp = enrich_player_coords_for_display(df_clean)
    rift_bg = _load_rift_map(size=240)
    pil_frames = []

    for i in indices:
        # Left: Annotated Video (560x315), Right Top: Zoomed YOLO Minimap (240x240) + Rift Radar (240x240)
        vid = cv2.resize(frames_rgb[i], (560, 315), interpolation=cv2.INTER_AREA)
        mmap = cv2.resize(minimaps_rgb[i], (240, 240), interpolation=cv2.INTER_AREA)
        radar = _draw_tactical_radar(rift_bg, df_disp.iloc[i], size=240)
        wp = _draw_winprob_panel(df_clean, probs_df, i, width=560, height=165, selected_models=selected_models)

        # Assemble 1060 x 480 canvas
        canvas = np.full((480, 1060, 3), 12, dtype=np.uint8)
        canvas[0:315, 0:560] = vid
        canvas[315:480, 0:560] = wp

        # Right panel: YOLO Minimap (top left) & Clean Rift Radar (top right) + Labels
        canvas[28:268, 568:808] = mmap
        canvas[28:268, 814:1054] = radar
        cv2.putText(canvas, "YOLO Minimap Detections", (572, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (56, 189, 248), 1, cv2.LINE_AA)
        cv2.putText(canvas, "Summoner's Rift Re-ID", (818, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (52, 211, 153), 1, cv2.LINE_AA)

        # Detection summary box bottom-right
        row = df_clean.iloc[i]
        cv2.putText(
            canvas,
            f"Status: {str(row.get('tracking_status', 'TRACKING')).split(':')[0]}",
            (572, 310),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.52,
            (226, 232, 240),
            1,
            cv2.LINE_AA,
        )
        cv2.putText(
            canvas,
            f"Detected Entities: {int(row.get('active_entities_count', 0))} | YOLO Boxes: {int(row.get('yolo_total_boxes', 0))}",
            (572, 340),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            (148, 163, 184),
            1,
            cv2.LINE_AA,
        )
        pil_frames.append(Image.fromarray(canvas).quantize(colors=128))

    buf = io.BytesIO()
    duration_ms = int(1000.0 / max(1.0, fps))
    pil_frames[0].save(
        buf,
        format="GIF",
        save_all=True,
        append_images=pil_frames[1:],
        duration=duration_ms,
        loop=0,
        optimize=True,
    )
    return buf.getvalue()


def build_match_replay_gif(
    df_match: pd.DataFrame,
    probs_df: pd.DataFrame,
    fps: float = 6.0,
    max_frames: int = 75,
    selected_models: Optional[List[str]] = None,
) -> bytes:
    """Build an animated Summoner's Rift + Win Probability GIF for any precomputed or Riot API match."""
    df_sub = enrich_player_coords_for_display(df_match.reset_index(drop=True))
    probs_sub = probs_df.reset_index(drop=True)
    n = min(len(df_sub), len(probs_sub))
    if n == 0:
        raise ValueError("Match dataframe is empty.")

    indices = np.linspace(0, n - 1, min(n, max_frames), dtype=int)
    rift_bg = _load_rift_map(size=360)
    pil_frames = []
    match_id = str(df_sub["match_id"].iloc[0]) if "match_id" in df_sub.columns else "Match"

    for i in indices:
        radar = _draw_tactical_radar(rift_bg, df_sub.iloc[i], size=360)
        wp = _draw_winprob_panel(df_sub, probs_sub, i, width=520, height=320, selected_models=selected_models)

        canvas = np.full((380, 895, 3), 12, dtype=np.uint8)
        canvas[10:370, 10:370] = radar
        canvas[10:35, 380:885] = (12, 17, 28)
        cv2.putText(canvas, f"{match_id}", (385, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (240, 248, 255), 1, cv2.LINE_AA)
        canvas[45:365, 375:895] = wp
        pil_frames.append(Image.fromarray(canvas).quantize(colors=128))

    buf = io.BytesIO()
    duration_ms = int(1000.0 / max(1.0, fps))
    pil_frames[0].save(
        buf,
        format="GIF",
        save_all=True,
        append_images=pil_frames[1:],
        duration=duration_ms,
        loop=0,
        optimize=True,
    )
    return buf.getvalue()
