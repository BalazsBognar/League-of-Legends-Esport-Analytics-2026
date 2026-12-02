"""League of Legends Esports Analytics & Win Probability Streamlit Application."""
import glob
import os
import tempfile

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from dotenv import load_dotenv
from plotly.subplots import make_subplots

from app_modules.cv_pipeline import (
    create_pipeline_instance,
    get_available_yolo_weights,
    load_yolo_detector_only,
    render_match_explorer_frame,
    resolve_local_stream_for_match,
    stream_video_yolo_analysis,
)
from app_modules.gif_visualizer import (
    _draw_tactical_radar,
    _load_rift_map,
    build_match_replay_gif,
    build_yolo_replay_gif,
    enrich_player_coords_for_display,
)
from app_modules.riot_pipeline import (
    fetch_riot_match_dfs,
    fuse_cv_with_riot_api,
    infer_region_from_match_id,
    riot_dfs_to_ml_1hz,
)
from app_modules.win_prob_engine import (
    ROLES,
    clean_raw_cv_dataframe,
    load_item_costs,
    load_model_suite,
    predict_match_win_probs,
)

load_dotenv(".env", override=False)

st.set_page_config(
    page_title="LoL Esports Analytics & Win Probability 2026",
    page_icon="🏆",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Keep sufficient top padding so Streamlit header & tab bar are never clipped
st.markdown(
    """
    <style>
    .stMetric { background-color: #111827; padding: 12px; border-radius: 10px; border: 1px solid #1f2937; }
    .block-container { padding-top: 3.4rem; padding-bottom: 1.5rem; }
    </style>
    """,
    unsafe_allow_html=True,
)

ALL_MODEL_NAMES = ["Logistic Regression", "XGBoost (With Champs)", "LSTM (Optimized)"]

KNOWN_MISPREDICTED_MATCHES = {
    "LCK2026_06_T1_vs_HLE_G3",
    "LCK2026_15_GEN_vs_HLE_G2",
    "LCK2026_47_GEN_vs_KT_G3",
    "LCK2026_04_GEN_vs_HLE_G1",
    "LCK2026_07_T1_vs_HLE_G2",
    "LCK2026_31_KT_vs_DK_G1",
    "LCK2026_50_T1_vs_GEN_G2",
    "LCK2026_68_HLE_vs_GEN_G2",
    "LCK2026_09_T1_vs_DK_G4",
    "LCK2026_80_T1_vs_KT_G2",
    "EUN1_4027241458",
    "EUN1_4028279572",
}


@st.cache_resource
def cached_model_suite(suite_name: str):
    return load_model_suite(suite=suite_name)


@st.cache_resource
def cached_cv_pipeline(weights_path: str):
    return create_pipeline_instance(model_path=weights_path)


@st.cache_resource
def cached_yolo_detector(weights_path: str):
    return load_yolo_detector_only(model_path=weights_path)


@st.cache_data
def cached_dataset(path: str) -> pd.DataFrame:
    return pd.read_csv(path, low_memory=False)


@st.cache_data
def cached_item_costs():
    return load_item_costs("item_data.json")


@st.cache_data
def cached_error_audit(ds_path: str, suite_name: str) -> pd.DataFrame:
    """Compute per-match prediction accuracy and final-30s outcomes for every match in a dataset."""
    df_all = pd.read_csv(ds_path, low_memory=False)
    bundle = load_model_suite(suite=suite_name)
    probs = predict_match_win_probs(df_all, bundle)
    work = df_all[["match_id", "game_sec", "target_win_t100", "totalGold_diff"]].copy()
    for col in ["LR_prob", "XGB_prob", "LSTM_prob"]:
        work[col] = probs[col].values

    rows = []
    for mid, grp in work.groupby("match_id", sort=True):
        y_true = int(grp["target_win_t100"].iloc[0])
        tail = grp.tail(30)
        p_lr_end = float(tail["LR_prob"].mean())
        p_xgb_end = float(tail["XGB_prob"].mean())
        p_lstm_end = float(tail["LSTM_prob"].mean())
        err_lr = int((p_lr_end >= 0.5) != y_true)
        err_xgb = int((p_xgb_end >= 0.5) != y_true)
        err_lstm = int((p_lstm_end >= 0.5) != y_true)
        rows.append({
            "match_id": mid,
            "Winner": "BLUE" if y_true == 1 else "RED",
            "End Gold Diff": int(grp["totalGold_diff"].iloc[-1]),
            "End LR %": round(p_lr_end * 100, 1),
            "End XGB %": round(p_xgb_end * 100, 1),
            "End LSTM %": round(p_lstm_end * 100, 1),
            "Full LR Acc %": round(float(((grp["LR_prob"] >= 0.5).astype(int) == y_true).mean() * 100), 1),
            "Full XGB Acc %": round(float(((grp["XGB_prob"] >= 0.5).astype(int) == y_true).mean() * 100), 1),
            "Full LSTM Acc %": round(float(((grp["LSTM_prob"] >= 0.5).astype(int) == y_true).mean() * 100), 1),
            "Any Final-30s Error": bool(err_lr or err_xgb or err_lstm),
            "Final LSTM Error": bool(err_lstm),
        })
    return pd.DataFrame(rows)


def plot_win_probability_timeline(
    df_match: pd.DataFrame,
    probs_df: pd.DataFrame,
    selected_models: list,
    show_gold_diff: bool = True,
    cursor_sec: float = None,
    title: str = "Second-by-Second Win Probability (Blue Team)",
) -> go.Figure:
    """Create interactive Plotly chart showing user-selected model curves & optional Gold Diff subplot."""
    tmin = df_match["game_sec"].values / 60.0
    n_rows = 2 if show_gold_diff else 1
    row_heights = [0.68, 0.32] if show_gold_diff else [1.0]
    sub_titles = (title, "Gold Diff (Blue - Red, Thousands)") if show_gold_diff else (title,)

    fig = make_subplots(
        rows=n_rows,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.09,
        row_heights=row_heights,
        subplot_titles=sub_titles,
    )

    traces = [
        ("LR_prob", "Logistic Regression", "#94a3b8", "dot"),
        ("XGB_prob", "XGBoost (With Champs)", "#f97316", "dash"),
        ("LSTM_prob", "LSTM (Optimized)", "#22c55e", "solid"),
    ]
    for col, label, color, dash_style in traces:
        if label in selected_models and col in probs_df.columns:
            fig.add_trace(
                go.Scatter(
                    x=tmin,
                    y=probs_df[col].values * 100.0,
                    mode="lines",
                    name=label,
                    line=dict(color=color, width=2.4 if col == "LSTM_prob" else 1.8, dash=dash_style),
                ),
                row=1,
                col=1,
            )

    fig.add_hline(y=50.0, line_dash="dash", line_color="rgba(255,255,255,0.4)", row=1, col=1)

    if show_gold_diff and "totalGold_diff" in df_match.columns:
        fig.add_trace(
            go.Scatter(
                x=tmin,
                y=df_match["totalGold_diff"].values / 1000.0,
                mode="lines",
                name="Gold Diff (k)",
                line=dict(color="#38bdf8", width=2),
                fill="tozeroy",
                fillcolor="rgba(56, 189, 248, 0.15)",
            ),
            row=2,
            col=1,
        )
        fig.add_hline(y=0.0, line_dash="dot", line_color="rgba(255,255,255,0.3)", row=2, col=1)
        fig.update_yaxes(title_text="Gold Diff (k)", row=2, col=1)
        fig.update_xaxes(title_text="Match Time (min)", row=2, col=1)
    else:
        fig.update_xaxes(title_text="Match Time (min)", row=1, col=1)

    if cursor_sec is not None:
        fig.add_vline(x=cursor_sec / 60.0, line_width=2, line_color="#eab308")

    fig.update_yaxes(range=[0, 100], title_text="Blue Win %", row=1, col=1)
    fig.update_layout(
        template="plotly_dark",
        height=490 if show_gold_diff else 370,
        margin=dict(l=20, r=20, t=42, b=20),
        legend=dict(orientation="h", yanchor="bottom", y=1.03, xanchor="left", x=0),
    )
    return fig


def render_roster_cards(row: pd.Series):
    """Display 5v5 Champion roster, levels, and HP% cleanly with local Champion tile icons."""
    c_blue, c_red = st.columns(2)
    for container, side, title in [
        (c_blue, "blue", "🔵 Blue Team (T100)"),
        (c_red, "red", "🔴 Red Team (T200)"),
    ]:
        with container:
            st.markdown(f"**{title}**")
            for r in ROLES:
                champ = str(row.get(f"{side}_{r}_champ", "Unknown"))
                lvl = row.get(f"{side}_{r}_level_clean", row.get(f"{side}_{r}_level", "?"))
                hp = row.get(f"{side}_{r}_hp_pct", np.nan)
                hp_str = f"{float(hp):.0f}%" if pd.notna(hp) else "--"
                c_stat = str(row.get(f"{side}_{r}_coord_status", "live"))
                stat_badge = "Live" if c_stat == "live" else ("Last Seen" if c_stat == "last_seen" else "Dead")
                icon_path = os.path.join("Champion tiles", f"{champ}.png")
                ic_col, txt_col = st.columns([1, 5])
                with ic_col:
                    if os.path.exists(icon_path):
                        st.image(icon_path, width=36)
                    else:
                        st.markdown(f"`{r[:3].upper()}`")
                with txt_col:
                    st.markdown(f"**{r.upper()}** — `{champ}` | Lvl **{lvl}** | HP `{hp_str}` | Map: `{stat_badge}`")


def _state_to_live_screen_table(state: dict) -> pd.DataFrame:
    """Format all 10 players' live screen OCR & Side-HUD extractions into a compact table."""
    rows = []
    roster = state.get("roster", {})
    spells_status = state.get("spells_status", {})
    inv = state.get("inventory", {})
    c_status_map = state.get("coord_status", {})
    for side in ["blue", "red"]:
        for r in ROLES:
            st_p = spells_status.get(side, {}).get(r, {})
            iv_p = inv.get(side, {}).get(r, {})
            c_st = c_status_map.get(side, {}).get(r, "live")
            rows.append({
                "Team": "Blue" if side == "blue" else "Red",
                "Role": r.upper(),
                "Champion": roster.get(side, {}).get(r, "?"),
                "Lvl": st_p.get("level", 1),
                "HP %": round(float(st_p.get("hp_pct", 0.0)), 1),
                "Mana %": round(float(st_p.get("mana_pct", 0.0)), 1),
                "Map Pos": "Live" if c_st == "live" else ("Last Seen" if c_st == "last_seen" else "Dead"),
                "Spells": f"{st_p.get('spell1', '?')}/{st_p.get('spell2', '?')}",
                "Items": len(iv_p.get("items", [])),
            })
    return pd.DataFrame(rows)


# ==============================================================================
# Sidebar
# ==============================================================================
with st.sidebar:
    st.title("LoL Esports Analytics")
    st.markdown(
        "**Balázs László Bognár**  \n"
        "BME VIK — *Department of Telecommunications and Artificial Intelligence*"
    )
    st.divider()

    suite_label = st.selectbox(
        "Win Probability Model Suite",
        options=["hybrid2026", "lck2026"],
        format_func=lambda s: "Hybrid 2026 (LCK Pro + Classic SoloQ)" if s == "hybrid2026" else "LCK Summer 2026 (Pure Pro)",
    )
    suite_bundle = cached_model_suite(suite_label)

    selected_models = st.multiselect(
        "Models to Plot (Win Probability Charts & GIFs)",
        options=ALL_MODEL_NAMES,
        default=ALL_MODEL_NAMES,
    )
    if not selected_models:
        st.warning("Select at least one model to plot curves.")

    show_gold_diff = st.checkbox("Show Gold Diff Subplot", value=True)

    st.divider()
    st.markdown("**Workspace Status:**")
    st.markdown(f"- Trained YOLO Checkpoints: `{len(get_available_yolo_weights())}`")
    env_key = os.getenv("RIOT_API_KEY", "")
    st.markdown(f"- `.env` Riot API Key: `{'Loaded' if env_key else 'Not found'}`")


# ==============================================================================
# Header + Main Navigation Tabs
# ==============================================================================
st.caption(
    "BME VIK — Department of Telecommunications and Artificial Intelligence | "
    "Author: Balázs László Bognár | YOLOv8 + Broadcast/Spectator OCR + Multimodal Win Probability"
)

tab_explorer, tab_riot, tab_yolo, tab_bench = st.tabs(
    [
        "📺 Match Explorer (LCK & Classic)",
        "🌐 Riot Match ID Analyzer",
        "🎥 Live Video Upload (YOLO + GIF)",
        "📊 Benchmarks & Error Audit",
    ]
)

# ------------------------------------------------------------------------------
# TAB 1: Match Explorer
# ------------------------------------------------------------------------------
with tab_explorer:
    st.subheader("Interactive Match Telemetry & Win Probability Replay")
    ds_choice = st.radio(
        "Select Dataset",
        [
            "LCK Summer 2026",
            "Classic SoloQ 2026 (10 CV Matches)",
            "Classic 2026 Fused (CV 1s + Riot Server API)",
        ],
        horizontal=True,
    )

    if ds_choice.startswith("LCK"):
        ds_path = "LCK_Summer_2026_Cleaned_ML.csv"
    elif "Fused" in ds_choice and os.path.exists("Data/Classic_API/Classic_2026_Fused_CV_API.csv"):
        ds_path = "Data/Classic_API/Classic_2026_Fused_CV_API.csv"
    else:
        ds_path = "Classic_2026_Cleaned_ML.csv"

    df_all = cached_dataset(ds_path)
    all_mids = sorted(df_all["match_id"].unique().tolist())

    f1, f2 = st.columns([2, 1])
    with f2:
        match_filter = st.selectbox(
            "Filter Matches",
            ["All Matches", "Known Mispredicted / Comeback Matches"],
            help="Filter directly to matches where one or more models mispredicted the final outcome or had low full-match accuracy.",
        )
    if match_filter.startswith("Known"):
        filtered_mids = [m for m in all_mids if m in KNOWN_MISPREDICTED_MATCHES]
        if not filtered_mids:
            filtered_mids = all_mids
    else:
        filtered_mids = all_mids

    with f1:
        sel_mid = st.selectbox("Select Match", filtered_mids)

    df_m = df_all[df_all["match_id"] == sel_mid].sort_values("game_sec").reset_index(drop=True)
    df_m_disp = enrich_player_coords_for_display(df_m)
    probs_m = predict_match_win_probs(df_m, suite_bundle)

    end_row = df_m.iloc[-1]
    y_true_m = int(end_row.get("target_win_t100", 1))
    winner_txt = "🔵 Blue" if y_true_m == 1 else "🔴 Red"

    # Per-match accuracy & final-30s correctness check
    tail_m = probs_m.tail(30).mean()
    lstm_final_ok = int(tail_m["LSTM_prob"] >= 0.5) == y_true_m
    xgb_final_ok = int(tail_m["XGB_prob"] >= 0.5) == y_true_m
    lr_final_ok = int(tail_m["LR_prob"] >= 0.5) == y_true_m
    lstm_full_acc = float(((probs_m["LSTM_prob"] >= 0.5).astype(int) == y_true_m).mean() * 100)

    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("Official Winner", winner_txt)
    k2.metric("Duration", f"{end_row['game_sec']/60:.1f} min")
    k3.metric("Final Gold (B / R)", f"{end_row['totalGold_t100']/1000:.1f}k / {end_row['totalGold_t200']/1000:.1f}k")
    k4.metric(
        "Final-30s Verdict (LR / XGB / LSTM)",
        f"{'OK' if lr_final_ok else 'ERR'} / {'OK' if xgb_final_ok else 'ERR'} / {'OK' if lstm_final_ok else 'ERR'}",
    )
    k5.metric("Full-Match LSTM Acc", f"{lstm_full_acc:.1f}%", delta=f"End LSTM {tail_m['LSTM_prob']*100:.1f}%")

    idx_slider = st.slider(
        "Scrub Match Timeline (frame index / second)",
        0,
        len(df_m_disp) - 1,
        min(len(df_m_disp) - 1, int(len(df_m_disp) * 0.734)),
    )
    curr_row = df_m_disp.iloc[idx_slider]
    curr_sec = float(curr_row["game_sec"])

    col_chart, col_map = st.columns([3, 2])
    with col_chart:
        st.plotly_chart(
            plot_win_probability_timeline(
                df_m,
                probs_m,
                selected_models=selected_models,
                show_gold_diff=show_gold_diff,
                cursor_sec=curr_sec,
                title=f"{sel_mid} ({suite_label})",
            ),
            width="stretch",
        )
    with col_map:
        st.markdown(f"**Summoner's Rift Position View (`t = {int(curr_sec//60):02d}:{int(curr_sec%60):02d}`)**")
        rift_bg = _load_rift_map(size=420)
        radar_img = _draw_tactical_radar(rift_bg, curr_row, size=420)
        st.image(
            radar_img,
            caption="Solid Circle = Live YOLO Pos | Ring (~) = Alive, Occluded (Last-Seen Pos) | Cross (*) = Dead | Diamonds = Team Centroids",
        )

    local_stream_path = resolve_local_stream_for_match(sel_mid)
    if local_stream_path is not None:
        v_hdr1, v_hdr2 = st.columns([3, 1])
        with v_hdr1:
            show_bcast_view = st.checkbox(
                f"📺 Show Synchronized Broadcast Detection View (`{os.path.basename(local_stream_path)}` — HUD + YOLOv8)",
                value=True,
                key="exp_show_bcast",
            )
        with v_hdr2:
            exp_conf = st.slider("Frame YOLO Conf", 0.15, 0.70, 0.35, 0.05, key="exp_yolo_conf")
        if show_bcast_view:
            w_avail = get_available_yolo_weights()
            yolo_det = cached_yolo_detector(w_avail[0]) if w_avail else None
            max_vsec_ds = float(df_m["video_sec"].max()) if "video_sec" in df_m.columns else float(df_m["game_sec"].max())
            rendered_pair = render_match_explorer_frame(
                video_path=local_stream_path,
                row=curr_row,
                max_dataset_video_sec=max_vsec_ds,
                yolo_model=yolo_det,
                hud_mode="lck" if ds_choice.startswith("LCK") else "classic",
                conf_thresh=float(exp_conf),
            )
            if rendered_pair is not None:
                bcast_full_rgb, bcast_map_rgb = rendered_pair
                bf_col, bm_col = st.columns([1.85, 1.0])
                with bf_col:
                    st.image(
                        bcast_full_rgb,
                        caption="Full Screen Detection View: Top HUD OCR + 10 Side-HUD Lv/HP% + Scoreboard ROI + Screen HP YOLO Boxes",
                    )
                with bm_col:
                    st.image(
                        bcast_map_rgb,
                        caption="Zoomed Minimap YOLOv8 Detections, Camera Viewport & Role Labels",
                    )

    render_roster_cards(curr_row)

    st.divider()
    g1, g2 = st.columns([1, 3])
    with g1:
        gif_fps = st.slider("Replay GIF FPS", 2, 12, 6, key="exp_gif_fps")
        if st.button("🎬 Generate Match Replay GIF", key="btn_exp_gif"):
            with st.spinner("Rendering animated Summoner's Rift + Win Probability GIF..."):
                st.session_state["exp_gif_bytes"] = build_match_replay_gif(
                    df_m, probs_m, fps=gif_fps, max_frames=75, selected_models=selected_models
                )
                st.session_state["exp_gif_id"] = sel_mid
    with g2:
        if "exp_gif_bytes" in st.session_state and st.session_state.get("exp_gif_id") == sel_mid:
            st.image(st.session_state["exp_gif_bytes"], caption=f"Animated Replay — {sel_mid}")
            st.download_button(
                "⬇️ Download Replay GIF",
                data=st.session_state["exp_gif_bytes"],
                file_name=f"{sel_mid}_replay.gif",
                mime="image/gif",
            )


# ------------------------------------------------------------------------------
# TAB 2: Riot Match ID Analyzer
# ------------------------------------------------------------------------------
with tab_riot:
    st.subheader("Analyze Any Match by Riot Match ID (Match-v5 Scraping Pipeline)")
    st.caption(
        "Scrapes live Match & Timeline data directly via `Scraping and Preparations.ipynb` pipeline and evaluates all Win Probability models."
    )

    rc1, rc2, rc3 = st.columns([2, 1, 2])
    with rc1:
        user_match_id = st.text_input("Riot Match ID", value="EUN1_4027217400", help="e.g. EUN1_4027217400, EUW1_..., KR_..., NA1_...")
    with rc2:
        region_opt = st.selectbox("Regional Routing", ["auto", "europe", "asia", "americas", "sea"])
    with rc3:
        user_api_key = st.text_input(
            "Riot API Key (defaults to .env RIOT_API_KEY)",
            value=os.getenv("RIOT_API_KEY", ""),
            type="password",
        )

    detected_reg = infer_region_from_match_id(user_match_id) if region_opt == "auto" else region_opt
    st.info(f"Target routing region: **`{detected_reg}`**")

    if st.button("🌐 Scrape Match & Run Win Probability Models", type="primary"):
        if not user_api_key.strip():
            st.error("Please enter a valid Riot API Key (or set `RIOT_API_KEY` in `.env`).")
        else:
            try:
                with st.spinner(f"Fetching {user_match_id} via Riot Match-v5 ({detected_reg}) & converting timeline to 1 Hz ML features..."):
                    m_df, f_df, e_df = fetch_riot_match_dfs(user_match_id, api_key=user_api_key.strip(), region=detected_reg)
                    df_1s, key_events, meta = riot_dfs_to_ml_1hz(m_df, f_df, e_df, item_costs=cached_item_costs())
                    st.session_state["riot_match_result"] = {
                        "df_1s": df_1s,
                        "key_events": key_events,
                        "meta": meta,
                        "m_df": m_df,
                    }
                st.success(f"Scraped and featurized `{meta['match_id']}` ({len(df_1s):,} 1s steps, Patch `{meta['patch']}`).")
            except Exception as exc:
                st.error(f"Scraping failed: {exc}")

    if "riot_match_result" in st.session_state:
        res = st.session_state["riot_match_result"]
        df_r = res["df_1s"]
        meta = res["meta"]
        probs_r = predict_match_win_probs(df_r, suite_bundle)

        r_end = df_r.iloc[-1]
        win_lbl = "🔵 Blue Won" if meta["target_win_t100"] == 1 else "🔴 Red Won"
        m1, m2, m3, m4, m5 = st.columns(5)
        m1.metric("Official Result", win_lbl)
        m2.metric("Duration", f"{meta['duration_sec']/60:.1f} min")
        m3.metric("Final Gold (B / R)", f"{r_end['totalGold_t100']/1000:.1f}k / {r_end['totalGold_t200']/1000:.1f}k")
        m4.metric("Dragons / Barons (B-R)", f"D: {int(r_end['api_dragons_t100'])}-{int(r_end['api_dragons_t200'])} | B: {int(r_end['api_barons_t100'])}-{int(r_end['api_barons_t200'])}")
        m5.metric("Final LSTM Blue Win %", f"{probs_r['LSTM_prob'].iloc[-1]*100:.1f}%")

        r_idx = st.slider("Scrub Scraped Match Time (s)", 0, len(df_r) - 1, len(df_r) // 2, key="riot_scrub")
        r_row = df_r.iloc[r_idx]

        rc_left, rc_right = st.columns([3, 2])
        with rc_left:
            st.plotly_chart(
                plot_win_probability_timeline(
                    df_r,
                    probs_r,
                    selected_models=selected_models,
                    show_gold_diff=show_gold_diff,
                    cursor_sec=float(r_row["game_sec"]),
                    title=f"{meta['match_id']} ({suite_label})",
                ),
                width="stretch",
            )
        with rc_right:
            st.markdown(f"**Summoner's Rift (`t = {int(r_row['game_sec']//60):02d}:{int(r_row['game_sec']%60):02d}`)**")
            radar_r = _draw_tactical_radar(_load_rift_map(size=420), r_row, size=420)
            st.image(radar_r, caption="Circles = Champions | Diamonds (B-CEN / R-CEN) = Team Centroids")

        render_roster_cards(r_row)

        dl1, dl2 = st.columns(2)
        with dl1:
            export_r = pd.concat([df_r, probs_r], axis=1)
            st.download_button(
                "⬇️ Download 1 Hz Featurized + Win Prob CSV",
                data=export_r.to_csv(index=False).encode("utf-8"),
                file_name=f"{meta['match_id']}_win_probs.csv",
                mime="text/csv",
            )
        with dl2:
            if st.button("🎬 Generate Replay GIF for This Match", key="btn_riot_gif"):
                with st.spinner("Rendering GIF..."):
                    st.session_state["riot_gif_bytes"] = build_match_replay_gif(
                        df_r, probs_r, fps=6.0, max_frames=75, selected_models=selected_models
                    )
        if "riot_gif_bytes" in st.session_state:
            st.image(st.session_state["riot_gif_bytes"], caption=f"Animated Replay — {meta['match_id']}")
            st.download_button(
                "⬇️ Download GIF",
                data=st.session_state["riot_gif_bytes"],
                file_name=f"{meta['match_id']}_replay.gif",
                mime="image/gif",
                key="dl_riot_gif",
            )


# ------------------------------------------------------------------------------
# TAB 3: Live Video Upload & YOLO Visualization + Optional Riot API Fusion + GIF
# ------------------------------------------------------------------------------
with tab_yolo:
    st.subheader("Live YOLOv8 Screen + Minimap Perception, Optional Riot API Fusion & GIF")
    st.caption(
        "Upload your own LoL broadcast/replay recording (or select a sample clip) to watch YOLOv8 bounding boxes, "
        "Side-HUD OCR (Levels, HP%, Mana%, Spells, Gold, Kills, Scoreboard Items), and Win Probability live."
    )

    src_mode = st.radio("Video Source", ["Upload Video File", "Select Sample Clip from Repo"], horizontal=True)
    video_path = None
    tmp_uploaded_path = None

    if src_mode == "Upload Video File":
        uploaded = st.file_uploader("Upload gameplay / broadcast recording (.mp4, .webm, .mkv, .avi)", type=["mp4", "webm", "mkv", "avi"])
        if uploaded is not None:
            suffix = os.path.splitext(uploaded.name)[1] or ".mp4"
            with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tfp:
                tfp.write(uploaded.read())
                tmp_uploaded_path = tfp.name
            video_path = tmp_uploaded_path
            st.success(f"Uploaded `{uploaded.name}` ({uploaded.size / 1024 / 1024:.1f} MB)")
    else:
        samples = (
            sorted(glob.glob("Streams/*.mp4"))
            + sorted(glob.glob("CVAT_Clips/*.mp4"))[:15]
            + sorted(glob.glob("Classic_clips/*.mp4"))[:15]
        )
        if samples:
            video_path = st.selectbox("Choose Sample Video", samples)
        else:
            st.warning("No local sample clips found in `Classic_clips/`, `CVAT_Clips/`, or `Streams/`.")

    cfg1, cfg2, cfg3, cfg4, cfg5, cfg6 = st.columns(6)
    with cfg1:
        weights_list = get_available_yolo_weights()
        sel_weights = st.selectbox("YOLO Weights", weights_list)
    with cfg2:
        hud_choice = st.selectbox("HUD Mode", ["auto", "lck", "classic"])
    with cfg3:
        conf_th = st.slider(
            "YOLO Conf Threshold",
            0.15,
            0.70,
            0.35,
            0.05,
            help="Minimum confidence probability (0.15-0.70) required for YOLO to keep a bounding box. Lower catches occluded icons (more noise); higher is stricter.",
        )
    with cfg4:
        step_sec = st.selectbox("Sample Step (s)", [1.0, 2.0, 0.5, 3.0], index=0)
    with cfg5:
        max_sec = st.number_input("Max Video Sec (0=all)", min_value=0, max_value=3600, value=25, step=5)
    with cfg6:
        gif_fps_yolo = st.slider("GIF FPS", 2, 10, 4, key="yolo_gif_fps")

    # Optional Riot Match ID for CV + Riot API Fusion
    with st.expander("Optional: Link Riot Match ID for CV + Riot API Fusion", expanded=False):
        fc1, fc2, fc3 = st.columns([2, 1, 2])
        with fc1:
            opt_match_id = st.text_input(
                "Optional Riot Match ID (leave empty for pure CV/YOLO mode)",
                value="",
                placeholder="e.g. EUN1_4027217400",
            )
        with fc2:
            opt_region = st.selectbox("Fusion Region", ["auto", "europe", "asia", "americas", "sea"])
        with fc3:
            opt_api_key = st.text_input(
                "Riot API Key (optional override)",
                value=os.getenv("RIOT_API_KEY", ""),
                type="password",
                key="yolo_api_key",
            )
        use_cached_classic_csv = st.checkbox(
            "Use cached `Data/Classic_API/*.csv` if Match ID is already present locally (avoids API call)",
            value=True,
        )

    run_yolo_btn = st.button("🚀 Run Live YOLO + OCR + Win Probability", type="primary", disabled=(video_path is None))

    if run_yolo_btn and video_path is not None:
        progress_bar = st.progress(0.0, text="Initializing YOLOv8 & CompleteBroadcastPipeline...")
        live_status_ph = st.empty()
        live_vcol, live_mcol = st.columns([1.75, 1.0])
        live_frame_ph = live_vcol.empty()
        live_screen_ph = live_vcol.empty()
        live_radar_ph = live_mcol.empty()
        live_map_ph = live_mcol.empty()
        live_boxes_ph = live_mcol.empty()
        live_chart_ph = st.empty()
        live_rift_bg = _load_rift_map(size=360)

        raw_rows = []
        vis_frames = []
        vis_maps = []
        last_roster = None
        last_hud = hud_choice
        last_speed = 1.0

        try:
            pipeline = cached_cv_pipeline(sel_weights)
            for item in stream_video_yolo_analysis(
                pipeline=pipeline,
                video_path=video_path,
                hud_mode_choice=hud_choice,
                sample_interval_sec=float(step_sec),
                max_seconds=None if max_sec == 0 else float(max_sec),
                conf_thresh=float(conf_th),
            ):
                raw_rows.append(item["row"])
                vis_frames.append(item["full_rgb"])
                vis_maps.append(item["map_rgb"])
                last_roster = item["roster"]
                last_hud = item["hud_mode"]
                last_speed = item["speed"]

                pct = min(1.0, item["step"] / max(1, item["total_steps"]))
                r = item["row"]
                progress_bar.progress(
                    pct,
                    text=f"Frame {item['step']}/{item['total_steps']} | HUD: {last_hud.upper()} ({last_speed:.0f}x) | Time: {r['match_time']} | YOLO boxes: {r['yolo_total_boxes']}",
                )
                live_status_ph.markdown(
                    f"**Live Screen + Minimap Detections:** Time `{r['match_time']}` | Gold `{r['blue_gold']}` vs `{r['red_gold']}` | "
                    f"Kills `{r['blue_kills']}-{r['red_kills']}` | Towers `{r['blue_towers']}-{r['red_towers']}` | "
                    f"Scoreboard: `{'OPEN' if r['scoreboard_visible'] else 'CLOSED'}` | "
                    f"Mode: `{str(r['tracking_status']).split(':')[0]}` (`{r['active_entities_count']}` entities)"
                )
                live_frame_ph.image(
                    item["full_rgb"],
                    caption="Full Screen Detection View: Top HUD OCR + 10 Side-HUD Lv/HP% + Lower Scoreboard ROI + Screen HP YOLO Boxes",
                )
                live_screen_ph.dataframe(_state_to_live_screen_table(item["state"]), hide_index=True, height=235)
                live_radar_ph.image(
                    _draw_tactical_radar(live_rift_bg, pd.Series(r), size=360),
                    caption="Summoner's Rift Position View (Live / Last-Seen / Dead)",
                )
                live_map_ph.image(item["map_rgb"], caption="Live YOLO Minimap Detections, Camera Viewport & Role Re-ID")

                if item["raw_boxes"]:
                    box_df = pd.DataFrame(
                        [{"Class": b["label"], "Conf": round(b["conf"], 3), "Box": str(b["xyxy"])} for b in item["raw_boxes"]]
                    )
                    live_boxes_ph.dataframe(box_df, hide_index=True, height=235)

                if len(raw_rows) >= 2 and (item["step"] % 3 == 0 or item["step"] == item["total_steps"]):
                    df_tmp_clean = clean_raw_cv_dataframe(pd.DataFrame(raw_rows), item_costs=cached_item_costs(), playback_speed=last_speed)
                    probs_tmp = predict_match_win_probs(df_tmp_clean, suite_bundle)
                    live_chart_ph.plotly_chart(
                        plot_win_probability_timeline(
                            df_tmp_clean,
                            probs_tmp,
                            selected_models=selected_models,
                            show_gold_diff=show_gold_diff,
                            title="Live Updating Win Probability",
                        ),
                        width="stretch",
                    )

            if raw_rows:
                df_raw_final = pd.DataFrame(raw_rows)
                df_clean_final = clean_raw_cv_dataframe(df_raw_final, item_costs=cached_item_costs(), playback_speed=last_speed)

                # Optional CV + Riot API Fusion
                fused_df = None
                audit_df = None
                fusion_note = None
                mid_clean = opt_match_id.strip()
                if mid_clean:
                    try:
                        m_df_f = f_df_f = e_df_f = None
                        if use_cached_classic_csv and os.path.exists("Data/Classic_API/classic_api_matches.csv"):
                            mc = pd.read_csv("Data/Classic_API/classic_api_matches.csv")
                            if mid_clean in set(mc["matchId"].astype(str)):
                                m_df_f = mc[mc["matchId"] == mid_clean]
                                fc = pd.read_csv("Data/Classic_API/classic_api_frames.csv")
                                ec = pd.read_csv("Data/Classic_API/classic_api_events.csv", low_memory=False)
                                f_df_f = fc[fc["matchId"] == mid_clean]
                                e_df_f = ec[ec["matchId"] == mid_clean]
                                fusion_note = f"Fused with cached Riot API records for `{mid_clean}`."

                        if m_df_f is None:
                            if not opt_api_key.strip():
                                raise RuntimeError("Riot API Key required to fetch Match ID not present in local cache.")
                            reg_f = infer_region_from_match_id(mid_clean) if opt_region == "auto" else opt_region
                            m_df_f, f_df_f, e_df_f = fetch_riot_match_dfs(mid_clean, api_key=opt_api_key.strip(), region=reg_f)
                            fusion_note = f"Scraped live via Riot API (`{reg_f}`) and fused with CV telemetry for `{mid_clean}`."

                        fused_df, audit_df = fuse_cv_with_riot_api(df_clean_final, m_df_f, f_df_f, e_df_f)
                    except Exception as f_exc:
                        fusion_note = f"Riot API fusion skipped ({f_exc})"

                probs_final = predict_match_win_probs(df_clean_final, suite_bundle)
                with st.spinner("Compiling animated YOLO + Win Probability GIF..."):
                    gif_bytes = build_yolo_replay_gif(
                        vis_frames,
                        vis_maps,
                        df_clean_final,
                        probs_final,
                        fps=float(gif_fps_yolo),
                        max_frames=85,
                        selected_models=selected_models,
                    )
                st.session_state["yolo_video_result"] = {
                    "df_raw": df_raw_final,
                    "df_clean": df_clean_final,
                    "vis_frames": vis_frames,
                    "vis_maps": vis_maps,
                    "fused_df": fused_df,
                    "audit_df": audit_df,
                    "fusion_note": fusion_note,
                    "gif_bytes": gif_bytes,
                    "roster": last_roster,
                    "hud_mode": last_hud,
                    "speed": last_speed,
                }
                progress_bar.progress(1.0, text="Analysis Complete!")
            else:
                st.warning("No frames could be extracted from the selected video.")
        except Exception as exc:
            st.error(f"YOLO video pipeline error: {exc}")
        finally:
            if tmp_uploaded_path and os.path.exists(tmp_uploaded_path):
                try:
                    os.remove(tmp_uploaded_path)
                except Exception:
                    pass

    if "yolo_video_result" in st.session_state:
        yr = st.session_state["yolo_video_result"]
        st.divider()
        st.markdown("### Interactive Frame & Position View Inspector")
        df_y_disp = enrich_player_coords_for_display(yr["df_clean"])
        probs_y = predict_match_win_probs(yr["df_clean"], suite_bundle)

        if yr.get("vis_frames"):
            n_vf = min(len(yr["vis_frames"]), len(df_y_disp))
            y_idx = st.slider(
                "Scrub Analyzed Video Frames",
                0,
                max(0, n_vf - 1),
                max(0, n_vf // 2),
                key="yolo_res_scrub",
            )
            vf_col, vm_col = st.columns([1.75, 1.0])
            with vf_col:
                st.image(
                    yr["vis_frames"][y_idx],
                    caption="Full Screen Detection View (HUD + YOLOv8)",
                )
            with vm_col:
                st.image(
                    _draw_tactical_radar(_load_rift_map(size=420), df_y_disp.iloc[y_idx], size=420),
                    caption="Summoner's Rift Position View (Live / Est / Dead & Team Centroids)",
                )

        st.markdown("### Final Extracted Result & Animated Detection GIF")
        g_col, c_col = st.columns([1.2, 1])
        with g_col:
            st.image(yr["gif_bytes"], caption="Animated YOLO Detection + Position View + Win Probability GIF")
            st.download_button(
                "⬇️ Download Annotated YOLO GIF",
                data=yr["gif_bytes"],
                file_name=f"yolo_detection_{yr['hud_mode']}.gif",
                mime="image/gif",
            )
        with c_col:
            st.plotly_chart(
                plot_win_probability_timeline(
                    yr["df_clean"],
                    probs_y,
                    selected_models=selected_models,
                    show_gold_diff=show_gold_diff,
                    title=f"Extracted Telemetry Win Prob ({suite_label})",
                ),
                width="stretch",
            )
            export_df = yr["fused_df"] if yr.get("fused_df") is not None else yr["df_clean"]
            full_export = pd.concat([export_df.reset_index(drop=True), probs_y.reset_index(drop=True)], axis=1)
            st.download_button(
                "⬇️ Download Extracted / Fused Telemetry + Win Prob CSV",
                data=full_export.to_csv(index=False).encode("utf-8"),
                file_name=f"extracted_yolo_{'fused' if yr.get('fused_df') is not None else yr['hud_mode']}.csv",
                mime="text/csv",
            )

        if yr.get("fusion_note"):
            st.info(yr["fusion_note"])
        if yr.get("fused_df") is not None:
            fdf = yr["fused_df"]
            fc_l, fc_r = st.columns(2)
            with fc_l:
                fig_f = go.Figure()
                fig_f.add_trace(go.Scatter(x=fdf["game_sec"] / 60.0, y=fdf["totalGold_diff"] / 1000.0, name="CV OCR Gold Diff (1s)", line=dict(color="#38bdf8", width=2)))
                api_g_col = "api_totalGold_diff_interp" if "api_totalGold_diff_interp" in fdf.columns else "api_totalGold_diff"
                fig_f.add_trace(go.Scatter(x=fdf["game_sec"] / 60.0, y=fdf[api_g_col] / 1000.0, name="Riot API Gold Diff", line=dict(color="#f97316", dash="dash")))
                fig_f.update_layout(template="plotly_dark", height=320, title="CV vs. Official Riot API Gold Diff", xaxis_title="Match Time (min)", yaxis_title="Gold Diff (k)")
                st.plotly_chart(fig_f, width="stretch")
            with fc_r:
                if yr.get("audit_df") is not None and not yr["audit_df"].empty:
                    st.markdown("**CV/OCR vs. Riot API Snapshot Accuracy**")
                    st.dataframe(yr["audit_df"], hide_index=True, width="stretch")
                    st.caption("`MAE` = Mean Absolute Error | `Pearson_r` = linear correlation (-1..+1; shows `Const` if a metric stayed unchanged during a short clip).")


# ------------------------------------------------------------------------------
# TAB 4: Benchmarks, CV-API Audit & Mispredicted Match Inspector
# ------------------------------------------------------------------------------
with tab_bench:
    st.subheader("Model Benchmarks, CV-API Audit & Mispredicted Match Testing")
    bm_path = "Models/lck2026_model_benchmark_results.csv"
    if os.path.exists(bm_path):
        bm_df = pd.read_csv(bm_path)
        st.markdown("#### LCK Summer 2026 Held-Out Test Benchmarks")
        st.dataframe(bm_df, hide_index=True, width="stretch")

        bc1, bc2 = st.columns(2)
        with bc1:
            fig_cls = go.Figure()
            cls_specs = [
                ("Accuracy", "Accuracy", "#38bdf8"),
                ("Precision", "Precision", "#a855f7"),
                ("Recall", "Recall (Blue)", "#3b82f6"),
                ("Red Recall", "Recall (Red)", "#f43f5e"),
                ("F1 Score", "F1 Score", "#14b8a6"),
                ("AUC Score", "ROC-AUC", "#22c55e"),
                ("ROC_AUC", "ROC-AUC", "#22c55e"),
            ]
            seen_lbls = set()
            for col_name, disp_lbl, color in cls_specs:
                if col_name in bm_df.columns and disp_lbl not in seen_lbls:
                    seen_lbls.add(disp_lbl)
                    fig_cls.add_trace(
                        go.Bar(
                            x=bm_df["Model"],
                            y=bm_df[col_name],
                            name=disp_lbl,
                            marker_color=color,
                            text=bm_df[col_name].round(3),
                            textposition="outside",
                        )
                    )
            fig_cls.update_layout(
                template="plotly_dark",
                barmode="group",
                height=400,
                showlegend=True,
                yaxis=dict(title="Score", range=[0, 1.14]),
                legend=dict(orientation="h", yanchor="bottom", y=1.01, xanchor="left", x=0),
                title=dict(text="Binary Classification & ROC-AUC (Higher is Better)", y=0.97),
                margin=dict(l=20, r=20, t=92, b=20),
            )
            st.plotly_chart(fig_cls, width="stretch")

        with bc2:
            fig_bm = go.Figure()
            loss_specs = [
                ("LogLoss", "Log Loss", "#f97316"),
                ("Brier Score", "Brier Score", "#ef4444"),
                ("Brier_Score", "Brier Score", "#ef4444"),
                ("ECE", "ECE (Calibration Error)", "#eab308"),
            ]
            seen_loss = set()
            max_loss_y = 0.7
            for col_name, disp_lbl, color in loss_specs:
                if col_name in bm_df.columns and disp_lbl not in seen_loss:
                    seen_loss.add(disp_lbl)
                    max_loss_y = max(max_loss_y, float(bm_df[col_name].max()) * 1.22)
                    fig_bm.add_trace(
                        go.Bar(
                            x=bm_df["Model"],
                            y=bm_df[col_name],
                            name=disp_lbl,
                            marker_color=color,
                            text=bm_df[col_name].round(3),
                            textposition="outside",
                        )
                    )
            fig_bm.update_layout(
                template="plotly_dark",
                barmode="group",
                height=400,
                showlegend=True,
                title="Probabilistic Loss & Calibration Error (Lower is Better)",
                yaxis=dict(title="Loss / Error", range=[0, max_loss_y]),
                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
                margin=dict(l=20, r=20, t=68, b=20),
            )
            st.plotly_chart(fig_bm, width="stretch")

    st.divider()
    st.markdown("#### Per-Match Error & Upset Audit (Find Mispredicted Matches)")
    ea1, ea2 = st.columns([2, 1])
    with ea1:
        audit_ds = st.selectbox(
            "Dataset to Audit",
            ["Classic_2026_Cleaned_ML.csv", "LCK_Summer_2026_Cleaned_ML.csv"],
        )
    with ea2:
        only_errs = st.checkbox("Show Only Mispredicted / Low-Acc (<60%) Matches", value=True)

    if st.button("🔍 Run Full Per-Match Error Audit", key="btn_run_audit"):
        with st.spinner(f"Evaluating all matches in {audit_ds} using `{suite_label}`..."):
            audit_tbl = cached_error_audit(audit_ds, suite_label)
            st.session_state["error_audit_tbl"] = audit_tbl
            st.session_state["error_audit_meta"] = f"{audit_ds} ({suite_label})"

    if "error_audit_tbl" in st.session_state:
        atbl = st.session_state["error_audit_tbl"].copy()
        st.caption(f"Audit source: `{st.session_state['error_audit_meta']}` ({len(atbl)} matches total)")
        if only_errs:
            atbl = atbl[atbl["Any Final-30s Error"] | (atbl["Full LSTM Acc %"] < 60.0)]
        st.dataframe(atbl, hide_index=True, width="stretch")
        st.info("Tip: Copy any `match_id` above and open it in **Tab 1 (`Match Explorer`)** using the `Known Mispredicted / Comeback Matches` filter to inspect where and why the prediction flipped.")

    fused_path = "Data/Classic_API/Classic_2026_Fused_CV_API.csv"
    if os.path.exists(fused_path):
        st.divider()
        st.markdown("#### Classic SoloQ: CV/OCR vs. Official Riot Server Accuracy Summary")
        fused_df = cached_dataset(fused_path)
        mids = fused_df["match_id"].nunique()
        st.caption(f"Verified across {len(fused_df):,} 1-second snapshots ({mids} EUN1 Classic matches).")
        c1, c2, c3 = st.columns(3)
        c1.metric("Gold Diff Pearson r (CV vs API)", f"{fused_df['totalGold_diff'].corr(fused_df['api_totalGold_diff']):.4f}")
        c2.metric("Blue Gold MAE (1s CV vs 60s API)", f"{(fused_df['totalGold_t100'] - fused_df['api_totalGold_t100']).abs().mean():.1f} g")
        c3.metric("Red Gold MAE (1s CV vs 60s API)", f"{(fused_df['totalGold_t200'] - fused_df['api_totalGold_t200']).abs().mean():.1f} g")
