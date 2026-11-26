"""Win probability inference and CV telemetry cleaning helpers."""
import json
import os
import pickle
import re
from typing import Dict, Optional

import numpy as np
import pandas as pd
import xgboost as xgb

os.environ.setdefault("KERAS_HOME", os.path.abspath(".keras"))
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

ROLES = ["top", "jungle", "mid", "adc", "support"]

DIFF_COLS = [
    "totalGold_diff",
    "inv_gold_diff",
    "completed_items_diff",
    "cum_CHAMPION_KILL_diff",
    "cum_BUILDING_KILL_diff",
    "cs_diff",
    "level_diff",
    "alive_diff",
    "hp_pct_diff",
    "mana_pct_diff",
    "map_control_diff",
]

TEAM_COLS = [
    "game_sec",
    "minute",
    "totalGold_t100",
    "totalGold_t200",
    "blue_inv_gold",
    "red_inv_gold",
    "cum_CHAMPION_KILL_t100",
    "cum_CHAMPION_KILL_t200",
    "cum_BUILDING_KILL_t100",
    "cum_BUILDING_KILL_t200",
    "totalCS_t100",
    "totalCS_t200",
    "totalLevel_t100",
    "totalLevel_t200",
    "aliveCount_t100",
    "aliveCount_t200",
    "avgHpPct_t100",
    "avgHpPct_t200",
    "centroidX_t100",
    "centroidY_t100",
    "spatialSpread_t100",
    "mapProjection_t100",
    "centroidX_t200",
    "centroidY_t200",
    "spatialSpread_t200",
    "mapProjection_t200",
]

FEATURE_COLS = DIFF_COLS + TEAM_COLS
LSTM_OPT_COLS = DIFF_COLS + ["game_sec"]
STRIDE_SEC = 15
MASK_VAL = -999.0
WIN_OPT = 20


def _get_custom_lstm_class():
    """Lazily define LoLWinPredictorLSTM so module import stays fast (<0.5s)."""
    import tensorflow as tf
    from tensorflow.keras import regularizers
    from tensorflow.keras.layers import BatchNormalization, Dense, Dropout, LSTM, Masking

    class LoLWinPredictorLSTM(tf.keras.Model):
        """Custom subclassed LSTM architecture matching Models/*_lstm_optimized.keras."""

        def __init__(self, lstm_units=32, dropout_rate=0.2, **kwargs):
            super().__init__(**kwargs)
            self.lstm_units = lstm_units
            self.dropout_rate = dropout_rate
            self.masking = Masking(mask_value=MASK_VAL)
            self.lstm1 = LSTM(
                lstm_units,
                return_sequences=False,
                dropout=dropout_rate,
                kernel_regularizer=regularizers.l2(1e-3),
            )
            self.bn1 = BatchNormalization()
            self.dense1 = Dense(16, activation="relu", kernel_regularizer=regularizers.l2(1e-3))
            self.drop2 = Dropout(dropout_rate)
            self.classifier = Dense(1, activation="sigmoid")

        def call(self, inputs, training=False):
            x = self.masking(inputs)
            x = self.lstm1(x, training=training)
            x = self.bn1(x, training=training)
            x = self.dense1(x)
            x = self.drop2(x, training=training)
            return self.classifier(x)

        def get_config(self):
            cfg = super().get_config()
            cfg.update({"lstm_units": self.lstm_units, "dropout_rate": self.dropout_rate})
            return cfg

    return LoLWinPredictorLSTM


def load_item_costs(item_data_path: str = "item_data.json") -> Dict[int, int]:
    """Load item total gold costs from local Riot Data Dragon item_data.json."""
    if not os.path.exists(item_data_path):
        return {}
    with open(item_data_path, encoding="utf-8") as f:
        meta = json.load(f).get("data", {})
    return {
        int(k): int(v.get("gold", {}).get("total", 0))
        for k, v in meta.items()
        if str(k).isdigit()
    }


def load_model_suite(suite: str = "hybrid2026", models_dir: str = "Models") -> dict:
    """Load scaler, Logistic Regression, XGBoost, and Optimized LSTM for a model suite."""
    from tensorflow.keras.models import load_model

    prefix = os.path.join(models_dir, suite)
    with open(f"{prefix}_scaler.pkl", "rb") as f:
        scaler = pickle.load(f)
    with open(f"{prefix}_logistic_regression.pkl", "rb") as f:
        lr = pickle.load(f)

    xgb_model = xgb.XGBClassifier()
    xgb_model.load_model(f"{prefix}_xgboost.json")

    lstm_cls = _get_custom_lstm_class()
    lstm_model = load_model(
        f"{prefix}_lstm_optimized.keras",
        custom_objects={"LoLWinPredictorLSTM": lstm_cls},
    )
    return {
        "suite": suite,
        "scaler": scaler,
        "lr": lr,
        "xgb": xgb_model,
        "lstm": lstm_model,
    }


def predict_match_win_probs(df_match: pd.DataFrame, suite_bundle: dict) -> pd.DataFrame:
    """Run Logistic Regression, XGBoost (With Champs), and Optimized LSTM on a cleaned 1 Hz match DataFrame."""
    df_sub = df_match.reset_index(drop=True)
    if df_sub.empty:
        return pd.DataFrame(columns=["LR_prob", "XGB_prob", "LSTM_prob"])

    sc_obj = suite_bundle["scaler"]
    lr_obj = suite_bundle["lr"]
    xgb_obj = suite_bundle["xgb"]
    lstm_obj = suite_bundle["lstm"]

    X_m = df_sub.reindex(columns=FEATURE_COLS, fill_value=0).fillna(0).values.astype("float32")
    X_m_sc = sc_obj.transform(X_m)
    p_lr = lr_obj.predict_proba(X_m_sc)[:, 1]

    exp_xgb_cols = xgb_obj.get_booster().feature_names or FEATURE_COLS
    X_wc = pd.DataFrame(0.0, index=df_sub.index, columns=exp_xgb_cols)
    for c in FEATURE_COLS:
        if c in df_sub.columns and c in X_wc.columns:
            X_wc[c] = df_sub[c].fillna(0).values.astype("float32")
    for side, pref in [("blue", "t100_champ_"), ("red", "t200_champ_")]:
        for r in ROLES:
            col_c = f"{side}_{r}_champ"
            if col_c not in df_sub.columns:
                continue
            ch_series = df_sub[col_c].astype(str)
            for idx_row, ch in zip(df_sub.index, ch_series):
                cname = f"{pref}{ch}"
                if cname in X_wc.columns:
                    X_wc.at[idx_row, cname] = 1.0
    p_xgb = xgb_obj.predict_proba(X_wc.values.astype("float32"))[:, 1]

    opt_idx = [FEATURE_COLS.index(c) for c in LSTM_OPT_COLS]
    m_opt, s_opt = sc_obj.mean_[opt_idx], sc_obj.scale_[opt_idx]
    p_lstm = np.zeros(len(df_sub), dtype="float32")
    offsets = np.arange(-(WIN_OPT - 1), 1) * STRIDE_SEC

    if "match_id" in df_sub.columns:
        groups = df_sub.groupby("match_id", sort=False)
    else:
        groups = [("single", df_sub)]

    for _, grp in groups:
        feats_sc = (
            (grp.reindex(columns=LSTM_OPT_COLS, fill_value=0).fillna(0).values.astype("float32") - m_opt)
            / s_opt
        ).astype("float32")
        n_r, n_f = feats_sc.shape
        Xw = np.full((n_r, WIN_OPT, n_f), MASK_VAL, dtype="float32")
        for t in range(n_r):
            ix = t + offsets
            v = ix >= 0
            Xw[t, v, :] = feats_sc[ix[v], :]
        p_lstm[grp.index] = lstm_obj.predict(Xw, batch_size=512, verbose=0).flatten()

    return pd.DataFrame(
        {"LR_prob": p_lr, "XGB_prob": p_xgb, "LSTM_prob": p_lstm},
        index=df_sub.index,
    )


def _parse_mmss(val) -> float:
    if pd.isna(val):
        return np.nan
    parts = str(val).strip().split(":")
    if len(parts) == 2:
        try:
            m, s = int(parts[0]), int(parts[1])
            if 0 <= m <= 90 and 0 <= s < 60:
                return float(m * 60 + s)
        except Exception:
            pass
    return np.nan


def _parse_gold(val) -> float:
    if pd.isna(val):
        return np.nan
    m = re.search(r"(\d+\.\d+|\d+)\s*K", str(val).upper())
    if m:
        g = float(m.group(1)) * 1000.0
        if 500.0 <= g <= 200000.0:
            return g
    digits = re.sub(r"[^0-9.]", "", str(val))
    if digits:
        try:
            val_f = float(digits)
            if val_f >= 500:
                return val_f
        except Exception:
            pass
    return np.nan


def _parse_kda_deaths(val) -> float:
    if pd.isna(val):
        return np.nan
    matches = re.findall(r"(\d+)/(\d+)/(\d+)", str(val))
    if len(matches) == 5:
        ds = [int(m[1]) for m in matches]
        if all(0 <= d <= 30 for d in ds):
            return float(sum(ds))
    return np.nan


def _filter_jumps(series, anchor=None, max_jump=5.0, window=19, max_val=80.0):
    s = pd.to_numeric(series, errors="coerce").copy()
    s[(s < 0.0) | (s > max_val)] = np.nan
    if anchor is not None:
        a = pd.Series(anchor, dtype=float).copy()
        a[(a < 0.0) | (a > max_val)] = np.nan
        s = a.combine_first(s)
    vals = s.rolling(window=min(window, max(1, len(s))), center=True, min_periods=1).median().values
    out = np.zeros(len(vals), dtype=np.float64)
    state = 0.0
    for i, v in enumerate(vals):
        if not np.isnan(v):
            if i == 0 and v > max_jump:
                state = np.round(v)
            elif 0.0 <= (v - state) <= max_jump:
                state = np.round(v)
        out[i] = state
    return out


def _clean_team_cs(cs_series, max_player_cs=450.0):
    cols = [[] for _ in range(5)]
    for val in cs_series:
        tokens = re.findall(r"\b(\d+)\b", "" if pd.isna(val) else str(val))
        if len(tokens) == 5:
            for p_idx in range(5):
                v = float(tokens[p_idx])
                cols[p_idx].append(v if 0.0 <= v <= max_player_cs else np.nan)
        else:
            for p_idx in range(5):
                cols[p_idx].append(np.nan)
    return np.sum(
        [
            _filter_jumps(pd.Series(cols[i], dtype=float), None, max_jump=25.0, window=15, max_val=max_player_cs)
            for i in range(5)
        ],
        axis=0,
    )


def _clean_gold_series(col_series):
    s = col_series.apply(_parse_gold)
    for win in (35, 21):
        w = min(win, max(1, len(s)))
        med = s.rolling(w, center=True, min_periods=1).median()
        s[(s - med).abs() > 2500] = np.nan
    w9 = min(9, max(1, len(s)))
    sm = s.interpolate().rolling(w9, center=True, min_periods=1).median().ffill().bfill().fillna(2500.0)
    return np.round(np.maximum.accumulate(sm.values), 0)


def clean_raw_cv_dataframe(df_raw: pd.DataFrame, item_costs: Optional[Dict[int, int]] = None, playback_speed: float = 1.0) -> pd.DataFrame:
    """Clean raw CV/OCR telemetry DataFrame into the 37-feature + 10-champion ML schema."""
    if df_raw.empty:
        return df_raw.copy()
    if item_costs is None:
        item_costs = load_item_costs()

    g = df_raw.sort_values("video_sec").reset_index(drop=True).copy()
    if "match_id" not in g.columns:
        g["match_id"] = "CUSTOM_CLIP"

    spd = float(g["detected_speed"].iloc[0]) if "detected_speed" in g.columns and pd.notna(g["detected_speed"].iloc[0]) else float(playback_speed)
    raw_sec = g["match_time"].apply(_parse_mmss) if "match_time" in g.columns else pd.Series(np.nan, index=g.index)
    valid_off = (raw_sec - spd * g["video_sec"]).dropna()
    med_off = float(np.round(valid_off.median())) if len(valid_off) else 0.0
    exp_sec = med_off + spd * g["video_sec"]
    raw_sec[(raw_sec - exp_sec).abs() > 20.0] = np.nan
    g["game_sec"] = np.round(np.maximum.accumulate(raw_sec.combine_first(exp_sec).values)).astype(float)
    g["minute"] = (g["game_sec"] // 60).astype(int)

    for side, tag in [("blue", "t100"), ("red", "t200")]:
        inv_gold = np.zeros(len(g), dtype=np.float64)
        comp_items = np.zeros(len(g), dtype=np.float64)
        for r in ROLES:
            col_i = f"{side}_{r}_items"
            if col_i not in g.columns:
                continue
            for i, s in enumerate(g[col_i]):
                if pd.notna(s) and str(s).strip():
                    for tok in str(s).split(";"):
                        tok = tok.strip()
                        if tok.isdigit() and int(tok) in item_costs:
                            cost = item_costs[int(tok)]
                            inv_gold[i] += cost
                            if cost >= 2200:
                                comp_items[i] += 1.0
        w_med = min(9, max(1, len(g)))
        g[f"{side}_inv_gold"] = pd.Series(inv_gold).rolling(w_med, center=True, min_periods=1).median()
        g[f"_{side}_comp_items"] = comp_items

    g["inv_gold_diff"] = g["blue_inv_gold"] - g["red_inv_gold"]
    g["completed_items_diff"] = g["_blue_comp_items"] - g["_red_comp_items"]
    g.drop(columns=["_blue_comp_items", "_red_comp_items"], inplace=True)

    bk_kda = g["red_team_kda"].apply(_parse_kda_deaths) if "red_team_kda" in g.columns else None
    rk_kda = g["blue_team_kda"].apply(_parse_kda_deaths) if "blue_team_kda" in g.columns else None
    g["cum_CHAMPION_KILL_t100"] = _filter_jumps(g.get("blue_kills", 0), bk_kda, max_jump=5.0, window=19, max_val=80.0)
    g["cum_CHAMPION_KILL_t200"] = _filter_jumps(g.get("red_kills", 0), rk_kda, max_jump=5.0, window=19, max_val=80.0)
    g["cum_CHAMPION_KILL_diff"] = g["cum_CHAMPION_KILL_t100"] - g["cum_CHAMPION_KILL_t200"]

    bt = pd.to_numeric(g.get("blue_towers", 0), errors="coerce")
    bt[bt > 11] = np.floor(bt[bt > 11] / 10.0)
    rt = pd.to_numeric(g.get("red_towers", 0), errors="coerce")
    rt[rt > 11] = np.floor(rt[rt > 11] / 10.0)
    g["cum_BUILDING_KILL_t100"] = _filter_jumps(bt, None, max_jump=3.0, window=31, max_val=11.0)
    g["cum_BUILDING_KILL_t200"] = _filter_jumps(rt, None, max_jump=3.0, window=31, max_val=11.0)
    g["cum_BUILDING_KILL_diff"] = g["cum_BUILDING_KILL_t100"] - g["cum_BUILDING_KILL_t200"]

    g["totalGold_t100"] = _clean_gold_series(g["blue_gold"]) if "blue_gold" in g.columns else 2500.0
    g["totalGold_t200"] = _clean_gold_series(g["red_gold"]) if "red_gold" in g.columns else 2500.0
    g["totalGold_diff"] = g["totalGold_t100"] - g["totalGold_t200"]

    g["totalCS_t100"] = _clean_team_cs(g["blue_team_cs"]) if "blue_team_cs" in g.columns else 0.0
    g["totalCS_t200"] = _clean_team_cs(g["red_team_cs"]) if "red_team_cs" in g.columns else 0.0
    g["cs_diff"] = g["totalCS_t100"] - g["totalCS_t200"]

    for side, tag in [("blue", "t100"), ("red", "t200")]:
        for r in ROLES:
            lvl_col = f"{side}_{r}_level"
            lvl_raw = g[lvl_col] if lvl_col in g.columns else pd.Series(1, index=g.index)
            w19 = min(19, max(1, len(g)))
            lvl_s = lvl_raw.replace(0, np.nan).rolling(w19, center=True, min_periods=1).median().ffill().bfill().fillna(1)
            g[f"{side}_{r}_level_clean"] = np.clip(np.maximum.accumulate(lvl_s), 1, 18)

        g[f"totalLevel_{tag}"] = sum(g[f"{side}_{r}_level_clean"] for r in ROLES)
        g[f"aliveCount_{tag}"] = sum((pd.to_numeric(g.get(f"{side}_{r}_hp_pct", 100.0), errors="coerce").fillna(100.0) > 5.0).astype(int) for r in ROLES)
        g[f"avgHpPct_{tag}"] = sum(pd.to_numeric(g.get(f"{side}_{r}_hp_pct", 100.0), errors="coerce").fillna(100.0) for r in ROLES) / 5.0
        g[f"avgManaPct_{tag}"] = sum(pd.to_numeric(g.get(f"{side}_{r}_mana_pct", 100.0), errors="coerce").fillna(100.0) for r in ROLES) / 5.0

        xm = np.column_stack([pd.to_numeric(g.get(f"{side}_{r}_x", np.nan), errors="coerce").values for r in ROLES])
        ym = np.column_stack([pd.to_numeric(g.get(f"{side}_{r}_y", np.nan), errors="coerce").values for r in ROLES])
        cx = np.array([np.nanmean(row) if np.any(~np.isnan(row)) else np.nan for row in xm], dtype=float)
        cy = np.array([np.nanmean(row) if np.any(~np.isnan(row)) else np.nan for row in ym], dtype=float)
        sp = np.array(
            [
                np.nanmean(np.hypot(xm[i] - cx[i], ym[i] - cy[i])) if not np.isnan(cx[i]) else np.nan
                for i in range(len(g))
            ],
            dtype=float,
        )
        default_xy = 2500.0 if side == "blue" else 12300.0
        g[f"centroidX_{tag}"] = pd.Series(cx).ffill().bfill().fillna(default_xy).values
        g[f"centroidY_{tag}"] = pd.Series(cy).ffill().bfill().fillna(default_xy).values
        g[f"spatialSpread_{tag}"] = pd.Series(sp).ffill().bfill().fillna(3000.0).values
        g[f"mapProjection_{tag}"] = (g[f"centroidX_{tag}"] + g[f"centroidY_{tag}"]) / (2.0 * 14820.0)

    g["level_diff"] = g["totalLevel_t100"] - g["totalLevel_t200"]
    g["alive_diff"] = g["aliveCount_t100"] - g["aliveCount_t200"]
    g["hp_pct_diff"] = g["avgHpPct_t100"] - g["avgHpPct_t200"]
    g["mana_pct_diff"] = g["avgManaPct_t100"] - g["avgManaPct_t200"]
    g["map_control_diff"] = (g["mapProjection_t100"] + g["mapProjection_t200"]) / 2.0 - 0.5
    return g
