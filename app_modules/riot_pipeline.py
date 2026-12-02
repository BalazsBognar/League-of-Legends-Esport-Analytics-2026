"""Riot Match-v5 scraper reusing the user's exact notebook pipeline and converting to ML features."""
import json
import os
from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd
import requests

from app_modules.win_prob_engine import ROLES, load_item_costs

REGION_PREFIX_MAP = {
    "EUN1": "europe",
    "EUW1": "europe",
    "TR1": "europe",
    "RU": "europe",
    "ME1": "europe",
    "KR": "asia",
    "JP1": "asia",
    "NA1": "americas",
    "BR1": "americas",
    "LA1": "americas",
    "LA2": "americas",
    "OC1": "sea",
    "PH2": "sea",
    "SG2": "sea",
    "TH2": "sea",
    "TW2": "sea",
    "VN2": "sea",
}


def infer_region_from_match_id(match_id: str) -> str:
    """Map Riot Match ID platform prefix (e.g. EUN1_...) to regional routing host."""
    prefix = str(match_id).strip().upper().split("_")[0]
    return REGION_PREFIX_MAP.get(prefix, "europe")


def load_scraping_pipeline_functions(nb_path: str = "Scraping and Preparations.ipynb") -> dict:
    """Compile the user's exact scraping/processing functions from Cells 2, 12, and 14."""
    with open(nb_path, encoding="utf-8") as f:
        nb = json.load(f)

    ns = {}
    cell2_src = "".join(nb["cells"][2]["source"]).replace("print(api_key)", "")
    exec(cell2_src, ns)
    exec("".join(nb["cells"][12]["source"]), ns)
    exec("".join(nb["cells"][14]["source"]), ns)
    return {
        "get_match_data_from_id": ns["get_match_data_from_id"],
        "get_match_timeline": ns["get_match_timeline"],
        "process_match_to_df": ns["process_match_to_df"],
        "process_timeline_to_frames_full": ns["process_timeline_to_frames_full"],
        "process_timeline_events_full": ns["process_timeline_events_full"],
    }


def get_champion_id_map(cache_path: str = "Data/Champions/champion_id_map.json") -> Dict[int, str]:
    """Load or fetch Riot Data Dragon championId -> canonical ChampionName mapping."""
    if os.path.exists(cache_path):
        with open(cache_path, encoding="utf-8") as f:
            raw = json.load(f)
        return {int(k): v for k, v in raw.items()}

    try:
        r = requests.get("https://ddragon.leagueoflegends.com/cdn/14.20.1/data/en_US/champion.json", timeout=10)
        if r.status_code == 200:
            data = r.json().get("data", {})
            mapping = {int(v["key"]): str(v["id"]) for v in data.values()}
            os.makedirs(os.path.dirname(cache_path), exist_ok=True)
            with open(cache_path, "w", encoding="utf-8") as f:
                json.dump({str(k): v for k, v in sorted(mapping.items())}, f, indent=2)
            return mapping
    except Exception:
        pass
    return {}


def fetch_riot_match_dfs(
    match_id: str,
    api_key: str,
    region: Optional[str] = None,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Fetch Match-v5 data & timeline using the user's notebook pipeline (no JSON files written)."""
    mid = str(match_id).strip()
    reg = region or infer_region_from_match_id(mid)
    fns = load_scraping_pipeline_functions()

    m_data = fns["get_match_data_from_id"](match_id=mid, region=reg, api_key=api_key)
    if not m_data:
        raise RuntimeError(f"Failed to fetch match details for '{mid}' (region={reg}). Check Match ID & API Key.")

    t_data = fns["get_match_timeline"](match_id=mid, region=reg, api_key=api_key)
    if not t_data or "info" not in t_data:
        raise RuntimeError(f"Failed to fetch match timeline for '{mid}' (region={reg}).")

    m_df = fns["process_match_to_df"](m_data)
    f_df = fns["process_timeline_to_frames_full"](t_data)
    e_df = fns["process_timeline_events_full"](t_data)
    return m_df, f_df, e_df


def _assign_team_roles(team_df: pd.DataFrame) -> Dict[str, int]:
    """Heuristically map 5 team participantIds (from process_match_to_df) to top/jungle/mid/adc/support."""
    ordered = team_df.sort_values("participantId").reset_index(drop=True)
    pids = ordered["participantId"].astype(int).tolist()
    if len(pids) != 5:
        return {r: pids[i] for i, r in enumerate(ROLES) if i < len(pids)}

    # Check if lane column already uniquely identifies JUNGLE/TOP/MIDDLE/BOTTOM
    assigned = {}
    used = set()

    # Jungle usually has highest neutralMinionsKilled
    jg_row = ordered.loc[ordered["neutralMinionsKilled"].fillna(0).idxmax()]
    assigned["jungle"] = int(jg_row["participantId"])
    used.add(assigned["jungle"])

    rem = ordered[~ordered["participantId"].isin(used)].copy()
    # Support usually has lowest CS proxy (lowest goldEarned or highest visionScore)
    sup_scores = rem["visionScore"].fillna(0) - 0.002 * rem["goldEarned"].fillna(0)
    sup_pid = int(rem.loc[sup_scores.idxmax(), "participantId"])
    assigned["support"] = sup_pid
    used.add(sup_pid)

    rem = ordered[~ordered["participantId"].isin(used)].copy()
    # Map remaining TOP / MIDDLE / BOTTOM preserving participantId fallback order
    for lane_key, role_key in [("TOP", "top"), ("MIDDLE", "mid"), ("BOTTOM", "adc")]:
        cand = rem[rem["lane"] == lane_key]
        if not cand.empty:
            pid = int(cand.iloc[0]["participantId"])
            assigned[role_key] = pid
            used.add(pid)
            rem = rem[rem["participantId"] != pid]

    leftover_pids = [p for p in pids if p not in used]
    for r in ROLES:
        if r not in assigned and leftover_pids:
            assigned[r] = leftover_pids.pop(0)
    return assigned


def riot_dfs_to_ml_1hz(
    m_df: pd.DataFrame,
    f_df: pd.DataFrame,
    e_df: pd.DataFrame,
    champ_id_map: Optional[Dict[int, str]] = None,
    item_costs: Optional[Dict[int, int]] = None,
) -> Tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Convert Riot Match-v5 DataFrames into a 1 Hz 37-feature + 10-champion DataFrame + summary."""
    if champ_id_map is None:
        champ_id_map = get_champion_id_map()
    if item_costs is None:
        item_costs = load_item_costs()

    mid = str(m_df["matchId"].iloc[0])
    duration_sec = int(round(float(m_df["gameDuration"].iloc[0])))
    duration_sec = max(duration_sec, int(round(f_df["timestamp"].max() / 1000.0)))

    blue_df = m_df[m_df["teamId"] == 100].copy()
    red_df = m_df[m_df["teamId"] == 200].copy()
    blue_roles = _assign_team_roles(blue_df)
    red_roles = _assign_team_roles(red_df)

    role_champs = {"blue": {}, "red": {}}
    for side, rdf, rmap in [("blue", blue_df, blue_roles), ("red", red_df, red_roles)]:
        for r, pid in rmap.items():
            cid = int(rdf.loc[rdf["participantId"] == pid, "championId"].iloc[0])
            role_champs[side][r] = champ_id_map.get(cid, f"Champ_{cid}")

    target_win = int(bool(blue_df["win"].iloc[0])) if not blue_df.empty else 0

    # Build 1-second time grid
    secs = np.arange(0, duration_sec + 1, dtype=float)
    df_1s = pd.DataFrame({"match_id": mid, "game_sec": secs, "minute": (secs // 60).astype(int)})
    df_1s["target_win_t100"] = target_win

    for side in ["blue", "red"]:
        for r in ROLES:
            df_1s[f"{side}_{r}_champ"] = role_champs[side].get(r, "Unknown")

    # Frame-level interpolation from 60s Riot timeline frames to 1s
    f = f_df.sort_values(["timestamp", "participantId"]).copy()
    f["sec"] = f["timestamp"].astype(float) / 1000.0
    f["cs"] = f["minionsKilled"].fillna(0) + f["jungleMinionsKilled"].fillna(0)
    f["hp_pct"] = np.where(f["stat_healthMax"] > 0, (f["stat_health"] / f["stat_healthMax"]) * 100.0, 0.0)
    f["mana_pct"] = np.where(f["stat_powerMax"] > 0, (f["stat_power"] / f["stat_powerMax"]) * 100.0, 100.0)

    # Track per-player x/y onto 1s grid
    for side, rmap in [("blue", blue_roles), ("red", red_roles)]:
        for r, pid in rmap.items():
            pf = f[f["participantId"] == pid].sort_values("sec")
            if pf.empty:
                df_1s[f"{side}_{r}_x"] = 7410.0
                df_1s[f"{side}_{r}_y"] = 7410.0
            else:
                df_1s[f"{side}_{r}_x"] = np.interp(secs, pf["sec"].values, pf["positionX"].ffill().bfill().fillna(7410.0).values)
                df_1s[f"{side}_{r}_y"] = np.interp(secs, pf["sec"].values, pf["positionY"].ffill().bfill().fillna(7410.0).values)

    team_rows = []
    for ts, grp in f.groupby("sec"):
        b = grp[grp["participantId"] <= 5]
        r = grp[grp["participantId"] >= 6]
        bcx, bcy = b["positionX"].mean(), b["positionY"].mean()
        rcx, rcy = r["positionX"].mean(), r["positionY"].mean()
        bsp = np.hypot(b["positionX"] - bcx, b["positionY"] - bcy).mean()
        rsp = np.hypot(r["positionX"] - rcx, r["positionY"] - rcy).mean()
        team_rows.append(
            {
                "sec": float(ts),
                "totalGold_t100": float(b["totalGold"].sum()),
                "totalGold_t200": float(r["totalGold"].sum()),
                "totalCS_t100": float(b["cs"].sum()),
                "totalCS_t200": float(r["cs"].sum()),
                "totalLevel_t100": float(b["level"].sum()),
                "totalLevel_t200": float(r["level"].sum()),
                "aliveCount_t100": float((b["hp_pct"] > 5.0).sum()),
                "aliveCount_t200": float((r["hp_pct"] > 5.0).sum()),
                "avgHpPct_t100": float(b["hp_pct"].mean()),
                "avgHpPct_t200": float(r["hp_pct"].mean()),
                "avgManaPct_t100": float(b["mana_pct"].mean()),
                "avgManaPct_t200": float(r["mana_pct"].mean()),
                "centroidX_t100": float(bcx),
                "centroidY_t100": float(bcy),
                "spatialSpread_t100": float(bsp),
                "centroidX_t200": float(rcx),
                "centroidY_t200": float(rcy),
                "spatialSpread_t200": float(rsp),
            }
        )
    tf = pd.DataFrame(team_rows).sort_values("sec")
    for col in [c for c in tf.columns if c != "sec"]:
        if col.startswith(("aliveCount", "totalLevel")):
            # Step-wise (backward fill) or linear interp rounded
            idx_pos = np.clip(np.searchsorted(tf["sec"].values, secs, side="right") - 1, 0, len(tf) - 1)
            df_1s[col] = tf[col].values[idx_pos]
        else:
            df_1s[col] = np.interp(secs, tf["sec"].values, tf[col].values)

    df_1s["totalGold_diff"] = df_1s["totalGold_t100"] - df_1s["totalGold_t200"]
    df_1s["cs_diff"] = df_1s["totalCS_t100"] - df_1s["totalCS_t200"]
    df_1s["level_diff"] = df_1s["totalLevel_t100"] - df_1s["totalLevel_t200"]
    df_1s["alive_diff"] = df_1s["aliveCount_t100"] - df_1s["aliveCount_t200"]
    df_1s["hp_pct_diff"] = df_1s["avgHpPct_t100"] - df_1s["avgHpPct_t200"]
    df_1s["mana_pct_diff"] = df_1s["avgManaPct_t100"] - df_1s["avgManaPct_t200"]
    df_1s["mapProjection_t100"] = (df_1s["centroidX_t100"] + df_1s["centroidY_t100"]) / (2.0 * 14820.0)
    df_1s["mapProjection_t200"] = (df_1s["centroidX_t200"] + df_1s["centroidY_t200"]) / (2.0 * 14820.0)
    df_1s["map_control_diff"] = (df_1s["mapProjection_t100"] + df_1s["mapProjection_t200"]) / 2.0 - 0.5

    # Exact event-driven cumulative counts & inventory gold on 1-second grid
    ev = e_df.copy()
    ev["ev_sec"] = pd.to_numeric(ev["timestamp"], errors="coerce").fillna(0) / 1000.0
    ev_type = ev["type"].fillna("").astype(str).values
    ev_sec = ev["ev_sec"].values
    killer_id = pd.to_numeric(ev.get("killerId", pd.Series(np.nan, index=ev.index)), errors="coerce").fillna(-1).values
    team_id = pd.to_numeric(ev.get("teamId", pd.Series(np.nan, index=ev.index)), errors="coerce").fillna(-1).values
    part_id = pd.to_numeric(ev.get("participantId", pd.Series(np.nan, index=ev.index)), errors="coerce").fillna(-1).values
    item_id = pd.to_numeric(ev.get("itemId", pd.Series(np.nan, index=ev.index)), errors="coerce").fillna(-1).astype(int).values
    b_type = ev.get("buildingType", pd.Series("", index=ev.index)).fillna("").astype(str).values
    m_type = ev.get("monsterType", pd.Series("", index=ev.index)).fillna("").astype(str).values
    killer_team = pd.to_numeric(ev.get("killerTeamId", pd.Series(np.nan, index=ev.index)), errors="coerce").fillna(-1).values

    def cum_count(mask):
        return np.searchsorted(np.sort(ev_sec[mask]), secs, side="right").astype(float)

    df_1s["cum_CHAMPION_KILL_t100"] = cum_count((ev_type == "CHAMPION_KILL") & (killer_id >= 1) & (killer_id <= 5))
    df_1s["cum_CHAMPION_KILL_t200"] = cum_count((ev_type == "CHAMPION_KILL") & (killer_id >= 6) & (killer_id <= 10))
    df_1s["cum_CHAMPION_KILL_diff"] = df_1s["cum_CHAMPION_KILL_t100"] - df_1s["cum_CHAMPION_KILL_t200"]

    df_1s["cum_BUILDING_KILL_t100"] = cum_count((ev_type == "BUILDING_KILL") & (b_type == "TOWER_BUILDING") & (team_id == 200))
    df_1s["cum_BUILDING_KILL_t200"] = cum_count((ev_type == "BUILDING_KILL") & (b_type == "TOWER_BUILDING") & (team_id == 100))
    df_1s["cum_BUILDING_KILL_diff"] = df_1s["cum_BUILDING_KILL_t100"] - df_1s["cum_BUILDING_KILL_t200"]

    is_b = (killer_team == 100) | ((killer_id >= 1) & (killer_id <= 5))
    is_r = (killer_team == 200) | ((killer_id >= 6) & (killer_id <= 10))
    df_1s["api_dragons_t100"] = cum_count((ev_type == "ELITE_MONSTER_KILL") & (m_type == "DRAGON") & is_b)
    df_1s["api_dragons_t200"] = cum_count((ev_type == "ELITE_MONSTER_KILL") & (m_type == "DRAGON") & is_r)
    df_1s["api_barons_t100"] = cum_count((ev_type == "ELITE_MONSTER_KILL") & (m_type == "BARON_NASHOR") & is_b)
    df_1s["api_barons_t200"] = cum_count((ev_type == "ELITE_MONSTER_KILL") & (m_type == "BARON_NASHOR") & is_r)

    # Reconstruct net inventory gold & completed items from timeline item events
    inv_gold_b = np.zeros(len(secs), dtype=float)
    inv_gold_r = np.zeros(len(secs), dtype=float)
    comp_b = np.zeros(len(secs), dtype=float)
    comp_r = np.zeros(len(secs), dtype=float)
    item_ev_mask = np.isin(ev_type, ["ITEM_PURCHASED", "ITEM_SOLD", "ITEM_DESTROYED", "ITEM_UNDO"])
    after_id = pd.to_numeric(ev.get("afterId", pd.Series(np.nan, index=ev.index)), errors="coerce").fillna(0).astype(int).values
    before_id = pd.to_numeric(ev.get("beforeId", pd.Series(np.nan, index=ev.index)), errors="coerce").fillna(0).astype(int).values
    for idx in np.where(item_ev_mask)[0]:
        s_idx = int(np.searchsorted(secs, ev_sec[idx], side="left"))
        if s_idx >= len(secs):
            continue
        et = ev_type[idx]
        if et == "ITEM_UNDO":
            delta_gold = float(item_costs.get(int(after_id[idx]), 0)) - float(item_costs.get(int(before_id[idx]), 0))
            delta_comp = (1.0 if item_costs.get(int(after_id[idx]), 0) >= 2200 else 0.0) - (
                1.0 if item_costs.get(int(before_id[idx]), 0) >= 2200 else 0.0
            )
        else:
            cost = float(item_costs.get(int(item_id[idx]), 0))
            if cost <= 0:
                continue
            sign = 1.0 if et == "ITEM_PURCHASED" else -1.0
            delta_gold = sign * cost
            delta_comp = sign if cost >= 2200 else 0.0
        if 1 <= part_id[idx] <= 5:
            inv_gold_b[s_idx:] += delta_gold
            comp_b[s_idx:] += delta_comp
        elif 6 <= part_id[idx] <= 10:
            inv_gold_r[s_idx:] += delta_gold
            comp_r[s_idx:] += delta_comp

    df_1s["blue_inv_gold"] = np.maximum(inv_gold_b, 0.0)
    df_1s["red_inv_gold"] = np.maximum(inv_gold_r, 0.0)
    df_1s["inv_gold_diff"] = df_1s["blue_inv_gold"] - df_1s["red_inv_gold"]
    df_1s["completed_items_diff"] = comp_b - comp_r

    # Clean milestone event log for visualization
    key_events = ev[ev["type"].isin(["CHAMPION_KILL", "ELITE_MONSTER_KILL", "BUILDING_KILL"])].copy()
    key_events["min_str"] = (key_events["ev_sec"] // 60).astype(int).astype(str).str.zfill(2) + ":" + (key_events["ev_sec"] % 60).astype(int).astype(str).str.zfill(2)

    meta = {
        "match_id": mid,
        "duration_sec": duration_sec,
        "target_win_t100": target_win,
        "patch": str(m_df["PATCH"].iloc[0]) if "PATCH" in m_df.columns else "",
        "role_champs": role_champs,
        "blue_roles": blue_roles,
        "red_roles": red_roles,
    }
    return df_1s, key_events, meta


def fuse_cv_with_riot_api(
    df_cv: pd.DataFrame,
    m_df: pd.DataFrame,
    f_df: pd.DataFrame,
    e_df: pd.DataFrame,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Fuse extracted 1 Hz CV/OCR video telemetry with official Riot API frames & events
    (matching Scraping and Preparations.ipynb Cell 31) and compute CV vs API audit metrics.
    """
    cgrp = df_cv.sort_values("game_sec").copy().reset_index(drop=True)
    secs = cgrp["game_sec"].astype(float).values
    mid = str(m_df["matchId"].iloc[0])
    cgrp["match_id"] = mid

    blue_m = m_df[m_df["teamId"] == 100]
    if not blue_m.empty and "win" in blue_m.columns:
        cgrp["target_win_t100"] = int(bool(blue_m["win"].iloc[0]))

    # Event-level exact cumulative counts aligned to CV game_sec
    ae = e_df.copy()
    ev_sec = (pd.to_numeric(ae["timestamp"], errors="coerce").fillna(0) / 1000.0).values
    ev_type = ae["type"].fillna("").astype(str).values
    killer_id = pd.to_numeric(ae.get("killerId", pd.Series(np.nan, index=ae.index)), errors="coerce").fillna(-1).values
    team_id = pd.to_numeric(ae.get("teamId", pd.Series(np.nan, index=ae.index)), errors="coerce").fillna(-1).values
    b_type = ae.get("buildingType", pd.Series("", index=ae.index)).fillna("").astype(str).values
    m_type = ae.get("monsterType", pd.Series("", index=ae.index)).fillna("").astype(str).values
    killer_team = pd.to_numeric(ae.get("killerTeamId", pd.Series(np.nan, index=ae.index)), errors="coerce").fillna(-1).values

    def cum_count(mask):
        return np.searchsorted(np.sort(ev_sec[mask]), secs, side="right")

    cgrp["api_kills_t100"] = cum_count((ev_type == "CHAMPION_KILL") & (killer_id >= 1) & (killer_id <= 5))
    cgrp["api_kills_t200"] = cum_count((ev_type == "CHAMPION_KILL") & (killer_id >= 6) & (killer_id <= 10))
    cgrp["api_kills_diff"] = cgrp["api_kills_t100"] - cgrp["api_kills_t200"]

    cgrp["api_towers_t100"] = cum_count((ev_type == "BUILDING_KILL") & (b_type == "TOWER_BUILDING") & (team_id == 200))
    cgrp["api_towers_t200"] = cum_count((ev_type == "BUILDING_KILL") & (b_type == "TOWER_BUILDING") & (team_id == 100))
    cgrp["api_towers_diff"] = cgrp["api_towers_t100"] - cgrp["api_towers_t200"]

    is_b = (killer_team == 100) | ((killer_id >= 1) & (killer_id <= 5))
    is_r = (killer_team == 200) | ((killer_id >= 6) & (killer_id <= 10))
    cgrp["api_dragons_t100"] = cum_count((ev_type == "ELITE_MONSTER_KILL") & (m_type == "DRAGON") & is_b)
    cgrp["api_dragons_t200"] = cum_count((ev_type == "ELITE_MONSTER_KILL") & (m_type == "DRAGON") & is_r)
    cgrp["api_dragons_diff"] = cgrp["api_dragons_t100"] - cgrp["api_dragons_t200"]

    cgrp["api_barons_t100"] = cum_count((ev_type == "ELITE_MONSTER_KILL") & (m_type == "BARON_NASHOR") & is_b)
    cgrp["api_barons_t200"] = cum_count((ev_type == "ELITE_MONSTER_KILL") & (m_type == "BARON_NASHOR") & is_r)
    cgrp["api_barons_diff"] = cgrp["api_barons_t100"] - cgrp["api_barons_t200"]
    cgrp["api_grubs_diff"] = cum_count((ev_type == "ELITE_MONSTER_KILL") & (m_type == "HORDE") & is_b) - cum_count((ev_type == "ELITE_MONSTER_KILL") & (m_type == "HORDE") & is_r)
    cgrp["api_heralds_diff"] = cum_count((ev_type == "ELITE_MONSTER_KILL") & (m_type == "RIFTHERALD") & is_b) - cum_count((ev_type == "ELITE_MONSTER_KILL") & (m_type == "RIFTHERALD") & is_r)

    # Frame-level Riot API alignment via merge_asof
    af = f_df.copy()
    af["cs"] = af["minionsKilled"].fillna(0) + af["jungleMinionsKilled"].fillna(0)
    af["hp_pct_api"] = np.where(af["stat_healthMax"] > 0, (af["stat_health"] / af["stat_healthMax"]) * 100.0, 0.0)
    tf_rows = []
    for (minute, ts), grp in af.groupby(["minute", "timestamp"]):
        b = grp[grp["participantId"] <= 5]
        r = grp[grp["participantId"] >= 6]
        tf_rows.append({
            "api_minute": int(minute),
            "api_frame_sec": float(ts) / 1000.0,
            "api_totalGold_t100": float(b["totalGold"].sum()),
            "api_totalGold_t200": float(r["totalGold"].sum()),
            "api_totalGold_diff": float(b["totalGold"].sum() - r["totalGold"].sum()),
            "api_xp_diff": float(b["xp"].sum() - r["xp"].sum()),
            "api_cs_t100": float(b["cs"].sum()),
            "api_cs_t200": float(r["cs"].sum()),
            "api_level_t100": float(b["level"].sum()),
            "api_level_t200": float(r["level"].sum()),
            "api_avgHpPct_t100": float(b["hp_pct_api"].mean()),
            "api_avgHpPct_t200": float(r["hp_pct_api"].mean()),
        })
    api_tf = pd.DataFrame(tf_rows).sort_values("api_frame_sec")
    fused = pd.merge_asof(cgrp, api_tf, left_on="game_sec", right_on="api_frame_sec", direction="backward")

    # Also add linearly interpolated Riot API curves so short clips (<2 min) have non-constant reference trajectories
    t_grid = api_tf["api_frame_sec"].values
    for interp_col in [
        "api_totalGold_t100",
        "api_totalGold_t200",
        "api_totalGold_diff",
        "api_cs_t100",
        "api_cs_t200",
        "api_level_t100",
        "api_level_t200",
    ]:
        if len(t_grid) >= 2 and interp_col in api_tf.columns:
            fused[f"{interp_col}_interp"] = np.interp(secs, t_grid, api_tf[interp_col].values)
        else:
            fused[f"{interp_col}_interp"] = fused[interp_col]

    # Audit snapshot comparisons: use exact 60s minute ticks when >=3 ticks fall in clip, else all 1s interpolated frames
    snap_df = pd.merge_asof(
        api_tf[api_tf["api_frame_sec"] >= float(cgrp["game_sec"].min()) - 2.0],
        cgrp,
        left_on="api_frame_sec",
        right_on="game_sec",
        direction="nearest",
        tolerance=3.0,
    ).dropna(subset=["game_sec"])

    use_exact_ticks = len(snap_df) >= 3
    eval_df = snap_df if use_exact_ticks else fused

    metric_specs = [
        ("Blue Gold", "totalGold_t100", "api_totalGold_t100" if use_exact_ticks else "api_totalGold_t100_interp"),
        ("Red Gold", "totalGold_t200", "api_totalGold_t200" if use_exact_ticks else "api_totalGold_t200_interp"),
        ("Gold Diff", "totalGold_diff", "api_totalGold_diff" if use_exact_ticks else "api_totalGold_diff_interp"),
        ("Blue Kills", "cum_CHAMPION_KILL_t100", "api_kills_t100"),
        ("Red Kills", "cum_CHAMPION_KILL_t200", "api_kills_t200"),
        ("Blue CS", "totalCS_t100", "api_cs_t100" if use_exact_ticks else "api_cs_t100_interp"),
        ("Red CS", "totalCS_t200", "api_cs_t200" if use_exact_ticks else "api_cs_t200_interp"),
        ("Blue Level Sum", "totalLevel_t100", "api_level_t100" if use_exact_ticks else "api_level_t100_interp"),
        ("Red Level Sum", "totalLevel_t200", "api_level_t200" if use_exact_ticks else "api_level_t200_interp"),
    ]

    audit_rows = []
    for lbl, cv_c, api_c in metric_specs:
        if not eval_df.empty and cv_c in eval_df.columns and api_c in eval_df.columns:
            s_cv = pd.to_numeric(eval_df[cv_c], errors="coerce")
            s_api = pd.to_numeric(eval_df[api_c], errors="coerce")
            valid = s_cv.notna() & s_api.notna()
            if valid.sum() == 0:
                continue
            d = (s_cv[valid] - s_api[valid]).abs()
            if valid.sum() >= 2 and s_cv[valid].std() > 1e-9 and s_api[valid].std() > 1e-9:
                corr_str = f"{float(s_cv[valid].corr(s_api[valid])):.4f}"
            else:
                corr_str = "Const (no change)"
            audit_rows.append({
                "Metric": lbl,
                "Points": int(valid.sum()),
                "Mode": "60s Ticks" if use_exact_ticks else "1s Interp",
                "MAE": round(float(d.mean()), 2),
                "Pearson_r": corr_str,
            })
    return fused, pd.DataFrame(audit_rows)
