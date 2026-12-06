from __future__ import annotations

import json
import math
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from .fetcher import MACRO_SPECS, SNAPSHOT_DIR


def _round_price(val: Any) -> Optional[float]:
    if val is None or (isinstance(val, float) and math.isnan(val)):
        return None
    v = float(val)
    if v >= 1000:
        return round(v, 1)
    return round(v, 2)


def _round_num(val: Any, digits: int = 2) -> Optional[float]:
    if val is None or (isinstance(val, float) and math.isnan(val)):
        return None
    return round(float(val), digits)


def _fmt_price(val: float) -> str:
    if abs(val - round(val)) < 0.05:
        return f"{int(round(val)):,}円"
    return f"{val:,.1f}円"


def _fmt_oku(yen: float) -> str:
    oku = yen / 1e8
    if oku >= 100:
        return f"{oku:,.0f}億円"
    if oku >= 10:
        return f"{oku:,.1f}億円"
    return f"{oku:,.2f}億円"


def _nearest_round_levels(price: float) -> Tuple[float, float]:
    """株価帯に応じた自然なキリ番（心理的節目）の上下を返す。"""
    if price < 500:
        step = 50.0
    elif price < 1500:
        step = 100.0
    elif price < 4000:
        step = 250.0
    elif price < 10000:
        step = 500.0
    else:
        step = 1000.0
    lower = math.floor(price / step) * step
    if abs(price - lower) / max(price, 1) < 0.004:
        lower -= step
    upper = math.ceil(price / step) * step
    if abs(upper - price) / max(price, 1) < 0.004:
        upper += step
    return lower, upper


def _add_common_technicals(df: pd.DataFrame) -> pd.DataFrame:
    """ボリンジャーバンド(20, ddof=0)・RSI(14, Wilder法)・MACD(12,26,9)を付加する。"""
    out = df.copy()
    close = out["Close"]

    # ボリンジャーバンド（証券会社・TradingView準拠の母標準偏差 ddof=0）
    bb_mid = close.rolling(20).mean()
    bb_std = close.rolling(20).std(ddof=0)
    out["BB_MID"] = bb_mid
    out["BB_U1"] = bb_mid + bb_std
    out["BB_L1"] = bb_mid - bb_std
    out["BB_U2"] = bb_mid + 2.0 * bb_std
    out["BB_L2"] = bb_mid - 2.0 * bb_std
    out["BB_WIDTH_PCT"] = np.where(bb_mid > 0, (out["BB_U2"] - out["BB_L2"]) / bb_mid * 100.0, np.nan)
    denom = out["BB_U2"] - out["BB_L2"]
    out["BB_PCT_B"] = np.where(denom > 0, (close - out["BB_L2"]) / denom, np.nan)

    # RSI(14) Wilder平滑化（RMA準拠）
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = (-delta).clip(lower=0.0)
    avg_gain = gain.ewm(alpha=1.0 / 14.0, min_periods=14, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1.0 / 14.0, min_periods=14, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    rsi = 100.0 - (100.0 / (1.0 + rs))
    rsi = np.where((avg_loss == 0.0) & (avg_gain > 0.0), 100.0, rsi)
    rsi = np.where((avg_loss == 0.0) & (avg_gain == 0.0), 50.0, rsi)
    out["RSI14"] = pd.Series(rsi, index=out.index)

    # MACD(12, 26, 9)
    ema12 = close.ewm(span=12, adjust=False).mean()
    ema26 = close.ewm(span=26, adjust=False).mean()
    macd = ema12 - ema26
    macd_sig = macd.ewm(span=9, adjust=False).mean()
    out["MACD"] = macd
    out["MACD_SIGNAL"] = macd_sig
    out["MACD_HIST"] = macd - macd_sig
    return out


def _reconcile_intraday_with_daily(
    intraday_df: pd.DataFrame,
    trade_date: str,
    daily_o: float,
    daily_h: float,
    daily_l: float,
    daily_c: float,
    daily_v: float,
) -> pd.DataFrame:
    """
    Yahoo Finance無料フィード特有の東証9:00〜9:04寄り付き欠損・15:30大引け欠損を、
    東証公式の日足四本値（始値・高値・安値・終値・総出来高）と100%整合するよう補完する。
    補完したバーには Estimated=True フラグを付与して画面上でも明示する。
    """
    if intraday_df is None or intraday_df.empty:
        return pd.DataFrame()

    df = intraday_df.copy()
    if "Estimated" not in df.columns:
        df["Estimated"] = False
    date_mask = df.index.strftime("%Y-%m-%d") == trade_date
    day_df = df.loc[date_mask].copy()
    if day_df.empty:
        return df

    other_df = df.loc[~date_mask].copy()
    tz = day_df.index.tz

    # 1) 出来高0かつ4本同値の不完全な先頭(09:00〜09:04) / 末尾(15:30)ダミーバーを一旦分離
    real_bars = day_df.copy()
    ts_open = pd.Timestamp(f"{trade_date} 09:00:00", tz=tz)
    ts_close = pd.Timestamp(f"{trade_date} 15:30:00", tz=tz)

    # 先頭の出来高0ダミー(09:00〜09:04の横線)は補完対象として取り除く
    while len(real_bars) > 1:
        r0 = real_bars.iloc[0]
        hm0 = real_bars.index[0].strftime("%H:%M")
        is_flat_v0 = (float(r0["Volume"]) == 0.0) and (abs(float(r0["High"]) - float(r0["Low"])) < 1e-6)
        if hm0 <= "09:04" and is_flat_v0:
            real_bars = real_bars.iloc[1:]
        else:
            break

    # 末尾の15:30出来高0バーは一旦除いて後で公式終値と正確に再接続
    if len(real_bars) > 1 and real_bars.index[-1].strftime("%H:%M") == "15:30" and float(real_bars.iloc[-1]["Volume"]) == 0.0:
        real_bars = real_bars.iloc[:-1]

    if real_bars.empty:
        return df

    cur_first_hm = real_bars.index[0].strftime("%H:%M")
    cur_first_open = float(real_bars.iloc[0]["Open"])
    cur_last_hm = real_bars.index[-1].strftime("%H:%M")
    cur_last_close = float(real_bars.iloc[-1]["Close"])
    real_high = float(real_bars["High"].max())
    real_low = float(real_bars["Low"].min())
    real_vol = float(real_bars["Volume"].sum())

    need_open_bar = (cur_first_hm > "09:00") or (abs(cur_first_open - daily_o) > 0.05)
    need_close_bar = (cur_last_hm < "15:30") or (abs(cur_last_close - daily_c) > 0.05)

    missing_vol = max(0.0, float(daily_v) - real_vol)
    if need_open_bar and need_close_bar:
        open_vol = round(missing_vol * 0.6)
        close_vol = round(missing_vol * 0.4)
    elif need_open_bar:
        open_vol = round(missing_vol)
        close_vol = 0.0
    elif need_close_bar:
        open_vol = 0.0
        close_vol = round(missing_vol)
    else:
        open_vol = 0.0
        close_vol = 0.0

    added_rows = []
    if need_open_bar and ts_open not in real_bars.index:
        o_bar_o = float(daily_o)
        o_bar_c = float(cur_first_open)
        o_bar_h = max(o_bar_o, o_bar_c, float(daily_h) if daily_h > real_high else o_bar_o)
        o_bar_l = min(o_bar_o, o_bar_c, float(daily_l) if daily_l < real_low else o_bar_o)
        added_rows.append(
            (
                ts_open,
                {
                    "Open": o_bar_o,
                    "High": o_bar_h,
                    "Low": o_bar_l,
                    "Close": o_bar_c,
                    "Volume": open_vol,
                    "Estimated": True,
                },
            )
        )
        real_high = max(real_high, o_bar_h)
        real_low = min(real_low, o_bar_l)
    elif need_open_bar and ts_open in real_bars.index:
        # 既に09:00があるが始値がズレている場合は始値・高値・安値を公式値へ整合
        real_bars.loc[ts_open, "Open"] = float(daily_o)
        real_bars.loc[ts_open, "High"] = max(float(real_bars.loc[ts_open, "High"]), float(daily_o), float(daily_h) if daily_h > real_high else float(daily_o))
        real_bars.loc[ts_open, "Low"] = min(float(real_bars.loc[ts_open, "Low"]), float(daily_o), float(daily_l) if daily_l < real_low else float(daily_o))
        real_bars.loc[ts_open, "Volume"] = float(real_bars.loc[ts_open, "Volume"]) + open_vol
        real_bars.loc[ts_open, "Estimated"] = True
        real_high = max(real_high, float(real_bars.loc[ts_open, "High"]))
        real_low = min(real_low, float(real_bars.loc[ts_open, "Low"]))

    if need_close_bar and ts_close not in real_bars.index:
        c_bar_o = float(cur_last_close)
        c_bar_c = float(daily_c)
        c_bar_h = max(c_bar_o, c_bar_c, float(daily_h) if daily_h > real_high else c_bar_c)
        c_bar_l = min(c_bar_o, c_bar_c, float(daily_l) if daily_l < real_low else c_bar_c)
        added_rows.append(
            (
                ts_close,
                {
                    "Open": c_bar_o,
                    "High": c_bar_h,
                    "Low": c_bar_l,
                    "Close": c_bar_c,
                    "Volume": close_vol,
                    "Estimated": True,
                },
            )
        )
    elif need_close_bar and ts_close in real_bars.index:
        real_bars.loc[ts_close, "Close"] = float(daily_c)
        real_bars.loc[ts_close, "High"] = max(float(real_bars.loc[ts_close, "High"]), float(daily_c))
        real_bars.loc[ts_close, "Low"] = min(float(real_bars.loc[ts_close, "Low"]), float(daily_c))
        real_bars.loc[ts_close, "Volume"] = float(real_bars.loc[ts_close, "Volume"]) + close_vol
        real_bars.loc[ts_close, "Estimated"] = True

    if added_rows:
        add_df = pd.DataFrame([r[1] for r in added_rows], index=pd.DatetimeIndex([r[0] for r in added_rows]))
        rebuilt_day = pd.concat([real_bars, add_df])
    else:
        rebuilt_day = real_bars
    rebuilt_day = rebuilt_day[~rebuilt_day.index.duplicated(keep="last")].sort_index()

    merged = pd.concat([other_df, rebuilt_day])
    merged = merged[~merged.index.duplicated(keep="last")].sort_index()
    merged["Estimated"] = merged["Estimated"].fillna(False).astype(bool)
    return merged


def _calc_intraday_indicators(intraday_df: pd.DataFrame) -> pd.DataFrame:
    """複数日連結のまま5分足/1分足のMA・BB(20)・RSI(14)・MACDと、日別リセットVWAPを計算する。"""
    if intraday_df is None or intraday_df.empty:
        return pd.DataFrame()
    df = _add_common_technicals(intraday_df)
    df["MA5"] = df["Close"].rolling(5).mean()
    df["MA25"] = df["Close"].rolling(25).mean()
    df["MA75"] = df["Close"].rolling(75).mean()
    df["date_str"] = df.index.strftime("%Y-%m-%d")
    tp = (df["High"] + df["Low"] + df["Close"]) / 3.0
    df["tp_vol"] = tp * df["Volume"]
    df["cum_tp_vol"] = df.groupby("date_str")["tp_vol"].cumsum()
    df["cum_vol"] = df.groupby("date_str")["Volume"].cumsum()
    df["VWAP"] = np.where(df["cum_vol"] > 0, df["cum_tp_vol"] / df["cum_vol"], tp)
    return df


def _analyze_intraday_story(today_5m: pd.DataFrame, prev_close: float) -> Dict[str, Any]:
    """5分足から前場・後場の流れ、VWAP攻防、5分足BB×VWAPの組み合わせを読み取る。"""
    if today_5m is None or today_5m.empty:
        return {"available": False}

    high_idx = today_5m["High"].idxmax()
    low_idx = today_5m["Low"].idxmin()
    high_time = high_idx.strftime("%H:%M")
    low_time = low_idx.strftime("%H:%M")
    high_val = float(today_5m.loc[high_idx, "High"])
    low_val = float(today_5m.loc[low_idx, "Low"])

    vwap_last = float(today_5m["VWAP"].iloc[-1])
    close_last = float(today_5m["Close"].iloc[-1])
    open_first = float(today_5m["Open"].iloc[0])

    above_vwap_ratio = float((today_5m["Close"] >= today_5m["VWAP"]).mean()) * 100.0
    vwap_diff_pct = ((close_last - vwap_last) / vwap_last * 100.0) if vwap_last > 0 else 0.0

    was_below_vwap = bool((today_5m["Low"] < today_5m["VWAP"] * 0.998).any())
    was_above_vwap = bool((today_5m["High"] > today_5m["VWAP"] * 1.002).any())
    vwap_reclaim = was_below_vwap and close_last > vwap_last * 1.002
    vwap_breakdown = was_above_vwap and close_last < vwap_last * 0.998

    peak_vol_idx = today_5m["Volume"].idxmax()
    peak_vol_time = peak_vol_idx.strftime("%H:%M")
    peak_vol_price = float(today_5m.loc[peak_vol_idx, "Close"])

    tp = (today_5m["High"] + today_5m["Low"] + today_5m["Close"]) / 3.0
    turnover_5m = float((tp * today_5m["Volume"]).sum())
    gap_pct = ((open_first - prev_close) / prev_close * 100.0) if prev_close > 0 else 0.0

    # 5分足BB × VWAP 組み合わせ分析（寄り付きギャップの最初の30分=6本を除外して誤判定防止）
    post_open = today_5m.iloc[6:] if len(today_5m) >= 10 else today_5m
    bb_valid = post_open.dropna(subset=["BB_MID", "BB_U1", "BB_U2", "BB_L1", "BB_L2"])
    upper_band_vwap_ratio = 0.0
    rubber_stretch_time: Optional[str] = None
    double_breakout_bull = False
    if not bb_valid.empty:
        strong_bars = (bb_valid["Close"] >= bb_valid["VWAP"]) & (bb_valid["Close"] >= bb_valid["BB_MID"])
        upper_band_vwap_ratio = float(strong_bars.mean()) * 100.0
        # ゴムひも伸び切り：VWAPから+2%以上乖離 かつ 5分足+2σ突破
        stretched = bb_valid[(bb_valid["High"] >= bb_valid["BB_U2"]) & ((bb_valid["High"] - bb_valid["VWAP"]) / bb_valid["VWAP"] >= 0.02)]
        if not stretched.empty:
            rubber_stretch_time = stretched["High"].idxmax().strftime("%H:%M")
        last_bb_mid = float(bb_valid["BB_MID"].iloc[-1])
        double_breakout_bull = (close_last > vwap_last) and (close_last > last_bb_mid) and vwap_reclaim

    return {
        "available": True,
        "high_time": high_time,
        "low_time": low_time,
        "high_first": high_idx < low_idx,
        "high_val": high_val,
        "low_val": low_val,
        "vwap": vwap_last,
        "vwap_diff_pct": vwap_diff_pct,
        "above_vwap_ratio": above_vwap_ratio,
        "vwap_reclaim": vwap_reclaim,
        "vwap_breakdown": vwap_breakdown,
        "peak_vol_time": peak_vol_time,
        "peak_vol_price": peak_vol_price,
        "turnover_5m": turnover_5m,
        "gap_pct": gap_pct,
        "upper_band_vwap_ratio": round(upper_band_vwap_ratio, 1),
        "rubber_stretch_time": rubber_stretch_time,
        "double_breakout_bull": double_breakout_bull,
    }


def _describe_single_candle(o: float, h: float, l: float, c: float) -> Tuple[str, str]:
    """1本のローソク足の形を短い名称とやさしい説明に言い換える。"""
    full = max(h - l, 1e-6)
    body = abs(c - o)
    body_r = body / full
    up_r = (h - max(o, c)) / full
    low_r = (min(o, c) - l) / full
    is_bull = c > o
    is_bear = c < o

    if low_r >= 0.45 and up_r <= 0.28:
        return ("下ヒゲの長い足", "安く売られた場面を下から買い戻した『下ヒゲ』が出ています")
    if up_r >= 0.45 and low_r <= 0.28:
        return ("上ヒゲの長い足", "高値で売りに押し戻された『上ヒゲ』が出ています")
    if is_bull and body_r >= 0.65:
        return ("強い陽線", "ヒゲの少ない力強い『陽線』で買いが優勢です")
    if is_bear and body_r >= 0.65:
        return ("強い陰線", "売り手に押し込まれた『陰線』で下げの勢いが強めです")
    if body_r <= 0.2:
        return ("十字線・コマ足", "買いと売りが拮抗した『迷い足』で転換の合図になりやすい形です")
    if is_bull:
        return ("陽線", "買いがやや勝った『陽線』です")
    if is_bear:
        return ("陰線", "売りがやや勝った『陰線』です")
    return ("同値足", "始値と終値が並んだ静かな足です")


def _build_intraday_timeline(today_5m: pd.DataFrame, prev_close: float) -> List[Dict[str, Any]]:
    """
    5分足を時系列で追い、『①寄り付き→②安値(下ヒゲ)→③VWAP転換→④高値(上ヒゲ)→⑤大引け』
    のようにチャート上のピンと連動する実況ストーリーを4〜5ステップで自動生成する。
    """
    if today_5m is None or len(today_5m) < 4:
        return []

    n = len(today_5m)
    circ = ["①", "②", "③", "④", "⑤", "⑥"]
    candidates: List[Dict[str, Any]] = []
    used_pos: List[int] = []

    def is_too_close(pos: int, min_gap: int = 3) -> bool:
        return any(abs(pos - u) < min_gap for u in used_pos)

    def make_time(ts: pd.Timestamp) -> Tuple[int, str]:
        return int(ts.timestamp()) + 9 * 3600, ts.strftime("%H:%M")

    # 1) 寄り付き（最初の足 pos=0）
    first_ts = today_5m.index[0]
    r0 = today_5m.iloc[0]
    o0, h0, l0, c0 = float(r0["Open"]), float(r0["High"]), float(r0["Low"]), float(r0["Close"])
    gap_pct = ((o0 - prev_close) / prev_close * 100.0) if prev_close > 0 else 0.0
    cname0, cdesc0 = _describe_single_candle(o0, h0, l0, c0)
    # 最初の3本（15分）で上がったか下がったか
    early_c = float(today_5m.iloc[min(2, n - 1)]["Close"])
    early_dir = "そのまま上昇してスタート" if early_c > o0 * 1.003 else ("直後は下げに転じるスタート" if early_c < o0 * 0.997 else "もみ合いスタート")
    gap_txt = f"前日比 {gap_pct:+.1f}% の" if abs(gap_pct) >= 0.4 else "前日とほぼ同じ水準の"
    t0, tl0 = make_time(first_ts)
    candidates.append(
        {
            "pos": 0,
            "time": t0,
            "time_label": tl0,
            "price": _round_price(o0),
            "position": "belowBar" if c0 >= o0 else "aboveBar",
            "shape": "circle",
            "color": "#38bdf8",
            "short_tag": "寄り",
            "title": f"寄り付き（{tl0}・{_fmt_price(o0)}）",
            "candle_badge": cname0,
            "story": f"{gap_txt}**{_fmt_price(o0)}**で寄り付き、{early_dir}でした。最初の5分足は「{cname0}」（{cdesc0}）。",
        }
    )
    used_pos.append(0)

    # 2) 当日安値（底・下ヒゲ反発チェック）
    low_pos = int(today_5m["Low"].values.argmin())
    if 0 < low_pos < n - 1 and not is_too_close(low_pos, 2):
        ts_l = today_5m.index[low_pos]
        rl = today_5m.iloc[low_pos]
        ol, hl, ll, cl = float(rl["Open"]), float(rl["High"]), float(rl["Low"]), float(rl["Close"])
        cn_l, cd_l = _describe_single_candle(ol, hl, ll, cl)
        after_c = float(today_5m.iloc[min(low_pos + 3, n - 1)]["Close"])
        rebound_pct = (after_c - ll) / max(ll, 1e-6) * 100.0
        tl_u, tl_s = make_time(ts_l)
        if rebound_pct >= 0.6:
            story_l = f"**{tl_s}**に今日の安値**{_fmt_price(ll)}**まで下げましたが、ここで**{cn_l}**（{cd_l}）をつけて買いが入り、**上げに転じました**（直後に+{rebound_pct:.1f}%反発）。"
            tag_l = "安値反発"
        else:
            story_l = f"売りに押されて**{tl_s}**に今日の安値**{_fmt_price(ll)}**をつけました。この足は「{cn_l}」（{cd_l}）で、ここが今日の底ラインになりました。"
            tag_l = "安値"
        candidates.append(
            {
                "pos": low_pos,
                "time": tl_u,
                "time_label": tl_s,
                "price": _round_price(ll),
                "position": "belowBar",
                "shape": "arrowUp",
                "color": "#10b981",
                "short_tag": tag_l,
                "title": f"今日の安値・反発点（{tl_s}・{_fmt_price(ll)}）",
                "candle_badge": cn_l,
                "story": story_l,
            }
        )
        used_pos.append(low_pos)

    # 3) 当日高値（天井・上ヒゲ失速チェック）
    high_pos = int(today_5m["High"].values.argmax())
    if 0 < high_pos < n - 1 and not is_too_close(high_pos, 2):
        ts_h = today_5m.index[high_pos]
        rh = today_5m.iloc[high_pos]
        oh, hh, lh, ch = float(rh["Open"]), float(rh["High"]), float(rh["Low"]), float(rh["Close"])
        cn_h, cd_h = _describe_single_candle(oh, hh, lh, ch)
        after_c = float(today_5m.iloc[min(high_pos + 3, n - 1)]["Close"])
        drop_pct = (hh - after_c) / max(hh, 1e-6) * 100.0
        th_u, th_s = make_time(ts_h)
        if drop_pct >= 0.6:
            story_h = f"**{th_s}**に今日の高値**{_fmt_price(hh)}**まで買われましたが、ここで**{cn_h}**（{cd_h}）が出て利益確定の売りに押され、**下げに転じました**。"
            tag_h = "高値天井"
        else:
            story_h = f"買いが続いて**{th_s}**に今日の高値**{_fmt_price(hh)}**を更新！この足は「{cn_h}」（{cd_h}）で、買い手の勢いが最も強まった場面です。"
            tag_h = "高値"
        candidates.append(
            {
                "pos": high_pos,
                "time": th_u,
                "time_label": th_s,
                "price": _round_price(hh),
                "position": "aboveBar",
                "shape": "arrowDown",
                "color": "#f43f5e",
                "short_tag": tag_h,
                "title": f"今日の高値・攻防点（{th_s}・{_fmt_price(hh)}）",
                "candle_badge": cn_h,
                "story": story_h,
            }
        )
        used_pos.append(high_pos)

    # 4) 決定的なVWAPクロス転換点（または出来高急増・長いヒゲ足）
    vwap_event = None
    closes = today_5m["Close"].values
    vwaps = today_5m["VWAP"].values
    vols = today_5m["Volume"].values
    best_cross_vol = -1.0
    for i in range(2, n - 2):
        if is_too_close(i, 3):
            continue
        cross_up = closes[i - 1] <= vwaps[i - 1] and closes[i] > vwaps[i] * 1.001
        cross_dn = closes[i - 1] >= vwaps[i - 1] and closes[i] < vwaps[i] * 0.999
        if (cross_up or cross_dn) and vols[i] > best_cross_vol:
            best_cross_vol = float(vols[i])
            vwap_event = (i, cross_up)

    if vwap_event is not None:
        i, is_up = vwap_event
        ts_v = today_5m.index[i]
        rv = today_5m.iloc[i]
        ov, hv, lv, cv, vv = float(rv["Open"]), float(rv["High"]), float(rv["Low"]), float(rv["Close"]), float(rv["VWAP"])
        cn_v, cd_v = _describe_single_candle(ov, hv, lv, cv)
        tv_u, tv_s = make_time(ts_v)
        if is_up:
            story_v = f"**{tv_s}**に「{cn_v}」で平均コストの**VWAP（{_fmt_price(vv)}）を下から上へ突破**！ここから買い手が主導権を取り戻す展開になりました。"
            tag_v = "VWAP突破"
            pos_v, shp_v, col_v = "belowBar", "arrowUp", "#fb923c"
        else:
            story_v = f"**{tv_s}**に「{cn_v}」で平均コストの**VWAP（{_fmt_price(vv)}）を割り込み**ました。今日買った人が含み損に変わりやすく、売り優勢へ傾いた分かれ目です。"
            tag_v = "VWAP割れ"
            pos_v, shp_v, col_v = "aboveBar", "arrowDown", "#f59e0b"
        candidates.append(
            {
                "pos": i,
                "time": tv_u,
                "time_label": tv_s,
                "price": _round_price(cv),
                "position": pos_v,
                "shape": shp_v,
                "color": col_v,
                "short_tag": tag_v,
                "title": f"{tag_v}の分かれ目（{tv_s}・{_fmt_price(cv)}）",
                "candle_badge": cn_v,
                "story": story_v,
            }
        )
        used_pos.append(i)
    else:
        # VWAPクロスが無い日は出来高ピークの勝負足（最初の足を除く）
        sub_vols = vols[1 : n - 1]
        if len(sub_vols) > 0:
            pk = int(sub_vols.argmax()) + 1
            if not is_too_close(pk, 3):
                ts_p = today_5m.index[pk]
                rp = today_5m.iloc[pk]
                op, hp, lp, cp = float(rp["Open"]), float(rp["High"]), float(rp["Low"]), float(rp["Close"])
                cn_p, cd_p = _describe_single_candle(op, hp, lp, cp)
                tp_u, tp_s = make_time(ts_p)
                candidates.append(
                    {
                        "pos": pk,
                        "time": tp_u,
                        "time_label": tp_s,
                        "price": _round_price(cp),
                        "position": "belowBar" if cp >= op else "aboveBar",
                        "shape": "circle",
                        "color": "#a855f7",
                        "short_tag": "出来高増",
                        "title": f"出来高が急増した勝負足（{tp_s}・{_fmt_price(cp)}）",
                        "candle_badge": cn_p,
                        "story": f"**{tp_s}**に今日いちばん大きな出来高が集中しました。足形は「{cn_p}」（{cd_p}）で、大口の売買が交錯したポイントです。",
                    }
                )
                used_pos.append(pk)

    # 5) 大引け（最後の足）
    last_pos = n - 1
    ts_e = today_5m.index[last_pos]
    re = today_5m.iloc[last_pos]
    oe, he, le, ce, ve = float(re["Open"]), float(re["High"]), float(re["Low"]), float(re["Close"]), float(re["VWAP"])
    te_u, te_s = make_time(ts_e)
    day_vs_open = "寄り付きより高く終えた陽線" if ce > o0 * 1.002 else ("寄り付きより安く押された陰線" if ce < o0 * 0.998 else "寄り付き付近で着地した拮抗")
    vwap_pos_txt = "VWAPより上で引けて買い手優勢" if ce >= ve else "VWAPより下で引けて売り手優勢"
    candidates.append(
        {
            "pos": last_pos,
            "time": te_u,
            "time_label": te_s,
            "price": _round_price(ce),
            "position": "aboveBar" if ce >= o0 else "belowBar",
            "shape": "circle",
            "color": "#94a3b8",
            "short_tag": "引け",
            "title": f"大引け着地（{te_s}・{_fmt_price(ce)}）",
            "candle_badge": "1日の決着",
            "story": f"最終は**{_fmt_price(ce)}**で取引終了。1日を通して見ると「{day_vs_open}」となり、**{vwap_pos_txt}**で終わりました。",
        }
    )

    # 時系列（pos昇順）に並べて①②③④⑤の番号を振る
    candidates.sort(key=lambda x: x["pos"])
    timeline: List[Dict[str, Any]] = []
    for idx, ev in enumerate(candidates[:5]):
        num_sym = circ[idx]
        timeline.append(
            {
                "step": idx + 1,
                "symbol": num_sym,
                "time": ev["time"],
                "time_label": ev["time_label"],
                "price": ev["price"],
                "position": ev["position"],
                "shape": ev["shape"],
                "color": ev["color"],
                "pin_text": f"{num_sym}{ev['short_tag']}",
                "title": f"{num_sym} {ev['title']}",
                "candle_badge": ev["candle_badge"],
                "story": ev["story"],
            }
        )
    return timeline


def _build_daily_timeline(df_tail: pd.DataFrame) -> List[Dict[str, Any]]:
    """日足（直近約45営業日）の転換点ストーリー（①底→②天井→③出来高急増→④今日）を作る。"""
    if df_tail is None or len(df_tail) < 10:
        return []
    sub = df_tail.tail(45)
    n = len(sub)
    circ = ["①", "②", "③", "④"]
    events: List[Dict[str, Any]] = []
    used: List[int] = []

    low_pos = int(sub["Low"].values.argmin())
    high_pos = int(sub["High"].values.argmax())
    vol_pos = int(sub["Volume"].values[:-1].argmax()) if n > 2 else 0

    def add_ev(pos: int, tag: str, title_prefix: str, shape: str, position: str, color: str, extra: str) -> None:
        if any(abs(pos - u) < 2 for u in used):
            return
        dt = sub.index[pos]
        r = sub.iloc[pos]
        o, h, l, c = float(r["Open"]), float(r["High"]), float(r["Low"]), float(r["Close"])
        cn, cd = _describe_single_candle(o, h, l, c)
        dstr = dt.strftime("%Y-%m-%d")
        dshort = dt.strftime("%m/%d")
        events.append(
            {
                "pos": pos,
                "time": dstr,
                "time_label": dshort,
                "price": _round_price(l if position == "belowBar" else h),
                "position": position,
                "shape": shape,
                "color": color,
                "short_tag": tag,
                "title": f"{title_prefix}（{dshort}・終値{_fmt_price(c)}）",
                "candle_badge": cn,
                "story": f"**{dshort}**のローソク足は「{cn}」（{cd}）。{extra}",
            }
        )
        used.append(pos)

    if low_pos < n - 1:
        ll = float(sub.iloc[low_pos]["Low"])
        add_ev(low_pos, "直近底", "直近2ヶ月の安値", "arrowUp", "belowBar", "#10b981", f"安値**{_fmt_price(ll)}**まで売られたあと、ここが下値の目安として意識されています。")
    if high_pos < n - 1:
        hh = float(sub.iloc[high_pos]["High"])
        add_ev(high_pos, "直近高値", "直近2ヶ月の高値", "arrowDown", "aboveBar", "#f43f5e", f"高値**{_fmt_price(hh)}**をつけた天井ライン。ここを抜けるか跳ね返されるかが大きな節目です。")
    if vol_pos < n - 1:
        add_ev(vol_pos, "大商い", "出来高が最も膨らんだ日", "circle", "aboveBar", "#a855f7", "市場の注目が一気に集まって大口の売買が交錯した重要日です。")

    # 最終日（今日）
    last_dt = sub.index[-1]
    rl = sub.iloc[-1]
    ol, hl, ll, cl = float(rl["Open"]), float(rl["High"]), float(rl["Low"]), float(rl["Close"])
    cnl, cdl = _describe_single_candle(ol, hl, ll, cl)
    events.append(
        {
            "pos": n - 1,
            "time": last_dt.strftime("%Y-%m-%d"),
            "time_label": last_dt.strftime("%m/%d"),
            "price": _round_price(cl),
            "position": "aboveBar" if cl >= ol else "belowBar",
            "shape": "circle",
            "color": "#38bdf8",
            "short_tag": "今日",
            "title": f"今日の足（{last_dt.strftime('%m/%d')}・終値{_fmt_price(cl)}）",
            "candle_badge": cnl,
            "story": f"今日は「{cnl}」（{cdl}）で引けました。上の5分足タブに切り替えると、この1本の中身を5分刻みで詳しく追えます。",
        }
    )

    events.sort(key=lambda x: x["pos"])
    out: List[Dict[str, Any]] = []
    for idx, ev in enumerate(events[:4]):
        sym = circ[idx]
        out.append(
            {
                "step": idx + 1,
                "symbol": sym,
                "time": ev["time"],
                "time_label": ev["time_label"],
                "price": ev["price"],
                "position": ev["position"],
                "shape": ev["shape"],
                "color": ev["color"],
                "pin_text": f"{sym}{ev['short_tag']}",
                "title": f"{sym} {ev['title']}",
                "candle_badge": ev["candle_badge"],
                "story": ev["story"],
            }
        )
    return out


def _detect_signals_and_technicals(
    df: pd.DataFrame,
    vol_ratio: float,
    range_pct: float,
    intraday: Dict[str, Any],
) -> Tuple[List[Dict[str, str]], Dict[str, Any]]:
    """ローソク足パターン＋BB・RSI・MACDの高度テクニカルサインを判定する。"""
    last = df.iloc[-1]
    prev = df.iloc[-2]
    o, h, l, c = float(last["Open"]), float(last["High"]), float(last["Low"]), float(last["Close"])
    prev_o, prev_c = float(prev["Open"]), float(prev["Close"])
    ma5 = float(last["MA5"]) if pd.notna(last["MA5"]) else None
    high_20d = float(df.tail(20)["High"].max())
    low_20d = float(df.tail(20)["Low"].min())

    signals: List[Dict[str, str]] = []
    full_range = max(h - l, 1e-6)
    body = abs(c - o)
    body_ratio = body / full_range
    body_pct = (c - o) / max(prev_c, 1e-6) * 100.0
    upper_ratio = (h - max(o, c)) / full_range
    lower_ratio = (min(o, c) - l) / full_range
    is_bull = c > o
    is_bear = c < o
    pos_in_20d = (c - low_20d) / max(high_20d - low_20d, 1e-6)

    # テクニカル判定フラグ（解説文で参照）
    tech_flags: Dict[str, Any] = {
        "bb_state": "normal",  # squeeze | expansion_up | expansion_down | bandwalk_up | touch_u2 | touch_l2 | normal
        "rsi_state": "normal",  # overbought | high | oversold | low | normal
        "macd_state": "normal",  # golden_cross | dead_cross | bullish_zone | bearish_zone | normal
        "divergence": None,  # bearish | bullish | None
    }

    # --- 1) ローソク足＆VWAP基本サイン ---
    if is_bull and body_pct >= 2.8 and body_ratio >= 0.62:
        signals.append({"name": "大陽線", "type": "bullish", "short": "買い手が一気に押し上げた強い陽線"})

    if lower_ratio >= 0.48 and range_pct >= 1.8 and upper_ratio <= 0.25:
        label = "長い下ヒゲ（底打ち示唆）" if pos_in_20d <= 0.4 else "長い下ヒゲ（押し目買い）"
        signals.append({"name": label, "type": "bullish", "short": "安く売られた場面で強い買い戻し"})

    if prev_c < prev_o and is_bull and o <= prev_c * 1.002 and c >= prev_o * 0.998 and body >= abs(prev_c - prev_o) * 1.05:
        signals.append({"name": "陽の包み足", "type": "bullish", "short": "前日の売りをまるごと飲み込む反転形"})

    if is_bull and upper_ratio <= 0.08 and body_pct >= 1.5:
        signals.append({"name": "高値引け（買い優勢）", "type": "bullish", "short": "大引けまで買いの勢いが落ちず終了"})

    if vol_ratio >= 1.7 and is_bull and body_pct >= 1.5:
        signals.append({"name": "出来高急増・陽線", "type": "bullish", "short": f"普段の{vol_ratio:.1f}倍の出来高を伴う上昇"})

    if intraday.get("available") and intraday.get("vwap_reclaim") and is_bull:
        signals.append({"name": "VWAP巻き返し", "type": "bullish", "short": "一度VWAPを割るも買い戻して上で引け"})

    if upper_ratio >= 0.48 and range_pct >= 1.8 and lower_ratio <= 0.28:
        label = "高値圏の長い上ヒゲ" if pos_in_20d >= 0.65 else "長い上ヒゲ（上値重い）"
        signals.append({"name": label, "type": "caution", "short": "高値で強い売り・利確を浴びた形"})

    if is_bear and body_pct <= -2.8 and body_ratio >= 0.62:
        signals.append({"name": "大陰線", "type": "caution", "short": "売り手に一気に押し込まれた強い陰線"})

    if prev_c > prev_o and is_bear and o >= prev_c * 0.998 and c <= prev_o * 1.002 and body >= abs(prev_c - prev_o) * 1.05:
        signals.append({"name": "陰の包み足", "type": "caution", "short": "前日の上昇を上から打ち消す弱気転換"})

    if is_bear and upper_ratio <= 0.08 and body_pct <= -1.8:
        signals.append({"name": "寄り天・売り優勢", "type": "caution", "short": "朝の高値からほぼ一方的に売られた形"})

    if intraday.get("available") and intraday.get("vwap_breakdown") and is_bear:
        signals.append({"name": "VWAP割れ失速", "type": "caution", "short": "日中の平均価格ラインを守れず失速"})

    if vol_ratio >= 1.8 and is_bear and body_pct <= -1.5:
        signals.append({"name": "出来高急増・下落", "type": "caution", "short": f"普段の{vol_ratio:.1f}倍の出来高で売り圧力"})

    # --- 2) ボリンジャーバンド(20) 自動判定 ---
    bb_valid = df.dropna(subset=["BB_WIDTH_PCT", "BB_U1", "BB_L1", "BB_U2", "BB_L2", "BB_PCT_B"])
    if len(bb_valid) >= 10:
        cur_w = float(bb_valid["BB_WIDTH_PCT"].iloc[-1])
        q20 = float(bb_valid.tail(60)["BB_WIDTH_PCT"].quantile(0.20))
        min5_w = float(bb_valid.tail(6).iloc[:-1]["BB_WIDTH_PCT"].min()) if len(bb_valid) >= 6 else cur_w
        u1, l1 = float(bb_valid["BB_U1"].iloc[-1]), float(bb_valid["BB_L1"].iloc[-1])
        u2, l2 = float(bb_valid["BB_U2"].iloc[-1]), float(bb_valid["BB_L2"].iloc[-1])
        prev_u2 = float(bb_valid["BB_U2"].iloc[-2])

        last4 = bb_valid.tail(4)
        above_u1_days = int((last4["Close"] >= last4["BB_U1"]).sum())
        near_u2_days = int((bb_valid.tail(2)["BB_PCT_B"] >= 0.85).sum())

        if above_u1_days >= 3 and near_u2_days >= 2 and u2 > prev_u2:
            tech_flags["bb_state"] = "bandwalk_up"
            signals.append({"name": "BB +2σバンドウォーク", "type": "bullish", "short": "強い上昇帯に沿って登り続けるトレンド"})
        elif min5_w > 0 and cur_w >= min5_w * 1.25 and vol_ratio >= 1.3 and c > u1:
            tech_flags["bb_state"] = "expansion_up"
            signals.append({"name": "BB上放れ（拡大）", "type": "bullish", "short": "バンドが急拡大し上方向へ勢い発生"})
        elif min5_w > 0 and cur_w >= min5_w * 1.25 and vol_ratio >= 1.3 and c < l1:
            tech_flags["bb_state"] = "expansion_down"
            signals.append({"name": "BB下放れ（拡大）", "type": "caution", "short": "バンドが急拡大し下方向へ売り加速"})
        elif cur_w <= q20 and range_pct < 2.4:
            tech_flags["bb_state"] = "squeeze"
            signals.append({"name": "BBスクイーズ（放たれ待ち）", "type": "neutral", "short": "バンドが縮みエネルギーを蓄積中"})
        elif h >= u2:
            tech_flags["bb_state"] = "touch_u2"
            if upper_ratio >= 0.35 or (pd.notna(last["RSI14"]) and float(last["RSI14"]) >= 70):
                signals.append({"name": "BB +2σ到達（過熱警戒）", "type": "caution", "short": "統計上の上限に到達、一服・利確に注意"})
        elif l <= l2:
            tech_flags["bb_state"] = "touch_l2"
            signals.append({"name": "BB -2σ到達（売られすぎ）", "type": "neutral", "short": "統計上の下限に到達、自律反発を注視"})

    # --- 3) RSI(14) & 簡易ダイバージェンス ---
    rsi_val = float(last["RSI14"]) if pd.notna(last["RSI14"]) else None
    if rsi_val is not None:
        if rsi_val >= 75.0:
            tech_flags["rsi_state"] = "overbought"
            signals.append({"name": f"RSI過熱({rsi_val:.0f})", "type": "caution", "short": "体温計が75超、買い急ぎによる反動注意"})
        elif rsi_val >= 70.0:
            tech_flags["rsi_state"] = "high"
        elif rsi_val <= 25.0:
            tech_flags["rsi_state"] = "oversold"
            signals.append({"name": f"RSI売られすぎ({rsi_val:.0f})", "type": "neutral", "short": "体温計が25以下、売り疲れからの反発注視"})
        elif rsi_val <= 30.0:
            tech_flags["rsi_state"] = "low"

        # 簡易ダイバージェンス（直近5日 vs その前15日）
        rsi_df = df.dropna(subset=["RSI14"])
        if len(rsi_df) >= 20:
            rec5 = rsi_df.tail(5)
            pre15 = rsi_df.iloc[-20:-5]
            if float(rec5["High"].max()) > float(pre15["High"].max()) * 1.005 and float(rec5["RSI14"].max()) < float(pre15["RSI14"].max()) - 3.0 and rsi_val >= 58:
                tech_flags["divergence"] = "bearish"
                signals.append({"name": "弱気ダイバージェンス", "type": "caution", "short": "高値更新の一方でRSIの勢いが鈍化"})
            elif float(rec5["Low"].min()) < float(pre15["Low"].min()) * 0.995 and float(rec5["RSI14"].min()) > float(pre15["RSI14"].min()) + 3.0 and rsi_val <= 42:
                tech_flags["divergence"] = "bullish"
                signals.append({"name": "強気ダイバージェンス", "type": "bullish", "short": "安値更新でも売りの勢いが弱まり底打ち示唆"})

    # --- 4) MACD(12, 26, 9) クロス ---
    if pd.notna(last["MACD"]) and pd.notna(last["MACD_SIGNAL"]) and pd.notna(prev["MACD"]) and pd.notna(prev["MACD_SIGNAL"]):
        m_cur, s_cur = float(last["MACD"]), float(last["MACD_SIGNAL"])
        m_prv, s_prv = float(prev["MACD"]), float(prev["MACD_SIGNAL"])
        if m_prv <= s_prv and m_cur > s_cur:
            tech_flags["macd_state"] = "golden_cross"
            signals.append({"name": "MACDゴールデンクロス", "type": "bullish", "short": "トレンドの勢いが上向きへギアチェンジ"})
        elif m_prv >= s_prv and m_cur < s_cur:
            tech_flags["macd_state"] = "dead_cross"
            signals.append({"name": "MACDデッドクロス", "type": "caution", "short": "上昇の勢いが鈍り下向きへ転換示唆"})
        elif m_cur > s_cur:
            tech_flags["macd_state"] = "bullish_zone"
        else:
            tech_flags["macd_state"] = "bearish_zone"

    # --- 5) 迷い足・デフォルト ---
    if body_ratio <= 0.16 and range_pct >= 1.5:
        signals.append({"name": "十字線・迷い足", "type": "neutral", "short": "買い手と売り手が拮抗、翌日動きやすい"})

    if not signals:
        if ma5 and c > ma5 and is_bull:
            signals.append({"name": "堅調推移", "type": "bullish", "short": "5日移動平均線の上で落ち着いた陽線"})
        elif ma5 and c < ma5 and is_bear:
            signals.append({"name": "軟調推移", "type": "caution", "short": "5日移動平均線の下でやや売り優勢"})
        else:
            signals.append({"name": "小動き・様子見", "type": "neutral", "short": "方向感を探る落ち着いた1日"})

    return signals, tech_flags


def _build_beginner_commentary(
    name: str,
    o: float,
    h: float,
    l: float,
    c: float,
    chg_pct: float,
    range_pct: float,
    vol_ratio: float,
    turnover_yen: float,
    ma5: Optional[float],
    ma25: Optional[float],
    bb_mid: Optional[float],
    bb_u2: Optional[float],
    bb_l2: Optional[float],
    rsi14: Optional[float],
    high_20d: float,
    low_20d: float,
    tech_flags: Dict[str, Any],
    intraday: Dict[str, Any],
) -> Dict[str, Any]:
    """中学生でもイメージできる4部構成のわかりやすい日本語解説を生成する（BB・RSI・MACD統合版）。"""
    full_range = max(h - l, 1e-6)
    body = abs(c - o)
    body_ratio = body / full_range
    upper_ratio = (h - max(o, c)) / full_range
    lower_ratio = (min(o, c) - l) / full_range
    is_bull = c > o
    is_bear = c < o
    pos_in_20d = (c - low_20d) / max(high_20d - low_20d, 1e-6)

    # === 1. 買い手と売り手の「心の綱引き」解説 ===
    tug_parts: List[str] = []
    if is_bull and body_ratio >= 0.6:
        tug_parts.append(
            f"今日は**買い手の完勝**といえる1日でした。始値（{_fmt_price(o)}）から終値（{_fmt_price(c)}）までしっかり押し上げ、ローソク足の実体が大きく伸びています。"
        )
    elif is_bear and body_ratio >= 0.6:
        tug_parts.append(
            f"今日は**売り手が主導権を握った**1日でした。始値（{_fmt_price(o)}）から終値（{_fmt_price(c)}）へ向かって押し戻され、買い手が踏ん張りきれない展開でした。"
        )
    elif upper_ratio >= 0.45:
        tug_parts.append(
            f"途中までは買い手が元気よく{_fmt_price(h)}まで引っ張り上げましたが、高値で売り手がどっと出てきて押し戻された**「上ヒゲの綱引き」**になりました。"
        )
    elif lower_ratio >= 0.45:
        tug_parts.append(
            f"一度は売り手に{_fmt_price(l)}まで押し込まれましたが、安くなったところを買い手が力強く引っ張り戻した**「下ヒゲの粘り」**が見られました。"
        )
    elif body_ratio <= 0.18:
        tug_parts.append(
            f"始値（{_fmt_price(o)}）と終値（{_fmt_price(c)}）がほぼ同じ位置で終わり、**買い手と売り手ががっぷり四つで引き分け**の状態です。"
        )
    else:
        side = "やや買い手優勢" if is_bull else "やや売り手優勢"
        tug_parts.append(f"上下に揺れながらも、最終的には**{side}**（前日比 {chg_pct:+.2f}%）で着地した1日でした。")

    if intraday.get("available"):
        ht, lt = intraday["high_time"], intraday["low_time"]
        if intraday["high_first"]:
            tug_parts.append(f"5分足では**{ht}に高値（{_fmt_price(h)}）**をつけたあと、**{lt}にかけて安値（{_fmt_price(l)}）**を試す流れでした。")
        else:
            tug_parts.append(f"5分足では**{lt}に安値（{_fmt_price(l)}）**をつけたあと、盛り返して**{ht}に高値（{_fmt_price(h)}）**をつける流れでした。")

    # BB / MACD の勢い補足
    bb_st = tech_flags["bb_state"]
    if bb_st == "squeeze":
        tug_parts.append("日足ボリンジャーバンドはギュッと細く縮んでおり、**『バネを押し縮めてエネルギーを溜めている状態（スクイーズ）』**です。上下どちらかへ大きく放たれやすい準備段階です。")
    elif bb_st == "expansion_up":
        tug_parts.append("狭かったボリンジャーバンドがラッパのように上へ開き（エクスパンション）、**『決着がついて上方向へ走り始めたサイン』**が出ています。")
    elif bb_st == "expansion_down":
        tug_parts.append("ボリンジャーバンドが下へ大きく広がり（エクスパンション）、**『売りの勢いが加速したサイン』**が出ています。")

    if tech_flags["macd_state"] == "golden_cross":
        tug_parts.append("さらにMACDがゴールデンクロスしており、**『車のギアが前進に切り替わった合図』**として注目される形です。")
    elif tech_flags["macd_state"] == "dead_cross":
        tug_parts.append("MACDはデッドクロスしており、**『これまでの上昇の勢いにブレーキがかかり始めた合図』**が点灯しています。")

    # === 2. ヒゲ・出来高・テクニカルから読み取れる「大口投資家の動き・罠」 ===
    whale_parts: List[str] = []
    if vol_ratio >= 2.0:
        whale_parts.append(
            f"出来高は**普段（20日平均）の{vol_ratio:.1f}倍**（売買代金 約{_fmt_oku(turnover_yen)}）へ急増！大口投資家やニュース反応の短期資金が一気に流れ込んだサインです。"
        )
    elif vol_ratio >= 1.3:
        whale_parts.append(f"出来高は**普段の{vol_ratio:.1f}倍**（売買代金 約{_fmt_oku(turnover_yen)}）と活発で、いつも以上に注目が集まっていました。")
    elif vol_ratio <= 0.7:
        whale_parts.append(f"出来高は**普段の{vol_ratio:.1f}倍**と控えめ（売買代金 約{_fmt_oku(turnover_yen)}）で、大口の本気仕掛けというより様子見ムードに近いです。")
    else:
        whale_parts.append(f"出来高は**普段どおりの水準（{vol_ratio:.1f}倍、売買代金 約{_fmt_oku(turnover_yen)}）**で、安定した板の中で売買されました。")

    if upper_ratio >= 0.45 and vol_ratio >= 1.4:
        whale_parts.append("**【だまし・罠に注意】** 出来高が増えながら長い上ヒゲが出ています。高値で飛びついた個人に大口が利益確定の売りをぶつけた可能性があり、高値掴みになりやすい典型パターンです。")
    elif lower_ratio >= 0.45 and vol_ratio >= 1.3:
        whale_parts.append("**【ふるい落としの可能性】** 一度大きく下げて怖くなった人の損切りが出たところで、大口がまとめて拾い上げたように見える形です。")

    # BB過熱・バンドウォーク・RSI体温計・ダイバージェンス
    if bb_st == "bandwalk_up":
        whale_parts.append("株価はボリンジャーバンドの+2σ付近を**『壁づたいに駆け上がるバンドウォーク状態』**です。高いからと安易に反対方向へ賭けると押し流されやすい強いトレンドの特徴です。")
    elif bb_st == "touch_u2":
        whale_parts.append("ボリンジャーバンドの**+2σ（ゴムひもがピンと張りつめた上限）**に触れており、利益確定の売りで中心線（20日線）へ引き戻されやすい位置です。")
    elif bb_st == "touch_l2":
        whale_parts.append("ボリンジャーバンドの**-2σ（下へ引っ張りすぎたゴムひも）**に達しており、一息ついて自律反発が起きやすいか観察したい位置です。")

    if rsi14 is not None:
        if rsi14 >= 75:
            whale_parts.append(f"市場の体温計である**RSI(14)が{rsi14:.0f}**とかなり高め（過熱圏）です。みんなが買い急いだぶん、ちょっとした悪材料で冷やされやすい点に注意です。")
        elif rsi14 <= 25:
            whale_parts.append(f"市場の体温計である**RSI(14)が{rsi14:.0f}**まで冷え込んでおり、怖くなって手放した人が多く売り疲れが出やすい状態です。")

    if tech_flags["divergence"] == "bearish":
        whale_parts.append("**【息切れサイン】** 株価は高値を更新したのにRSIは下がる『弱気ダイバージェンス』が出ています。見た目は全力疾走でも実は息切れし始めている可能性があるため慎重に観察したい場面です。")
    elif tech_flags["divergence"] == "bullish":
        whale_parts.append("**【売り疲れサイン】** 安値を更新したのにRSIは切り上がる『強気ダイバージェンス』が出ており、下げの勢いが弱まってきた可能性があります。")

    if len(whale_parts) == 1:
        if pos_in_20d >= 0.85:
            whale_parts.append("直近1ヶ月の高値圏にあるため、利益確定の売りが出やすい（上ヒゲになりやすい）場所であることは意識しておきたいところです。")
        elif pos_in_20d <= 0.15:
            whale_parts.append("直近1ヶ月の安値圏にあり、反発狙いの買いと諦めの売りがぶつかりやすい価格帯です。")

    # === 3. 今日デイトレするとしたら、ここが振り返りポイント ===
    review_parts: List[str] = []
    if intraday.get("available"):
        vwap = intraday["vwap"]
        gap = intraday["gap_pct"]
        if abs(gap) >= 2.0:
            g_dir = "高く始まった（ギャップアップ）" if gap > 0 else "安く始まった（ギャップダウン）"
            review_parts.append(f"朝は前日比 {gap:+.1f}% と大きく{g_dir}スタートでした。最初の5〜15分は注文が荒れやすいため、飛び乗らずに落ち着くのを待てたかが最初のチェックポイントです。")

        if intraday["double_breakout_bull"]:
            review_parts.append(f"**VWAP（{_fmt_price(vwap)}）と5分足ボリンジャー中央線の両方を上抜けて定着**しました。当日の平均コストと直近の流れの両方で買い手が優位に立った綺麗な場面です。")
        elif intraday["vwap_reclaim"]:
            review_parts.append(f"一番の見どころは**VWAP（{_fmt_price(vwap)}付近）を下から上へ抜き返した場面**です。「買い手が優勢に変わった合図」として5分足で見返しておきましょう。")
        elif intraday["vwap_breakdown"]:
            review_parts.append(f"最大の振り返りポイントは**VWAP（{_fmt_price(vwap)}付近）を上から下へ割り込んだ場面**です。今日買った人が含み損に変わりやすく、割った後に戻せない動きを覚えておくと危険察知の力がつきます。")
        elif intraday["upper_band_vwap_ratio"] >= 60:
            review_parts.append(f"5分足では**VWAPより上かつボリンジャーバンド上半分**に{intraday['upper_band_vwap_ratio']:.0f}%の時間滞在しました。今日買った人の多くが含み益で安心していたため押し目が浅くなりやすい展開でした。")
        else:
            review_parts.append(f"5分足チャートで**VWAP（{_fmt_price(vwap)}付近）とボリンジャーバンド（±2σ）の距離感**を見てみましょう。バンドの外側へ飛び出した後に中心線へ戻る動きを観察するとリズムが掴みやすいです。")

        if intraday.get("rubber_stretch_time"):
            review_parts.append(f"**{intraday['rubber_stretch_time']}頃**にはVWAPから大きく離れつつ5分足+2σを突き抜ける『ゴムひも伸び切り』が起きました。飛びつき買いに利確がぶつかりやすい瞬間として要復習です。")
        else:
            review_parts.append(f"出来高が最も集中した**{intraday['peak_vol_time']}頃（{_fmt_price(intraday['peak_vol_price'])}付近）**は買い手と売り手が激しくぶつかった重要ポイントです。その直後にどちらへ動いたか確認してみてください。")
    else:
        review_parts.append(f"1日の値幅が**{range_pct:.1f}%**（安値{_fmt_price(l)}〜高値{_fmt_price(h)}）ありました。日足のボリンジャーバンドと合わせて勢いの方向を振り返ってみましょう。")

    # === 4. 翌日に注目したい価格ライン（節目・サポート／レジスタンス） ===
    round_low, round_high = _nearest_round_levels(c)
    resistances: List[Dict[str, Any]] = []
    supports: List[Dict[str, Any]] = []

    if h > c * 1.002:
        resistances.append({"label": "当日高値（今日の天井）", "price": _round_price(h)})
    if bb_u2 and bb_u2 > c * 1.003:
        resistances.append({"label": "日足BB +2σ（上値目安）", "price": _round_price(bb_u2)})
    if ma5 and ma5 > c * 1.003:
        resistances.append({"label": "5日移動平均線", "price": _round_price(ma5)})
    if bb_mid and bb_mid > c * 1.003:
        resistances.append({"label": "BB中央線（20日平均）", "price": _round_price(bb_mid)})
    if high_20d > max(h, c) * 1.005:
        resistances.append({"label": "直近1ヶ月高値", "price": _round_price(high_20d)})
    resistances.append({"label": "上のキリ番（心理的節目）", "price": _round_price(round_high)})

    if l < c * 0.998:
        supports.append({"label": "当日安値（今日の底）", "price": _round_price(l)})
    if ma5 and ma5 < c * 0.997:
        supports.append({"label": "5日移動平均線", "price": _round_price(ma5)})
    if bb_mid and bb_mid < c * 0.997:
        supports.append({"label": "BB中央線（20日平均）", "price": _round_price(bb_mid)})
    if bb_l2 and bb_l2 < c * 0.997:
        supports.append({"label": "日足BB -2σ（下値目安）", "price": _round_price(bb_l2)})
    if low_20d < min(l, c) * 0.995:
        supports.append({"label": "直近1ヶ月安値", "price": _round_price(low_20d)})
    supports.append({"label": "下のキリ番（心理的節目）", "price": _round_price(round_low)})

    # 近似価格の重複を軽く整理して上位3件
    resistances = sorted(resistances, key=lambda x: x["price"])[:3]
    supports = sorted(supports, key=lambda x: x["price"], reverse=True)[:3]

    pivot_line = _round_price(intraday["vwap"]) if intraday.get("available") else _round_price((h + l + c) / 3.0)
    next_day_note = (
        f"翌日はまず今日の終値（{_fmt_price(c)}）から上へ伸びるなら**{_fmt_price(resistances[0]['price'])}（{resistances[0]['label']}）**を超えられるか、"
        f"下へ押すなら**{_fmt_price(supports[0]['price'])}（{supports[0]['label']}）**で下げ止まれるかが観察ポイントです。"
        f"あわせて、今日の平均約定価格である**VWAP（{_fmt_price(pivot_line)}）**より上か下かも、買い手と売り手の優勢を見分ける目安になります。"
    )

    return {
        "tug_of_war": " ".join(tug_parts),
        "whale_check": " ".join(whale_parts),
        "review_point": " ".join(review_parts),
        "next_day_note": next_day_note,
        "pivot_price": pivot_line,
        "resistances": resistances,
        "supports": supports,
    }


def _summarize_macro(macro_map: Optional[Dict[str, pd.DataFrame]], market_date: str) -> Dict[str, Any]:
    """日経平均・TOPIX・ドル円・米ナスダック・米SOXの直近値を日付ズレガード付きで集計する。"""
    summary: Dict[str, Any] = {}
    if not macro_map:
        return summary
    cutoff = pd.Timestamp(market_date)
    for spec in MACRO_SPECS:
        key = spec["key"]
        df = macro_map.get(key)
        if df is None or len(df) < 2:
            continue
        sub = df[df.index <= cutoff]
        if len(sub) < 2:
            sub = df
        last_row = sub.iloc[-1]
        prev_row = sub.iloc[-2]
        c = float(last_row["Close"])
        p = float(prev_row["Close"])
        chg = c - p
        chg_pct = (chg / p * 100.0) if p > 0 else 0.0
        as_of = sub.index[-1].strftime("%Y-%m-%d")
        summary[key] = {
            "key": key,
            "name": spec["name"],
            "ticker": spec["ticker"],
            "close": round(c, 2) if key == "usdjpy" else round(c, 1),
            "change": round(chg, 2) if key == "usdjpy" else round(chg, 1),
            "change_pct": round(chg_pct, 2),
            "as_of_date": as_of,
            "is_stale": (not spec["is_overnight"]) and (as_of < market_date),
            "is_overnight": spec["is_overnight"],
            "unit": spec["unit"],
        }
    return summary


def _evaluate_relative_strength(chg_pct: float, nikkei_chg: float) -> Tuple[float, str, str, str]:
    """対・日経平均の相対強度（RS）と初心者向け解説を返す。"""
    rs = round(chg_pct - nikkei_chg, 2)
    if nikkei_chg <= -0.3 and chg_pct >= 0.5 and rs >= 1.5:
        return (
            rs,
            "counter_up",
            f"💪 逆行高 (RS {rs:+.1f}%)",
            f"日経平均が**{nikkei_chg:+.2f}%**と弱い逆風の中で**{chg_pct:+.2f}%**上昇（対日経 **RS {rs:+.2f}%**）。市場全体が売られる日に買われた**本物の強い資金流入**の証拠です。",
        )
    if nikkei_chg <= -1.0 and -1.0 < chg_pct < 0.5 and rs >= 1.2:
        return (
            rs,
            "resilient",
            f"🛡️ 底堅い (RS {rs:+.1f}%)",
            f"日経平均が**{nikkei_chg:+.2f}%**と崩れた中で踏みとどまりました（対日経 **RS {rs:+.2f}%**）。売り圧力が少なく下値を支える買いが入っています。",
        )
    if nikkei_chg > -0.3 and rs >= 1.5:
        return (
            rs,
            "outperform",
            f"🚀 市場超え (RS {rs:+.1f}%)",
            f"日経平均（{nikkei_chg:+.2f}%）以上の勢いで買われました（対日経 **RS {rs:+.2f}%**）。個別材料やテーマに短期資金が集中した主役銘柄です。",
        )
    if nikkei_chg >= 0.3 and chg_pct <= -0.5 and rs <= -1.5:
        return (
            rs,
            "weak",
            f"🥀 独歩安 (RS {rs:+.1f}%)",
            f"日経平均が**{nikkei_chg:+.2f}%**上げたのに**{chg_pct:+.2f}%**下落（対日経 **RS {rs:+.2f}%**）。地合いが良くても売られる個別の売り圧力・資金流出に注意が必要です。",
        )
    if rs <= -2.0:
        return (
            rs,
            "underperform",
            f"📉 市場比弱め (RS {rs:+.1f}%)",
            f"日経平均（{nikkei_chg:+.2f}%）に比べて下げが大きく（対日経 **RS {rs:+.2f}%**）、相対的に売り圧力が強めでした。",
        )
    return (
        rs,
        "inline",
        "",
        f"日経平均（{nikkei_chg:+.2f}%）とほぼ同じ歩調でした（対日経 **RS {rs:+.2f}%**）。相場全体の風向きに素直に従った値動きです。",
    )


def _build_market_mood(
    up_count: int,
    down_count: int,
    avg_chg: float,
    avg_range: float,
    top_sector: str,
    macro: Optional[Dict[str, Any]] = None,
) -> Dict[str, str]:
    total = max(up_count + down_count, 1)
    up_ratio = up_count / total
    macro_prefix = ""
    if macro:
        bits = []
        if "nikkei" in macro:
            bits.append(f"日経平均 {macro['nikkei']['change_pct']:+.2f}%")
        if "sox" in macro:
            bits.append(f"前夜米SOX {macro['sox']['change_pct']:+.2f}%")
        if "usdjpy" in macro:
            fx_dir = "円安" if macro["usdjpy"]["change"] > 0 else "円高"
            bits.append(f"ドル円 {macro['usdjpy']['close']:.1f}円({fx_dir})")
        if bits:
            macro_prefix = f"【外部環境】{' / '.join(bits)}。 "

    if up_ratio >= 0.7 and avg_chg >= 1.0:
        title = "☀️ 全面高・買い手優勢の強い相場"
        desc = f"{macro_prefix}監視銘柄の約{up_ratio*100:.0f}%が上昇（平均値幅{avg_range:.1f}%）。特に「{top_sector}」へ資金が集中しました。"
    elif up_ratio <= 0.3 and avg_chg <= -1.0:
        title = "☔ 全面安・売り圧力強めの警戒相場"
        desc = f"{macro_prefix}全体の約{(1-up_ratio)*100:.0f}%が下落（平均値幅{avg_range:.1f}%）。こういう日に逆行高した強い銘柄と、VWAP下で売られ続ける形を比較して学びましょう。"
    elif avg_range >= 4.0:
        title = "⚡ 激しい綱引き・ボラティリティ大の相場"
        desc = f"{macro_prefix}上昇{up_count} vs 下落{down_count}と明暗が分かれつつ平均値幅{avg_range:.1f}%！「{top_sector}」を中心に強い株・弱い株の差を見る絶好の教材日です。"
    else:
        title = "⚖️ 方向感を探る落ち着いた選別相場"
        desc = f"{macro_prefix}上昇{up_count} vs 下落{down_count}（平均値幅{avg_range:.1f}%）。「{top_sector}」など資金が偏った主役銘柄に注目です。"
    return {"title": title, "desc": desc}


def analyze_all_stocks(
    watchlist: List[Dict[str, str]],
    daily_map: Dict[str, pd.DataFrame],
    intraday_map: Dict[str, pd.DataFrame],
    macro_map: Optional[Dict[str, pd.DataFrame]] = None,
    intraday_1m_map: Optional[Dict[str, pd.DataFrame]] = None,
) -> Dict[str, Any]:
    """全銘柄の指標（MA・BB・RSI・MACD・VWAP）・解説・チャートデータ（1分足含む）を一括生成する。"""
    results: List[Dict[str, Any]] = []
    latest_dates: List[str] = []
    intraday_1m_exports: Dict[str, Dict[str, Any]] = {}

    for item in watchlist:
        code = item["code"]
        daily_df = daily_map.get(code)
        if daily_df is None or len(daily_df) < 2:
            continue

        df = _add_common_technicals(daily_df)
        df["MA5"] = df["Close"].rolling(5).mean()
        df["MA25"] = df["Close"].rolling(25).mean()
        df["MA75"] = df["Close"].rolling(75).mean()
        df["VolMA20"] = df["Volume"].rolling(20).mean()

        last = df.iloc[-1]
        prev = df.iloc[-2]
        trade_date = df.index[-1].strftime("%Y-%m-%d")
        latest_dates.append(trade_date)

        o, h, l, c, v = float(last["Open"]), float(last["High"]), float(last["Low"]), float(last["Close"]), float(last["Volume"])
        prev_c = float(prev["Close"])

        chg = c - prev_c
        chg_pct = (chg / prev_c * 100.0) if prev_c > 0 else 0.0
        range_pct = ((h - l) / prev_c * 100.0) if prev_c > 0 else 0.0

        vol_ma20 = float(df["VolMA20"].iloc[-2]) if len(df) >= 21 and pd.notna(df["VolMA20"].iloc[-2]) else float(df["Volume"].iloc[:-1].mean() or 1.0)
        vol_ratio = v / max(vol_ma20, 1.0)

        ma5 = float(last["MA5"]) if pd.notna(last["MA5"]) else None
        ma25 = float(last["MA25"]) if pd.notna(last["MA25"]) else None
        ma75 = float(last["MA75"]) if pd.notna(last["MA75"]) else None
        bb_mid = float(last["BB_MID"]) if pd.notna(last["BB_MID"]) else None
        bb_u2 = float(last["BB_U2"]) if pd.notna(last["BB_U2"]) else None
        bb_l2 = float(last["BB_L2"]) if pd.notna(last["BB_L2"]) else None
        bb_width_pct = float(last["BB_WIDTH_PCT"]) if pd.notna(last["BB_WIDTH_PCT"]) else None
        bb_pct_b = float(last["BB_PCT_B"]) if pd.notna(last["BB_PCT_B"]) else None
        rsi14 = float(last["RSI14"]) if pd.notna(last["RSI14"]) else None
        macd = float(last["MACD"]) if pd.notna(last["MACD"]) else None
        macd_signal = float(last["MACD_SIGNAL"]) if pd.notna(last["MACD_SIGNAL"]) else None
        macd_hist = float(last["MACD_HIST"]) if pd.notna(last["MACD_HIST"]) else None

        recent_20 = df.tail(20)
        high_20d = float(recent_20["High"].max())
        low_20d = float(recent_20["Low"].min())

        # 5分足処理（日足公式値で9:00/15:30を整合補完した上でMA・BB・RSI・MACD・VWAP算出）
        intra_raw = intraday_map.get(code)
        if intra_raw is not None and not intra_raw.empty:
            intra_reconciled = _reconcile_intraday_with_daily(intra_raw, trade_date, o, h, l, c, v)
            intra_ind = _calc_intraday_indicators(intra_reconciled)
        else:
            intra_ind = pd.DataFrame()

        today_5m = pd.DataFrame()
        intraday_chart_records: List[Dict[str, Any]] = []
        if not intra_ind.empty:
            available_dates = sorted(intra_ind["date_str"].unique())
            target_5m_date = trade_date if trade_date in available_dates else available_dates[-1]
            today_5m = intra_ind[intra_ind["date_str"] == target_5m_date].copy()

            recent_5m_dates = available_dates[-2:]
            sub_5m = intra_ind[intra_ind["date_str"].isin(recent_5m_dates)]
            for ts, row in sub_5m.iterrows():
                jst_unix = int(ts.timestamp()) + 9 * 3600
                intraday_chart_records.append(
                    {
                        "time": jst_unix,
                        "date": row["date_str"],
                        "label": ts.strftime("%m/%d %H:%M"),
                        "open": _round_price(row["Open"]),
                        "high": _round_price(row["High"]),
                        "low": _round_price(row["Low"]),
                        "close": _round_price(row["Close"]),
                        "volume": int(row["Volume"]),
                        "vwap": _round_price(row["VWAP"]),
                        "ma5": _round_price(row["MA5"]),
                        "ma25": _round_price(row["MA25"]),
                        "ma75": _round_price(row["MA75"]),
                        "bb_mid": _round_price(row["BB_MID"]),
                        "bb_u1": _round_price(row["BB_U1"]),
                        "bb_l1": _round_price(row["BB_L1"]),
                        "bb_u2": _round_price(row["BB_U2"]),
                        "bb_l2": _round_price(row["BB_L2"]),
                        "rsi14": _round_num(row["RSI14"], 1),
                        "macd": _round_num(row["MACD"], 2),
                        "macd_signal": _round_num(row["MACD_SIGNAL"], 2),
                        "macd_hist": _round_num(row["MACD_HIST"], 2),
                        "estimated": bool(row.get("Estimated", False)),
                    }
                )

        intraday_story = _analyze_intraday_story(today_5m, prev_c)
        intraday_timeline = _build_intraday_timeline(today_5m, prev_c)
        daily_timeline = _build_daily_timeline(df.tail(90))

        # 1分足処理（日足公式値で9:00/15:30を整合補完し当日分を銘柄別軽量JSON出力）
        intraday_1m_records: List[Dict[str, Any]] = []
        raw_1m = intraday_1m_map.get(code) if intraday_1m_map else None
        if raw_1m is not None and not raw_1m.empty:
            reconciled_1m = _reconcile_intraday_with_daily(raw_1m, trade_date, o, h, l, c, v)
            ind_1m = _calc_intraday_indicators(reconciled_1m)
            if not ind_1m.empty:
                dates_1m = sorted(ind_1m["date_str"].unique())
                target_1m_date = trade_date if trade_date in dates_1m else dates_1m[-1]
                sub_1m = ind_1m[ind_1m["date_str"] == target_1m_date]
                for ts, row in sub_1m.iterrows():
                    jst_unix = int(ts.timestamp()) + 9 * 3600
                    intraday_1m_records.append(
                        {
                            "time": jst_unix,
                            "date": row["date_str"],
                            "label": ts.strftime("%m/%d %H:%M"),
                            "open": _round_price(row["Open"]),
                            "high": _round_price(row["High"]),
                            "low": _round_price(row["Low"]),
                            "close": _round_price(row["Close"]),
                            "volume": int(row["Volume"]),
                            "vwap": _round_price(row["VWAP"]),
                            "ma5": _round_price(row["MA5"]),
                            "ma25": _round_price(row["MA25"]),
                            "ma75": _round_price(row["MA75"]),
                            "bb_mid": _round_price(row["BB_MID"]),
                            "bb_u1": _round_price(row["BB_U1"]),
                            "bb_l1": _round_price(row["BB_L1"]),
                            "bb_u2": _round_price(row["BB_U2"]),
                            "bb_l2": _round_price(row["BB_L2"]),
                            "rsi14": _round_num(row["RSI14"], 1),
                            "macd": _round_num(row["MACD"], 2),
                            "macd_signal": _round_num(row["MACD_SIGNAL"], 2),
                            "macd_hist": _round_num(row["MACD_HIST"], 2),
                            "estimated": bool(row.get("Estimated", False)),
                        }
                    )
                if intraday_1m_records:
                    intraday_1m_exports[code] = {
                        "code": code,
                        "date": target_1m_date,
                        "bars": intraday_1m_records,
                    }

        turnover_daily = ((h + l + c) / 3.0) * v
        turnover_yen = intraday_story["turnover_5m"] if intraday_story.get("available") and intraday_story.get("turnover_5m", 0) > turnover_daily * 0.5 else turnover_daily
        turnover_oku = item.get("tse_turnover_oku") if item.get("tse_turnover_oku") else round(turnover_yen / 1e8, 2)
        if item.get("tse_turnover_oku"):
            turnover_yen = float(item["tse_turnover_oku"]) * 1e8

        lot_man = round((c * 100.0) / 10000.0, 1)
        if lot_man <= 30.0:
            price_band = "A"
        elif lot_man <= 90.0:
            price_band = "B"
        else:
            price_band = "OVER"

        turnover_score = min(max((math.log10(max(turnover_oku, 0.1)) + 1.0) * 14.0, 0.0), 45.0)
        vola_score = min(range_pct * 7.5, 38.0)
        vol_surge_score = min(max((vol_ratio - 0.8) * 10.0, 0.0), 17.0)
        daytrade_score = round(min(turnover_score + vola_score + vol_surge_score, 100.0), 1)

        signals, tech_flags = _detect_signals_and_technicals(
            df=df,
            vol_ratio=vol_ratio,
            range_pct=range_pct,
            intraday=intraday_story,
        )

        commentary = _build_beginner_commentary(
            name=item["name"],
            o=o, h=h, l=l, c=c,
            chg_pct=chg_pct, range_pct=range_pct,
            vol_ratio=vol_ratio, turnover_yen=turnover_yen,
            ma5=ma5, ma25=ma25, bb_mid=bb_mid, bb_u2=bb_u2, bb_l2=bb_l2, rsi14=rsi14,
            high_20d=high_20d, low_20d=low_20d,
            tech_flags=tech_flags, intraday=intraday_story,
        )

        daily_chart_records: List[Dict[str, Any]] = []
        for dt, row in df.tail(90).iterrows():
            daily_chart_records.append(
                {
                    "time": dt.strftime("%Y-%m-%d"),
                    "open": _round_price(row["Open"]),
                    "high": _round_price(row["High"]),
                    "low": _round_price(row["Low"]),
                    "close": _round_price(row["Close"]),
                    "volume": int(row["Volume"]),
                    "ma5": _round_price(row["MA5"]),
                    "ma25": _round_price(row["MA25"]),
                    "ma75": _round_price(row["MA75"]),
                    "bb_mid": _round_price(row["BB_MID"]),
                    "bb_u1": _round_price(row["BB_U1"]),
                    "bb_l1": _round_price(row["BB_L1"]),
                    "bb_u2": _round_price(row["BB_U2"]),
                    "bb_l2": _round_price(row["BB_L2"]),
                    "rsi14": _round_num(row["RSI14"], 1),
                    "macd": _round_num(row["MACD"], 2),
                    "macd_signal": _round_num(row["MACD_SIGNAL"], 2),
                    "macd_hist": _round_num(row["MACD_HIST"], 2),
                }
            )

        has_bullish = any(s["type"] == "bullish" for s in signals)
        has_caution = any(s["type"] == "caution" for s in signals)
        primary_signal = signals[0]

        results.append(
            {
                "code": code,
                "name": item["name"],
                "config_group": item["group"] or price_band,
                "price_band": price_band,
                "sector": item["sector"],
                "tag": item.get("tag", ""),
                "is_main": item.get("tag", "") == "MAIN",
                "is_sub": item.get("tag", "") == "SUB",
                "is_pick50": bool(item.get("is_pick50", False) or item.get("tag", "") == "PICK50"),
                "tse_rank": item.get("tse_rank"),
                "in_tse_top": bool(item.get("in_tse_top", False)),
                "is_dynamic": bool(item.get("is_dynamic", False)),
                "memo": item["memo"],
                "trade_date": trade_date,
                "open": _round_price(o),
                "high": _round_price(h),
                "low": _round_price(l),
                "close": _round_price(c),
                "prev_close": _round_price(prev_c),
                "change": _round_price(chg),
                "change_pct": round(chg_pct, 2),
                "range_pct": round(range_pct, 2),
                "volume": int(v),
                "vol_ratio": round(vol_ratio, 2),
                "turnover_oku": turnover_oku,
                "lot_man": lot_man,
                "vwap": _round_price(intraday_story["vwap"]) if intraday_story.get("available") else None,
                "vwap_diff_pct": round(intraday_story["vwap_diff_pct"], 2) if intraday_story.get("available") else None,
                "above_vwap_ratio": round(intraday_story["above_vwap_ratio"], 1) if intraday_story.get("available") else None,
                "ma5": _round_price(ma5),
                "ma25": _round_price(ma25),
                "ma75": _round_price(ma75),
                "bb_mid": _round_price(bb_mid),
                "bb_u2": _round_price(bb_u2),
                "bb_l2": _round_price(bb_l2),
                "bb_width_pct": _round_num(bb_width_pct, 1),
                "bb_pct_b": _round_num(bb_pct_b, 2),
                "rsi14": _round_num(rsi14, 1),
                "macd": _round_num(macd, 2),
                "macd_signal": _round_num(macd_signal, 2),
                "macd_hist": _round_num(macd_hist, 2),
                "tech_flags": tech_flags,
                "daytrade_score": daytrade_score,
                "signals": signals,
                "primary_signal": primary_signal,
                "has_bullish": has_bullish,
                "has_caution": has_caution,
                "commentary": commentary,
                "intraday_timeline": intraday_timeline,
                "daily_timeline": daily_timeline,
                "daily_chart": daily_chart_records,
                "intraday_chart": intraday_chart_records,
                "has_1m": bool(intraday_1m_records),
                "intraday_1m_count": len(intraday_1m_records),
            }
        )

    # 売買代金が多い順
    results.sort(key=lambda x: x["turnover_oku"], reverse=True)
    for idx, r in enumerate(results, start=1):
        r["turnover_rank"] = idx

    by_score = sorted(results, key=lambda x: x["daytrade_score"], reverse=True)
    for idx, r in enumerate(by_score, start=1):
        r["daytrade_rank"] = idx

    # 業種（セクター）別資金ランキング
    sec_bucket: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for r in results:
        sec_bucket[r["sector"]].append(r)
    sector_ranking: List[Dict[str, Any]] = []
    for sec, items in sec_bucket.items():
        sector_ranking.append(
            {
                "sector": sec,
                "count": len(items),
                "turnover_oku": round(sum(x["turnover_oku"] for x in items), 1),
                "avg_change_pct": round(float(np.mean([x["change_pct"] for x in items])), 2),
                "avg_range_pct": round(float(np.mean([x["range_pct"] for x in items])), 2),
            }
        )
    sector_ranking.sort(key=lambda x: x["turnover_oku"], reverse=True)

    market_date = max(latest_dates) if latest_dates else datetime.now().strftime("%Y-%m-%d")
    macro_summary = _summarize_macro(macro_map, market_date)

    # 対・日本市場ベンチマーク（日経平均優先、遅延時はTOPIX ETFへ自動フォールバック）相対強度RSを付与
    nk = macro_summary.get("nikkei")
    tp_etf = macro_summary.get("topix")
    for r in results:
        bench = None
        if nk and nk.get("as_of_date") == r["trade_date"]:
            bench = nk
        elif tp_etf and tp_etf.get("as_of_date") == r["trade_date"]:
            bench = tp_etf
        if bench:
            rs_val, rs_tag, rs_label, rs_comment = _evaluate_relative_strength(r["change_pct"], bench["change_pct"])
            if bench["key"] == "topix":
                rs_comment = rs_comment.replace("日経平均", "TOPIX（市場全体）").replace("対日経", "対市場")
            r["rs_nikkei"] = rs_val
            r["rs_tag"] = rs_tag
            r["rs_label"] = rs_label
            r["rs_comment"] = rs_comment
        else:
            r["rs_nikkei"] = None
            r["rs_tag"] = "none"
            r["rs_label"] = ""
            r["rs_comment"] = ""

    up_count = sum(1 for r in results if r["change"] > 0)
    down_count = sum(1 for r in results if r["change"] < 0)
    flat_count = len(results) - up_count - down_count
    avg_chg = round(float(np.mean([r["change_pct"] for r in results])), 2) if results else 0.0
    avg_range = round(float(np.mean([r["range_pct"] for r in results])), 2) if results else 0.0
    total_turnover_oku = round(sum(r["turnover_oku"] for r in results), 1)
    top_sector_name = sector_ranking[0]["sector"] if sector_ranking else "主力株"
    market_mood = _build_market_mood(up_count, down_count, avg_chg, avg_range, top_sector_name, macro=macro_summary)

    snapshot = {
        "market_date": market_date,
        "updated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "stock_count": len(results),
        "summary": {
            "up_count": up_count,
            "down_count": down_count,
            "flat_count": flat_count,
            "avg_change_pct": avg_chg,
            "avg_range_pct": avg_range,
            "total_turnover_oku": total_turnover_oku,
            "macro": macro_summary,
            "market_mood": market_mood,
            "sector_ranking": sector_ranking[:8],
            "top_turnover_codes": [r["code"] for r in results[:10]],
            "top_daytrade_codes": [r["code"] for r in by_score[:10]],
            "bullish_codes": [r["code"] for r in results if r["has_bullish"] and not r["has_caution"]][:12],
            "caution_codes": [r["code"] for r in results if r["has_caution"]][:12],
        },
        "stocks": results,
    }

    SNAPSHOT_DIR.mkdir(parents=True, exist_ok=True)
    date_path = SNAPSHOT_DIR / f"{market_date}.json"
    latest_path = SNAPSHOT_DIR / "latest.json"
    # ファイルサイズを抑えて静的公開の読み込みを爆速化（separators圧縮）
    payload = json.dumps(snapshot, ensure_ascii=False, separators=(",", ":"))
    date_path.write_text(payload, encoding="utf-8")
    latest_path.write_text(payload, encoding="utf-8")

    # 1分足データを銘柄別ファイルとして出力（オンデマンド読込で爆速化）
    if intraday_1m_exports:
        dir_1m = SNAPSHOT_DIR / "intraday_1m" / market_date
        dir_1m.mkdir(parents=True, exist_ok=True)
        for code, obj in intraday_1m_exports.items():
            (dir_1m / f"{code}.json").write_text(
                json.dumps(obj, ensure_ascii=False, separators=(",", ":")),
                encoding="utf-8",
            )

    # 静的サイト（GitHub Pages等）用の日付一覧 index.json を同時出力
    dates = sorted([p.stem for p in SNAPSHOT_DIR.glob("20*.json")], reverse=True)
    index_payload = json.dumps(
        {"dates": dates, "latest": market_date, "updated_at": snapshot["updated_at"]},
        ensure_ascii=False,
        indent=2,
    )
    (SNAPSHOT_DIR / "index.json").write_text(index_payload, encoding="utf-8")

    return snapshot
