from __future__ import annotations

import csv
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import pandas as pd
import yfinance as yf

BASE_DIR = Path(__file__).resolve().parent.parent
CONFIG_PATH = BASE_DIR / "config" / "watchlist.csv"
PICK50_PATH = BASE_DIR / "config" / "daytrade_pick50.csv"
DATA_DIR = BASE_DIR / "data"
DAILY_DIR = DATA_DIR / "daily"
INTRADAY_DIR = DATA_DIR / "intraday"
INTRADAY_1M_DIR = DATA_DIR / "intraday_1m"
MACRO_DIR = DATA_DIR / "macro"
SNAPSHOT_DIR = DATA_DIR / "snapshots"
REPORTS_DIR = BASE_DIR / "reports"

MACRO_SPECS = [
    {"key": "nikkei", "ticker": "^N225", "name": "日経平均", "is_overnight": False, "unit": "円"},
    {"key": "topix", "ticker": "1306.T", "name": "TOPIX", "is_overnight": False, "unit": "円"},
    {"key": "usdjpy", "ticker": "JPY=X", "name": "ドル円", "is_overnight": False, "unit": "円"},
    {"key": "nasdaq", "ticker": "^IXIC", "name": "米ナスダック", "is_overnight": True, "unit": "pt"},
    {"key": "sox", "ticker": "^SOX", "name": "米SOX半導体", "is_overnight": True, "unit": "pt"},
]


def ensure_directories() -> None:
    for d in (DAILY_DIR, INTRADAY_DIR, INTRADAY_1M_DIR, MACRO_DIR, SNAPSHOT_DIR, REPORTS_DIR):
        d.mkdir(parents=True, exist_ok=True)


def load_watchlist(path: Path = CONFIG_PATH) -> List[Dict[str, str]]:
    """watchlist.csv を読み込む（UTF-8 / UTF-8-SIG / CP932 に対応）。"""
    raw_bytes = path.read_bytes()
    text: Optional[str] = None
    for enc in ("utf-8-sig", "utf-8", "cp932"):
        try:
            text = raw_bytes.decode(enc)
            break
        except UnicodeDecodeError:
            continue
    if text is None:
        raise ValueError(f"watchlist.csv の文字コードを判別できませんでした: {path}")

    rows: List[Dict[str, str]] = []
    reader = csv.DictReader(text.splitlines())
    for row in reader:
        code = (row.get("code") or "").strip()
        if not code:
            continue
        ticker = code if code.endswith(".T") else f"{code}.T"
        clean_code = code.replace(".T", "")
        rows.append(
            {
                "code": clean_code,
                "ticker": ticker,
                "name": (row.get("name") or clean_code).strip(),
                "group": (row.get("group") or "").strip().upper(),
                "sector": (row.get("sector") or "その他").strip(),
                "tag": (row.get("tag") or "").strip().upper(),
                "memo": (row.get("memo") or "").strip(),
            }
        )
    return rows


def load_pick50(path: Path = PICK50_PATH) -> List[Dict[str, str]]:
    """普段のデイトレ向き厳選50銘柄（別枠リスト）を読み込む。"""
    if not path.exists():
        return []
    return load_watchlist(path)


def _extract_ticker_df(downloaded: pd.DataFrame, ticker: str, single: bool) -> pd.DataFrame:
    """yfinance.download の戻り値（単一/複数・MultiIndex）から1銘柄分のOHLCVを抽出する。"""
    if downloaded is None or downloaded.empty:
        return pd.DataFrame()

    if isinstance(downloaded.columns, pd.MultiIndex):
        level0 = downloaded.columns.get_level_values(0)
        level1 = downloaded.columns.get_level_values(1)
        if ticker in level0:
            df = downloaded[ticker].copy()
        elif ticker in level1:
            df = downloaded.xs(ticker, axis=1, level=1).copy()
        elif single:
            df = downloaded.droplevel(1, axis=1).copy()
        else:
            return pd.DataFrame()
    else:
        df = downloaded.copy()

    cols = [c for c in ("Open", "High", "Low", "Close", "Volume") if c in df.columns]
    if len(cols) < 5:
        return pd.DataFrame()
    df = df[["Open", "High", "Low", "Close", "Volume"]].copy()
    for col in ("Open", "High", "Low", "Close", "Volume"):
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna(subset=["Open", "High", "Low", "Close"])
    df["Volume"] = df["Volume"].fillna(0)
    return df


def _normalize_index_jst(df: pd.DataFrame, is_intraday: bool) -> pd.DataFrame:
    if df.empty:
        return df
    idx = pd.to_datetime(df.index)
    if is_intraday:
        if idx.tz is None:
            idx = idx.tz_localize("UTC").tz_convert("Asia/Tokyo")
        else:
            idx = idx.tz_convert("Asia/Tokyo")
    else:
        if idx.tz is not None:
            idx = idx.tz_convert("Asia/Tokyo").tz_localize(None)
        idx = idx.normalize()
    df = df.copy()
    df.index = idx
    df = df[~df.index.duplicated(keep="last")].sort_index()
    return df


def _filter_tse_session(df: pd.DataFrame) -> pd.DataFrame:
    """東証の立会時間（09:00〜11:30、12:30〜15:30）のバーのみを残す。"""
    if df.empty:
        return df
    hm = df.index.strftime("%H:%M")
    mask = ((hm >= "09:00") & (hm <= "11:30")) | ((hm >= "12:30") & (hm <= "15:30"))
    return df.loc[mask].copy()


def _save_and_merge_csv(df: pd.DataFrame, path: Path, is_intraday: bool) -> pd.DataFrame:
    """既存CSVとマージして保存し、過去の5分足・日足データをローカルに蓄積する。"""
    if df.empty:
        return df
    if path.exists():
        try:
            old = pd.read_csv(path, index_col=0, parse_dates=True)
            old = _normalize_index_jst(old, is_intraday=is_intraday)
            merged = pd.concat([old, df])
            merged = merged[~merged.index.duplicated(keep="last")].sort_index()
        except Exception:
            merged = df
    else:
        merged = df
    # 5分足は最大60営業日分程度（約4500行）まで保持して肥大化を防ぐ
    if is_intraday and len(merged) > 5000:
        merged = merged.iloc[-5000:]
    merged.to_csv(path, encoding="utf-8")
    return merged


def fetch_all_market_data(
    watchlist: List[Dict[str, str]],
    progress_callback: Optional[Callable[[int, str], None]] = None,
) -> Tuple[Dict[str, pd.DataFrame], Dict[str, pd.DataFrame], List[str]]:
    """
    全銘柄の日足（6ヶ月分）と5分足（直近5日分）を無料取得し、ローカルに保存する。
    戻り値: (daily_map, intraday_map, errors)
    """
    ensure_directories()
    tickers = [item["ticker"] for item in watchlist]
    daily_map: Dict[str, pd.DataFrame] = {}
    intraday_map: Dict[str, pd.DataFrame] = {}
    errors: List[str] = []

    def report(pct: int, msg: str) -> None:
        if progress_callback:
            progress_callback(pct, msg)

    report(5, f"{len(tickers)}銘柄の日足データ（過去6ヶ月分）を取得中...")

    # 1) 日足をバッチ取得（25銘柄ずつで安定性を高める）
    batch_size = 25
    total_batches = (len(tickers) + batch_size - 1) // batch_size
    for b_idx in range(total_batches):
        batch = tickers[b_idx * batch_size : (b_idx + 1) * batch_size]
        pct = 10 + int(30 * (b_idx / max(total_batches, 1)))
        report(pct, f"日足データ取得中 ({b_idx + 1}/{total_batches}バッチ)...")
        try:
            dl = yf.download(
                tickers=batch,
                period="6mo",
                interval="1d",
                group_by="ticker",
                auto_adjust=False,
                threads=True,
                progress=False,
            )
            single = len(batch) == 1
            for t in batch:
                code = t.replace(".T", "")
                df = _extract_ticker_df(dl, t, single=single)
                df = _normalize_index_jst(df, is_intraday=False)
                if df.empty:
                    errors.append(f"{code}: 日足データ取得失敗")
                    continue
                saved = _save_and_merge_csv(df, DAILY_DIR / f"{code}.csv", is_intraday=False)
                daily_map[code] = saved
        except Exception as e:
            errors.append(f"日足バッチ{b_idx + 1}取得エラー: {e}")

    # 2) 5分足（日中足）をバッチ取得
    report(45, f"{len(tickers)}銘柄の5分足（日中値動き・VWAP計算用）を取得中...")
    for b_idx in range(total_batches):
        batch = tickers[b_idx * batch_size : (b_idx + 1) * batch_size]
        pct = 45 + int(40 * (b_idx / max(total_batches, 1)))
        report(pct, f"5分足データ取得中 ({b_idx + 1}/{total_batches}バッチ)...")
        try:
            dl = yf.download(
                tickers=batch,
                period="5d",
                interval="5m",
                group_by="ticker",
                auto_adjust=False,
                prepost=True,
                threads=True,
                progress=False,
            )
            single = len(batch) == 1
            for t in batch:
                code = t.replace(".T", "")
                df = _extract_ticker_df(dl, t, single=single)
                df = _normalize_index_jst(df, is_intraday=True)
                df = _filter_tse_session(df)
                if df.empty:
                    continue
                saved = _save_and_merge_csv(df, INTRADAY_DIR / f"{code}.csv", is_intraday=True)
                intraday_map[code] = saved
        except Exception as e:
            errors.append(f"5分足バッチ{b_idx + 1}取得エラー: {e}")

    report(82, "5分足データの保存が完了しました。")
    return daily_map, intraday_map, errors


def fetch_intraday_1m_data(
    watchlist: List[Dict[str, str]],
    progress_callback: Optional[Callable[[int, str], None]] = None,
) -> Tuple[Dict[str, pd.DataFrame], List[str]]:
    """
    全銘柄の1分足（直近2日分）を無料取得し、ローカルに保存する。
    前日終盤〜当日寄り付きの連続性を持たせることで朝イチからBB・RSI・MACDを算出できる。
    """
    ensure_directories()
    tickers = [item["ticker"] for item in watchlist]
    intraday_1m_map: Dict[str, pd.DataFrame] = {}
    errors: List[str] = []

    def report(pct: int, msg: str) -> None:
        if progress_callback:
            progress_callback(pct, msg)

    batch_size = 20
    total_batches = (len(tickers) + batch_size - 1) // batch_size
    for b_idx in range(total_batches):
        batch = tickers[b_idx * batch_size : (b_idx + 1) * batch_size]
        pct = 82 + int(7 * (b_idx / max(total_batches, 1)))
        report(pct, f"1分足データ取得中 ({b_idx + 1}/{total_batches}バッチ)...")
        try:
            dl = yf.download(
                tickers=batch,
                period="2d",
                interval="1m",
                group_by="ticker",
                auto_adjust=False,
                prepost=True,
                threads=True,
                progress=False,
            )
            single = len(batch) == 1
            for t in batch:
                code = t.replace(".T", "")
                df = _extract_ticker_df(dl, t, single=single)
                df = _normalize_index_jst(df, is_intraday=True)
                df = _filter_tse_session(df)
                if df.empty:
                    # 取得失敗時はローカルキャッシュがあればフォールバック
                    cache_path = INTRADAY_1M_DIR / f"{code}.csv"
                    if cache_path.exists():
                        try:
                            old = pd.read_csv(cache_path, index_col=0, parse_dates=True)
                            intraday_1m_map[code] = _normalize_index_jst(old, is_intraday=True)
                        except Exception:
                            pass
                    continue
                saved = _save_and_merge_csv(df, INTRADAY_1M_DIR / f"{code}.csv", is_intraday=True)
                intraday_1m_map[code] = saved
        except Exception as e:
            errors.append(f"1分足バッチ{b_idx + 1}取得エラー: {e}")

    return intraday_1m_map, errors


def fetch_macro_indicators() -> Dict[str, pd.DataFrame]:
    """日経平均・TOPIX ETF・ドル円・米ナスダック・米SOX指数を無料取得して保存する。"""
    ensure_directories()
    macro_map: Dict[str, pd.DataFrame] = {}
    tickers = [m["ticker"] for m in MACRO_SPECS]
    try:
        dl = yf.download(
            tickers=tickers,
            period="1mo",
            interval="1d",
            group_by="ticker",
            auto_adjust=False,
            threads=True,
            progress=False,
        )
    except Exception:
        dl = pd.DataFrame()

    for spec in MACRO_SPECS:
        t = spec["ticker"]
        key = spec["key"]
        df = pd.DataFrame()
        if dl is not None and not dl.empty:
            try:
                if isinstance(dl.columns, pd.MultiIndex):
                    if t in dl.columns.get_level_values(0):
                        sub = dl[t].copy()
                    elif t in dl.columns.get_level_values(1):
                        sub = dl.xs(t, axis=1, level=1).copy()
                    else:
                        sub = pd.DataFrame()
                else:
                    sub = dl.copy()
                if not sub.empty and "Close" in sub.columns:
                    sub["Close"] = pd.to_numeric(sub["Close"], errors="coerce")
                    sub = sub.dropna(subset=["Close"])
                    for col in ("Open", "High", "Low"):
                        if col not in sub.columns:
                            sub[col] = sub["Close"]
                        else:
                            sub[col] = pd.to_numeric(sub[col], errors="coerce").fillna(sub["Close"])
                    sub["Volume"] = pd.to_numeric(sub.get("Volume", 0), errors="coerce").fillna(0)
                    df = sub[["Open", "High", "Low", "Close", "Volume"]].copy()
                    df = _normalize_index_jst(df, is_intraday=False)
            except Exception:
                df = pd.DataFrame()
        if not df.empty:
            saved = _save_and_merge_csv(df, MACRO_DIR / f"{key}.csv", is_intraday=False)
            macro_map[key] = saved
        elif (MACRO_DIR / f"{key}.csv").exists():
            try:
                old = pd.read_csv(MACRO_DIR / f"{key}.csv", index_col=0, parse_dates=True)
                macro_map[key] = _normalize_index_jst(old, is_intraday=False)
            except Exception:
                pass
    return macro_map
