from __future__ import annotations

import re
import time
from datetime import datetime
from typing import Any, Dict, List

import requests
from bs4 import BeautifulSoup


RANKING_URL = "https://finance.yahoo.co.jp/stocks/ranking/tradingValueHigh"
VOLUME_RANKING_URL = "https://finance.yahoo.co.jp/stocks/ranking/volume"


def _clean_company_name(raw: str) -> str:
    name = raw.replace("(株)", "").replace("（株）", "").strip()
    return re.sub(r"\s+", " ", name)


def _parse_number(text: str) -> float:
    m = re.search(r"([0-9][0-9,]*(?:\.[0-9]+)?)", text or "")
    if not m:
        return 0.0
    try:
        return float(m.group(1).replace(",", ""))
    except ValueError:
        return 0.0


def fetch_tse_turnover_ranking(pages: int = 2, exclude_etf: bool = True) -> List[Dict[str, Any]]:
    """
    Yahoo!ファイナンスの「東証・全市場 売買代金ランキング」から当日上位銘柄を取得する。
    取得失敗時は空リストを返し、既存の watchlist.csv 運用を止めない安全設計。
    """
    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/125.0.0.0 Safari/537.36"
    }
    ranked: List[Dict[str, Any]] = []
    seen_codes = set()
    stock_rank = 0

    for page in range(1, pages + 1):
        try:
            res = requests.get(
                RANKING_URL,
                params={"market": "all", "term": "daily", "page": str(page)},
                headers=headers,
                timeout=12,
            )
            if res.status_code != 200:
                continue
        except Exception:
            continue

        soup = BeautifulSoup(res.text, "html.parser")
        for tr in soup.select("tr"):
            cells = tr.select("th, td")
            if len(cells) < 5:
                continue
            rank_raw = cells[0].get_text(" ", strip=True)
            if not rank_raw.isdigit():
                continue
            overall_rank = int(rank_raw)

            info_text = cells[1].get_text(" ", strip=True)
            # 例: "イビデン(株) 4062 東証PRM 掲示板"
            m = re.search(r"^(.+?)\s+([1-9][0-9]{2}[0-9A-Z])\s+(東証\S+)", info_text)
            if not m:
                continue
            name = _clean_company_name(m.group(1))
            code = m.group(2).upper()
            market = m.group(3)

            if exclude_etf and ("ETF" in market or "ETN" in market or "REIT" in market):
                continue
            if code in seen_codes:
                continue
            seen_codes.add(code)

            stock_rank += 1
            price = _parse_number(cells[2].get_text(" ", strip=True))
            turnover_yen = _parse_number(cells[4].get_text(" ", strip=True))
            lot_man = round((price * 100.0) / 10000.0, 1) if price > 0 else 0.0

            ranked.append(
                {
                    "tse_rank": stock_rank,          # ETF除く東証個別株の売買代金順位 (1, 2, 3...)
                    "overall_rank": overall_rank,    # ETF含む全市場順位
                    "code": code,
                    "ticker": f"{code}.T",
                    "name": name,
                    "market": market,
                    "price": price,
                    "lot_man": lot_man,
                    "tse_turnover_oku": round(turnover_yen / 1e8, 2) if turnover_yen > 0 else None,
                }
            )
    return ranked


def merge_watchlist_with_tse_ranking(
    base_watchlist: List[Dict[str, str]],
    tse_ranking: List[Dict[str, Any]],
    top_overall_keep: int = 10,
    max_under_90man: int = 35,
) -> List[Dict[str, Any]]:
    """
    固定の watchlist.csv に、当日の東証売買代金ランキング上位を自動統合する。
    - 東証個別株TOP10は地合い把握の主役として無条件で収録
    - さらに100株90万円以下（株価9,000円以下）の東証上位35銘柄を自動収録
    - 既存watchlistにある銘柄にも tse_rank / tse_turnover_oku を付与
    """
    rank_by_code: Dict[str, Dict[str, Any]] = {r["code"]: r for r in tse_ranking}
    merged: List[Dict[str, Any]] = []
    existing_codes = set()

    # 1) 既存watchlist銘柄に東証順位情報を付与
    for item in base_watchlist:
        code = item["code"]
        existing_codes.add(code)
        r = rank_by_code.get(code)
        entry: Dict[str, Any] = dict(item)
        entry["tse_rank"] = r["tse_rank"] if r else None
        entry["tse_market"] = r["market"] if r else ""
        entry["tse_turnover_oku"] = r["tse_turnover_oku"] if r else None
        entry["in_tse_top"] = bool(r and r["tse_rank"] <= 50)
        entry["is_dynamic"] = False
        merged.append(entry)

    # 2) 当日ランキングから監視リスト外の「今日動いた主役」を自動追加
    under90_count = 0
    for r in tse_ranking:
        code = r["code"]
        is_top10 = r["tse_rank"] <= top_overall_keep
        is_under90 = r["price"] > 0 and r["price"] <= 9000.0
        if is_under90:
            under90_count += 1

        should_include = is_top10 or (is_under90 and under90_count <= max_under_90man)
        if not should_include or code in existing_codes:
            continue

        existing_codes.add(code)
        group = "A" if r["lot_man"] <= 30.0 else ("B" if r["lot_man"] <= 90.0 else "OVER")
        merged.append(
            {
                "code": code,
                "ticker": r["ticker"],
                "name": r["name"],
                "group": group,
                "sector": f"東証ランキング({r['market'].replace('東証', '')})",
                "tag": "RANK",
                "memo": f"本日の東証・売買代金ランキング {r['tse_rank']}位（自動ピックアップ）",
                "tse_rank": r["tse_rank"],
                "tse_market": r["market"],
                "tse_turnover_oku": r["tse_turnover_oku"],
                "in_tse_top": True,
                "is_dynamic": True,
            }
        )

    return merged


def _parse_signed_change(text: str) -> tuple[float, float]:
    """例: '+164 +1.73 %' や '-16.5 -0.59 %' から (前日比円, 前日比%) を抽出する。"""
    nums = re.findall(r"[+-]?[0-9][0-9,]*(?:\.[0-9]+)?", text or "")
    chg = float(nums[0].replace(",", "")) if len(nums) >= 1 else 0.0
    chg_pct = float(nums[1].replace(",", "")) if len(nums) >= 2 else 0.0
    return chg, chg_pct


def fetch_tse_volume_top500(pages: int = 10) -> Dict[str, Any]:
    """
    Yahoo!ファイナンス「東証・全市場 出来高ランキング」から上位500社（50件×10ページ）を取得する。
    画面を重くしないよう、軽量な専用JSONとして保存する。
    """
    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/125.0.0.0 Safari/537.36"
    }
    session = requests.Session()
    items: List[Dict[str, Any]] = []
    seen = set()
    date_label = ""

    for page in range(1, pages + 1):
        try:
            res = session.get(
                VOLUME_RANKING_URL,
                params={"market": "all", "term": "daily", "page": str(page)},
                headers=headers,
                timeout=12,
            )
            if res.status_code != 200:
                continue
        except Exception:
            continue

        soup = BeautifulSoup(res.text, "html.parser")
        for tr in soup.select("tr"):
            cells = tr.select("th, td")
            if len(cells) < 5:
                continue
            rank_raw = cells[0].get_text(" ", strip=True)
            if not rank_raw.isdigit():
                continue
            rank = int(rank_raw)

            info_text = cells[1].get_text(" ", strip=True)
            m = re.search(r"^(.+?)\s+([1-9][0-9]{2}[0-9A-Z])\s+(東証\S+)", info_text)
            if not m:
                continue
            name = _clean_company_name(m.group(1))
            code = m.group(2).upper()
            market = m.group(3)
            if code in seen:
                continue
            seen.add(code)

            price_text = cells[2].get_text(" ", strip=True)
            if not date_label:
                dm = re.search(r"(\d{2}/\d{2})", price_text)
                if dm:
                    date_label = dm.group(1)
            price = _parse_number(price_text)
            chg, chg_pct = _parse_signed_change(cells[3].get_text(" ", strip=True))
            volume = int(_parse_number(cells[4].get_text(" ", strip=True)))
            lot_man = round((price * 100.0) / 10000.0, 1) if price > 0 else 0.0
            est_turnover_oku = round((price * volume) / 1e8, 2) if price > 0 and volume > 0 else 0.0
            band = "A" if lot_man <= 30.0 else ("B" if lot_man <= 90.0 else "OVER")

            items.append(
                {
                    "rank": rank,
                    "code": code,
                    "name": name,
                    "market": market,
                    "is_etf": ("ETF" in market or "ETN" in market or "REIT" in market),
                    "price": price,
                    "change": chg,
                    "change_pct": chg_pct,
                    "volume": volume,
                    "lot_man": lot_man,
                    "price_band": band,
                    "est_turnover_oku": est_turnover_oku,
                }
            )
        if page < pages:
            time.sleep(0.12)

    return {
        "date_label": date_label,
        "updated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "count": len(items),
        "items": items,
    }
