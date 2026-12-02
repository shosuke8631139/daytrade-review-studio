from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List

from .fetcher import REPORTS_DIR


def _fmt_price(val: Any) -> str:
    if val is None:
        return "-"
    v = float(val)
    if abs(v - round(v)) < 0.05:
        return f"{int(round(v)):,}円"
    return f"{v:,.1f}円"


def generate_markdown_report(snapshot: Dict[str, Any]) -> Path:
    """日次の振り返りMarkdownレポートを生成・保存し、ファイルパスを返す。"""
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    market_date = snapshot["market_date"]
    updated_at = snapshot["updated_at"]
    summary = snapshot["summary"]
    stocks: List[Dict[str, Any]] = snapshot["stocks"]
    mood = summary.get("market_mood") or {}

    lines: List[str] = []
    lines.append(f"# 日本株デイトレ振り返りレポート（{market_date}）")
    lines.append("")
    lines.append(f"- **データ基準日**: {market_date}（更新時刻: {updated_at}）")
    lines.append(f"- **対象銘柄数**: {snapshot['stock_count']}銘柄（A帯：30万円以下 / B帯：30万〜90万円目安）")
    lines.append(
        f"- **50銘柄の地合い**: 上昇 **{summary['up_count']}** / 下落 **{summary['down_count']}** / 変わらず **{summary['flat_count']}**（平均騰落率 **{summary['avg_change_pct']:+.2f}%** / 平均日中値幅 **{summary['avg_range_pct']:.2f}%**）"
    )
    lines.append(f"- **対象銘柄の合計概算売買代金**: 約 **{summary['total_turnover_oku']:,.1f}億円**")
    macro = summary.get("macro") or {}
    if macro:
        m_bits = []
        for k in ("nikkei", "topix", "usdjpy", "nasdaq", "sox"):
            if k in macro:
                m = macro[k]
                ov = "(前夜)" if m.get("is_overnight") else ""
                m_bits.append(f"{m['name']} {m['close']:,.1f} ({m['change_pct']:+.2f}%){ov}")
        if m_bits:
            lines.append(f"- **外部マクロ環境**: {' / '.join(m_bits)}")
    if mood:
        lines.append(f"- **今日の相場ムード**: **{mood.get('title', '')}** — {mood.get('desc', '')}")
    lines.append("")
    lines.append("> ※このレポートは学習・振り返り用であり、投資助言ではありません。")
    lines.append("")

    # メイン監視銘柄サマリー
    main_stocks = [s for s in stocks if s.get("is_main")]
    if main_stocks:
        lines.append(f"## 👑 メイン監視グループ（{len(main_stocks)}銘柄・売買代金順）")
        lines.append("")
        lines.append("| 全体順位 | コード | 銘柄名 | 帯(100株) | 終値 | 前日比 | 値幅 | 売買代金 | RSI(14) | 主なサイン |")
        lines.append("|:---:|:---:|:---|:---:|---:|---:|---:|---:|---:|:---|")
        for s in main_stocks:
            sig_names = " / ".join(sig["name"] for sig in s["signals"][:2])
            rsi_txt = f"{s['rsi14']:.0f}" if s.get("rsi14") is not None else "-"
            lines.append(
                f"| {s['turnover_rank']} | {s['code']} | **{s['name']}** | {s['price_band']}({s['lot_man']:.0f}万) | {_fmt_price(s['close'])} | {s['change_pct']:+.2f}% | {s['range_pct']:.2f}% | {s['turnover_oku']:,.1f}億 | {rsi_txt} | {sig_names} |"
            )
        lines.append("")

    # 別枠監視銘柄サマリー
    sub_stocks = [s for s in stocks if s.get("is_sub")]
    if sub_stocks:
        lines.append(f"## ⚡ 別枠監視グループ（{len(sub_stocks)}銘柄・売買代金順）")
        lines.append("")
        lines.append("| 全体順位 | コード | 銘柄名 | 帯(100株) | 終値 | 前日比 | 値幅 | 売買代金 | RSI(14) | 主なサイン |")
        lines.append("|:---:|:---:|:---|:---:|---:|---:|---:|---:|---:|:---|")
        for s in sub_stocks:
            sig_names = " / ".join(sig["name"] for sig in s["signals"][:2])
            rsi_txt = f"{s['rsi14']:.0f}" if s.get("rsi14") is not None else "-"
            lines.append(
                f"| {s['turnover_rank']} | {s['code']} | **{s['name']}** | {s['price_band']}({s['lot_man']:.0f}万) | {_fmt_price(s['close'])} | {s['change_pct']:+.2f}% | {s['range_pct']:.2f}% | {s['turnover_oku']:,.1f}億 | {rsi_txt} | {sig_names} |"
            )
        lines.append("")

    # 業種別資金ランキング
    sec_list = summary.get("sector_ranking") or []
    if sec_list:
        lines.append("## 0. 資金が集まった業種トップ5")
        lines.append("")
        lines.append("| 業種 | 銘柄数 | 合計売買代金 | 平均騰落率 | 平均値幅 |")
        lines.append("|:---|:---:|---:|---:|---:|")
        for sec in sec_list[:5]:
            lines.append(
                f"| **{sec['sector']}** | {sec['count']} | {sec['turnover_oku']:,.1f}億 | {sec['avg_change_pct']:+.2f}% | {sec['avg_range_pct']:.2f}% |"
            )
        lines.append("")

    # 1. 東証売買代金トップ15（本物の東証順位）
    lines.append("## 1. 🏆 東証・売買代金ランキング TOP15（今日いちばんお金が動いた主役）")
    lines.append("")
    lines.append("| 順位 | 東証順位 | コード | 銘柄名 | 帯(100株) | 終値 | 前日比 | 値幅 | 売買代金 | RSI(14) | 主なサイン |")
    lines.append("|:---:|:---:|:---:|:---|:---:|---:|---:|---:|---:|---:|:---|")
    for s in stocks[:15]:
        sig_names = " / ".join(sig["name"] for sig in s["signals"][:2])
        rsi_txt = f"{s['rsi14']:.0f}" if s.get("rsi14") is not None else "-"
        tse_txt = f"🏆東証{s['tse_rank']}位" if s.get("tse_rank") else "-"
        new_mark = " 🆕" if s.get("is_dynamic") else ""
        lines.append(
            f"| {s['turnover_rank']} | {tse_txt} | {s['code']} | **{s['name']}**{new_mark} | {s['price_band']}({s['lot_man']:.0f}万) | {_fmt_price(s['close'])} | {s['change_pct']:+.2f}% | {s['range_pct']:.2f}% | {s['turnover_oku']:,.1f}億 | {rsi_txt} | {sig_names} |"
        )
    lines.append("")

    # 2. デイトレ適性トップ10
    by_dt = sorted(stocks, key=lambda x: x["daytrade_score"], reverse=True)[:10]
    lines.append("## 2. 今日のデイトレ適性トップ10（値幅 × 売買代金 × 出来高急増）")
    lines.append("")
    lines.append("| 適性順位 | コード | 銘柄名 | スコア | 帯(100株) | 前日比 | 値幅 | 売買代金 | 主なサイン |")
    lines.append("|:---:|:---:|:---|---:|:---:|---:|---:|---:|:---|")
    for s in by_dt:
        sig_names = " / ".join(sig["name"] for sig in s["signals"][:2])
        lines.append(
            f"| {s['daytrade_rank']} | {s['code']} | **{s['name']}** | {s['daytrade_score']:.1f} | {s['price_band']}({s['lot_man']:.0f}万) | {s['change_pct']:+.2f}% | {s['range_pct']:.2f}% | {s['turnover_oku']:,.1f}億 | {sig_names} |"
        )
    lines.append("")

    # 3. サイン別ピックアップ
    bullish = [s for s in stocks if s["has_bullish"] and not s["has_caution"]][:8]
    caution = [s for s in stocks if s["has_caution"]][:8]

    lines.append("## 3. サイン別ピックアップ")
    lines.append("")
    lines.append("### ✨ 綺麗なローソク足・強気サイン")
    if bullish:
        for s in bullish:
            tags = "・".join(sig["name"] for sig in s["signals"] if sig["type"] == "bullish")
            lines.append(
                f"- **{s['code']} {s['name']}**（{s['price_band']}帯 {s['lot_man']:.0f}万 / 売買代金 {s['turnover_oku']:,.1f}億 / {s['change_pct']:+.2f}%）：`{tags}`"
            )
    else:
        lines.append("- 該当銘柄なし")
    lines.append("")

    lines.append("### ⚠️ 警戒・だまし注意サイン（上ヒゲ・大陰線・VWAP割れ・過熱など）")
    if caution:
        for s in caution:
            tags = "・".join(sig["name"] for sig in s["signals"] if sig["type"] == "caution")
            lines.append(
                f"- **{s['code']} {s['name']}**（{s['price_band']}帯 {s['lot_man']:.0f}万 / 売買代金 {s['turnover_oku']:,.1f}億 / {s['change_pct']:+.2f}%）：`{tags}`"
            )
    else:
        lines.append("- 該当銘柄なし")
    lines.append("")

    # 4. 注目銘柄のくわしい振り返り解説
    featured_codes: List[str] = []
    featured: List[Dict[str, Any]] = []
    for s in stocks[:5] + by_dt[:5]:
        if s["code"] not in featured_codes:
            featured_codes.append(s["code"])
            featured.append(s)
        if len(featured) >= 8:
            break

    lines.append("## 4. 今日の主役銘柄・わかりやすい振り返り解説")
    lines.append("")
    for s in featured:
        com = s["commentary"]
        vwap_txt = _fmt_price(s["vwap"]) if s["vwap"] else "算出なし"
        rsi_txt = f"{s['rsi14']:.1f}" if s.get("rsi14") is not None else "-"
        lines.append(
            f"### {s['code']} {s['name']}（売買代金 {s['turnover_rank']}位：{s['turnover_oku']:,.1f}億円 / 100株 約{s['lot_man']:.1f}万円）"
        )
        lines.append(
            f"- **四本値・指標**: 始 {_fmt_price(s['open'])} / 高 {_fmt_price(s['high'])} / 安 {_fmt_price(s['low'])} / 終 {_fmt_price(s['close'])}（前日比 **{s['change_pct']:+.2f}%** / 値幅 **{s['range_pct']:.2f}%** / VWAP **{vwap_txt}** / RSI(14) **{rsi_txt}**）"
        )
        lines.append(f"- **1. 心の綱引き**: {com['tug_of_war']}")
        lines.append(f"- **2. 大口の動き・テクニカル注意**: {com['whale_check']}")
        lines.append(f"- **3. 今日の振り返りポイント**: {com['review_point']}")
        lines.append(f"- **4. 翌日の注目ライン**: {com['next_day_note']}")
        lines.append("")

    # 5. 全監視銘柄一覧
    lines.append("## 5. 全監視銘柄一覧（売買代金が多い順）")
    lines.append("")
    lines.append("| 順位 | コード | 銘柄名 | 業種 | 帯(100株) | 終値 | 前日比 | 値幅 | 売買代金 | RSI | VWAP | 主サイン |")
    lines.append("|:---:|:---:|:---|:---|:---:|---:|---:|---:|---:|---:|---:|:---|")
    for s in stocks:
        rsi_txt = f"{s['rsi14']:.0f}" if s.get("rsi14") is not None else "-"
        lines.append(
            f"| {s['turnover_rank']} | {s['code']} | {s['name']} | {s['sector']} | {s['price_band']}({s['lot_man']:.0f}万) | {_fmt_price(s['close'])} | {s['change_pct']:+.2f}% | {s['range_pct']:.2f}% | {s['turnover_oku']:,.1f}億 | {rsi_txt} | {_fmt_price(s['vwap'])} | {s['primary_signal']['name']} |"
        )
    lines.append("")

    content = "\n".join(lines)
    report_path = REPORTS_DIR / f"{market_date}_振り返りレポート.md"
    latest_path = REPORTS_DIR / "latest_振り返りレポート.md"
    report_path.write_text(content, encoding="utf-8")
    latest_path.write_text(content, encoding="utf-8")
    return report_path
