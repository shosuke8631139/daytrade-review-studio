from __future__ import annotations

import json
import shutil
from pathlib import Path

from src.analyzer import analyze_all_stocks
from src.fetcher import BASE_DIR, REPORTS_DIR, SNAPSHOT_DIR, fetch_all_market_data, fetch_intraday_1m_data, fetch_macro_indicators, load_pick50, load_watchlist
from src.ranking import fetch_tse_turnover_ranking, fetch_tse_volume_top500, merge_watchlist_with_tse_ranking
from src.reporter import generate_markdown_report

DOCS_DIR = BASE_DIR / "docs"
STATIC_DIR = BASE_DIR / "static"


def sync_public_site(max_days: int = 15, max_1m_days: int = 5) -> Path:
    """GitHub Pages 等へそのまま公開できる docs/ フォルダを最新状態に同期する。"""
    docs_snap = DOCS_DIR / "data" / "snapshots"
    docs_rep = DOCS_DIR / "reports"
    docs_snap.mkdir(parents=True, exist_ok=True)
    docs_rep.mkdir(parents=True, exist_ok=True)

    # index.html と Jekyll 無効化用 .nojekyll を配置
    shutil.copy2(STATIC_DIR / "index.html", DOCS_DIR / "index.html")
    (DOCS_DIR / ".nojekyll").write_text("", encoding="utf-8")

    # 最新スナップショット＋直近 max_days 営業日分＋出来高500社データをコピー
    for name in ("latest.json", "index.json", "volume_top500.json"):
        src = SNAPSHOT_DIR / name
        if src.exists():
            shutil.copy2(src, docs_snap / name)

    dated_snaps = sorted(SNAPSHOT_DIR.glob("20*.json"), reverse=True)
    keep_names = {p.name for p in dated_snaps[:max_days]}
    for p in dated_snaps[:max_days]:
        shutil.copy2(p, docs_snap / p.name)
    for old in docs_snap.glob("20*.json"):
        if old.name not in keep_names:
            old.unlink(missing_ok=True)

    # 1分足オンデマンドJSON（直近 max_1m_days 営業日分）を同期
    src_1m_root = SNAPSHOT_DIR / "intraday_1m"
    docs_1m_root = docs_snap / "intraday_1m"
    if src_1m_root.exists():
        docs_1m_root.mkdir(parents=True, exist_ok=True)
        dated_1m_dirs = sorted([d for d in src_1m_root.iterdir() if d.is_dir()], key=lambda p: p.name, reverse=True)
        keep_1m_names = {d.name for d in dated_1m_dirs[:max_1m_days]}
        for d in dated_1m_dirs[:max_1m_days]:
            dst_dir = docs_1m_root / d.name
            dst_dir.mkdir(parents=True, exist_ok=True)
            for f in d.glob("*.json"):
                shutil.copy2(f, dst_dir / f.name)
        for old_dir in docs_1m_root.iterdir():
            if old_dir.is_dir() and old_dir.name not in keep_1m_names:
                shutil.rmtree(old_dir, ignore_errors=True)

    # レポートも同様に同期
    latest_rep = REPORTS_DIR / "latest_振り返りレポート.md"
    if latest_rep.exists():
        shutil.copy2(latest_rep, docs_rep / latest_rep.name)
    dated_reps = sorted(REPORTS_DIR.glob("20*_振り返りレポート.md"), reverse=True)
    keep_reps = {p.name for p in dated_reps[:max_days]}
    for p in dated_reps[:max_days]:
        shutil.copy2(p, docs_rep / p.name)
    for old in docs_rep.glob("20*_振り返りレポート.md"):
        if old.name not in keep_reps:
            old.unlink(missing_ok=True)

    return DOCS_DIR


def run_pipeline(progress_callback=None):
    base_watchlist = load_watchlist()
    if progress_callback:
        progress_callback(3, "東証・全市場の最新売買代金ランキング（1〜100位）を取得中...")
    tse_ranking = fetch_tse_turnover_ranking(pages=2, exclude_etf=True)
    watchlist = merge_watchlist_with_tse_ranking(
        base_watchlist, tse_ranking, top_overall_keep=10, max_under_90man=35
    )
    # 別枠：普段のデイトレ向き厳選50銘柄を合流（既存と重複する銘柄には is_pick50 フラグのみ付与）
    pick50_list = load_pick50()
    by_code = {item["code"]: item for item in watchlist}
    tse_by_code = {item["code"]: item for item in tse_ranking}
    for p in pick50_list:
        code = p["code"]
        if code in by_code:
            by_code[code]["is_pick50"] = True
        else:
            entry = dict(p)
            entry["is_pick50"] = True
            entry["is_dynamic"] = False
            tse_hit = tse_by_code.get(code)
            if tse_hit:
                entry["tse_rank"] = tse_hit["tse_rank"]
                entry["in_tse_top"] = True
                entry["tse_turnover_oku"] = tse_hit["tse_turnover_oku"]
            else:
                entry["tse_rank"] = None
                entry["in_tse_top"] = False
            watchlist.append(entry)
            by_code[code] = entry
    daily_map, intraday_map, errors = fetch_all_market_data(
        watchlist, progress_callback=progress_callback
    )
    intraday_1m_map, errors_1m = fetch_intraday_1m_data(
        watchlist, progress_callback=progress_callback
    )
    errors.extend(errors_1m)
    if progress_callback:
        progress_callback(89, "日経平均・ドル円・米SOXと東証・出来高上位500社を取得中...")
    macro_map = fetch_macro_indicators()
    vol500 = fetch_tse_volume_top500(pages=10)
    if vol500.get("count", 0) > 0:
        SNAPSHOT_DIR.mkdir(parents=True, exist_ok=True)
        (SNAPSHOT_DIR / "volume_top500.json").write_text(
            json.dumps(vol500, ensure_ascii=False, separators=(",", ":")),
            encoding="utf-8",
        )
    if progress_callback:
        progress_callback(92, "ボリンジャーバンド・RSI・MACD・相対強度(RS)と日本語解説を生成中...")
    snapshot = analyze_all_stocks(
        watchlist, daily_map, intraday_map, macro_map=macro_map, intraday_1m_map=intraday_1m_map
    )
    if progress_callback:
        progress_callback(95, "Markdown振り返りレポートと公開用ファイルを出力中...")
    report_path = generate_markdown_report(snapshot)
    sync_public_site()
    if progress_callback:
        progress_callback(100, f"完了しました！（{snapshot['stock_count']}銘柄・基準日 {snapshot['market_date']}）")
    return snapshot, report_path, errors


if __name__ == "__main__":
    def _cli_progress(pct: int, msg: str) -> None:
        print(f"[{pct:3d}%] {msg}", flush=True)

    snapshot, report_path, errors = run_pipeline(progress_callback=_cli_progress)
    print(f"\n分析銘柄数: {snapshot['stock_count']}銘柄")
    print(f"基準日: {snapshot['market_date']}")
    print(f"レポート出力先: {report_path}")
    print(f"公開用サイト出力先: {DOCS_DIR}")
    if errors:
        print("\n警告・スキップ:")
        for e in errors:
            print(f"  - {e}")
