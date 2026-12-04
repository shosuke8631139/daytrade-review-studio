from __future__ import annotations

import argparse
import json
import threading
import time
import webbrowser
from pathlib import Path
from typing import Any, Dict, List, Optional

import uvicorn
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse, JSONResponse, PlainTextResponse
from fastapi.staticfiles import StaticFiles

from run_daily import run_pipeline
from src.fetcher import BASE_DIR, REPORTS_DIR, SNAPSHOT_DIR, ensure_directories

ensure_directories()

app = FastAPI(title="日本株デイトレ振り返りスタジオ", version="1.0.0")
STATIC_DIR = BASE_DIR / "static"
STATIC_DIR.mkdir(parents=True, exist_ok=True)
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

_refresh_lock = threading.Lock()
_refresh_state: Dict[str, Any] = {
    "running": False,
    "progress": 0,
    "message": "待機中",
    "errors": [],
    "last_finished_at": None,
}


def _run_refresh_job() -> None:
    global _refresh_state
    try:
        def _cb(pct: int, msg: str) -> None:
            _refresh_state["progress"] = pct
            _refresh_state["message"] = msg

        snapshot, report_path, errors = run_pipeline(progress_callback=_cb)
        _refresh_state["errors"] = errors
        _refresh_state["last_finished_at"] = snapshot.get("updated_at")
        _refresh_state["message"] = (
            f"更新完了：{snapshot['stock_count']}銘柄（基準日 {snapshot['market_date']}）"
        )
        _refresh_state["progress"] = 100
    except Exception as e:
        _refresh_state["errors"] = [str(e)]
        _refresh_state["message"] = f"更新中にエラーが発生しました: {e}"
    finally:
        _refresh_state["running"] = False


@app.get("/")
def index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/dates")
def list_dates() -> Dict[str, List[str]]:
    dates = sorted(
        [p.stem for p in SNAPSHOT_DIR.glob("20*.json")],
        reverse=True,
    )
    return {"dates": dates}


@app.get("/api/snapshot")
def get_snapshot(date: Optional[str] = Query(default=None)) -> JSONResponse:
    if date:
        # 簡易パストラバーサル防止
        clean = "".join(ch for ch in date if ch.isdigit() or ch == "-")
        target = SNAPSHOT_DIR / f"{clean}.json"
    else:
        target = SNAPSHOT_DIR / "latest.json"

    if not target.exists():
        return JSONResponse(
            status_code=200,
            content={
                "empty": True,
                "message": "まだデータがありません。右上の『今日の最新データを取得・分析』ボタンを押してください。",
            },
        )
    data = json.loads(target.read_text(encoding="utf-8"))
    data["empty"] = False
    return JSONResponse(content=data)


@app.post("/api/refresh")
def start_refresh() -> Dict[str, Any]:
    with _refresh_lock:
        if _refresh_state["running"]:
            return {"started": False, "state": _refresh_state}
        _refresh_state["running"] = True
        _refresh_state["progress"] = 2
        _refresh_state["message"] = "データ取得を開始しています..."
        _refresh_state["errors"] = []
        thread = threading.Thread(target=_run_refresh_job, daemon=True)
        thread.start()
        return {"started": True, "state": _refresh_state}


@app.get("/api/refresh/status")
def refresh_status() -> Dict[str, Any]:
    return _refresh_state


@app.get("/api/volume500")
def get_volume500() -> JSONResponse:
    target = SNAPSHOT_DIR / "volume_top500.json"
    if not target.exists():
        return JSONResponse(status_code=200, content={"count": 0, "items": []})
    return JSONResponse(content=json.loads(target.read_text(encoding="utf-8")))


@app.get("/api/intraday_1m")
def get_intraday_1m(
    code: str = Query(...),
    date: Optional[str] = Query(default=None),
) -> JSONResponse:
    clean_code = "".join(ch for ch in code if ch.isalnum())
    clean_date = "".join(ch for ch in (date or "") if ch.isdigit() or ch == "-")
    if not clean_date:
        latest_path = SNAPSHOT_DIR / "latest.json"
        if latest_path.exists():
            try:
                clean_date = json.loads(latest_path.read_text(encoding="utf-8")).get("market_date", "")
            except Exception:
                clean_date = ""
    target = SNAPSHOT_DIR / "intraday_1m" / clean_date / f"{clean_code}.json"
    if not target.exists():
        return JSONResponse(status_code=200, content={"code": clean_code, "date": clean_date, "bars": []})
    return JSONResponse(content=json.loads(target.read_text(encoding="utf-8")))


@app.get("/api/report")
def get_report(date: Optional[str] = Query(default=None)) -> PlainTextResponse:
    if date:
        clean = "".join(ch for ch in date if ch.isdigit() or ch == "-")
        target = REPORTS_DIR / f"{clean}_振り返りレポート.md"
    else:
        target = REPORTS_DIR / "latest_振り返りレポート.md"
    if not target.exists():
        raise HTTPException(status_code=404, detail="レポートがまだ作成されていません。")
    return PlainTextResponse(target.read_text(encoding="utf-8"))


def _open_browser_later(url: str) -> None:
    time.sleep(1.2)
    try:
        webbrowser.open(url)
    except Exception:
        pass


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args()

    url = f"http://{args.host}:{args.port}"
    print("=" * 60)
    print("  日本株デイトレ振り返りスタジオを起動します")
    print(f"  ブラウザで開くURL: {url}")
    print("  終了するときはこのウィンドウを閉じてください。")
    print("=" * 60)

    if not args.no_browser:
        threading.Thread(target=_open_browser_later, args=(url,), daemon=True).start()

    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")
