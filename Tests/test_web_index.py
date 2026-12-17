"""The date page must render every exported day (web/app.py index + templates/index.html)."""
import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def client():
    sys.path.insert(0, str(ROOT / "web"))
    cwd = os.getcwd()
    os.chdir(ROOT / "web")
    try:
        import app as web_app
        c = web_app.app.test_client()
        with c.session_transaction() as s:
            s["authenticated"] = True
        yield c
    finally:
        os.chdir(cwd)
        sys.path.remove(str(ROOT / "web"))


def test_snapshot_without_a_spread_does_not_break_the_page(client):
    # 2026-11-11 OKC @ POR has one line snapshot with no spread; min() over the
    # sparkline values raised and the whole date answered 500 until 2026-12-17.
    r = client.get("/?date=2026-11-11")
    assert r.status_code == 200
    assert "spread-sparkline" in r.get_data(as_text=True)


def test_closing_line_block_is_in_points_not_percent(client):
    html = client.get("/").get_data(as_text=True)
    start = html.index("跟收盤盤口比")
    row = html[start:start + 900]
    assert "分</span>" in row and "%</span>" not in row
