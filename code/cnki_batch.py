"""Run a batch of CNKI professional searches and dump the first page of results."""
import json
import os
import re
import sys
import time

from bs4 import BeautifulSoup
from playwright.sync_api import sync_playwright

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
STATE = os.path.join(BASE, "logs", "cnki_state.json")
OUT = os.path.join(BASE, "docs", "cnki_results")
SHOTS = os.path.join(BASE, "logs")

QUERIES = [
    ("q1_depth", "SU=('深度'+'层数')*('量化'+'位宽')*('语言模型'+'大模型')"),
    ("q2_width", "SU=('宽度'+'宽深比'+'隐藏维度')*('量化'+'位宽')*('语言模型'+'大模型')"),
    ("q3_structure", "SU=('模型结构'+'架构'+'形状')*('量化'+'位宽')*('小模型'+'轻量')"),
    ("q4_param_match", "SU=('参数对齐'+'固定参数'+'参数量匹配')*('量化'+'位宽')"),
    ("q5_storage", "SU=('固定存储'+'等存储'+'存储预算'+'内存预算')*('量化'+'位宽')"),
    ("q6_chinese_lowbit", "SU=('低比特'+'低位宽')*('中文'+'汉语')*('语言模型'+'大模型')"),
]


def parse_rows(html):
    soup = BeautifulSoup(html, "lxml")
    table = soup.find("table", class_="result-table-list")
    if table is None:
        return []
    rows = []
    for tr in table.find_all("tr"):
        cells = {td.get("class", [""])[0]: td for td in tr.find_all("td")}
        if "name" not in cells:
            continue
        a = cells["name"].find("a")
        title = cells["name"].get_text(" ", strip=True)
        link = a.get("href") if a else ""
        authors = cells["author"].get_text(" ", strip=True) if "author" in cells else ""
        source = cells["source"].get_text(" ", strip=True) if "source" in cells else ""
        date = cells["date"].get_text(" ", strip=True) if "date" in cells else ""
        rows.append(
            {"title": title, "authors": authors, "source": source, "date": date, "link": link}
        )
    return rows


def main():
    os.makedirs(OUT, exist_ok=True)
    results = {}
    with sync_playwright() as p:
        browser = p.chromium.launch(
            channel="msedge",
            headless=False,
            args=["--start-maximized", "--disable-blink-features=AutomationControlled"],
        )
        ctx = browser.new_context(storage_state=STATE, no_viewport=True, locale="zh-CN")
        page = ctx.new_page()

        for name, query in QUERIES:
            page.goto(
                "https://kns.cnki.net/kns8s/AdvSearch?type=expert",
                wait_until="domcontentloaded",
                timeout=60000,
            )
            page.wait_for_timeout(3000)
            if "/verify/" in page.url:
                print(f"[{name}] captcha again, stop", flush=True)
                break
            page.locator("textarea.textarea-major").first.fill(query)
            page.wait_for_timeout(500)
            buttons = page.locator("input.search-btn, input.btn-search")
            clicked = False
            for i in range(buttons.count()):
                b = buttons.nth(i)
                if b.is_visible():
                    b.click()
                    clicked = True
                    break
            if not clicked:
                print(f"[{name}] no search button", flush=True)
                continue

            try:
                page.wait_for_selector("table.result-table-list tbody tr", timeout=25000)
            except Exception:
                print(f"[{name}] no result table", page.title(), flush=True)
                continue
            page.wait_for_timeout(1500)

            html = page.content()
            rows = parse_rows(html)
            total = ""
            m = re.search(r"<em>(\d+)</em>\s*<span>条结果</span>", html)
            if m:
                total = m.group(1)
            results[name] = {"query": query, "total": total, "rows": rows}
            with open(os.path.join(OUT, name + ".json"), "w", encoding="utf-8") as f:
                json.dump(results[name], f, ensure_ascii=False, indent=2)
            page.screenshot(path=os.path.join(SHOTS, f"cnki_{name}.png"))
            print(f"[{name}] total={total} rows={len(rows)}", flush=True)
            for r in rows[:8]:
                print("   ", r["date"], "|", r["title"][:60], "|", r["source"][:20], flush=True)
            time.sleep(2)

        browser.close()

    with open(os.path.join(OUT, "all.json"), "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print("done", len(results), "queries", flush=True)


if __name__ == "__main__":
    sys.exit(main())
