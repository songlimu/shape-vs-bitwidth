"""Second CNKI pass with narrower queries; always save screenshot and HTML."""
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
    ("r1_depth_quant", "SU=('深度'+'层数')*('量化')*('小模型'+'Transformer')"),
    ("r2_aspect", "SU=('宽深比'+'深度宽度'+'层数宽度')*('量化'+'位宽')"),
    ("r3_param_match", "SU=('参数量匹配'+'参数对齐'+'同参数量'+'固定参数量')*('量化'+'位宽')"),
    ("r4_bitwidth_depth", "SU=('位宽')*('深度'+'层数')"),
    ("r5_storage", "SU=('固定存储'+'等存储'+'存储预算'+'内存预算')*('量化')"),
    ("r6_chinese_lowbit", "SU=('低比特'+'低位宽')*('中文'+'汉语')"),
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
        rows.append(
            {
                "title": cells["name"].get_text(" ", strip=True),
                "authors": cells["author"].get_text(" ", strip=True) if "author" in cells else "",
                "source": cells["source"].get_text(" ", strip=True) if "source" in cells else "",
                "date": cells["date"].get_text(" ", strip=True) if "date" in cells else "",
                "link": a.get("href") if a else "",
            }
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
            for i in range(buttons.count()):
                b = buttons.nth(i)
                if b.is_visible():
                    b.click()
                    break
            page.wait_for_timeout(6000)

            html = page.content()
            page.screenshot(path=os.path.join(SHOTS, f"cnki_{name}.png"))
            with open(os.path.join(SHOTS, f"cnki_{name}.html"), "w", encoding="utf-8") as f:
                f.write(html)

            rows = parse_rows(html)
            m = re.search(r"<em>(\d+)</em>\s*<span>条结果</span>", html)
            total = m.group(1) if m else "0"
            empty = "没有找到" in html or "无相关" in html
            results[name] = {"query": query, "total": total, "empty_flag": empty, "rows": rows}
            with open(os.path.join(OUT, name + ".json"), "w", encoding="utf-8") as f:
                json.dump(results[name], f, ensure_ascii=False, indent=2)
            print(f"[{name}] total={total} rows={len(rows)} empty_text={empty}", flush=True)
            for r in rows[:10]:
                print("   ", r["date"], "|", r["title"][:55], "|", r["source"][:18], flush=True)
            time.sleep(2)

        browser.close()

    with open(os.path.join(OUT, "refine_all.json"), "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print("done", flush=True)


if __name__ == "__main__":
    sys.exit(main())
