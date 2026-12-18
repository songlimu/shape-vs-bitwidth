"""Fetch abstract pages for the closest Chinese papers and grep shape keywords."""
import json
import os
import re
import sys

from playwright.sync_api import sync_playwright

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
STATE = os.path.join(BASE, "logs", "cnki_state.json")
OUT = os.path.join(BASE, "docs", "cnki_results")

TARGETS = [
    "大语言模型低比特量化方法综述",
    "针对低比特Transformer的无约束训练后量化",
    "面向神经网络量化的计算机体系结构研究进展",
]
KEYS = ["深度", "宽度", "层数", "隐藏", "结构", "架构", "规模", "参数量", "形状"]


def main():
    data = json.load(open(os.path.join(OUT, "all.json"), encoding="utf-8"))
    rows = []
    for v in data.values():
        rows.extend(v["rows"])

    with sync_playwright() as p:
        browser = p.chromium.launch(
            channel="msedge",
            headless=False,
            args=["--start-maximized", "--disable-blink-features=AutomationControlled"],
        )
        ctx = browser.new_context(storage_state=STATE, no_viewport=True, locale="zh-CN")
        page = ctx.new_page()

        for name in TARGETS:
            hit = next((r for r in rows if name.replace(" ", "") in r["title"].replace(" ", "")), None)
            if not hit:
                print("not found:", name, flush=True)
                continue
            page.goto(hit["link"], wait_until="domcontentloaded", timeout=60000)
            page.wait_for_timeout(4000)
            text = page.inner_text("body")
            text = re.sub(r"\n{2,}", "\n", text)
            safe = re.sub(r"[^\w]+", "_", name)[:40]
            path = os.path.join(OUT, f"abs_{safe}.txt")
            with open(path, "w", encoding="utf-8") as f:
                f.write(text)
            print("=" * 70, flush=True)
            print(name, "|", hit["source"], hit["date"], flush=True)
            print("hits:", {k: text.count(k) for k in KEYS}, flush=True)
            print(text[:900].replace("\n", " "), flush=True)
            page.wait_for_timeout(1500)

        browser.close()


if __name__ == "__main__":
    sys.exit(main())
