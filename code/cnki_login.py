"""Open CNKI, let the user solve the slider captcha, then save the session.

The window stays open while the user drags the slider. Once the URL leaves
/verify/, cookies and the advanced-search page HTML are saved so later runs
can reuse the session.
"""
import json
import os
import time

from playwright.sync_api import sync_playwright

URL = "https://kns.cnki.net/kns8s/AdvSearch"
BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
STATE = os.path.join(BASE, "logs", "cnki_state.json")
HTML = os.path.join(BASE, "logs", "cnki_adv.html")
SHOT = os.path.join(BASE, "logs", "cnki_adv.png")


def main():
    with sync_playwright() as p:
        browser = p.chromium.launch(
            channel="msedge",
            headless=False,
            args=["--start-maximized", "--disable-blink-features=AutomationControlled"],
        )
        ctx = browser.new_context(no_viewport=True, locale="zh-CN")
        page = ctx.new_page()
        page.goto(URL, wait_until="domcontentloaded", timeout=60000)
        print("opened", page.url, flush=True)

        deadline = time.time() + 300
        while time.time() < deadline:
            if "/verify/" not in page.url:
                break
            page.wait_for_timeout(2000)

        if "/verify/" in page.url:
            print("captcha not solved in time", page.url, flush=True)
            browser.close()
            return

        page.wait_for_timeout(3000)
        ctx.storage_state(path=STATE)
        page.screenshot(path=SHOT)
        with open(HTML, "w", encoding="utf-8") as f:
            f.write(page.content())
        print("passed", page.url, flush=True)
        print("saved", STATE, HTML, SHOT, flush=True)
        browser.close()


if __name__ == "__main__":
    main()
