"""Open CNKI advanced search in Edge via Playwright and dump the page."""
import os
import sys

from playwright.sync_api import sync_playwright

URL = "https://kns.cnki.net/kns8s/AdvSearch"
BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SHOT = os.path.join(BASE, "logs", "cnki_probe.png")
HTML = os.path.join(BASE, "logs", "cnki_probe.html")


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
        page.wait_for_timeout(6000)
        page.screenshot(path=SHOT)
        with open(HTML, "w", encoding="utf-8") as f:
            f.write(page.content())
        print("title:", page.title())
        print("url:", page.url)
        print("saved", SHOT, HTML)
        browser.close()


if __name__ == "__main__":
    sys.exit(main())
