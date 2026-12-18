"""One professional-search query on CNKI, dumping the result page."""
import os
import sys

from playwright.sync_api import sync_playwright

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
STATE = os.path.join(BASE, "logs", "cnki_state.json")
SHOT = os.path.join(BASE, "logs", "cnki_result.png")
HTML = os.path.join(BASE, "logs", "cnki_result.html")
QUERY = "SU=('深度'+'层数')*('量化'+'位宽')*('语言模型'+'大模型')"


def main():
    with sync_playwright() as p:
        browser = p.chromium.launch(
            channel="msedge",
            headless=False,
            args=["--start-maximized", "--disable-blink-features=AutomationControlled"],
        )
        ctx = browser.new_context(
            storage_state=STATE, no_viewport=True, locale="zh-CN"
        )
        page = ctx.new_page()
        page.goto(
            "https://kns.cnki.net/kns8s/AdvSearch?type=expert",
            wait_until="domcontentloaded",
            timeout=60000,
        )
        page.wait_for_timeout(4000)
        print("landed:", page.url, page.title(), flush=True)

        box = page.locator("textarea.textarea-major")
        print("textarea count", box.count(), "visible", box.first.is_visible(), flush=True)

        box.first.fill(QUERY)
        page.wait_for_timeout(800)

        buttons = page.locator("input.search-btn, input.btn-search")
        n = buttons.count()
        print("buttons", n, flush=True)
        clicked = False
        for i in range(n):
            b = buttons.nth(i)
            if b.is_visible():
                print("clicking button", i, b.get_attribute("class"), flush=True)
                b.click()
                clicked = True
                break
        if not clicked:
            print("no visible search button", flush=True)

        page.wait_for_timeout(7000)
        if len(ctx.pages) > 1:
            page = ctx.pages[-1]
            page.wait_for_timeout(3000)
        print("after:", page.url, page.title(), flush=True)
        page.screenshot(path=SHOT)
        with open(HTML, "w", encoding="utf-8") as f:
            f.write(page.content())
        print("saved", SHOT, HTML, flush=True)
        browser.close()


if __name__ == "__main__":
    sys.exit(main())
