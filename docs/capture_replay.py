"""Capture a generated five-seed HTML report with Playwright and Pillow."""
import os
from pathlib import Path
import sys

from PIL import Image
from playwright.sync_api import sync_playwright


def capture(report):
    out = Path(__file__).resolve().parent
    frames = []
    with sync_playwright() as pw:
        browser = pw.chromium.launch(executable_path=os.getenv("CHROMIUM"))
        page = browser.new_page(viewport={"width": 1440, "height": 900})
        errors = []
        page.on("pageerror", lambda error: errors.append(str(error)))
        page.goto(report.resolve().as_uri())
        assert page.locator("#seed option").count() == 5
        page.select_option("#seed", index=2)
        for second in range(0, 41, 2):
            page.locator("#time").fill(str(second))
            data = page.screenshot()
            if second == 20:
                (out / "warehouse.png").write_bytes(data)
            from io import BytesIO
            frames.append(Image.open(BytesIO(data)).resize((800, 500)))
        assert not errors, errors
        browser.close()
    frames[0].save(out / "warehouse.gif", save_all=True, append_images=frames[1:],
                   duration=500, loop=0)


if __name__ == "__main__":
    capture(Path(sys.argv[1]))
