"""Turnover cost + role line (session 72). Usage: python3 turnover_role_test.py SITE_DIR. Screens -> /tmp/tr_*.png"""
import asyncio, subprocess, sys, time, json
from playwright.async_api import async_playwright
SITE = sys.argv[1]
srv = subprocess.Popen(["python3", "-m", "http.server", "8816", "-d", SITE], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL); time.sleep(1)
KS = {q["k"]: q["n"] for q in json.load(open(f"{SITE}/data/latest.json"))["players"]}
WANT = ["p1629029", "p1629018", "p1630595", "p1642843", "p1641705"]   # Doncic, Trent, Cade, Flagg (rookie season 2025-26), Wembanyama
async def run(phone):
    async with async_playwright() as p:
        b = await p.chromium.launch(); lab = "phone" if phone else "desktop"
        ctx = await b.new_context(**(p.devices["iPhone 13"] if phone else {"viewport": {"width": 1400, "height": 1000}}))
        await ctx.route("**/raw.githubusercontent.com/**", lambda r: r.abort()); await ctx.route("**/fonts.g*/**", lambda r: r.abort())
        pg = await ctx.new_page(); errs = []; pg.on("pageerror", lambda e: errs.append(str(e)))
        await pg.goto("http://localhost:8816/index.html"); await pg.wait_for_timeout(5000)
        for k in WANT:
            if k not in KS: print("missing", k); continue
            await pg.evaluate("document.getElementById('t-pl').click()"); await pg.fill("#q", KS[k].split()[-1]); await pg.wait_for_timeout(500)
            row = pg.locator(f'tr.p[data-k="{k}"]')
            if not await row.count(): print("no row", KS[k]); continue
            await row.first.click(); await pg.wait_for_timeout(1000)
            await pg.evaluate("document.querySelector('[data-pvtab=\"season\"]')?.click()"); await pg.wait_for_timeout(300)
            el = pg.locator('.rolel[data-role="sea"]'); print(lab, KS[k], "| SEA |", " ".join((await el.inner_text()).split()) if await el.count() else None)
            if await el.count(): await el.scroll_into_view_if_needed(); await pg.screenshot(path=f"/tmp/tr_{lab}_{k}_sea.png")
            await pg.evaluate("document.querySelector('[data-pvtab=\"rating\"]')?.click()"); await pg.wait_for_timeout(300)
            bar = pg.locator('li.skr[data-sk="ball_security"]')
            if await bar.count():
                await bar.click(); await pg.wait_for_timeout(300); el = pg.locator('.rolel[data-role="last"]')
                print("   bar:", " ".join((await bar.inner_text()).split()), "| LAST |", " ".join((await el.inner_text()).split()) if await el.count() else None)
                if await el.count(): await el.scroll_into_view_if_needed(); await pg.screenshot(path=f"/tmp/tr_{lab}_{k}_last.png")
            print("   overflow:", await pg.evaluate("document.documentElement.scrollWidth>innerWidth"), "old label left:", await pg.evaluate("/Ball security(?! for his role)/i.test(document.body.innerText)"))
            await pg.click("#pvBack"); await pg.wait_for_timeout(300)
        print(lab, "errors:", errs); await b.close()
async def main(): await run(True); await run(False)
asyncio.run(main()); srv.terminate()
