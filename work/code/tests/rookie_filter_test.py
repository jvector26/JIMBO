"""Players tab Rookies toggle (session 66). Usage: python3 work/code/tests/rookie_filter_test.py SITE_DIR"""
import asyncio, subprocess, sys, time
from playwright.async_api import async_playwright
SITE = sys.argv[1] if len(sys.argv) > 1 else "site"
srv = subprocess.Popen(["python3", "-m", "http.server", "8812", "-d", SITE], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL); time.sleep(1)
import json
_d = json.load(open(SITE + "/data/dash.json")); _H = _d["hist"]
ROOK = {p["n"] for p in _d["players"] if not (_H.get(p["k"], {}).get("s")) and not p.get("rt")}
_dk = {p["k"] for p in _d["players"]}
ROOK |= {z["n"] or z["k"] for z in json.load(open(SITE + "/data/latest.json"))["players"] if z["k"] not in _dk and z["r_pre"] == -4.53}
NAMES = "id=>[...document.querySelectorAll('#'+id+' tr.p .nm')].map(x=>x.textContent)"
async def run(dev, label):
    async with async_playwright() as p:
        b = await p.chromium.launch()
        ctx = await b.new_context(**(p.devices["iPhone 13"] if dev else {"viewport": {"width": 1400, "height": 1000}}))
        await ctx.route("**/raw.githubusercontent.com/**", lambda r: r.abort()); await ctx.route("**/fonts.g*/**", lambda r: r.abort())
        pg = await ctx.new_page(); errs = []; pg.on("pageerror", lambda e: errs.append(str(e)))
        await pg.goto("http://localhost:8812/index.html"); await pg.wait_for_timeout(5000)
        await pg.evaluate("document.getElementById('t-pl').click()"); await pg.wait_for_timeout(400)
        print(f"--- {label} before:", await pg.text_content("#count"), await pg.input_value("#minf"))
        await pg.click("#rkf"); await pg.wait_for_timeout(300)
        await pg.click("#more") if await pg.locator("#more:visible").count() else None; await pg.wait_for_timeout(200)
        nm = await pg.evaluate(f"({NAMES})('rows')")
        print(" rookies on:", await pg.text_content("#count"), "minf", await pg.input_value("#minf"), len(nm), nm[:6])
        print(" non-rookies shown:", [n for n in nm if n not in ROOK][:5])
        await pg.select_option("#posf", "G"); await pg.wait_for_timeout(200); print(" + guards:", await pg.text_content("#count"))
        await pg.select_option("#posf", ""); await pg.screenshot(path=f"/tmp/rk/{label}_proj.png")
        if await pg.locator('[data-plv="season"]:visible').count():
            await pg.click('[data-plv="season"]'); await pg.wait_for_timeout(600)
            print(" season view:", await pg.text_content("#count"), (await pg.evaluate(f"({NAMES})('srows')"))[:5])
            await pg.screenshot(path=f"/tmp/rk/{label}_season.png")
            await pg.click('[data-plv="games"]'); await pg.wait_for_timeout(1500)
            print(" top games:", await pg.text_content("#count"), (await pg.evaluate(f"({NAMES})('grows')"))[:5])
            await pg.click('[data-plv="proj"]') if await pg.locator('[data-plv="proj"]').count() else await pg.locator('#plv button').first.click()
            await pg.wait_for_timeout(300)
        await pg.click("#rkf"); await pg.wait_for_timeout(300)
        print(" off again:", await pg.text_content("#count"), "minf", await pg.input_value("#minf"))
        print(" widths:", await pg.evaluate("[document.documentElement.scrollWidth, innerWidth]"), "errors:", errs); await b.close()
async def main():
    await run(True, "phone"); await run(False, "desktop")
asyncio.run(main()); srv.kill()
