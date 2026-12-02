"""Player page restructure test (2026-12-02): tabs This season | Rating; header cards; Rating section order; folds open/close
and survive a re-render; skill drill-down "See ... by season" switches the chart. Phone + desktop, no page errors, no overflow.
usage: python3 code/tests/player_page_test.py URL OUTDIR"""
import asyncio, sys, os
from playwright.async_api import async_playwright
NAMES = ["Luka Doncic", "Cooper Flagg", "Victor Wembanyama", "LeBron James", "Tyrese Haliburton"]
async def main(url, out):
    os.makedirs(out, exist_ok=True); bad = 0
    async with async_playwright() as p:
        b = await p.chromium.launch()
        for dev, ca in (("phone", p.devices["iPhone 13"]), ("desktop", {"viewport": {"width": 1280, "height": 900}})):
            ctx = await b.new_context(**ca); pg = await ctx.new_page(); errs = []
            pg.on("pageerror", lambda e: errs.append(str(e)))
            await pg.goto(url); await pg.wait_for_timeout(5000)
            for name in NAMES:
                k = await pg.evaluate(f"fetch('data/dash.json').then(r=>r.json()).then(d=>(d.players.find(x=>x.n==={name!r})||{{}}).k)")
                if not k: print(dev, name, "not found"); continue
                await pg.evaluate("document.getElementById('t-pl').click()"); await pg.wait_for_timeout(400)
                await pg.fill("#q", name); await pg.wait_for_timeout(500)
                await pg.locator(f'tr.p[data-k="{k}"]').first.click(); await pg.wait_for_timeout(1500)
                tabs = await pg.evaluate("[...document.querySelectorAll('#pv [data-pvtab]')].map(b=>b.textContent+(b.getAttribute('aria-selected')==='true'?'*':''))")
                head = await pg.evaluate("[...document.querySelectorAll('#pv .pvhc .card .k')].map(x=>x.textContent)")
                await pg.locator('[data-pvtab="rating"]').click(); await pg.wait_for_timeout(300)
                secs = await pg.evaluate("[...document.querySelectorAll('#pvp-rating > .cards, #pvp-rating > .pvsec')].map(x=>x.classList.contains('cards')?'[cards]':(x.querySelector('h3,h4')||{}).textContent+(x.tagName==='DETAILS'?(x.open?' (open)':' (closed)'):''))")
                opts = await pg.evaluate("[...document.querySelectorAll('#pvMode option')].map(o=>o.textContent)")
                print(dev, name, "| tabs", tabs, "| header", head); print("   sections", secs, "| show", opts)
                if len(tabs) != 2: bad += 1; print("   FAIL tabs")
                # fold: open the build table, re-render via chart mode change, still open
                f = pg.locator('#pvp-rating details[data-fold="build"] > summary')
                if await f.count():
                    await f.click(); await pg.wait_for_timeout(200)
                    if await pg.locator('#pvMode').count(): await pg.select_option('#pvMode', 'od'); await pg.wait_for_timeout(300)
                    op = await pg.evaluate("document.querySelector('#pvp-rating details[data-fold=\"build\"]').open")
                    rows = await pg.evaluate("document.querySelectorAll('#pvp-rating table.build tr').length")
                    print("   build fold open after re-render:", op, "rows", rows)
                    if not op: bad += 1; print("   FAIL fold")
                # skill drill-down -> see by season
                sk = pg.locator('#pvp-rating .skr.tap').first
                if await sk.count():
                    c = await sk.get_attribute('data-sk'); await sk.click(); await pg.wait_for_timeout(200)
                    btn = pg.locator(f'#pvp-rating [data-pvmode="{c}"]')
                    if await btn.count():
                        await btn.click(); await pg.wait_for_timeout(800)
                        mv = await pg.evaluate("document.getElementById('pvMode').value"); print("   see-by-season", c, "->", mv)
                        if mv != c: bad += 1; print("   FAIL pvmode")
                over = await pg.evaluate("document.documentElement.scrollWidth>window.innerWidth+1")
                if over: bad += 1; print("   FAIL overflow")
                if name in ("Luka Doncic", "Cooper Flagg"):
                    await pg.select_option('#pvMode', 'all') if await pg.locator('#pvMode').count() else None
                    await pg.evaluate("window.scrollTo(0,0)"); await pg.wait_for_timeout(300)
                    await pg.locator('#pv').screenshot(path=f"{out}/{dev}_{name.split()[-1]}_rating.png")
                await pg.click("#pvBack"); await pg.wait_for_timeout(400); await pg.fill("#q", "")
            print(dev, "page errors:", errs[:3]); bad += len(errs); await ctx.close()
        await b.close()
    print("RESULT", "FAIL" if bad else "OK", bad)
asyncio.run(main(sys.argv[1], sys.argv[2]))
