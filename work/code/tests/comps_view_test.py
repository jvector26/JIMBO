"""Player comps UI test (2026-12-01): Projection tab shows 'Closest comps' + comps row in the build table; Career tab shows
grey outlook bars. Phone + desktop, no page errors, no page overflow. usage: python3 code/tests/comps_view_test.py URL OUTDIR"""
import asyncio, sys, os
from playwright.async_api import async_playwright
async def main(url, out):
    os.makedirs(out, exist_ok=True)
    async with async_playwright() as p:
        b = await p.chromium.launch()
        for dev, ca in (("phone", p.devices["iPhone 13"]), ("desktop", {"viewport": {"width": 1280, "height": 900}})):
            ctx = await b.new_context(**ca); pg = await ctx.new_page(); errs = []
            pg.on("pageerror", lambda e: errs.append(str(e)))
            await pg.goto(url); await pg.wait_for_timeout(5000)
            for name in ["Anthony Davis", "Luka Doncic", "Tari Eason", "Victor Wembanyama", "LeBron James", "Cooper Flagg"]:
                k = await pg.evaluate(f"fetch('data/dash.json').then(r=>r.json()).then(d=>(d.players.find(x=>x.n==={name!r})||{{}}).k)")
                if not k: print(dev, name, "not found"); continue
                await pg.evaluate("document.getElementById('t-pl').click()"); await pg.wait_for_timeout(400)
                await pg.fill("#q", name); await pg.wait_for_timeout(500)
                await pg.locator(f'tr.p[data-k="{k}"]').first.click(); await pg.wait_for_timeout(1500)
                if await pg.locator('[data-pvtab="rating"]').count(): await pg.locator('[data-pvtab="rating"]').click(); await pg.wait_for_timeout(300)
                info = await pg.evaluate("""()=>{ const h=[...document.querySelectorAll('#pv h4')].find(x=>x.textContent==='Closest comps');
                  const rows=h?[...h.parentElement.querySelectorAll('tbody tr')].map(t=>t.innerText.replace(/\\s+/g,' ')):[];
                  const cr=[...document.querySelectorAll('#pv table.build tr')].map(t=>t.innerText.replace(/\\s+/g,' ')).filter(t=>/Age adj|comps/.test(t));
                  return {rows, cr, over:document.documentElement.scrollWidth>window.innerWidth+1}; }""")
                print(dev, name, info)
                h3 = pg.locator("#pv h4", has_text="Closest comps")
                if await h3.count():
                    sec = h3.locator("xpath=.."); await sec.scroll_into_view_if_needed(); await sec.screenshot(path=f"{out}/{dev}_{name.split()[-1]}_comps.png")
                mb = pg.locator("#pvCmp [data-cmpall]")
                if await mb.count():   # drill-down (2026-12-07): all comps, then back to top 5
                    await mb.click(); await pg.wait_for_timeout(300)
                    ex = await pg.evaluate("""()=>{ const b=document.getElementById('pvCmp'); const tr=[...b.querySelectorAll('tbody tr')];
                      const w=tr.map(t=>parseFloat(t.lastElementChild.textContent)||0);
                      return {n:tr.length, own:b.querySelectorAll('tr.own').length, wsum:Math.round(w.reduce((a,x)=>a+x,0)), btn:b.querySelector('[data-cmpall]').textContent,
                              over:document.documentElement.scrollWidth>window.innerWidth+1}; }""")
                    print(dev, name, "expanded:", ex)
                    await pg.locator("#pvCmp").screenshot(path=f"{out}/{dev}_{name.split()[-1]}_comps_all.png")
                    await pg.locator("#pvCmp [data-cmpall]").click(); await pg.wait_for_timeout(300)
                    print(dev, name, "collapsed rows:", await pg.evaluate("document.querySelectorAll('#pvCmp tbody tr').length"))
                if await pg.locator('[data-pvtab="rating"]').count(): await pg.locator('[data-pvtab="rating"]').click(); await pg.wait_for_timeout(400)
                cc = pg.locator("#pvp-rating .cchart, #pv > .pvsec .cchart").first
                if await cc.count():
                    sec = cc.locator("xpath=.."); await sec.scroll_into_view_if_needed(); await sec.screenshot(path=f"{out}/{dev}_{name.split()[-1]}_career.png")
                    print(dev, name, "outlook:", await pg.evaluate("(()=>{const h=[...document.querySelectorAll('#pv h4')].find(x=>/Next three/.test(x.textContent)); return h?[...h.parentElement.querySelectorAll('tbody tr')].map(t=>t.innerText.replace(/\\s+/g,' ')):null})()"),
                          "bands:", await pg.evaluate("[...document.querySelectorAll('#pvp-rating .cchart rect title')].filter(t=>/outlook/.test(t.textContent)).length"),
                          "over:", await pg.evaluate("document.documentElement.scrollWidth>window.innerWidth+1"))
                await pg.click("#pvBack"); await pg.wait_for_timeout(400); await pg.fill("#q", "")
            print(dev, "page errors:", errs[:3]); await ctx.close()
        await b.close()
asyncio.run(main(sys.argv[1], sys.argv[2]))
