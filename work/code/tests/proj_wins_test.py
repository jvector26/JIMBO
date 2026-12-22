"""Players tab 'Proj wins added' (session 69). Usage: python3 work/code/tests/proj_wins_test.py SITE_DIR OUTDIR"""
import asyncio, json, os, subprocess, sys, time
from playwright.async_api import async_playwright
SITE, OUT = sys.argv[1], sys.argv[2]; os.makedirs(OUT, exist_ok=True)
srv = subprocess.Popen(["python3", "-m", "http.server", "8813", "-d", SITE], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL); time.sleep(1)
PACE = json.load(open(SITE + "/data/latest.json"))["pace"]
TOP = "[...document.querySelectorAll('#rows tr.p')].slice(0,12).map(x=>x.innerText.replace(/\\s+/g,' ').slice(0,95))"
async def run(dev, label):
    async with async_playwright() as p:
        b = await p.chromium.launch()
        ctx = await b.new_context(service_workers="block", **(p.devices["iPhone 13"] if dev else {"viewport": {"width": 1400, "height": 1000}}))
        await ctx.route("**/raw.githubusercontent.com/**", lambda r: r.abort()); await ctx.route("**/fonts.g*/**", lambda r: r.abort())
        pg = await ctx.new_page(); errs = []; pg.on("pageerror", lambda e: errs.append(str(e)))
        await pg.goto("http://localhost:8813/index.html"); await pg.wait_for_timeout(5000)
        await pg.evaluate("document.getElementById('t-pl').click()"); await pg.wait_for_timeout(400)
        print("---", label); print("\n".join(await pg.evaluate(TOP))); await pg.screenshot(path=f"{OUT}/{label}.png")
        print("cells = formula, max diff:", await pg.evaluate("p=>Math.max(...__jimbo.P.rows.filter(r=>r.wa!=null).map(r=>Math.abs(r.wa-r.tot*r.min/48*p/100/36.7)))", PACE))
        print("roster sum vs model wins above .500 left (wins; includes schedule + results offset), mean/max gap:", await pg.evaluate("p=>{const g=__jimbo.P.team.map(x=>Math.abs(x.roster.reduce((a,r)=>a+r.tot*r.min/48*p/100/36.7,0)-(x.mw-x.w-x.gr/2)));return [g.reduce((a,b)=>a+b)/30,Math.max(...g)]}", PACE))
        await pg.click("#waH"); await pg.wait_for_timeout(200); print("reversed:", (await pg.evaluate(TOP))[:2])
        await pg.click('[data-sort="tot"]'); await pg.wait_for_timeout(200); print("by overall:", (await pg.evaluate(TOP))[:3], "sort marks", await pg.evaluate("document.querySelectorAll('.ptab [aria-sort]').length"))
        await pg.click('[data-plv="season"]'); await pg.wait_for_timeout(300); print("note hidden in season view:", await pg.evaluate("document.getElementById('pNote').hidden"))
        await pg.click('[data-plv="proj"]'); print("widths", await pg.evaluate("[document.documentElement.scrollWidth,innerWidth]"), "table", await pg.evaluate("(()=>{const t=document.querySelector('.ptab').parentElement;return [t.scrollWidth,t.clientWidth]})()"), "errors", errs); await b.close()
async def main():
    await run(True, "phone"); await run(False, "desktop")
asyncio.run(main()); srv.kill()
