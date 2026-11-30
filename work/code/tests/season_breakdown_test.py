"""Season rating breakdown (session 61). Usage: python3 season_breakdown_test.py SITE_DIR"""
import asyncio, subprocess, sys, time
from playwright.async_api import async_playwright
SITE = sys.argv[1]
srv = subprocess.Popen(["python3", "-m", "http.server", "8813", "-d", SITE], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL); time.sleep(1)
WID = "[document.documentElement.scrollWidth, innerWidth]"
async def run(dev, label):
    async with async_playwright() as p:
        b = await p.chromium.launch()
        ctx = await b.new_context(**(p.devices["iPhone 13"] if dev else {"viewport": {"width": 1400, "height": 1000}}))
        await ctx.route("**/raw.githubusercontent.com/**", lambda r: r.abort()); await ctx.route("**/fonts.g*/**", lambda r: r.abort())
        pg = await ctx.new_page(); errs = []; pg.on("pageerror", lambda e: errs.append(str(e)))
        await pg.goto("http://localhost:8813/index.html"); await pg.wait_for_timeout(5000)
        for k, nm in [("p1641705","Wembanyama"), ("p1630183","McDaniels"), ("p203497","Gobert")]:
            await pg.evaluate("document.getElementById('t-pl').click()"); await pg.wait_for_timeout(400)
            await pg.fill("#q", nm); await pg.wait_for_timeout(500)
            await pg.locator(f'tr.p[data-k="{k}"]').first.click(); await pg.wait_for_timeout(1500)
            await pg.evaluate("(()=>{const t=document.querySelector('[data-pvtab=\"season\"]'); if(t) t.click();})()"); await pg.wait_for_timeout(500)
            info = await pg.evaluate("""(()=>{const t=document.querySelector('.sbx table'); if(!t) return null;
              const rs=[...t.querySelectorAll('tbody tr')].map(r=>[r.className,[...r.children].map(c=>c.textContent.trim().replace(/\\s+/g,' '))]);
              const sub=[...t.querySelectorAll('tr.sb1 td:last-child, tr.sbf td:last-child')].map(c=>+c.textContent.replace('−','-').replace('+',''));
              return {n:rs.length, sum:sub.reduce((a,b)=>a+b,0), last:rs[rs.length-1], first:rs.slice(0,5), tblW:[t.scrollWidth,t.clientWidth],
                tot:document.querySelector('.stot')&&document.querySelector('.stot').textContent.replace(/\\s+/g,' ').slice(0,400)};})()""")
            print(label, k, info); print(" widths:", await pg.evaluate(WID))
            el = pg.locator(".sbx").first
            if await el.count():
                await el.scroll_into_view_if_needed(); await pg.screenshot(path=f"/tmp/sb_{label}_{k}.png", full_page=False)
            await pg.click("#pvBack"); await pg.wait_for_timeout(400); await pg.fill("#q", "")
        print(" errors:", errs); await b.close()
async def main():
    await run(True, "phone"); await run(False, "desktop")
asyncio.run(main()); srv.terminate()
