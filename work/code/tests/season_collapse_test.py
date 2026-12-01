"""Collapsed season-rating bars (session 63). Usage: python3 season_collapse_test.py SITE_DIR. Screens -> /tmp/cl_*.png"""
import asyncio, subprocess, sys, time
from playwright.async_api import async_playwright
SITE=sys.argv[1]
srv=subprocess.Popen(["python3","-m","http.server","8814","-d",SITE],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL); time.sleep(1)
async def run(dev,label):
    async with async_playwright() as p:
        b=await p.chromium.launch()
        ctx=await b.new_context(**(p.devices["iPhone 13"] if dev else {"viewport":{"width":1400,"height":1000}}))
        await ctx.route("**/raw.githubusercontent.com/**",lambda r:r.abort()); await ctx.route("**/fonts.g*/**",lambda r:r.abort())
        pg=await ctx.new_page(); errs=[]; pg.on("pageerror",lambda e:errs.append(str(e)))
        await pg.goto("http://localhost:8814/index.html"); await pg.wait_for_timeout(5000)
        for k,nm in [("p1641705","Wembanyama"),("p1630183","McDaniels"),("p203497","Gobert")]:
            await pg.evaluate("document.getElementById('t-pl').click()"); await pg.wait_for_timeout(400)
            await pg.fill("#q",nm); await pg.wait_for_timeout(500)
            await pg.locator(f'tr.p[data-k="{k}"]').first.click(); await pg.wait_for_timeout(1500)
            await pg.evaluate("(()=>{const t=document.querySelector('[data-pvtab=\"season\"]'); if(t) t.click();})()"); await pg.wait_for_timeout(600)
            info=await pg.evaluate("""(()=>{const bars=[...document.querySelectorAll('li.skr[data-ssk]')];
              const vals=bars.map(b=>+b.querySelector('.skv').textContent.replace('−','-').replace('+',''));
              const sum=[...document.querySelectorAll('.sbsum b')].map(b=>b.textContent);
              const vis=[...document.querySelectorAll('li[data-sskd]')].filter(d=>!d.hidden).length;
              return {n:bars.length, sum:vals.reduce((a,b)=>a+b,0).toFixed(2), sbsum:sum, vis};})()""")
            first=pg.locator('li.skr[data-ssk]').first
            await first.scroll_into_view_if_needed(); await pg.screenshot(path=f"/tmp/cl_{label}_{k}_closed.png")
            await first.click(); await pg.wait_for_timeout(300)
            v2=await pg.evaluate("[[...document.querySelectorAll('li[data-sskd]')].filter(d=>!d.hidden).length, document.documentElement.scrollWidth, innerWidth]")
            await pg.screenshot(path=f"/tmp/cl_{label}_{k}_open.png")
            await first.click(); await pg.wait_for_timeout(200)
            v3=await pg.evaluate("[...document.querySelectorAll('li[data-sskd]')].filter(d=>!d.hidden).length")
            print(label,k,info,"open->",v2,"closed->",v3)
            await pg.click("#pvBack"); await pg.wait_for_timeout(400); await pg.fill("#q","")
        print(" errors:",errs); await b.close()
async def main(): await run(True,"phone"); await run(False,"desktop")
asyncio.run(main()); srv.terminate()
