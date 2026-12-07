// Run against disposable household and history files with the project Python environment on PATH.
import assert from 'node:assert/strict'
import { spawn } from 'node:child_process'
import { once } from 'node:events'
import { mkdtemp, mkdir, writeFile, rm, unlink } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { createInterface } from 'node:readline'
import test from 'node:test'
import { chromium } from 'playwright'
import { checkExperimentFlows } from './check-experiment-controls.mjs'
import { checkWealthInteractions } from './check-wealth-interactions.mjs'

async function startPlanner(t, households) {
  const dir = await mkdtemp(join(tmpdir(), 'futurebucks-ux-'))
  let browser
  let server
  let stopped
  t.after(async()=>{
    try {
      await browser?.close()
      if(server && server.exitCode===null && server.signalCode===null) server.kill()
      if(stopped) await stopped
    } finally {
      await rm(dir, {recursive:true, force:true})
    }
  })
  const plans = join(dir, 'plans')
  await mkdir(plans)
  for (const [filename,household] of Object.entries(households)) {
    await writeFile(join(plans,filename),JSON.stringify(household))
  }
  server=spawn('python',['-m','uvicorn','futurebucks.planner_api:create_app','--factory','--host','127.0.0.1','--port','0'],{
    env:{...process.env,FUTUREBUCKS_SCENARIOS_DIR:plans,FUTUREBUCKS_HISTORY_DB:join(dir,'runs.sqlite3')},
    stdio:['ignore','ignore','pipe'],
  })
  stopped=once(server,'exit')
  const log=createInterface({input:server.stderr})
  const base=await new Promise((resolve,reject)=>{
    log.on('line',line=>{const match=line.match(/Uvicorn running on (http:\/\/127\.0\.0\.1:\d+)/); if(match)resolve(match[1])})
    stopped.then(([code])=>reject(new Error('Planner stopped with exit code '+code)),reject)
  })
  browser=await chromium.launch()
  return { browser, base, plans }
}

const exampleHousehold = {
  name:'Example family',start_year:2026,projection_end_age:62,
  person:{name:'Sam',birth_year:1970,retirement_age:58},
  assets:[{name:'Savings',type:'taxable',balance:180000,expected_return:0,market_exposed:false}],
  life_events:[{name:'College begins',year:2028,month:8,type:'expense_change',
    details:{expense_name:'Tuition',new_amount:12000,goal_name:'College',inflation_category:'education'}}],
}

test('a planning decision keeps its household, year, dollar basis and saved result', { timeout: 90_000 }, async t => {
  const filename = 'example.yaml'
  const { browser, base, plans } = await startPlanner(t, { [filename]:exampleHousehold })
  const page=await browser.newPage({viewport:{width:390,height:844}})
  const errors=[]
  page.on('pageerror',error=>errors.push(error.message))
  await page.goto(base+'/?scenario='+filename+'&year=2028')
  await page.getByRole('button',{name:'Nominal $',exact:true}).click()
  await page.getByRole('button',{name:'Trace cash flow in 2028'}).click()
  await page.getByRole('heading',{name:'Inside 2028'}).waitFor()
  assert.equal(await page.evaluate(()=>document.activeElement?.textContent),'Inside 2028')
  await page.keyboard.press('Tab')
  assert.equal(await page.getByRole('combobox',{name:'Inspect cash-flow year'}).evaluate(el=>el===document.activeElement),true)
  assert.equal(await page.getByRole('button',{name:'Nominal $',exact:true}).getAttribute('aria-pressed'),'true')
  await page.getByRole('region',{name:'Goal funding in nominal dollars'}).focus()
  await page.goBack()
  await page.getByRole('heading',{name:'Net worth over time'}).waitFor()
  await page.goForward()
  await page.getByRole('heading',{name:'Inside 2028'}).waitFor()
  await page.goto(base+'/?scenario='+filename+'&view=cash&year=9999')
  await page.getByRole('heading',{name:'Inside 2032'}).waitFor()
  await page.waitForURL(url=>url.searchParams.get('year')==='2032')
  await page.goto(base+'/?scenario='+filename+'&view=scenarios')
  await page.getByRole('button',{name:'Duplicate scenario'}).click()
  await page.getByRole('textbox',{name:'Scenario name'}).fill('Earlier retirement')
  await page.reload()
  await page.getByRole('heading',{name:'Save a scenario copy'}).waitFor()
  assert.equal(await page.getByRole('textbox',{name:'Scenario name'}).inputValue(),'Earlier retirement')
  await page.goto(base+'/?scenario='+filename+'&view=scenarios&tab=compare&alternative=saved%2Fmissing.yaml')
  await page.getByRole('alert').filter({hasText:/alternative plan.*unavailable/i}).waitFor()
  assert.equal(await page.getByRole('combobox',{name:'Alternative plan'}).inputValue(),'saved/missing.yaml')
  assert.equal(await page.getByRole('table',{name:'Deterministic projections'}).count(),0)
  await page.goto(base+'/?scenario=missing.yaml')
  await page.getByText(/requested scenario is unavailable/i).waitFor()
  assert.equal(await page.getByRole('combobox',{name:'Scenario',exact:true}).inputValue(),'')
  assert.equal(await page.getByRole('heading',{name:'Net worth over time'}).count(),0)
  const start=await page.request.post(base+'/api/runs',{data:{filename,source:'saved',paths:10,seed:31}})
  assert.equal(start.status(),202)
  const {id}=await start.json()
  await page.getByRole('button',{name:'Run history',exact:true}).click()
  await page.getByRole('button',{name:'Open run',exact:true}).click()
  await page.waitForURL(url=>url.searchParams.get('run')===id)
  await page.getByText('Monte Carlo simulation',{exact:true}).waitFor()
  await unlink(join(plans,filename))
  await page.reload()
  await page.getByText(/original scenario file is unavailable/i).waitFor()
  await page.getByText('Monte Carlo simulation',{exact:true}).waitFor()
  assert.equal(await page.getByRole('combobox',{name:'Scenario',exact:true}).count(),0)
  assert.deepEqual(errors,[])
})

test('experiment controls keep results paired with their inputs', {timeout:90_000}, async t=>{
  const {browser,base}=await startPlanner(t,{})
  const page=await browser.newPage({viewport:{width:1366,height:900}})
  await checkExperimentFlows(page,base)
})

test('wealth chart interactions align the selected year, milestones and dollar values', {timeout:90_000}, async t=>{
  const {browser,base}=await startPlanner(t,{'example.yaml':exampleHousehold})
  const page=await browser.newPage({viewport:{width:390,height:844}})
  await page.goto(base+'/?scenario=example.yaml&year=2028')
  await checkWealthInteractions(page)
})

// Derive pointer coordinates from a painted bar. These checks exercise browser input, including
// hit testing and chart margins, without dispatching chart-library events.
async function barCentre(page, year, firstYear=2026) {
  const path=page.locator('.barlayer .trace').first().locator('.point path').nth(year-firstYear)
  await path.scrollIntoViewIfNeeded()
  const box=await path.boundingBox()
  assert.ok(box && box.width>0 && box.height>0,'the target year has a visible bar')
  return {x:box.x+box.width/2,y:box.y+box.height/2}
}

async function assertReadableDetails(page,details) {
  const [chartBox,panelBox]=await Promise.all([
    page.getByRole('slider',{name:'Cash flow chart year'}).boundingBox(),details.boundingBox(),
  ])
  assert.ok(chartBox && panelBox)
  assert.ok(panelBox.x>=chartBox.x+chartBox.width-1 || panelBox.y>=chartBox.y+chartBox.height-1,
    'the year detail panel must be beside or below the bars, including while hovering')
  // Verify text against the effective background, including when the panel inherits it.
  const contrast=await details.evaluate(panel=>{
    const rgb=value=>value.match(/[\d.]+/g).map(Number)
    const light=channels=>channels.slice(0,3).map(channel=>{
      const v=channel/255
      return v<=.04045?v/12.92:((v+.055)/1.055)**2.4
    }).reduce((sum,v,i)=>sum+v*[.2126,.7152,.0722][i],0)
    const walker=document.createTreeWalker(panel,NodeFilter.SHOW_TEXT)
    const ratios=[]
    for(let text=walker.nextNode();text;text=walker.nextNode()) {
      if(!text.textContent.trim())continue
      const node=text.parentElement
      let bg=[255,255,255]
      const layers=[]
      for(let el=node;el;el=el.parentElement)layers.push(rgb(getComputedStyle(el).backgroundColor))
      for(const [r,g,b,alpha=1] of layers.reverse()) {
        bg=[r,g,b].map((value,i)=>value*alpha+bg[i]*(1-alpha))
      }
      const fg=light(rgb(getComputedStyle(node).color)), back=light(bg)
      ratios.push((Math.max(fg,back)+.05)/(Math.min(fg,back)+.05))
    }
    return Math.min(...ratios)
  })
  assert.ok(Number.isFinite(contrast) && contrast>=4.5,'lowest year detail text contrast ratio '+contrast)
  assert.equal(await page.locator('.hoverlayer .legend:visible').count(),0,
    'a chart tooltip must not obscure the bars while year details are visible')
}

const cashHousehold={
  name:'Chart family',start_year:2026,projection_end_age:90,
  person:{name:'Sam',birth_year:1990,retirement_age:65},
  income_sources:[{name:'Salary',owner:'Sam',income_type:'wages',amount:72000,growth_rate:0}],
  expenses:[{name:'Living costs',amount:12000,inflation_adjusted:false}],
  assets:[
    {name:'Savings',type:'taxable',balance:180000,expected_return:0,market_exposed:false},
    {name:'Retirement',type:'401k',balance:50000,expected_return:.05,market_exposed:true},
  ],
  assumptions:{inflation_rates:{general:{mean:.03,stddev:0}}},
  life_events:[{name:'College starts',year:2030,type:'expense_change',details:{
    expense_name:'Tuition',new_amount:5000,one_time:true,goal_name:'College',
  }}],
}

test('cash-flow bars preview, select and expose the same year by pointer, keyboard and touch', { timeout:90_000 }, async t=>{
  const {browser,base}=await startPlanner(t,{'cash.yaml':cashHousehold})
  const url=base+'/?scenario=cash.yaml&view=cash&year=2062'
  const page=await browser.newPage({viewport:{width:1450,height:960}})
  const errors=[]
  page.on('pageerror',error=>errors.push(error.message))
  await page.goto(url)
  const details=page.getByRole('region',{name:'Cash flow chart details'})
  const slider=page.getByRole('slider',{name:'Cash flow chart year'})
  const inspect=page.getByRole('combobox',{name:'Inspect cash-flow year'})
  await details.getByRole('heading',{name:'Selected · 2062'}).waitFor()
  const projection=await (await page.request.get(base+'/api/preview?filename=cash.yaml&source=saved')).json()
  const preview=projection.years.find(row=>row.year===2052)
  assert.equal(preview.cash_flow.income.Salary,72000)
  const realSalary=new Intl.NumberFormat('en-US',{style:'currency',currency:'USD',maximumFractionDigits:0})
    .format(72000/preview.price_index)
  // Reproduce a hovered 2052 while a different year remains selected in the inspector.
  const hover=await barCentre(page,2052)
  await page.mouse.move(hover.x,hover.y)
  await details.getByRole('heading',{name:'Preview · 2052'}).waitFor()
  assert.equal(await inspect.inputValue(),'2062')
  assert.ok((await details.innerText()).includes(realSalary),'income matches the displayed dollar basis')
  assert.equal(await page.locator('.cash-legend').getByText('Goal expenses',{exact:true}).count(),1,
    'the plotted horizon contains a goal expense in a different year')
  assert.equal(await details.getByText('Goal expenses',{exact:true}).count(),0,'suppress zero rows for the preview year')
  await assertReadableDetails(page,details)
  await page.mouse.move(0,0)
  await details.getByRole('heading',{name:'Selected · 2062'}).waitFor()
  await page.getByRole('button',{name:'Nominal $',exact:true}).click()
  const choose=await barCentre(page,2052)
  await page.mouse.click(choose.x,choose.y)
  await page.getByRole('heading',{name:'Inside 2052'}).waitFor()
  assert.equal(await inspect.inputValue(),'2052')
  await page.mouse.move(0,0)
  await details.getByRole('heading',{name:'Selected · 2052'}).waitFor()
  assert.ok((await details.innerText()).includes('$72,000'))
  await slider.focus()
  await page.keyboard.press('ArrowRight')
  await page.getByRole('heading',{name:'Inside 2053'}).waitFor()
  await page.getByRole('button',{name:'Around retirement'}).click()
  await page.waitForFunction(()=>document.querySelector('.barlayer .trace')?.querySelectorAll('.point').length===11)
  await slider.focus()
  await page.keyboard.press('Home')
  await page.getByRole('heading',{name:'Inside 2050'}).waitFor()
  await page.keyboard.press('End')
  await page.getByRole('heading',{name:'Inside 2060'}).waitFor()
  await page.getByRole('button',{name:'Show full timeline'}).click()
  await page.getByRole('button',{name:'Spending by purpose'}).click()
  assert.equal(await details.getByText('Household income',{exact:true}).count(),0)

  const phone=await browser.newPage({viewport:{width:320,height:740},hasTouch:true,isMobile:true})
  phone.on('pageerror',error=>errors.push(error.message))
  await phone.goto(url)
  const tap=await barCentre(phone,2052)
  await phone.touchscreen.tap(tap.x,tap.y)
  const phoneDetails=phone.getByRole('region',{name:'Cash flow chart details'})
  await phoneDetails.getByRole('heading',{name:'Selected · 2052'}).waitFor()
  await phone.getByRole('heading',{name:'Inside 2052'}).waitFor()
  await assertReadableDetails(phone,phoneDetails)
  assert.equal(await phone.evaluate(()=>document.documentElement.scrollWidth>window.innerWidth),false)
  assert.deepEqual(errors,[])
})

test('actual progress shows each point on its own date', {timeout:60_000}, async t=>{
  const filename='historical.yaml'
  const {browser,base}=await startPlanner(t,{[filename]:{...exampleHousehold,start_year:2024}})
  const url=base+'/?scenario='+filename+'&view=progress'
  const entry=await browser.newPage()
  await entry.goto(url)
  await entry.getByRole('button',{name:'Save forecast snapshot'}).click()
  await entry.getByLabel('Balance date').fill('2025-12-30')
  await entry.getByLabel('Total assets').fill('543210')
  await entry.getByLabel('Total liabilities').fill('0')
  await entry.getByRole('button',{name:'Record balance'}).click()
  const row=entry.getByRole('row',{name:/2025-12-30/})
  const forecast=await row.getByRole('cell').nth(1).innerText()
  assert.notEqual(forecast,'$543,210')
  for(const width of [1440,320]) {
    const page=await browser.newPage({viewport:{width,height:800}})
    await page.goto(url)
    const plot=page.getByRole('img',{name:/Fixed year-end forecast/})
    const traces=plot.locator('.scatterlayer g.trace')
    const placements=[
      [traces.nth(1).locator('.point').first(),'Actual balance','Dec 30, 2025','$543,210'],
      [traces.first().locator('.point').nth(1),'Year-end forecast','Dec 31, 2025',forecast],
    ]
    for(const [marker,kind,date,amount] of placements) {
      await marker.scrollIntoViewIfNeeded()
      const box=await marker.boundingBox()
      assert.ok(box)
      await page.mouse.move(box.x+box.width/2,box.y+box.height/2)
      const label=plot.locator('.hoverlayer .hovertext').filter({hasText:kind})
      await label.waitFor()
      assert.equal(await label.textContent(),kind+date+' · '+amount)
      assert.equal(await plot.locator('.hoverlayer .hovertext').count(),1)
    }
    await page.close()
  }
})
