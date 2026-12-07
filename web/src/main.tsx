import { useCallback, useEffect, useRef, useState } from 'react'
import { createRoot } from 'react-dom/client'
import { comparisonLabel, integer, pending, pollHistory, scenarioKey, submit, useResource, when,
  type Decision, type Preview, type Run, type RunDetail, type RunRequest, type Scenario } from './api'
import ActualProgress from './ActualProgress'
import CashFlow from './CashFlow'
import GoalsPanel from './GoalsPanel'
import {resolvePreviewPurchase} from './goalDocument'
import ScenarioWorkspace from './ScenarioWorkspace'
import Experiments, {SimulationRisk} from './Experiments'
import Projection from './Projection'
import '@fontsource-variable/dm-sans/wght.css'
import '@fontsource/dm-serif-text/latin-400.css'
import './style.css'
import './workspace.css'
import { clampedYear, sections, usePlannerLocation, type Section } from './plannerLocation'

const preferredScenarioKey = 'futurebucks.lastScenario'
function rememberedScenario() {
  try { return localStorage.getItem(preferredScenarioKey) ?? '' } catch { return '' }
}

function App() {
  const [route,go]=usePlannerLocation()
  const drillDownTarget=useRef<string|null>(null)
  const focusDetail=useCallback((heading:HTMLHeadingElement|null)=>{
    if(!heading || heading.id!==drillDownTarget.current) return
    drillDownTarget.current=null
    heading.focus({preventScroll:true})
    heading.scrollIntoView({block:'start'})
  },[])
  const {section,scenarioTab,run:runId,basis}=route
  const [lastPlan,remember]=useState(rememberedScenario)
  const [refresh,setRefresh]=useState(0)
  const [posting,setPosting]=useState(false)
  const [baselineError,setBaselineError]=useState('')
  const [confirmation,setConfirmation]=useState<{key:string;message:string}|null>(null)
  const baseline=useResource<{filename:string|null}>('/api/plans/baseline',refresh)
  const scenarios=useResource<Scenario[]>('/api/scenarios',refresh)
  const history=useResource<Run[]>(route.history?'/api/runs':null,refresh,pollHistory)
  const run=useResource<RunDetail>(runId && !route.history?'/api/runs/'+encodeURIComponent(runId):null,refresh,pending)
  const item=run.value
  const catalog=scenarios.value??[]
  const selected=runId ? (item?scenarioKey(item):route.scenario) : route.scenario
  const wanted=catalog.find(x=>scenarioKey(x)===selected)
  const householdBaseline=catalog.find(x=>x.source==='saved' && x.filename===baseline.value?.filename && !x.error)
  const savedPlans=catalog.filter(x=>x.source==='saved' && !x.error)
  const fallback=householdBaseline??catalog.find(x=>scenarioKey(x)===lastPlan && !x.error)??
    (savedPlans.length===1?savedPlans[0]:savedPlans.length===0?catalog.find(x=>!x.error):undefined)
  const chosen=wanted??(!selected && !runId && baseline.value?fallback:undefined)
  const valid=chosen && !chosen.error
  const chosenKey=chosen?scenarioKey(chosen):''
  useEffect(()=>{
    if (runId || route.history || !valid || !selected || chosenKey===lastPlan) return
    try { localStorage.setItem(preferredScenarioKey,chosenKey) } catch { /* Storage is optional. */ }
    remember(chosenKey)
  },[chosenKey,lastPlan,route.history,runId,selected,valid])
  const params=chosen && new URLSearchParams({source:chosen.source,filename:chosen.filename,revision:chosen.revision})
  const preview=useResource<Preview>(!route.history && !runId && valid && (section==='overview'||section==='cash')?'/api/preview?'+params:null,refresh)
  const current=preview.value
  const first=runId?item?.result?.baseline.years[0]?.year:chosen?.start_year
  const last=runId?item?.result?.baseline.years.at(-1)?.year:chosen?.end_year
  const focusYear=route.year==null?null:clampedYear(route.year,first,last)
  const currentYear=focusYear??clampedYear(current?.health.primary_retirement_year??last??0,first,last)
  const reload=()=>setRefresh(v=>v+1)
  const setFocusYear=useCallback((year:number)=>go({year},'replace'),[go])
  const setBasis=useCallback((basis:'real'|'nominal')=>go({basis},'replace'),[go])
  useEffect(()=>{
    if (route.history || !first || !last) return
    // A copied link identifies the actual household, date, and dollar basis on screen.
    if ((!selected && chosenKey) || (runId && item && route.scenario!==scenarioKey(item)) || route.year!==focusYear) {
      go({scenario:runId && item?scenarioKey(item):chosenKey||selected,year:focusYear},'replace')
    }
  },[chosenKey,selected,focusYear,route.year,route.history,route.scenario,first,last,go,runId,item])
  function openRun(summary:Run) {
    go({scenario:scenarioKey(summary),run:summary.id,section:'overview',history:false,year:null})
  }
  async function launch(request: RunRequest) {
    setPosting(true)
    try { const next = await submit<Run>('/api/runs',request); openRun(next); reload() }
    finally { setPosting(false) }
  }
  async function decide(choice: Decision) {
    if (!runId) {
      if(!valid) throw Error('Select a saved scenario first.')
      saved(await resolvePreviewPurchase(chosen,choice))
      return
    }
    const next = await submit<Run>('/api/runs/'+encodeURIComponent(runId)+'/purchase-decisions',choice)
    openRun(next); reload()
  }
  async function replay() {
    if (!runId) return
    const next = await submit<Run>('/api/runs/'+encodeURIComponent(runId)+'/replay',{})
    openRun(next); reload()
  }
  function rememberPlan(value:string) {
    try {localStorage.setItem(preferredScenarioKey,value)} catch { /* Storage is optional. */ }
    remember(value)
  }
  function selectScenario(value:string) {
    setBaselineError('');setConfirmation(null);rememberPlan(value)
    go({scenario:value,history:false,run:null,year:null})
  }
  function saved(filename:string,year?:number) {
    const key='saved/'+filename
    rememberPlan(key)
    setConfirmation({key,message:section==='goals'?'Changes saved to the plan.':'Scenario saved.'})
    go({scenario:key,history:false,run:null,section:section==='goals'?'goals':'overview',year:year??focusYear},'replace')
    reload()
  }
  function navigate(next:Section,year:number|null=focusYear,heading:string|null=null) {
    drillDownTarget.current=heading
    setConfirmation(null)
    go({section:next,history:false,scenario:chosenKey||selected,run:null,year})
  }
  function inspectYear(next:'goals'|'cash',year:number) {
    navigate(next,year,next==='cash'?'cash-year-heading':'goals-heading')
  }
  function compare() {
    go({section:'scenarios',scenarioTab:'compare',history:false,scenario:chosenKey,run:null})
  }
  async function setBaseline() {
    if(!chosen || chosen.source!=='saved')return
    setBaselineError('')
    try{await submit('/api/plans/baseline',{filename:chosen.filename});reload()}
    catch(reason){setBaselineError(reason instanceof Error?reason.message:'Could not set the household baseline.')}
  }
  const errors=[scenarios.error,baseline.error,route.history?history.error:runId?run.error:preview.error].filter(Boolean)
  return <>
    <header className="topbar"><div className="shell">
      <a className="wordmark" href="#" onClick={event=>{event.preventDefault();navigate('overview')}}>FutureBucks</a>
      <nav aria-label="Main navigation">
        <button aria-current={!route.history ? 'page' : undefined} onClick={()=>go({history:false})}>Planner</button>
        <button aria-current={route.history ? 'page' : undefined} onClick={()=>{go({history:true});reload()}}>Run history</button>
      </nav>
    </div></header>
    <main className="shell main-shell">
      {errors.length>0 && <div className="error-banner" role="alert">{errors.join(' · ')} <button onClick={reload}>Retry</button></div>}
      {route.history ? <>
        <div className="page-title"><h1>Run history</h1><p>Saved simulations and assumption comparisons on this device.</p></div>
        {!history.value ? <p aria-live="polite">Loading runs…</p> : history.value.length===0
          ? <div className="empty"><h2>No saved runs yet</h2><p>Start a simulation to record its assumptions and results.</p><button onClick={()=>go({history:false})}>Open planner</button></div>
          : <div className="history-list">{history.value.map(entry=><article key={entry.id}>
            <div><h2>{entry.scenario_name}</h2><p>{comparisonLabel(entry.comparison)}{entry.purchase_decision && ' · Purchase '+entry.purchase_decision.action}</p>
              <small>{when.format(new Date(entry.created_at))} · {integer.format(entry.paths)} paths per case · Seed {entry.seed}</small></div>
            <div><span className="run-status">{entry.status}</span><button onClick={()=>openRun(entry)}>Open run</button></div>
          </article>)}</div>}
      </> : <>
        <div className="page-title planner-title"><h1>{runId?'Saved simulation':'Household lifetime planner'}</h1>
          {runId && item && <p>{item.scenario_name} · {when.format(new Date(item.created_at))}</p>}</div>
        <div className="workspace">
          {!runId && <section className="scenario-tools" aria-label="Scenario and planning views">
            <div className="plan-toolbar">
              <label className="scenario-field"><span>Scenario</span><select aria-label="Scenario" value={chosenKey} onChange={event=>selectScenario(event.target.value)}>
                {!chosen && <option value="">Choose a scenario…</option>}
                {(['saved','sample'] as const).map(source=><optgroup key={source} label={source==='saved'?'Saved scenarios':'Public examples'}>
                  {catalog.filter(entry=>entry.source===source).map(entry=><option key={scenarioKey(entry)} value={scenarioKey(entry)}>
                    {entry.name}{entry.error ? ' (unavailable)' : ''}</option>)}</optgroup>)}
              </select></label>
              {valid && <><span className="horizon">{chosen.source==='sample'?'Public example · ':chosen.filename===baseline.value?.filename?'Household baseline · ':''}{chosen.start_year}–{chosen.end_year}</span>
                {section!=='scenarios' && baseline.value && (householdBaseline ? chosenKey!==scenarioKey(householdBaseline) ?
                  <button type="button" className="baseline-action" onClick={()=>selectScenario(scenarioKey(householdBaseline))}>Open baseline</button> : null
                  : chosen.source==='saved' && <button type="button" className="baseline-action" onClick={setBaseline}>Set as baseline</button>)}
                <button className="compare-action" type="button" onClick={compare}>Compare plans</button></>}
            </div>
            {chosen?.error && <p className="error" role="alert">{chosen.error}</p>}
            {baselineError && <p className="error" role="alert">{baselineError}</p>}

            {valid && <nav aria-label="Planning views" className="plan-nav">{sections.map(([id,label])=>
              <button key={id} aria-current={section===id?'page':undefined} onClick={()=>navigate(id)}>{label}</button>)}</nav>}
          </section>}
          {confirmation?.key===chosenKey && !runId && <p className="saved-note" role="status">{confirmation?.message}</p>}
          <div className="analysis">
            {section==='progress' && valid ? <ActualProgress key={scenarioKey(chosen)} scenario={chosen}/> :
             section==='scenarios' && valid ? <ScenarioWorkspace key={scenarioKey(chosen)+chosen.revision} initialTab={scenarioTab} onTabChange={tab=>go({scenarioTab:tab})} scenario={chosen} catalog={catalog} onSaved={saved} onBaselineChange={reload}/> :
             section==='goals' && valid ? <GoalsPanel key={scenarioKey(chosen)+chosen.revision} scenario={chosen} onSaved={saved} onYear={setFocusYear} focusYear={focusYear??undefined} headingRef={focusDetail}/> :
             section==='cash' && valid && preview.value ? <CashFlow preview={preview.value} year={currentYear} onYear={setFocusYear} basis={basis} setBasis={setBasis} onOverview={()=>navigate('overview')}
               onGoals={()=>inspectYear('goals',currentYear)} headingRef={focusDetail}/> :
             section==='experiments' && valid ? <Experiments key={scenarioKey(chosen)+chosen.revision} scenario={chosen} initialTab={route.experimentTab} onTabChange={tab=>go({experimentTab:tab})} onRun={launch} busy={posting}
               onSelect={key=>saved(key.startsWith('saved/')?key.slice(6):key)}/> :
             <>
            {runId && item && <div className="run-line"><span>Saved inputs · {integer.format(item.paths)} paths per case · Seed {item.seed}</span>
              {item.result && <a href="#simulation-risk">Shortfalls &amp; assumptions</a>}
              {valid && <button className="text-button" onClick={()=>navigate('overview',null)}>Open current plan</button>}</div>}
            {runId && item && chosen?.revision!==item.revision && <p className="notice">{chosen?'The current plan has different inputs.':'The original scenario file is unavailable.'} This report uses the inputs saved with the run.</p>}
            {runId && item && pending(item)
              ? <section className="progress-panel" aria-live="polite"><h2>{item.status==='queued'?'Simulation queued':'Simulating net worth'}</h2>
                <p>{integer.format(item.progress)} of {integer.format(item.total)} path evaluations</p>
                <progress value={item.progress} max={item.total || 1} aria-label="Run progress"/>
                <p className="hint">This run will be available in run history.</p></section>
              : runId && item && (item.status==='failed' || item.status==='interrupted')
                ? <section className="empty" role="alert"><h2>{item.status==='failed'?'Simulation failed':'Simulation interrupted'}</h2><p>{item.error || 'Start a new run to retry.'}</p></section>
                : item?.result || (!runId && preview.value) ? <Projection key={runId ?? (chosen && scenarioKey(chosen))}
                    run={runId ? item : null} preview={runId ? null : preview.value} onDecision={decide} onReplay={replay}
                    focusYear={focusYear} onYear={setFocusYear} basis={basis} setBasis={setBasis} onInspect={runId?undefined:inspectYear}/>
                : <section className="empty" aria-live="polite">
                    <h2>{runId?'Saved simulation':!chosen && scenarios.value?'Choose your household plan':section==='cash'?'Lifetime cash flow':'Net worth over time'}</h2>
                    <p>{runId?run.error?'This saved run could not be opened.':'Opening the saved simulation…':
                      selected && !chosen && scenarios.value?'The requested scenario is unavailable. Choose a different plan above.':
                      chosen?.error?'Choose a valid scenario above.':scenarios.value && !chosen?'Choose a saved scenario or the public example above. You can set your usual plan as the household baseline.':
                      errors.length?'Unable to load this plan.':'Opening the projection…'}</p>
                    {runId && run.error && <button onClick={()=>go({history:true})}>Open run history</button>}</section>}
            {runId && item?.result && <SimulationRisk result={item.result} onReplay={replay}/>}
            </>}
          </div>
        </div>
      </>}
    </main>
  </>
}

createRoot(document.getElementById('root')!).render(<App/>)
