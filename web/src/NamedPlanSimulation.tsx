import { useEffect, useMemo, useState } from 'react'
import { dollars, errorText, integer, pending, scenarioKey, submit, useResource, when, type Arm, type RunDetail, type Scenario } from './api'
import TraceChart, { type Series } from './TraceChart'
import PlanDifferences, {type Diff} from './PlanDifferences'
import {comparisonParam, setComparisonParams} from './comparisonLocation'

type Pair = {reference_id:string;alternative_id:string}
const cash=(v:number|null|undefined)=>v==null?'—':dollars.format(v)
function Distributions({left,right}:{left:RunDetail;right:RunDetail}) {
  const results=[left.result!,right.result!]
  const arms=useMemo(()=>[left.result!.baseline,right.result!.baseline],[left,right])
  const sameBase=results[0].base_year===results[1].base_year
  const basis=sameBase?'real':'nominal'
  const unit=sameBase?results[0].base_year+' dollars':'Nominal dollars'
  const [year,setYear]=useState<number|null>(null)
  const years=useMemo(()=>{const rightYears=new Set(arms[1].years.map(p=>p.year))
    return arms[0].years.filter(p=>rightYears.has(p.year)).map(p=>p.year)},[arms])
  const retirement=arms[0].health?.primary_retirement_year
  const selected=year!=null&&years.includes(year)?year:retirement!=null&&years.includes(retirement)?retirement:years.at(-1)
  const series=useMemo(()=>arms.map((arm,i):Series=>{
    const data=arm.years.filter(p=>years.includes(p.year))
    return {label:[left,right][i].scenario_name,alternative:i===1,years,median:data.map(p=>p[basis]?.p50??null),
      lower:data.map(p=>p[basis]?.p10??null),upper:data.map(p=>p[basis]?.p90??null)}
  }),[arms,years,basis,left,right])
  const rows:[string,(arm:Arm)=>string][]=[
    ['Funded through horizon',arm=>arm.health?integer.format(arm.health.funded_paths)+' / '+integer.format(arm.attempted)+' through '+arm.health.projection_end_year:'—'],
    ['Purchase stops',arm=>integer.format(arm.stopped)],
    ['Median first FIRE pass among paths reaching it',arm=>String(arm.health?.fire_year??'—')],
    ['Median first draw among paths drawing',arm=>String(arm.health?.first_draw_year??'—')],
    ['Median net worth',arm=>cash(arm.years.find(p=>p.year===selected)?.[basis]?.p50)],
    ['Middle 80% of net worth',arm=>{const band=arm.years.find(p=>p.year===selected)?.[basis];return band?cash(band.p10)+' – '+cash(band.p90):'—'}],
    ['Mean portfolio withdrawals',arm=>cash(arm.health?.years.find(p=>p.year===selected)?.[basis]?.withdrawals)],
  ]
  return <><div className="scenario-compare-year"><h3>Simulated wealth</h3>{selected!=null&&<label>Simulation year<select aria-label="Simulation year" value={selected} onChange={e=>setYear(Number(e.target.value))}>
    {years.map(y=><option key={y}>{y}</option>)}</select></label>}</div>
    {selected!=null && series.some(v=>v.median.some(p=>p!=null)) && <TraceChart series={series} year={selected} unit={unit} chooseYear={setYear}/>}
    <div className="legend">{series.map((s,i)=><span key={i}><i className={i?'alternative':''}/>{s.label}</span>)}
      <span><i className="band"/>Middle 80% of completed paths</span></div>
    <div className="table-scroll" tabIndex={0} role="region" aria-label="Simulated outcomes by plan"><table><caption>{selected??'No overlapping calendar years'} · {unit} · Seed {left.seed}</caption>
      <thead><tr><th scope="col">Measure</th><th scope="col">{left.scenario_name}</th><th scope="col">{right.scenario_name}</th></tr></thead>
      <tbody>{rows.map(([label,f])=><tr key={label}><th scope="row">{label}</th>{arms.map((arm,i)=><td key={i}>{f(arm)}</td>)}</tr>)}</tbody></table></div>
    <p className="hint">Each band uses paths completing that plan. The funding fraction includes every attempted path.</p></>
}
export default function NamedPlanSimulation({left,right,currentDiff}:{left:Scenario;right:Scenario;currentDiff:Diff}) {
  const [paths,setPaths]=useState('500'),[seed,setSeed]=useState('42')
  const [refresh,setRefresh]=useState(0),[chosen,setChosen]=useState<Pair|null>(null)
  const [savedId,setSavedId]=useState(()=>comparisonParam('pair'))
  const [busy,setBusy]=useState(false),[error,setError]=useState('')
  const params=new URLSearchParams({original:left.filename,original_source:left.source,alternative:right.filename,alternative_source:right.source})
  const history=useResource<Pair[]>('/api/plans/comparisons?'+params,refresh)
  const pair=chosen??(savedId?history.value?.find(p=>p.reference_id===savedId):history.value?.[0])
  const a=useResource<RunDetail>(pair?'/api/runs/'+pair.reference_id:null,refresh,pending)
  const b=useResource<RunDetail>(pair?'/api/runs/'+pair.alternative_id:null,refresh,pending)
  const earlier=!!(pair && a.value && b.value && (a.value.revision!==currentDiff.original_revision || b.value.revision!==currentDiff.alternative_revision))
  const recorded=useResource<Diff>(pair?'/api/plans/comparisons/'+pair.reference_id+'/inputs':null,refresh)
  useEffect(()=>{
    if(pair && !savedId) {
      setSavedId(pair.reference_id)
      setComparisonParams({reference:scenarioKey(left),alternative:scenarioKey(right),analysis:'simulation',pair:pair.reference_id})
    }
  },[pair,savedId,left,right])
  function select(pair:Pair) {
    setChosen(pair);setSavedId(pair.reference_id);setComparisonParams({pair:pair.reference_id})
  }
  async function run() {
    setBusy(true);setError('')
    try{const reference=(s:Scenario)=>({source:s.source,filename:s.filename,revision:s.revision})
      const pair=await submit<Pair>('/api/plans/comparisons',{original:reference(left),alternative:reference(right),paths:Number(paths),seed:Number(seed)})
      select(pair);setRefresh(v=>v+1)
    }catch(reason){setError(errorText(reason))}finally{setBusy(false)}
  }
  const problem=error||a.error||b.error||history.error||recorded.error
  return <section className="pair-simulation"><h3>Compare with Monte Carlo</h3>
    <p className="hint">Both saved plans use the same seed and path count. Different accounts, event lists or horizons can change how random draws are assigned.</p>
    <form onSubmit={e=>{e.preventDefault();void run()}}><div className="scenario-field-grid">
      <label>Paths per plan<input type="number" min="10" max="100000" required value={paths} onChange={e=>setPaths(e.target.value)}/></label>
      <label>Comparison seed<input type="number" min="0" max={Number.MAX_SAFE_INTEGER} required value={seed} onChange={e=>setSeed(e.target.value)}/></label>
    </div><button type="submit" disabled={busy}>{busy?'Starting…':'Simulate both plans'}</button></form>
    {problem&&<p role="alert" className="error">{problem}</p>}
    {!pair && !savedId && history.value && <PlanDifferences diff={currentDiff} heading="Current plan inputs"/>}
    {savedId && history.value && !pair && <p className="notice">The requested comparison is unavailable for these plans.</p>}
    {history.value && (history.value.length>1 || (!pair && history.value.length>0)) && <label>Saved comparison<select aria-label="Saved comparison" value={pair?.reference_id??''} onChange={e=>{const selected=history.value?.find(v=>v.reference_id===e.target.value);if(selected)select(selected)}}>
      {!pair&&<option value="">Choose a saved comparison…</option>}
      {history.value.map((v,i)=><option key={v.reference_id} value={v.reference_id}>Comparison {history.value!.length-i} {i===0?'· newest':''}</option>)}</select></label>}
    {pair && a.value && b.value && <div aria-live="polite">
      <p className="hint">{when.format(new Date(a.value.created_at))} · {integer.format(a.value.paths)} paths per plan · Seed {a.value.seed}</p>
      {earlier&&<p className="notice">These results use earlier saved inputs. Simulate both plans to compare their current revisions.</p>}
      {recorded.value && <PlanDifferences diff={recorded.value} heading="Inputs used in this saved comparison"/>}
      {a.value.result&&b.value.result ? <Distributions left={a.value} right={b.value}/> :
        <p>Reference {a.value.status} ({a.value.progress}/{a.value.total}). Alternative {b.value.status} ({b.value.progress}/{b.value.total}).
        {' '}{a.value.error||b.value.error}</p>}</div>}
  </section>
}
