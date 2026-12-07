import {useState} from 'react'
import type {components} from './api.generated'
import {dollars, errorText, integer, useResource, type Arm, type Result, type RunRequest, type Scenario} from './api'
import MarketStress, {describeStress} from './MarketStress'
import RunForm from './RunForm'
import Sensitivity from './Sensitivity'
import './experiments.css'

type Options = components['schemas']['ExperimentOptions']
type Assumptions = components['schemas']['SimulationAssumptions']
type Tab = 'sensitivity'|'stress'|'monte'
const percent=(value:number)=>(value*100).toLocaleString(undefined,{maximumFractionDigits:2})+'%'
function AssumptionDetails({settings}:{settings:Assumptions}) {
  const rate=(d:components['schemas']['Distribution'], fallback?:number)=>{
    const deviation=d.stddev || fallback || 0
    if(d.type==='uniform')return 'uniform · '+percent(d.min??d.mean-deviation*1.732)+' to '+percent(d.max??d.mean+deviation*1.732)
    if(d.type==='lognormal' && d.mean<=0)return 'constant at the configured mean'
    return (d.type??'normal')+' · '+percent(deviation)+' volatility'+(!d.stddev && fallback?' (scenario default)':'')
  }
  return <details className="experiment-assumptions"><summary>Model assumptions and limits</summary>
    <p>The model samples account returns, inflation, income growth and event occurrence. The range depends on these choices. Annual market shocks use a fixed correlation across exposed accounts.</p>
    <p>Market correlation · {settings.market_correlation.toLocaleString()} · Fallback volatility · {percent(settings.fallback_market_volatility)}</p>
    {settings.market_stress && <p>Market condition · {describeStress(settings.market_stress)}</p>}
    {settings.conservative && <p>Conservative adjustments reduce return means by one percentage point and widen positive standard deviations by 20% before sampling.</p>}
    <div className="table-scroll" role="region" aria-label="Return and inflation assumptions" tabIndex={0}><table className="risk-table">
      <caption>Configured inputs before sampling adjustments</caption><thead><tr><th>Input</th><th>Mean</th><th>Distribution</th></tr></thead>
      <tbody>{Object.entries(settings.returns).map(([name,d])=><tr key={name}><th scope="row">{name}</th><td>{percent(d.mean)}</td>
        <td>{rate(d,settings.exposed_accounts.includes(name)?settings.fallback_market_volatility:undefined)}</td></tr>)}
        {Object.entries(settings.inflation).map(([name,d])=><tr key={name}><th scope="row">{name} inflation</th><td>{percent(d.mean)}</td><td>{rate(d)}</td></tr>)}</tbody></table></div>
  </details>
}
function RiskCase({arm,name,year}:{arm:Arm;name:string;year:number}) {
  const risk=arm.risk
  if(!risk)return null
  const formatYear=(v:number)=>Number.isInteger(v)?String(v):Math.floor(v)+'–'+Math.ceil(v)
  return <section className="risk-case"><h4>{name}</h4>
    <div className="risk-stats"><div><span>Spending funded through horizon</span><strong>{integer.format(arm.completed-risk.affected)} / {integer.format(arm.attempted)}</strong><small>all attempted paths</small></div>
      <div><span>Spending shortfall</span><strong>{arm.completed ? integer.format(risk.affected)+' / '+integer.format(arm.completed) : 'Unavailable'}</strong><small>{arm.completed?'completed paths':'No paths completed the horizon'}</small></div>
      <div><span>Stopped at a purchase</span><strong>{integer.format(arm.stopped)} / {integer.format(arm.attempted)}</strong><small>all attempted paths</small></div></div>
    {risk.affected>0 && <p>The earliest spending shortfall appeared in <b>{risk.first_year}</b>. Among affected paths the median first shortfall was in <b>{risk.median_first_year==null?'—':formatYear(risk.median_first_year)}</b>.
      {' '}Their median peak outstanding shortfall debt was <b>{risk.median_peak_debt_real!=null?dollars.format(risk.median_peak_debt_real)+' in '+year+' dollars':
        risk.median_peak_debt_nominal!=null?dollars.format(risk.median_peak_debt_nominal)+' in nominal dollars':'unavailable'}</b>.</p>}
    {arm.stopped>0 && <p>Purchase findings identify the expense and funding gap. Paths stopped by a purchase contribute to the attempted count and are excluded from the wealth band and spending-shortfall amounts.</p>}
    <AssumptionDetails settings={risk.assumptions}/>
  </section>
}
export function SimulationRisk({result,onReplay}:{result:Result;onReplay?:()=>Promise<void>}) {
  const [busy,setBusy]=useState(false),[error,setError]=useState('')
  const legacy=!result.baseline.risk || (result.comparison && !result.comparison.risk)
  async function replay() {
    if (!onReplay) return
    setBusy(true);setError('')
    try {await onReplay()} catch(reason){setError(errorText(reason))} finally {setBusy(false)}
  }
  return <section id="simulation-risk" tabIndex={-1} className="simulation-risk" aria-labelledby="simulation-risk-heading"><h2 id="simulation-risk-heading">Monte Carlo funding risk</h2>
    {legacy && <><p>This saved run predates the shortfall timing and severity report.</p>
      {onReplay && <button type="button" disabled={busy} onClick={replay}>{busy?'Starting…':'Replay for shortfall analysis'}</button>}</>}
    {error && <p role="alert">{error}</p>}
    <RiskCase arm={result.baseline} name={result.comparison?'Baseline scenario':'Simulated scenario'} year={result.base_year}/>
    {result.comparison && <RiskCase arm={result.comparison} name="Alternative scenario" year={result.base_year}/>}
  </section>
}
export default function Experiments({scenario,initialTab='sensitivity',busy,onRun,onSelect,onTabChange}:{
  scenario:Scenario;initialTab?:Tab;busy:boolean;onRun:(request:RunRequest)=>Promise<void>;onSelect?:(key:string)=>void;onTabChange?:(tab:Tab)=>void
}) {
  const [localTab,setTab]=useState<Tab>(initialTab)
  const tab=onTabChange?initialTab:localTab
  const resource=useResource<Options>('/api/experiments/options?'+new URLSearchParams({
    filename:scenario.filename,source:scenario.source,revision:scenario.revision,
  }),0)
  return <section className="experiments"><h2>Test your assumptions</h2>
    <div className="experiment-tabs" role="group" aria-label="Analysis tools">
      {(['sensitivity','stress','monte'] as const).map((t,i)=><button type="button" key={t} aria-pressed={tab===t}
        onClick={()=>onTabChange?onTabChange(t):setTab(t)}>{['Sensitivity','Market stress','Monte Carlo'][i]}</button>)}
    </div>
    {resource.error && <p className="error" role="alert">{resource.error}</p>}
    {resource.value && <>
      <div hidden={tab!=='sensitivity'}><Sensitivity scenario={scenario} variables={resource.value.variables}/></div>
      <div hidden={tab!=='stress'}><MarketStress scenario={scenario} options={resource.value} onSelect={onSelect}/></div>
    </>}
    <div hidden={tab!=='monte'}>
      <RunForm scenario={scenario} busy={busy} onRun={onRun}/>
      {resource.value && <AssumptionDetails settings={resource.value.assumptions}/>}
    </div>
    {tab!=='monte' && !resource.value && !resource.error && <p role="status">Loading scenario inputs…</p>}
  </section>
}
