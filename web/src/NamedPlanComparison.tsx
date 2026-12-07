import { useMemo, useState } from 'react'
import { dollars, scenarioKey, useResource, type Preview, type Scenario } from './api'
import TraceChart, { type Series } from './TraceChart'
import PlanDifferences, {type Diff} from './PlanDifferences'
import { comparisonParam, setComparisonParams } from './comparisonLocation'
import NamedPlanSimulation from './NamedPlanSimulation'

const date = (value:number|null|undefined) => value==null?'—':String(value)
const amount = (value:number|null|undefined) => value==null?'—':dollars.format(value)
const refUrl = (s:Scenario) => '/api/preview?'+new URLSearchParams({filename:s.filename,source:s.source,revision:s.revision})
function ComparisonResults({left,right,plans}:{left:Preview;right:Preview;plans:Scenario[]}) {
  const [year,setYear]=useState<number|null>(null)
  const sameBase=left.base_year===right.base_year
  const basis=sameBase?'real':'nominal'
  const unit=sameBase?left.base_year+' dollars':'Nominal dollars'
  const shared=useMemo(()=>{const available=new Set(right.years.map(row=>row.year))
    return left.years.filter(row=>available.has(row.year)).map(row=>row.year)},[left,right])
  const retirement=left.health?.primary_retirement_year
  const selected=year!=null&&shared.includes(year)?year:retirement!=null&&shared.includes(retirement)?retirement:shared.at(-1)
  const series=useMemo(():Series[]=>[left,right].map((data,i)=>({label:plans[i].name,alternative:i===1,
    years:shared,median:data.years.filter(p=>shared.includes(p.year)).map(p=>p[basis])})),[left,right,basis,plans,shared])
  const summaries=[left,right], health=summaries.map(p=>p.health)
  const periods=health.map(h=>h?.years.find(row=>row.year===selected)?.[basis])
  const wealth=summaries.map(p=>p.years.find(r=>r.year===selected)?.[basis])
  const rows:[string,(string|undefined)[]][]=[
    ['Retirement target',health.map(h=>date(h?.primary_retirement_year))],
    ['First FIRE pass',health.map(h=>h?.completed && h.fire_year==null?'Not reached':date(h?.fire_year))],
    ['First portfolio draw',health.map(h=>date(h?.first_draw_year))],
    ['Funding through each horizon',summaries.map(p=>p.failure?'Purchase stop in '+p.failure.year:p.health?.funded_paths?'Funded to '+p.health.projection_end_year:'Spending shortfall')],
  ]
  const amounts:[string,(number|null|undefined)[]][]=[
    ['Net worth',wealth],['Accessible bridge capital',periods.map(p=>p?.bridge_capital)],['Income',periods.map(p=>p?.income)],
    ['Spending including debt',periods.map(p=>p?.spending)],['Taxes',periods.map(p=>p?.taxes)],
    ['Gross portfolio draw',periods.map(p=>p?.withdrawals)],
  ]
  return <div>{summaries.map((p,i)=>p.failure&&<p className="notice" key={i}>{plans[i].name} stops at {p.failure.event_name} in {p.failure.year}.
    {' '}Funding gap {amount(p.failure.median_funding_gap)} in that year's dollars. Open the plan to resolve this purchase.</p>)}
    <div className="table-scroll" tabIndex={0} role="region" aria-label="Projected milestones by plan"><table><caption>Deterministic projections</caption><thead><tr><th scope="col">Milestone</th>
      {plans.map(plan=><th scope="col" key={scenarioKey(plan)}>{plan.name}</th>)}</tr></thead>
      <tbody>{rows.map(([label,values])=><tr key={label}><th scope="row">{label}</th>{values.map((v,i)=><td key={i}>{v}</td>)}</tr>)}</tbody></table></div>
    {selected!=null ? <><div className="scenario-compare-year"><h3>Net worth over time</h3><label>Compare year
      <select aria-label="Compare year" value={selected} onChange={e=>setYear(Number(e.target.value))}>{shared.map(y=><option key={y}>{y}</option>)}</select></label></div>
      <TraceChart series={series} year={selected} unit={unit} chooseYear={setYear}/>
      <div className="legend">{plans.map((p,i)=><span key={scenarioKey(p)}><i className={i?'alternative':''}/>{p.name}</span>)}</div>
      <div className="table-scroll" tabIndex={0} role="region" aria-label={'Projected amounts by plan in '+selected}><table><caption>{selected} · {unit} · Alternative minus reference</caption>
        <thead><tr><th scope="col">Measure</th>{plans.map(p=><th scope="col" key={scenarioKey(p)}>{p.name}</th>)}<th scope="col">Difference</th></tr></thead>
        <tbody>{amounts.map(([label,values])=><tr key={label}><th scope="row">{label}</th>{values.map((v,i)=><td key={i}>{amount(v)}</td>)}
          <td>{values[0]!=null&&values[1]!=null?amount(values[1]-values[0]):'—'}</td></tr>)}</tbody></table></div></>
        : <p className="hint">There are no common completed years to chart for this pair.</p>}
  </div>
}

export default function NamedPlanComparison({scenario,catalog,baseline}:{scenario:Scenario;catalog:Scenario[];baseline:string|null}) {
  const options=catalog.filter(p=>!p.error)
  const selectedKey=scenarioKey(scenario)
  const [leftKey,setLeft]=useState(()=>comparisonParam('reference')??'')
  const [rightKey,setRight]=useState(()=>comparisonParam('alternative')??'')
  const left=leftKey?options.find(v=>scenarioKey(v)===leftKey):options.find(v=>v.filename===baseline && v.source==='saved')??scenario
  const right=rightKey?options.find(v=>scenarioKey(v)===rightKey):left && (scenarioKey(left)!==selectedKey?scenario:options.find(v=>scenarioKey(v)!==scenarioKey(left)))
  const leftValue=left?scenarioKey(left):leftKey
  const rightValue=right?scenarioKey(right):rightKey
  const distinct=left!=null && right!=null && leftValue!==rightValue
  const unavailable=(!left && Boolean(leftKey)) || (!right && Boolean(rightKey))
  const previewsL=useResource<Preview>(distinct?refUrl(left):null,0)
  const previewsR=useResource<Preview>(distinct?refUrl(right):null,0)
  const pair=useMemo(()=>left && right?[left,right]:[],[left,right])
  const diffUrl=distinct?'/api/plans/compare?'+new URLSearchParams({original:left.filename,alternative:right.filename,
    original_source:left.source,alternative_source:right.source,left_revision:left.revision,right_revision:right.revision}):null
  const diff=useResource<Diff>(diffUrl,0)
  const [analysis,setAnalysis]=useState<'projection'|'simulation'>(()=>comparisonParam('analysis')==='simulation'||comparisonParam('pair')?'simulation':'projection')
  const error=diff.error||previewsL.error||previewsR.error
  function selectPair(side:'reference'|'alternative',value:string) {
    const ref=side==='reference'?value:leftValue
    const alt=side==='alternative'?value:rightValue
    setLeft(ref);setRight(alt)
    setComparisonParams({reference:ref,alternative:alt,pair:null})
  }
  function changeMode(mode:'projection'|'simulation') {
    setAnalysis(mode)
    setComparisonParams({reference:leftValue,alternative:rightValue,analysis:mode==='simulation'?'simulation':null,pair:null})
  }
  const selector=(value:string,update:(v:string)=>void,label:string)=><label>{label}<select aria-label={label} value={value}
    onChange={e=>update(e.target.value)}>
      {!options.some(p=>scenarioKey(p)===value) && <option disabled value={value}>{value?'Unavailable · '+value:'Choose a plan…'}</option>}
      {options.map(p=><option key={scenarioKey(p)} value={scenarioKey(p)}>{p.name}{
      options.some(other=>other!==p && other.name===p.name)?' · '+scenarioKey(p):p.source==='sample'?' · Example':''}</option>)}</select></label>
  return <div className="scenario-comparison"><h2>Compare two plans</h2>
    <div className="scenario-field-grid">{selector(leftValue,v=>selectPair('reference',v),'Reference plan')}{selector(rightValue,v=>selectPair('alternative',v),'Alternative plan')}</div>
    {!left && leftKey && <p className="notice" role="alert">The linked reference plan {leftKey} is unavailable. Choose another reference plan to compare.</p>}
    {!right && rightKey && <p className="notice" role="alert">The linked alternative plan {rightKey} is unavailable. Choose another alternative plan to compare.</p>}
    {!distinct?(!unavailable && <p>Select two different plans to compare.</p>):error?<p className="error" role="alert">{error}</p>:!diff.value||!previewsL.value||!previewsR.value
      ?<p aria-live="polite">Comparing saved plans…</p>:diff.value.original_revision!==previewsL.value.revision||diff.value.alternative_revision!==previewsR.value.revision
      ? <p className="notice">A plan changed during comparison. Reopen the comparison to use the latest revisions.</p>
      : <>{analysis==='projection' && <PlanDifferences diff={diff.value} heading="Current plan inputs"/>}
        <div className="segmented compare-mode"><button type="button" aria-pressed={analysis==='projection'} onClick={()=>changeMode('projection')}>Projected outcomes</button>
          <button type="button" aria-pressed={analysis==='simulation'} onClick={()=>changeMode('simulation')}>Monte Carlo comparison</button></div>
        {analysis==='projection'?<ComparisonResults plans={pair} left={previewsL.value} right={previewsR.value}/>:
          <NamedPlanSimulation key={scenarioKey(left)+'|'+scenarioKey(right)} left={left} right={right} currentDiff={diff.value}/>}</>}
  </div>
}
