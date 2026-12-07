import {useMemo, useState, type FormEvent} from 'react'
import type {components} from './api.generated'
import {dollars, errorText, submit, type Scenario} from './api'
import TraceChart, {type Series} from './TraceChart'

type Options = components['schemas']['ExperimentOptions']
type Stress = components['schemas']['MarketStress']
type Results = components['schemas']['StressResult']
export function describeStress(stress:Stress) {
  const magnitude=(stress.magnitude*100).toLocaleString(undefined,{maximumFractionDigits:2})
  return stress.kind==='retirement_drop' ? magnitude+'% loss in the primary retirement year' :
    magnitude+' percentage points less return each year'
}
const amount=(v:number|null|undefined)=>v==null?'—':dollars.format(v)
export default function MarketStress({scenario,options,onSelect}:{scenario:Scenario;options:Options;onSelect?:(key:string)=>void}) {
  const coversRetirement=scenario.start_year!=null && scenario.end_year!=null && options.retirement_year>=scenario.start_year && options.retirement_year<=scenario.end_year
  const hasExposure=options.assumptions.exposed_accounts.length>0
  const [kind,setKind]=useState<Stress['kind']>(coversRetirement?'retirement_drop':'persistent_drag')
  const [percent,setPercent]=useState(coversRetirement?'25':'2')
  const [data,setData]=useState<Results|null>(null),[year,setYear]=useState(options.retirement_year)
  const [error,setError]=useState(''),[busy,setBusy]=useState(false)
  const [name,setName]=useState(''),[saved,setSaved]=useState('')
  const plan={filename:scenario.filename,source:scenario.source,revision:scenario.revision}
  const stress={kind,magnitude:Number(percent)/100}
  function clear(){setError('');setData(null);setSaved('');setName('')}
  async function test(e:FormEvent){
    e.preventDefault();clear();setBusy(true)
    try{
      const result=await submit<Results>('/api/experiments/stress',{...plan,stress});setData(result)
      const years=result.baseline.years.length?result.baseline.years:result.alternative.years
      setYear(years.find(p=>p.year===result.retirement_year)?.year ?? years.at(-1)?.year ?? result.retirement_year)
    }catch(reason){setError(errorText(reason))}finally{setBusy(false)}
  }
  async function save(e:FormEvent){
    e.preventDefault();setError('');setBusy(true)
    const slug=name.trim().toLowerCase().replace(/[^a-z0-9]+/g,'-').replace(/^-+|-+$/g,'')
    try{
      if(!slug)throw Error('Enter a scenario name containing a letter or number.')
      const copy=await submit<{filename:string}>('/api/experiments/stress/save',{...plan,stress,name:name.trim(),new_filename:slug+'.yaml'})
      setSaved(copy.filename);onSelect?.('saved/'+copy.filename)
    }catch(reason){setError(errorText(reason))}finally{setBusy(false)}
  }
  const chartSeries=useMemo<Series[]>(()=>data?[data.baseline,data.alternative].flatMap((v,i)=>v.years.length?[{
    years:v.years.map(p=>p.year),median:v.years.map(p=>p.net_worth),label:i?'Stressed scenario':'Saved scenario',alternative:Boolean(i)
  }]:[]):[],[data])
  const years=data?.baseline.years.length?data.baseline.years:data?.alternative.years
  const now=data?.baseline.years.find(p=>p.year===year), alt=data?.alternative.years.find(p=>p.year===year)
  return <section><h3>What happens in a weaker market?</h3>
    {!hasExposure && <p className="notice">This plan has no market-exposed accounts. To model a market loss, edit the account’s market exposure in Scenarios.</p>}
    {!coversRetirement && <p className="hint">The {options.retirement_year} retirement target falls outside this projection. A persistent return reduction applies to the years covered.</p>}
    <form onSubmit={test}><fieldset disabled={busy || !hasExposure} className="experiment-controls">
      <div className="field-pair"><label>Market condition<select value={kind} onChange={e=>{clear();const k=e.target.value as Stress['kind'];setKind(k);setPercent(k==='retirement_drop'?'25':'2')}}>
        <option disabled={!coversRetirement} value="retirement_drop">Market decline at retirement</option><option value="persistent_drag">Persistently lower returns</option></select></label>
        <label>{kind==='retirement_drop'?'Annual loss (%)':'Annual return reduction (percentage points)'}
          <input type="number" min=".01" max="100" step="any" required value={percent} onChange={e=>{clear();setPercent(e.target.value)}}/></label></div>
      <p className="hint">{kind==='retirement_drop'?`Market-exposed accounts earn the specified negative return throughout ${options.retirement_year}, then resume their planned returns.`:
      'Subtract the chosen number of percentage points from each market-exposed account’s annual return throughout the projection.'}</p>
      <p className="hint">Affected accounts · {options.assumptions.exposed_accounts.join(', ') || 'None'}</p>
      {options.assumptions.market_stress && <p>Saved market condition · {describeStress(options.assumptions.market_stress)}. The test replaces this condition in the alternative.</p>}
      <button className="primary">{busy?'Working…':'Run stress test'}</button>
    </fieldset></form>
    {data && <div className="experiment-output"><h3>Stress test results</h3>
      {data.baseline.purchase_stop && <p className="notice">Saved scenario stopped · {data.baseline.purchase_stop}</p>}
      {data.alternative.purchase_stop && <p className="notice">Stressed scenario stopped · {data.alternative.purchase_stop}</p>}
      {!!years?.length && <><div className="experiment-chart-heading"><span>Projected net worth · {data.base_year} dollars</span>
        <label>Stress test year<select aria-label="Stress test year" value={year} onChange={e=>setYear(Number(e.target.value))}>
          {years.map(p=><option key={p.year}>{p.year}</option>)}</select></label></div>
        <TraceChart series={chartSeries} year={year} chooseYear={setYear} unit={data.base_year+' dollars'} retirementYear={data.retirement_year}/>
        <div className="legend">{chartSeries.map(s=><span key={s.label}><i className={s.alternative?'alternative':''}/>{s.label}</span>)}</div>
        <div className="table-scroll stress-outcomes" role="region" aria-label="Market stress outcomes" tabIndex={0}><table className="risk-table"><thead><tr><th>Outcome</th><th>Saved</th><th>Stressed</th></tr></thead><tbody>
          <tr><th>Net worth in {year}</th><td>{amount(now?.net_worth)}</td><td>{amount(alt?.net_worth)}</td></tr>
          <tr><th>Portfolio draws in {year}</th><td>{amount(now?.withdrawals)}</td><td>{amount(alt?.withdrawals)}</td></tr>
          {(['fire_year','first_shortfall_year','peak_shortfall'] as const).map((key,i)=><tr key={key}><th>{['First FIRE pass','First spending gap','Peak unfunded debt'][i]}</th>
            {[data.baseline,data.alternative].map((p,j)=><td key={j}>{p.purchase_stop?'Stopped':key==='peak_shortfall'?amount(p[key]):p[key]??'None'}</td>)}</tr>)}
        </tbody></table></div></>}
      <form className="stress-save" onSubmit={save}><label>Name for this alternative<input required value={name} placeholder="e.g. Retirement downturn" onChange={e=>setName(e.target.value)}/></label>
        <button disabled={busy || !!saved} type="submit">Save as new scenario</button></form>
      {saved && <p role="status">Saved {saved}</p>}
    </div>}{error && <p role="alert" className="error">{error}</p>}
  </section>
}
