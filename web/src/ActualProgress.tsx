import { useMemo, useState, type FormEvent } from 'react'
import type { Data, Layout } from 'plotly.js'
import { dollars, errorText, submit, useResource, type Scenario } from './api'
import type {components} from './api.generated'
import PlanningPlot from './PlanningPlot'

type Record=components['schemas']['ProgressRecord']
type Observation=Record['observations'][number]
const layout:Partial<Layout>={hovermode:'closest',xaxis:{type:'date',fixedrange:true,showgrid:false},
  yaxis:{tickprefix:'$',tickformat:'~s',fixedrange:true,gridcolor:'#dbe2d8'}}
function today() {
  const d=new Date()
  return [d.getFullYear(),String(d.getMonth()+1).padStart(2,'0'),String(d.getDate()).padStart(2,'0')].join('-')
}

export default function ActualProgress({scenario}:{scenario:Scenario}) {
  const [refresh,reload]=useState(0)
  const url='/api/progress?'+new URLSearchParams({source:scenario.source,filename:scenario.filename})
  const request=useResource<Record>(url,refresh)
  const [busy,setBusy]=useState(false)
  const [error,setError]=useState('')
  const [selectedDate,setAsOf]=useState<string|null>(null)
  const [assets,setAssets]=useState('')
  const [debt,setDebt]=useState('')
  const [editing,setEditing]=useState<Observation|null>(null)
  const [fullHorizon,setFullHorizon]=useState(false)
  const [committed,setCommitted]=useState<Record|null>(null)
  const [message,setMessage]=useState('')
  const progress=committed??request.value
  const frozen=progress?.forecast
  const firstDate=frozen?.projection[0]?.year+'-01-01'
  const endDate=frozen?.projection.at(-1)?.year+'-12-31'
  const lastDate=today()<endDate?today():endDate
  const canRecord=Boolean(frozen && firstDate<=lastDate)
  const asOf=selectedDate??lastDate
  const data=useMemo<Data[]>(()=>{
    if(!frozen || !progress) return []
    let projection=frozen.projection
    if(!fullHorizon && progress.observations.length) {
      const first=Number(progress.observations[0].as_of.slice(0,4))
      const last=Number(progress.observations.at(-1)!.as_of.slice(0,4))
      projection=projection.filter(row=>row.year>=first-1 && row.year<=last+1)
    }
    return [{type:'scatter',mode:'lines+markers',name:'Fixed year-end forecast',x:projection.map(y=>y.year+'-12-31'),y:projection.map(y=>y.net_worth),
      line:{color:'#668170',width:2},hovertemplate:'Year-end forecast<br>%{x|%b %d, %Y} · %{y:$,.0f}<extra></extra>'},
      {type:'scatter',mode:'markers',name:'Actual net worth',x:progress.observations.map(y=>y.as_of),y:progress.observations.map(y=>y.assets-y.liabilities),
        marker:{color:'#784b92',size:10},hovertemplate:'Actual balance<br>%{x|%b %d, %Y} · %{y:$,.0f}<extra></extra>'}]
  },[frozen,progress,fullHorizon])
  const plan={filename:scenario.filename,source:scenario.source}
  async function save(event:FormEvent) {
    event.preventDefault()
    setBusy(true);setError('');setMessage('')
    try {
      if (!frozen) {setCommitted(await submit<Record>('/api/progress/freeze',{...plan,revision:scenario.revision}));setMessage('Forecast snapshot saved.')}
      else {
        setCommitted(await submit<Record>(editing?'/api/progress/corrections':'/api/progress/observations',{...plan,as_of:asOf,
          assets:Number(assets),liabilities:Number(debt),...(editing?{previous_as_of:editing.as_of,previous_assets:editing.assets,previous_liabilities:editing.liabilities}:{})}))
        setMessage((editing?'Updated':'Recorded')+' balance for '+asOf+'.')
        setAssets('');setDebt('');setEditing(null);setAsOf(null)
      }
    } catch(reason){setError(errorText(reason))}
    finally {setBusy(false)}
  }
  return <section className="work-panel"><div className="work-heading"><div><h2>Actual progress</h2>
    <p>Compare dated household balances with a fixed forecast for this plan.</p></div></div>
    {(request.error || error) && <div role="alert" className="error">{error||request.error} <button onClick={()=>{
      setCommitted(null);setError('');setEditing(null);setMessage('');reload(n=>n+1)
    }}>Reload balances</button></div>}
    {message && <p role="status">{message}</p>}
    {!progress ? !request.error && <p aria-live="polite">Loading balances…</p> : !frozen ?
      <form onSubmit={save}><p>Save today’s projection of {scenario.name} as your reference for balance check-ins. You can keep editing the plan afterward.</p>
        <button className="primary" disabled={busy}>{busy?'Saving…':'Save forecast snapshot'}</button></form> : <>
      <p className="hint">{frozen.scenario_name} · Forecast fixed {new Date(frozen.captured_at).toLocaleDateString()} · Nominal dollars</p>
      {progress.observations.length>0 && <fieldset className="segmented progress-window"><legend className="sr-only">Progress time window</legend>
        <button aria-pressed={!fullHorizon} onClick={()=>setFullHorizon(false)}>Recorded years</button>
        <button aria-pressed={fullHorizon} onClick={()=>setFullHorizon(true)}>Full forecast</button></fieldset>}
      <PlanningPlot data={data} layout={layout} label="Fixed year-end forecast and dated observed household net worth"/>
      <div className="cash-legend"><span><i style={{backgroundColor:'#668170'}}/>Fixed year-end forecast</span><span><i style={{backgroundColor:'#784b92'}}/>Actual net worth</span></div>
      {canRecord ? <><h3>{editing?'Correct balance':'Record a balance'}</h3>
      <form className="balance-form" onSubmit={save}><label>Balance date<input required type="date" min={firstDate} max={lastDate} value={asOf} onChange={e=>setAsOf(e.target.value)}/></label>
        <label>Total assets ($)<input required min="0" step=".01" type="number" value={assets} onChange={e=>setAssets(e.target.value)}/></label>
        <label>Total liabilities ($)<input required min="0" step=".01" type="number" value={debt} onChange={e=>setDebt(e.target.value)}/></label>
        <button className="primary" disabled={busy}>{busy?'Saving…':editing?'Save correction':'Record balance'}</button>
        {editing&&<button type="button" onClick={()=>{setEditing(null);setAsOf(null);setAssets('');setDebt('');setError('')}}>Cancel</button>}</form></> : <p className="notice">Balance check-ins open on {firstDate}, when this forecast begins.</p>}
      {progress.observations.length>0 && <div className="table-scroll" role="region" aria-label="Recorded and projected balances" tabIndex={0}><table><caption>Balances compared with the forecast for December 31 of the same year</caption>
        <thead><tr>{['Balance date','Actual net worth','Year-end forecast','Actual less year-end forecast',''].map((x,i)=><th key={i}>{x}</th>)}</tr></thead>
        <tbody>{progress.observations.map(o=>{const target=frozen.projection.find(p=>p.year===Number(o.as_of.slice(0,4)))?.net_worth
          const net=o.assets-o.liabilities
          return <tr key={o.as_of}><th scope="row">{o.as_of}</th><td>{dollars.format(net)}</td>
            <td>{target!=null?dollars.format(target):'—'}</td><td>{target!=null?dollars.format(net-target):'—'}</td>
            <td><button aria-label={'Correct balance for '+o.as_of} onClick={()=>{setEditing(o);setMessage('');setError('');setAsOf(o.as_of);setAssets(String(o.assets));setDebt(String(o.liabilities))}}>Correct</button></td></tr>})}</tbody></table></div>}
    </>}</section>
}
