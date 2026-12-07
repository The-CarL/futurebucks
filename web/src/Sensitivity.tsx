import {useState, type FormEvent} from 'react'
import type {components} from './api.generated'
import {errorText, money, submit, type Scenario} from './api'

type Variable = components['schemas']['Variable']
type Ranking = components['schemas']['TornadoResult']
type Grid = components['schemas']['WhatIfMatrix']
type Metric = 'final_real_net_worth'|'final_net_worth'|'peak_real_shortfall'|'fire_year'|'final_savings_rate'
const metrics: Record<Metric,string> = {
  final_real_net_worth:'Ending net worth · start-year dollars',
  peak_real_shortfall:'Peak unfunded spending debt · start-year dollars',
  fire_year:'First FIRE year', final_net_worth:'Ending net worth · nominal dollars',
  final_savings_rate:'Final savings rate',
}
function outcome(value:number|null|undefined, metric:Metric) {
  if (value==null) return '—'
  if (metric==='fire_year') return String(value)
  if (metric==='final_savings_rate') return (100*value).toFixed(1)+'%'
  return money.format(value)
}
function axisAmount(value:number, item:Variable) {
  return item.unit==='rate' ? (value*100).toLocaleString(undefined,{maximumFractionDigits:3})+'%'
    : item.unit==='dollars' ? money.format(value) : Math.round(value).toString()
}
function chooseAxis(item:Variable) {
  const middle=item.value*(item.unit==='rate'?100:1)
  const difference=item.unit==='years'?2:Math.abs(middle)*.2 || (item.unit==='rate'?1:1000)
  return {path:item.path,low:String(+(middle-difference).toFixed(4)),high:String(+(middle+difference).toFixed(4))}
}
type AxisChoice = ReturnType<typeof chooseAxis>
function AxisField({name,axis,variables,onChange}:{name:string;axis:AxisChoice;variables:Variable[];onChange:(v:AxisChoice)=>void}) {
  const variable=variables.find(v=>v.path===axis.path)!
  const unit=variable.unit==='rate'?' (%)':variable.unit==='dollars'?' ($)':' (years)'
  return <fieldset className="experiment-axis"><legend>{name} input</legend>
    <label>Assumption<select value={axis.path} onChange={e=>onChange(chooseAxis(variables.find(v=>v.path===e.target.value)!))}>
      {variables.map(v=><option key={v.path} value={v.path}>{v.label}</option>)}
    </select></label>
    <div className="field-pair">{(['low','high'] as const).map(key=><label key={key}>{key==='low'?'Minimum':'Maximum'}{unit}
      <input required type="number" step={variable.unit==='years'?1:'any'} value={axis[key]}
        onChange={e=>onChange({...axis,[key]:e.target.value})}/></label>)}</div>
  </fieldset>
}
function RankingTable({data,metric,variables}:{data:Ranking;metric:Metric;variables:Variable[]}) {
  const extent=Math.max(...data.sensitivities.flatMap(v=>[Math.abs(v.low_result-v.base_result),Math.abs(v.high_result-v.base_result)]),1)
  return <div className="experiment-output"><h3>Ranked drivers</h3>
    {data.base_value!=null && <p>Baseline {outcome(data.base_value,metric)}. Up to 15 inputs are ranked by the difference between their low and high outcomes.</p>}
    {data.base_reason && <p className="notice"><strong>Baseline outcome unavailable.</strong> {data.base_reason}</p>}
    {data.sensitivities.length>0 && <div className="table-scroll ranked-drivers" role="region" aria-label="Sensitivity rankings" tabIndex={0}><table className="risk-table">
      <thead><tr><th>Assumption</th><th>At low input</th><th>Change from baseline</th><th>At high input</th></tr></thead>
      <tbody>{data.sensitivities.map(row=>{
        const input=variables.find(v=>v.path===row.variable_path)!
        const a=(row.low_result-row.base_result)/extent*49, b=(row.high_result-row.base_result)/extent*49
        return <tr key={row.variable_path}><th scope="row">{row.variable_label}<small>
          {axisAmount(row.low_value,input)} to {axisAmount(row.high_value,input)}</small></th>
          <td>{outcome(row.low_result,metric)}</td><td><div aria-hidden="true" className="risk-bar"><i style={{
            left:(50+Math.min(a,b))+'%',width:Math.abs(b-a)+'%',
          }}/></div></td><td>{outcome(row.high_result,metric)}</td></tr>
      })}</tbody></table></div>}
    {!!data.unranked?.length && <details open={data.base_value==null || undefined}><summary>{data.unranked.length} inputs outside the ranking</summary>
      <div className="table-scroll" role="region" aria-label="Funding by assumption" tabIndex={0}><table className="risk-table"><thead><tr><th>Assumption</th><th>At low input</th><th>At high input</th></tr></thead>
        <tbody>{data.unranked.map((r,i)=><tr key={i}><th scope="row">{r.variable_label}</th>
          {!r.low && !r.high ? <td colSpan={2}>{r.reason}</td> : [r.low,r.high].map((v,j)=>
            <td key={j}>{v?.value!=null?outcome(v.value,metric):v?.reason??'Unavailable'}</td>)}</tr>)}</tbody></table></div></details>}
  </div>
}
function MatrixTable({data,metric,variables}:{data:Grid;metric:Metric;variables:Variable[]}) {
  const x=variables.find(v=>v.path===data.variable1_path)!, y=variables.find(v=>v.path===data.variable2_path)!
  const numbers=data.cells.flatMap(c=>c.result==null?[]:[c.result])
  const min=Math.min(...numbers), max=Math.max(...numbers)
  const warnings=[...new Set(data.cells.flatMap(c=>c.reason?[c.reason]:[]))]
  return <div className="experiment-output"><h3>Two-input results</h3>
    {data.base_reason && <p className="notice"><strong>Baseline outcome unavailable.</strong> {data.base_reason}</p>}
    <p>{data.base_result!=null && <>Baseline {outcome(data.base_result,metric)}. </>}Columns vary {x.label.toLowerCase()}. Rows vary {y.label.toLowerCase()}.</p>
    <div className="table-scroll" role="region" aria-label="Two-assumption sensitivity grid" tabIndex={0}><table className="risk-table matrix"><thead><tr><th scope="col" aria-label={y.label}>Row input</th>
      {data.variable1_values.map((v,i)=><th scope="col" key={i}>{axisAmount(v,x)}</th>)}</tr></thead>
      <tbody>{data.variable2_values.map((v,iy)=><tr key={iy}><th scope="row">{axisAmount(v,y)}</th>
        {data.variable1_values.map((_,ix)=>{const cell=data.cells[ix*data.variable2_values.length+iy]
          return <td key={ix} title={cell.reason ?? undefined} style={{background:cell.result!=null?
            'rgba(63,121,94,'+(.05+.25*(max>min?(cell.result-min)/(max-min):.5))+')':undefined}}>
            {cell.result==null?cell.status:outcome(cell.result,metric)}</td>})}</tr>)}</tbody></table></div>
    {warnings.length>0 && <details><summary>Results without a numeric outcome</summary><ul>{warnings.map(s=><li key={s}>{s}</li>)}</ul></details>}
  </div>
}
export default function Sensitivity({scenario,variables}:{scenario:Scenario;variables:Variable[]}) {
  const [mode,setMode]=useState<'ranking'|'grid'>('ranking')
  const [metric,setMetric]=useState<Metric>('final_real_net_worth')
  const [variation,setVariation]=useState('20'), [count,setCount]=useState('5')
  const [x,setX]=useState(()=>chooseAxis(variables.find(v=>v.path==='person.retirement_age') ?? variables[0]))
  const [y,setY]=useState(()=>chooseAxis(variables.find(v=>v.path.startsWith('expenses[')) ?? variables.find(v=>v.path!==x.path)!))
  const [ranking,setRanking]=useState<Ranking|null>(null), [grid,setGrid]=useState<Grid|null>(null)
  const [error,setError]=useState(''), [busy,setBusy]=useState(false)
  const gridIssue=x.path===y.path?'Select a different assumption for each axis.':[x,y].map((axis,i)=>{
    if(!axis.low || !axis.high)return 'Enter both bounds for each input.'
    const low=Number(axis.low), high=Number(axis.high), which=i===0?'Column':'Row'
    if(high<=low)return which+' maximum must exceed the minimum.'
    if(variables.find(v=>v.path===axis.path)?.unit==='years' &&
       (!Number.isInteger(low) || !Number.isInteger((high-low)/(Number(count)-1)))) {
      return which+' ages must be distinct whole years. Adjust the range or select fewer values.'
    }
    return ''
  }).find(Boolean)
  function clearResults(){setRanking(null);setGrid(null);setError('')}
  async function run(e:FormEvent){
    e.preventDefault();clearResults();setBusy(true)
    const plan={filename:scenario.filename,source:scenario.source,revision:scenario.revision,metric}
    const axis=(v:AxisChoice)=>{const divisor=variables.find(item=>item.path===v.path)?.unit==='rate'?100:1
      return {path:v.path,low:Number(v.low)/divisor,high:Number(v.high)/divisor,count:Number(count)}}
    try {
      if(mode==='ranking')setRanking(await submit<Ranking>('/api/experiments/ranking',{...plan,variation:Number(variation)/100}))
      else setGrid(await submit<Grid>('/api/experiments/grid',{...plan,x:axis(x),y:axis(y)}))
    }catch(reason){setError(errorText(reason))}finally{setBusy(false)}
  }
  return <section><h3>Which assumptions matter most?</h3>
    <p className="hint">Test starting balances, account returns, income and expense inputs, retirement ages, inflation and the state tax rate.
      To test a future payout or tuition event, edit it in a copied scenario and compare the plans.</p>
    <form onSubmit={run}><fieldset disabled={busy} className="experiment-controls" onChange={clearResults}>
      <div className="field-pair"><label>Analysis type<select value={mode} onChange={e=>setMode(e.target.value as typeof mode)}>
        <option value="ranking">Rank the drivers</option><option value="grid">Two-input grid</option></select></label>
        <label>Outcome<select value={metric} onChange={e=>setMetric(e.target.value as Metric)}>
          {Object.entries(metrics).map(([key,v])=><option key={key} value={key}>{v}</option>)}</select></label></div>
      {mode==='ranking'?<label>Change each input by (%)<input min="1" max="50" required type="number" value={variation}
        onChange={e=>setVariation(e.target.value)}/></label>:<>
        <div className="axis-pair"><AxisField name="Column" axis={x} onChange={setX} variables={variables}/>
          <AxisField name="Row" axis={y} onChange={setY} variables={variables}/></div>
        <label>Values per input<select value={count} onChange={e=>setCount(e.target.value)}>
          {[3,5,7,9].map(n=><option key={n}>{n}</option>)}</select></label>
        {gridIssue && <p className="hint" role="status">{gridIssue}</p>}</>}
      <button className="primary" disabled={mode==='grid' && Boolean(gridIssue)}>{busy?'Calculating…':mode==='ranking'?'Rank assumptions':'Calculate grid'}</button>
    </fieldset></form>
    {error && <p className="error" role="alert">{error}</p>}
    {ranking && <RankingTable data={ranking} metric={metric} variables={variables}/>}
    {grid && <MatrixTable data={grid} metric={metric} variables={variables}/>}
  </section>
}
