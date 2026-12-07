import { useState } from 'react'
import { fieldName, type Value } from './ScenarioFields'

export type Diff = {original_revision:string; alternative_revision:string; input_basis?:'effective'|'saved_fields'; changes:{path:string[];before:Value;after:Value;change:string}[]}
function fmtValue(value:Value, key:string) {
  if(value==null) return '—'
  if(typeof value ==='boolean') return value?'Yes':'No'
  if(typeof value ==='number' && /mean|stddev|probability|annual_rate|tax_rate|correlation|fraction|magnitude/.test(key))
    return new Intl.NumberFormat('en-US',{style:'percent',maximumFractionDigits:4}).format(value)
  if(typeof value ==='object')return JSON.stringify(value,null,2)
  return typeof value==='number'?value.toLocaleString('en-US',{maximumFractionDigits:6,useGrouping:!key.includes('year')}):value
}
export default function PlanDifferences({diff,heading}:{diff:Diff;heading:string}) {
  const [filter,setFilter]=useState('')
  const differences=diff.changes
  const keys=[...new Set(differences.map(ch=>ch.path[0]))]
  return <details className="scenario-diffs" open><summary>{heading} · {differences.length} changed {diff.input_basis==='saved_fields'?'file field':'planning input'}{differences.length===1?'':'s'}</summary>
        {diff.input_basis==='saved_fields' && <p className="hint">This comparison used an earlier engine. The table compares the fields explicitly saved with the two runs.</p>}
        {differences.length>0 ? <><label>Input group<select aria-label="Input group" value={keys.includes(filter)?filter:''} onChange={e=>setFilter(e.target.value)}>
          <option value="">All input groups</option>{keys.map(k=><option key={k} value={k}>{fieldName(k)}</option>)}</select></label>
          <div className="table-scroll diff-table" role="region" aria-label="Differences between plan inputs" tabIndex={0}><table><thead><tr><th>Input</th><th>Reference</th><th>Alternative</th></tr></thead><tbody>
            {differences.filter(ch=>!keys.includes(filter)||ch.path[0]===filter).map((ch,i)=><tr key={i}><th scope="row">{ch.path.map(fieldName).join(' › ')}</th>
              {[ch.before,ch.after].map((v,j)=><td key={j}>{v!=null&&typeof v==='object'?<details><summary>{ch.change==='changed'?'View values':ch.change}</summary><pre>{fmtValue(v,'')}</pre></details>:fmtValue(v,ch.path.at(-1)??'')}</td>)}</tr>)}
          </tbody></table></div></>:<p>The two plans use the same financial inputs.</p>}</details>
}
