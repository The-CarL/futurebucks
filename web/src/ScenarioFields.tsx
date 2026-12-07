import { useRef, useState } from 'react'

export type Value = string | number | boolean | null | Value[] | { [key: string]: Value }
export type Fields = { [key: string]: Value }
export type FieldSchema = {
  $ref?: string; $defs?: Record<string, FieldSchema>; properties?: Record<string, FieldSchema>
  type?: string; enum?: string[]; anyOf?: FieldSchema[]; default?: Value; description?: string
  items?: FieldSchema; minimum?: number; maximum?: number; required?: string[]
}
export const object = (value: Value | undefined): Fields =>
  value != null && typeof value==='object' && !Array.isArray(value) ? value : {}

const labels: Record<string, string> = {
  person:'Primary person', household_members:'Other household members', assets:'Investments & accounts',
  expenses:'Recurring expenses', income_sources:'Income sources', assumptions:'Economic & tax assumptions',
  liabilities:'Existing loans', life_events:'Life events', monte_carlo:'Simulation defaults',
  expected_return:'Annual return', life_expectancy:'Life expectancy (age)', retirement_age:'Retirement age',
  inflation_rates:'Inflation by spending category', state_tax_rate:'State income tax override',
  asset_return_correlation:'Correlation across market-exposed accounts', market_return_mean:'Market return assumption',
  market_return_stddev:'Market volatility', required_distributions:'Model required minimum distributions',
  market_exposed:'Market exposure', retirement_withdrawal_tax_rate:'Effective tax on retirement withdrawals',
  liquid:'Available for withdrawals', include_in_fire:'Counts toward FIRE', stddev:'Standard deviation',
  projection_end_age:'End age override', hsa_qualified:'HSA-qualified expense', type:'Type',
  birth_year:'Year of birth', social_security_annual_benefit:'Annual Social Security benefit',
  irs_retirement_age:'Retirement account access age', household:'Household',
}
export const fieldName = (key:string) => labels[key] ?? key.replaceAll('_',' ').replace(/^./,x=>x.toUpperCase())
const ratios = new Set(['market_return_mean','market_return_stddev','state_tax_rate','asset_return_correlation',
  'retirement_withdrawal_tax_rate','social_security_taxable_fraction','annual_rate','probability',
  'expected_utilization','magnitude','coinsurance_rate','tax_rate','ltc_probability'])
const distributionTypes = new Set(['expected_return','growth_rate','inflation_rate','general','healthcare','housing','education'])
const arrayNames: Record<string,string> = {assets:'account',liabilities:'loan',expenses:'expense',income_sources:'income source',household_members:'person'}
function resolve(schema:FieldSchema, defs:Record<string,FieldSchema>):FieldSchema {
  const node = schema.anyOf?.find(alt=>alt.type!=='null') ?? schema
  return node.$ref ? defs[node.$ref.split('/').at(-1)!] ?? node : node
}

export function JsonInput({value,onChange,label}:{value:Value;onChange:(v:Value)=>void|boolean;label:string}) {
  const original=JSON.stringify(value,null,2)
  const [text,setText] = useState(original)
  const [error,setError] = useState('')
  const input=useRef<HTMLTextAreaElement>(null)
  return <div className="scenario-json"><label>{label}
    <textarea ref={input} spellCheck={false} rows={9} value={text} onChange={e=>{setText(e.target.value);setError('')
      e.target.setCustomValidity(e.target.value===original?'':'Apply these JSON edits or discard them before saving.')
    }}/></label>
    <button type="button" onClick={()=>{try {const v:Value=JSON.parse(text);if(onChange(v)===false)return;setText(JSON.stringify(v,null,2));input.current?.setCustomValidity('');setError('')} catch {setError('Enter valid JSON, then apply it to the draft.')}}}>Apply to draft</button>
    {text!==original&&<button type="button" onClick={()=>{setText(original);setError('');input.current?.setCustomValidity('')}}>Discard JSON edits</button>}
    {error && <p role="alert">{error}</p>}</div>
}

type FieldProps = {
  name:string; schema:FieldSchema; defs:Record<string,FieldSchema>; value:Value|undefined
  effective?:Value; onChange:(value:Value)=>void; unit?:boolean; title?:string
  required?:boolean
}
export function EditorField({name,schema,defs,value,effective,onChange,unit,title,required}:FieldProps) {
  const node=resolve(schema,defs)
  const label=title??fieldName(name)
  const current=value!==undefined ? value : effective!==undefined ? effective : schema.default
  const optional = schema.anyOf?.some(x=>x.type==='null') ?? false
  const distribution=(schema.$ref??schema.anyOf?.[0]?.$ref)?.endsWith('/Distribution')
  if (node.type==='object' && node.properties) {
    if (optional && current==null) return <div className="scenario-optional"><button type="button"
      onClick={()=>onChange({})}>Add {label.toLowerCase()}</button></div>
    const raw=typeof value==='number' && distribution ? {mean:value} : object(value)
    const display=typeof current==='number' && distribution ? {mean:current} : object(effective??current)
    const requiredValues=Object.fromEntries((node.required??[]).filter(key=>display[key]!=null).map(key=>[key,display[key]]))
    return <details className="scenario-block" open={name==='person' || undefined}><summary>{label}{
      distribution && (raw.mean??display.mean)!=null && <small>{Number((Number(raw.mean??display.mean)*100).toFixed(3))}% mean</small>}</summary>
      <div className="scenario-field-grid">{Object.entries(node.properties).map(([key, child])=>
        <EditorField key={key} name={key} schema={child} defs={defs} value={raw[key]} effective={display[key]}
          required={node.required?.includes(key) && (current!=null || required)}
          unit={Boolean(distribution && distributionTypes.has(name))}
          onChange={next=>onChange({...requiredValues,...raw,[key]:next})}/>)}</div>
      {optional && <button type="button" className="text-button" onClick={()=>onChange(null)}>Clear {label.toLowerCase()}</button>}</details>
  }
  if (node.type==='array' && node.items && resolve(node.items,defs).type==='object') {
    const rows=Array.isArray(current)?current:[]
    const effectiveRows=Array.isArray(effective)?effective:[]
    return <details className="scenario-block"><summary>{label}<small>{rows.length}</small></summary>
      <div className="scenario-list">{rows.map((row,i)=>{
        const nameOfRow=String(object(row).name || (arrayNames[name]??'Item')+' '+(i+1))
        const matching=effectiveRows.find(original=>object(original).name===object(row).name)
        return <div key={i}><EditorField title={nameOfRow} name={nameOfRow} schema={node.items!} defs={defs}
          value={row} effective={matching} onChange={next=>onChange(rows.map((v,j)=>j===i?next:v))}/>
          <button className="text-button" type="button" aria-label={'Remove '+nameOfRow+' from draft'}
            onClick={()=>onChange(rows.filter((_,j)=>j!==i))}>Remove from draft</button></div>
      })}</div><button type="button" onClick={()=>onChange([...rows,{}])}>Add {arrayNames[name]??'item'}</button></details>
  }
  if (node.type==='array' || node.type==='object') return <details className="scenario-block"><summary>{label}</summary>
    <JsonInput key={JSON.stringify(current)} value={current??(node.type==='array'?[]:{})} label={label}
      onChange={onChange}/></details>
  if (node.enum || node.type==='boolean') {
    const options=node.enum??['true','false']
    const selected=current==null ? '' : String(current)
    return <label>{label}{required?' (required)':''}<select aria-label={label} required={required} value={selected} onChange={e=>onChange(e.target.value==='' ? null :
      node.type==='boolean' ? e.target.value==='true' : e.target.value)}>
      {(optional || selected==='') && <option value="">{optional?'Automatic':'Choose…'}</option>}
      {options.map(option=><option key={option} value={option}>{node.type==='boolean' ? option==='true'?'Yes':'No' : option.replaceAll('_',' ')}</option>)}
    </select></label>
  }
  const numeric=node.type==='number' || node.type==='integer'
  const percent=numeric && (unit||ratios.has(name))
  return <label>{label}{percent?' (%)':''}{required?' (required)':''}<input aria-label={label+(percent?' (%)':'')} required={required}
    type={numeric?'number':'text'} step={node.type==='integer'?1:'any'} min={node.minimum==null?undefined:node.minimum*(percent?100:1)}
    max={node.maximum==null?undefined:node.maximum*(percent?100:1)} value={current==null?'':percent?Number((Number(current)*100).toFixed(8)):String(current)}
    placeholder={optional?'Automatic':undefined} onChange={e=>{const v=e.target.value
      onChange(numeric?(v===''?null:Number(v)/(percent?100:1)):(optional && v===''?null:v))}}/></label>
}
