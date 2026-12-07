import { useEffect, useState } from 'react'
import { errorText, scenarioKey, submit, useResource, type Scenario } from './api'
import { EditorField, JsonInput, object, type Fields, type FieldSchema, type Value } from './ScenarioFields'
import NamedPlanComparison from './NamedPlanComparison'
import './scenarioWorkspace.css'

type Document = {filename:string;source:Scenario['source'];revision:string;document:Fields;effective:Fields}
type Tab='edit'|'compare'
type Props = {scenario:Scenario;catalog:Scenario[];onSaved:(filename:string)=>void;initialTab?:Tab;onTabChange?:(tab:Tab)=>void;onBaselineChange?:()=>void}
const slug = (name:string) => name.trim().normalize('NFKD').replace(/[\u0300-\u036f]/g,'')
  .toLowerCase().replace(/[^a-z0-9]+/g,'-').replace(/^-|-$/g,'')
type Mode='edit'|'duplicate'|'blank'
type Draft = {document:Fields;mode:Mode;filename:string;revision:string}
// The session copy also restores an unfinished plan after a page reload.
const drafts = new Map<string,Draft>()
const draftKey=(key:string)=>'futurebucks.scenario-draft.v1.'+key
function readDraft(key:string):Draft|undefined {
  if(drafts.has(key))return drafts.get(key)
  try{
    const raw=window.sessionStorage.getItem(draftKey(key))
    if(!raw)return undefined
    const saved=JSON.parse(raw) as Draft
    if(typeof saved.document==='object' && saved.document!==null && ['edit','blank','duplicate'].includes(saved.mode)
      && typeof saved.filename==='string' && typeof saved.revision==='string') return saved
  }catch{ /* In-memory drafts remain available when browser storage is disabled. */ }
}
function rememberDraft(key:string,draft?:Draft) {
  if(draft)drafts.set(key,draft)
  else drafts.delete(key)
  try {
    if(draft)window.sessionStorage.setItem(draftKey(key),JSON.stringify(draft))
    else window.sessionStorage.removeItem(draftKey(key))
  } catch { /* Keep the in-memory draft if browser storage is unavailable. */ }
}

function PlanEditor({stored,schema,onSaved,onReload}:{stored:Document;schema:FieldSchema;onSaved:Props['onSaved'];onReload:()=>void}) {
  const storageKey=scenarioKey(stored)
  const [initial]=useState(()=>readDraft(storageKey))
  const [draft,setDraft]=useState<Fields>(initial?.document??stored.document)
  const [mode,setMode]=useState<Mode>(initial?.mode??(stored.source==='sample'?'duplicate':'edit'))
  const [filename,setFilename]=useState(initial?.filename??'')
  const [error,setError]=useState('')
  const [busy,setBusy]=useState(false)
  const [saved,setSaved]=useState('')
  const [revision,setRevision]=useState(initial?.revision??stored.revision)
  const changed=JSON.stringify(draft)!==JSON.stringify(stored.document)
  useEffect(()=>{
    if(changed || mode==='blank' || filename) rememberDraft(storageKey,{document:draft,mode,filename,revision})
    else rememberDraft(storageKey)
  },[changed,mode,filename,revision,storageKey,draft])
  const defs=schema.$defs??{}, properties=schema.properties??{}
  const effective=mode==='blank'?{}:stored.effective
  const targetFilename=mode==='edit'?stored.filename:filename.trim()||((slug(String(draft.name??''))||'my-plan')+'.yaml')
  function change(key:string,value:Value) {setDraft(current=>({...current,[key]:value}));setError('');setSaved('')}
  function switchMode(next:Mode) {
    setMode(next);setFilename('');setSaved('');setError('')
    if(next==='blank')setDraft({name:'',start_year:Number(stored.effective.start_year),person:{name:'Primary person'}})
    else if(next==='duplicate')setDraft(current=>{const source=mode==='edit'?current:stored.document;return {...source,name:String(source.name)+' alternative'}})
    else {setDraft(stored.document);setRevision(stored.revision)}
  }
  async function save() {
    if(!String(draft.name??'').trim()){setError('Enter a scenario name before saving.');return}
    setBusy(true);setError('')
    try {
      const result=await submit<Document>('/api/plans/save',{filename:targetFilename,revision:mode==='edit'?revision:null,document:draft})
      rememberDraft(storageKey);setSaved('Saved '+result.document.name+'.');onSaved(result.filename)
    }catch(reason){setError(errorText(reason));onReload()}finally{setBusy(false)}
  }
  function field(key:string) {
    const s=properties[key]; if(!s)return null
    return <EditorField key={key} name={key} schema={s} defs={defs} value={draft[key]} effective={effective[key]}
      required={schema.required?.includes(key)} onChange={v=>change(key,v)}/>
  }
  const rawAssumptions=object(draft.assumptions)
  const defaults=object(effective.assumptions)
  const assumptions=defs.Assumptions?.properties??{}
  // A legacy inflation_rate overrides all category inputs in the engine. Preserve it until the
  // user edits inflation, then transfer its effective values before publishing a category edit.
  function economic(key:string,value:Value) {
    const next={...rawAssumptions,[key]:value}
    if(key==='inflation_rates' && next.inflation_rate!=null) delete next.inflation_rate
    change('assumptions',next)
  }
  const assumption=(key:string)=>assumptions[key]&&<EditorField key={key} name={key} schema={assumptions[key]} defs={defs}
    value={key==='inflation_rates' && rawAssumptions.inflation_rate!=null?defaults.inflation_rates:rawAssumptions[key]}
    effective={defaults[key]} onChange={v=>economic(key,v)}/>
  const market=['market_return_mean','market_return_stddev','asset_return_correlation','inflation_rates','market_stress','use_conservative_defaults']
  const retirement=['fire_expense_basis','fire_target_expenses','cash_buffer_months','irs_retirement_age','irs_retirement_age_increase_per_decade','hsa_nonmedical_access_age']
  const tax=Object.keys(assumptions).filter(k=>!market.includes(k)&&!retirement.includes(k)&&k!=='inflation_rate')
  const sources=Array.isArray(draft.life_events)?draft.life_events:[]
  const payouts=sources.map((row,index)=>({row:object(row),index})).filter(({row})=>row.type==='windfall'&&object(row.details).liquidity_year!=null)
  return <div className="scenario-editor">
    <div className="scenario-edit-header"><div><h2>{mode==='edit'?'Edit saved scenario':mode==='blank'?'Create a scenario':'Save a scenario copy'}</h2>
      <p className="hint">{mode==='edit'?'Changes apply to this named scenario.':mode==='duplicate'?'The copy starts with this plan’s household, events, and assumptions.':'Start with your household details, then add accounts, income, and costs.'}</p></div>
      <div className="scenario-actions">{mode==='edit'&&<button type="button" onClick={()=>switchMode('duplicate')}>Duplicate scenario</button>}
        {mode!=='blank'&&<button type="button" disabled={Boolean(changed||filename)} title={changed||filename?'Save or discard your draft first':undefined}
          onClick={()=>switchMode('blank')}>New blank scenario</button>}
        {(mode!=='edit'||changed)&&<button type="button" onClick={()=>{
          setDraft(stored.document);setRevision(stored.revision);setFilename('');setError('');
          setMode(stored.source==='sample'?'duplicate':'edit')
        }}>Discard draft</button>}</div>
    </div>
    {revision!==stored.revision ? <p className="notice">This draft began from an earlier revision. Save it as a separate scenario or discard the draft to load the current file.</p>
      : initial && changed && <p className="hint" role="status">Restored your unsaved draft in this tab.</p>}
    <form onSubmit={e=>{e.preventDefault();void save()}} onInvalid={e=>{
      const target=e.target as HTMLInputElement
      for(let parent=target.parentElement;parent;parent=parent.parentElement)if(parent instanceof HTMLDetailsElement)parent.open=true
      setError((target.getAttribute('aria-label') || target.labels?.[0]?.textContent || 'Input')+' · '+target.validationMessage)
    }}>
    <div className="scenario-field-grid"><label>Scenario name<input required value={String(draft.name??'')} onChange={e=>change('name',e.target.value)}/></label>
      {mode!=='edit'&&<label>Save as filename<input value={filename} placeholder={targetFilename} onChange={e=>setFilename(e.target.value)}/></label>}
      <label>Plan description<input value={String(draft.description??'')} onChange={e=>change('description',e.target.value)}/></label></div>
    <div className="scenario-groups">
      <details open><summary>Household &amp; retirement</summary>
        <div className="scenario-field-grid">{field('start_year')}{field('projection_end_age')}</div>{field('person')}{field('household_members')}</details>
      {['assets','income_sources','expenses','liabilities'].map(field)}
      <details><summary>Markets &amp; inflation</summary><div className="scenario-field-grid">{market.map(assumption)}</div></details>
      {payouts.length>0&&<details><summary>Equity payout timing <small>{payouts.length}</small></summary>
        <div className="scenario-field-grid">{payouts.map(({row,index})=><label key={index}>{String(row.name)} · liquidity year
          <input type="number" min={Number(row.year)} required value={String(object(row.details).liquidity_year??'')}
            onChange={e=>change('life_events',sources.map((event,i)=>i===index?{...row,details:{...object(row.details),liquidity_year:e.target.value===''?null:Number(e.target.value)}}:event))}/></label>)}</div></details>}
      <details><summary>FIRE &amp; account access</summary><div className="scenario-field-grid">{retirement.map(assumption)}</div></details>
      <details><summary>Taxes &amp; contributions</summary><div className="scenario-field-grid">{tax.map(assumption)}</div></details>
      {field('healthcare')}{field('monte_carlo')}
      <details><summary>Complete scenario inputs</summary><JsonInput key={JSON.stringify(draft)} label="Scenario document (JSON)" value={draft}
        onChange={v=>{if(v==null||typeof v!=='object'||Array.isArray(v)){setError('Enter the complete scenario as a JSON object.');return false}setDraft(v);setError('');return true}}/></details>
    </div>
    <div className="scenario-save"><button className="primary" type="submit" disabled={busy || (mode==='edit'&&(!changed||revision!==stored.revision))}>
      {busy?'Saving…':mode==='edit'?'Save changes':'Save new scenario'}</button>
      <small>{targetFilename}</small></div>
    {error&&<p role="alert" className="error">{error}</p>}{saved&&<p role="status">{saved}</p>}
    </form></div>
}

export default function ScenarioWorkspace({scenario,catalog,onSaved,initialTab='edit',onTabChange,onBaselineChange}:Props) {
  const [localTab,setLocalTab]=useState(initialTab)
  const tab=onTabChange ? initialTab : localTab
  const setTab=onTabChange??setLocalTab
  const [reload,setReload]=useState(0)
  const [problem,setProblem]=useState('')
  const [settingBaseline,setSettingBaseline]=useState(false)
  const baseline=useResource<{filename:string|null}>('/api/plans/baseline',reload)
  const args=new URLSearchParams({source:scenario.source,filename:scenario.filename,revision:scenario.revision})
  const stored=useResource<Document>(tab==='edit'?'/api/plans/document?'+args:null,reload)
  const schema=useResource<FieldSchema>(tab==='edit'?'/api/plans/schema':null,0)
  async function choose() {
    setSettingBaseline(true);setProblem('')
    try{await submit('/api/plans/baseline',{filename:scenario.filename});setReload(v=>v+1);onBaselineChange?.()}
    catch(reason){setProblem(errorText(reason))}finally{setSettingBaseline(false)}
  }
  const isBaseline=baseline.value?.filename===scenario.filename&&scenario.source==='saved'
  return <section aria-label="Saved scenario workspace" className="named-plans">
    <div className="scenario-workspace-nav"><div className="segmented"><button type="button" aria-pressed={tab==='edit'} onClick={()=>setTab('edit')}>Scenario editor</button>
      <button type="button" aria-pressed={tab==='compare'} onClick={()=>setTab('compare')}>Compare plans</button></div>
      {scenario.source==='saved'&&(isBaseline?<strong>Household baseline</strong>:<button type="button" disabled={settingBaseline}
        onClick={choose}>Set as household baseline</button>)}</div>
    {(problem||baseline.error)&&<p role="alert" className="error">{problem||baseline.error}</p>}
    {tab==='compare'?<NamedPlanComparison scenario={scenario} catalog={catalog} baseline={baseline.value?.filename??null}/>
      :stored.error||schema.error?<p role="alert" className="error">{stored.error||schema.error}</p>
      :stored.value&&schema.value?<PlanEditor key={scenarioKey(scenario)+stored.value.revision} stored={stored.value} schema={schema.value} onSaved={onSaved} onReload={()=>setReload(v=>v+1)}/>
      :<p role="status">Opening scenario…</p>}
  </section>
}
