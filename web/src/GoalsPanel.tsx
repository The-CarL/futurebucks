import { useEffect, useMemo, useState, type FormEvent } from 'react'
import { dollars, errorText, submit, useResource, type Scenario } from './api'
import GoalEventEditor from './GoalEventEditor'
import { expenseEndIndex, kindLabels, type DocumentEnvelope, type EventKind, type GoalReport, type PlanDocument } from './goalDocument'
import './goals.css'

type Props={scenario:Scenario;onSaved:(filename:string,year:number)=>void;focusYear?:number;onYear:(year:number)=>void;headingRef:(node:HTMLHeadingElement|null)=>void}
type Selection={kind:EventKind; index:number|null} | {kind:'target';member:number} | {kind:'expense';expense:number}
function MemberTarget({plan,member,save,cancel}:{plan:PlanDocument; member:number; save:(p:PlanDocument)=>Promise<void>;cancel:()=>void}) {
  const people=[plan.person,...plan.household_members??[]],person=people[member]
  const [age,setAge]=useState(String(person.retirement_age??65)), [busy,setBusy]=useState(false), [err,setErr]=useState('')
  async function amend(e:FormEvent) {
    e.preventDefault();setBusy(true);setErr('')
    try {people[member]={...person,retirement_age:Number(age)};await save({...plan,person:people[0],household_members:people.slice(1)})}
    catch(reason){setErr(errorText(reason))}finally{setBusy(false)}
  }
  return <form className="goal-editor" onSubmit={amend}><h3>{person.name}’s retirement target</h3>
    <div className="goal-fields"><label>Retirement age<input required type="number" min="0" max="125" value={age} onChange={e=>setAge(e.target.value)}/></label>
      <p className="goal-year-value">Retirement target year <strong>{age?person.birth_year+Number(age):"—"}</strong>.</p></div>
    <div className="goal-actions"><button className="primary" disabled={busy}>Save retirement target</button><button type="button" onClick={cancel}>Cancel</button></div>{err && <p className="error" role="alert">{err}</p>}
    </form>
}

function ExpenseGoal({plan,index,save,cancel}:{plan:PlanDocument;index:number;save:(plan:PlanDocument)=>Promise<void>;cancel:()=>void}) {
  const original=plan.expenses![index]
  const [amount,setAmount]=useState(String(original.amount)),[source,setSource]=useState(original.funding_account??'')
  const [start,setStart]=useState(String(original.start_year??'')),[end,setEnd]=useState(String(original.end_year??''))
  const [firstMonth,setFirstMonth]=useState(original.start_month??1),[lastMonth,setLastMonth]=useState(original.end_month??12)
  const [busy,setBusy]=useState(false),[error,setError]=useState('')
  const accounts=(plan.assets??[]).filter(a=>a.type==='taxable' && a.liquid!==false && !a.is_primary_residence)
  async function amend(e:FormEvent){
    e.preventDefault();setError('')
    if(start && end && (Number(end)<Number(start) || (Number(end)===Number(start) && lastMonth<firstMonth))){
      setError('The final payment must be on or after the first payment.');return
    }
    setBusy(true)
    try {
      const expenses=[...plan.expenses!]
      expenses[index]={...original,amount:Number(amount),funding_account:source||null,start_year:start?Number(start):null,
        end_year:end?Number(end):null,start_month:firstMonth,end_month:lastMonth}
      await save({...plan,expenses})
    }catch(reason){setError(errorText(reason))}finally{setBusy(false)}
  }
  return <form className="goal-editor" onSubmit={amend}><h3>Edit {original.goal_name??original.name}</h3>
    <div className="goal-fields"><label>Annual cost ($)<input autoFocus type="number" required min="0" step="any" value={amount} onChange={e=>setAmount(e.target.value)}/></label>
    <label>Funding source<select value={source} onChange={e=>setSource(e.target.value)}><option value="">Household cash flow</option>
      {accounts.map(a=><option key={a.name}>{a.name}</option>)}</select></label>
    <label>First payment year<input type="number" min="1" max="9999" placeholder="Start of plan" value={start} onChange={e=>setStart(e.target.value)}/></label>
    <label>First payment month<input type="number" min="1" max="12" required disabled={!start} value={firstMonth} onChange={e=>setFirstMonth(Number(e.target.value))}/></label>
    <label>Final payment year<input type="number" min={start||1} max="9999" placeholder="End of plan" value={end} onChange={e=>setEnd(e.target.value)}/></label>
    <label>Final payment month<input type="number" min="1" max="12" required disabled={!end} value={lastMonth} onChange={e=>setLastMonth(Number(e.target.value))}/></label></div>
    {error && <p role="alert" className="error">{error}</p>}
    <div className="goal-actions"><button className="primary" disabled={busy}>{busy?'Saving…':'Save goal'}</button><button type="button" onClick={cancel}>Cancel</button></div>
  </form>
}

function GoalFundingTable({report,year:selected,onYear,editFor}:{report:GoalReport;year:number;onYear:(year:number)=>void;editFor:(row:GoalReport['years'][number]['goals'][number],year:number)=>null|(()=>void)}) {
  const point=report.years.find(p=>p.year===selected)
  if(report.stopped_at) {
    const overview=new URL(window.location.href)
    overview.searchParams.set('view','overview')
    return <p className="notice">Funding stops at {report.stopped_at}. <a href={overview.toString()}>Review purchase options in Overview</a></p>
  }
  if(!report.years.length)return null
  const loans=Object.entries(point?.loans??{}).filter(([,loan])=>loan.opening_balance || loan.borrowed || loan.closing_balance)
  return <section className="goal-funding"><div className="goal-title"><h3>How the plan pays for goals</h3>
    <label>Funding year<select aria-label="Funding year" value={selected} onChange={e=>onYear(Number(e.target.value))}>
      {report.years.map(p=><option key={p.year} value={p.year}>{p.year}{p.goals.length?' · '+p.goals.length+' goal'+(p.goals.length>1?'s':''):''}</option>)}</select></label></div>
    {point?.goals.some(g=>g.unfunded>0.005) && <div className="notice" role="status"><strong>Unfunded goals in {selected}</strong>
      {point.goals.filter(g=>g.unfunded>0.005).map((g,i)=><p key={i}>{g.name} · {dollars.format(g.unfunded)} remaining after available funding</p>)}</div>}
    {point?.goals.length ? <><div className="table-scroll" role="region" aria-label="Goal costs and funding sources" tabIndex={0}><table><caption>Nominal dollars in {selected}</caption><thead><tr><th>Goal</th><th>Cost</th><th>Designated account</th><th>Household cash flow</th><th>Financing</th><th>Unfunded</th></tr></thead>
      <tbody>{point.goals.map((g,i)=><tr key={g.name+i}><th scope="row">{editFor(g,selected)?<button className="goal-name-link" onClick={()=>editFor(g,selected)?.()}>{g.name}</button>:g.name}{g.source_account && <small>{g.source_account}</small>}</th>
        <td>{dollars.format(g.cost)}</td><td>{dollars.format(g.from_account)}{g.source_gap>0 && <small>{dollars.format(g.source_gap)} source gap</small>}</td>
        <td>{dollars.format(g.from_household)}</td><td>{g.planned_financing||g.gap_financing ? <>{g.planned_financing>0 && <small>{dollars.format(g.planned_financing)} planned</small>}{g.gap_financing>0 && <small>{dollars.format(g.gap_financing)} gap loan</small>}</>:'—'}</td>
        <td className={g.unfunded?'goal-shortfall':''}>{dollars.format(g.unfunded)}</td></tr>)}</tbody></table></div>
      <p className="hint">Household cash flow pools income and available withdrawals. Other household spending is paid first, then goals in plan order.</p></>
      :<p className="hint">No goal payments in {selected}.</p>}
    {loans.length>0 && <details className="report-details"><summary>Loan balances and payments in {selected}</summary>
      <div className="table-scroll" role="region" aria-label="Loan balances and payments" tabIndex={0}><table><thead><tr><th>Loan</th><th>Borrowed</th><th>Principal paid</th><th>Interest paid</th><th>Closing balance</th></tr></thead>
        <tbody>{loans.map(([name,v])=><tr key={name}><th>{name}</th>{[v.borrowed,v.principal_paid,v.interest_paid,v.closing_balance].map((n,i)=><td key={i}>{dollars.format(n)}</td>)}</tr>)}</tbody></table></div></details>}
  </section>
}

export default function GoalsPanel({scenario,onSaved,focusYear,onYear,headingRef}:Props) {
  const query=new URLSearchParams({filename:scenario.filename,source:scenario.source,revision:scenario.revision})
  const input=useResource<DocumentEnvelope>('/api/plans/document?'+query,0)
  const report=useResource<GoalReport>('/api/plans/goals?'+query,0)
  const [selection,setSelection]=useState<Selection|null>(null)
  const [kind,setKind]=useState<EventKind>('expense_change')
  const [copyName,setCopyName]=useState(scenario.name+' · my plan')
  const [search,setSearch]=useState('')
  const plan=input.value?.document
  const people=useMemo(()=>plan?[plan.person,...plan.household_members??[]]:[],[plan])
  const year=focusYear??(plan?plan.person.birth_year+(plan.person.retirement_age??65):scenario.start_year??2026)
  const start=scenario.start_year??2026, end=scenario.end_year??year
  const activeYear=Math.min(end,Math.max(start,year))
  useEffect(()=>{setSelection(null);setSearch('');setCopyName(scenario.name+' · my plan')},[scenario.filename,scenario.source,scenario.name])
  const rows=useMemo(()=>{
    if (!plan)return []
    const events=plan.life_events??[]
    const ends=new Set(events.map((_,i)=>expenseEndIndex(events,i)).filter(i=>i>=0))
    const entries=events.flatMap((e,i)=>{
      if(ends.has(i))return []
      let description:string=kindLabels[e.type]
      const f=e.details?.financing as {annual_rate:number;principal:number}|undefined
      if(e.type==='asset_purchase') description=f ? 'Planned financing · '+dollars.format(f.principal)+' at '+(f.annual_rate*100)+'%': 'Purchase · '+String(e.details?.source_asset??'Taxable Brokerage')
      if(e.type==='expense_change')description=String(e.details?.expense_name??description)+' · '+String(e.details?.funding_account??'Household cash flow')
      if(e.type==='windfall' && e.details?.liquidity_year!=null)description+=' · spendable '+e.details.liquidity_year
      if(e.probability===0)description+=' · excluded'
      return [{key:'event-'+i,selection:{kind:e.type,index:i} as Selection,label:e.name,date:e.year,month:e.month??1,description}]
    })
    for(const [expense,item] of (plan.expenses??[]).entries()){
      if(item.goal_name || item.funding_account || item.inflation_category==='education') entries.push({
        key:'expense-'+expense,selection:{kind:'expense',expense},label:item.goal_name??item.name,
        date:item.start_year??start,month:item.start_month??1,description:item.name+' · '+(item.funding_account??'Household cash flow')})
    }
    for(const [member,p] of people.entries())entries.push({key:'person-'+member,selection:{kind:'target',member},label:p.name+'’s retirement target',
      date:p.birth_year+(p.retirement_age??65),month:1,description:'Retirement age '+(p.retirement_age??65)})
    return entries.sort((a,b)=>a.date-b.date || a.month-b.month)
  },[plan,people,start])
  function editFunding(row:GoalReport['years'][number]['goals'][number],fundingYear:number) {
    const events=plan?.life_events??[]
    const match=events.map((event,index)=>({event,index})).filter(({event:e})=>
      e.year<=fundingYear && (e.probability??1)>0 && (row.kind==='purchase' ? e.type==='asset_purchase' && e.name===row.name && e.year===fundingYear :
      e.type==='expense_change' && (!e.details?.one_time || e.year===fundingYear) && Number(e.details?.new_amount??0)>0 && (e.details?.goal_name??plan?.expenses?.find(expense=>expense.name===e.details?.expense_name)?.goal_name??e.details?.expense_name)===row.name &&
      (e.details?.funding_account===undefined || e.details.funding_account===row.source_account))
    ).sort((a,b)=>b.event.year-a.event.year || (b.event.month??1)-(a.event.month??1))[0]
    const expense=plan?.expenses?.findIndex(item=>(item.goal_name??item.name)===row.name && (item.funding_account??null)===row.source_account)??-1
    const entry:Selection|null=match ? {kind:match.event.type,index:match.index} : row.kind==='expense' && expense>=0 ? {kind:'expense',expense}:null
    if(!entry)return null
    return ()=>{open(entry);requestAnimationFrame(()=>document.querySelector('.goal-editor')?.scrollIntoView({block:'nearest'}))}
  }
  async function save(next:PlanDocument) {
    const original=input.value
    if(!original)throw Error('Reopen the plan first.')
    if(scenario.source==='sample' && !copyName.trim())throw Error('Name the saved copy first.')
    const filename=scenario.source==='sample'? (copyName.trim().toLowerCase().replace(/[^a-z0-9]+/g,'-').replace(/^-|-$/g,'')||'household')+'.yaml':scenario.filename
    const result=await submit<DocumentEnvelope>('/api/plans/save',{filename,revision:scenario.source==='sample'?null:original.revision,
      document:scenario.source==='sample'?{...next,name:copyName.trim()}:next})
    setSelection(null);onSaved(result.filename,activeYear)
  }
  if(input.error) return <p className="error" role="alert">{input.error}</p>
  if(!plan)return <p aria-live="polite">Loading goals and events…</p>
  const filtered=rows.filter(r=>(r.label+' '+r.description+' '+r.date).toLowerCase().includes(search.toLowerCase()))
  function open(next:Selection){setSelection(next)}
  return <section className="goals-panel"><div className="goal-title"><div><h2 id="goals-heading" tabIndex={-1} ref={headingRef}>Goals &amp; life events</h2><p className="subtle">{plan.name}</p></div>
    <div className="goal-actions"><label>New event type<select aria-label="New event type" value={kind} onChange={e=>setKind(e.target.value as EventKind)}>{Object.entries(kindLabels).map(([val,label])=><option key={val} value={val}>{label}</option>)}</select></label>
    <button type="button" onClick={()=>open({kind,index:null})}>Add event</button></div></div>
    {scenario.source==='sample' && <label className="goal-copy">Name for your editable copy<input required value={copyName} onChange={e=>setCopyName(e.target.value)}/></label>}
    {selection && (selection.kind==='target' ? <MemberTarget key={'target'+selection.member} member={selection.member} plan={plan} save={save} cancel={()=>setSelection(null)}/>
      : selection.kind==='expense' ? <ExpenseGoal key={'expense'+selection.expense} plan={plan} index={selection.expense} save={save} cancel={()=>setSelection(null)}/>
      : <GoalEventEditor key={selection.kind+String(selection.index)} kind={selection.kind} index={selection.index} year={activeYear} plan={plan} save={save} cancel={()=>setSelection(null)}/>)}
    {report.error && <p className="error" role="alert">{report.error}</p>}
    {report.value && report.value.revision!==input.value?.revision && <p role="alert" className="notice">This plan changed while its funding was loading. Reopen it to see the latest figures.</p>}
    {report.value && report.value.revision===input.value?.revision && <GoalFundingTable report={report.value} year={activeYear} onYear={onYear} editFor={editFunding}/>}
    <div className="goal-title"><h3>Event timeline</h3><label>Find an event<input type="search" value={search} placeholder="Name or year" onChange={e=>setSearch(e.target.value)}/></label></div>
    <ol className="goal-list">{filtered.map(r=><li key={r.key}><time>{r.date}</time><div><strong>{r.label}</strong><small>{r.description}</small></div>
      <button type="button" aria-label={'Edit '+r.label} onClick={()=>{
        open(r.selection);requestAnimationFrame(()=>document.querySelector('.goal-editor')?.scrollIntoView({block:'nearest'}))
      }}>Edit</button></li>)}</ol>
    {!filtered.length && <p>No matching events.</p>}
  </section>
}
