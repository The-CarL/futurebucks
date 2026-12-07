import { useState, type FormEvent } from 'react'
import { errorText } from './api'
import { expenseEndIndex, kindLabels, priorExpenseTerms, shiftMonth, type EventKind, type PlanDocument, type PlanEvent } from './goalDocument'

type Props={plan:PlanDocument;index:number|null;kind:EventKind;year:number;save:(plan:PlanDocument)=>Promise<void>;cancel:()=>void}
const str=(v:unknown)=>v==null?'':String(v)
const months=Array.from({length:12},(_,i)=>i+1)
function Month({value,set,label}:{value:number;set:(value:number)=>void;label:string}) {
  return <label>{label}<select aria-label={label} value={value} onChange={e=>set(Number(e.target.value))}>{months.map(m=><option key={m} value={m}>{new Intl.DateTimeFormat('en',{month:'long',timeZone:'UTC'}).format(new Date(Date.UTC(2020,m-1)))}</option>)}</select></label>
}
export default function GoalEventEditor({plan,index,kind,year,save,cancel}:Props) {
  const events=plan.life_events??[]
  const original=index==null?undefined:events[index]
  const details=original?.details??{}
  const endIndex=index==null?-1:expenseEndIndex(events,index)
  const endEvent=events[endIndex]
  const last=endEvent ? shiftMonth(endEvent.year,Number(endEvent.details?.start_month??endEvent.month??1),-1) : undefined
  const amountKey={expense_change:'new_amount',asset_purchase:'cost',windfall:'amount',income_change:'new_amount',child:'annual_cost',retirement:''}[kind]
  const endingIncome=Boolean(original && kind==='income_change' && details.new_amount==null)
  const sourceKey={expense_change:'funding_account',asset_purchase:'source_asset',windfall:'target_asset',income_change:endingIncome && details.end_source_name?'end_source_name':'source_name',child:'name',retirement:'owner'}[kind]
  const assets=plan.assets??[]
  const liquid=assets.filter(a=>a.type==='taxable' && a.liquid!==false && !a.is_primary_residence)
  const cash=liquid.filter(a=>a.market_exposed===false || (a.market_exposed==null && /cash|saving|checking/i.test(a.name)))
  const purchase=kind==='asset_purchase', expense=kind==='expense_change'
  const originalGroup=str(details.expense_name??details.asset_name??(original && expense?'New Expense':original && purchase?'New Asset':''))
  const inherited=index==null || details.one_time?{}:priorExpenseTerms(plan,index)
  const originalSource=str(sourceKey in details?details[sourceKey]:purchase?(original?'Taxable Brokerage':cash[0]?.name):kind==='income_change' && original?'Primary Job':
    kind==='child' && original?'Child (born '+original.year+')':expense?inherited.funding_account:'')
  const originalCategory=str(details.inflation_category??inherited.inflation_category??'general')
  const originalAdjust=(details.inflation_adjusted??inherited.inflation_adjusted)!==false
  const originalTax=str(details.tax_treatment??(details.target_asset?'net':'ordinary_income'))
  const originalAmount=str(details[amountKey]??(kind==='child'?20000:expense && original?0:undefined))
  const [name,setName]=useState(original?.name??'')
  const [when,setWhen]=useState(str(original?.year??year))
  const [month,setMonth]=useState(Number(details.start_month??original?.month??1))
  const [end,setEnd]=useState(str(last?.year??details.end_year??(expense && !original?year:'')))
  const [endMonth,setEndMonth]=useState(Number(last?.month??details.end_month??12))
  const [amount,setAmount]=useState(originalAmount)
  const [oneTime,setOneTime]=useState(Boolean(details.one_time))
  const [source,setSource]=useState(originalSource)
  const [group,setGroup]=useState(originalGroup)
  const [category,setCategory]=useState(originalCategory)
  const [adjust,setAdjust]=useState(originalAdjust)
  const [payYear,setPayYear]=useState(str(details.liquidity_year??original?.year??year))
  const [tax,setTax]=useState(originalTax)
  const [assetValue,setAssetValue]=useState(str(details.asset_value))
  const financing=(details.financing??{}) as Record<string,number>
  const [financed,setFinanced]=useState(Boolean(details.financing))
  const [principal,setPrincipal]=useState(str(financing.principal))
  const [rate,setRate]=useState(str(financing.annual_rate==null?'':financing.annual_rate*100))
  const [term,setTerm]=useState(str(financing.term_months))
  const [chance,setChance]=useState(str((original?.probability??1)*100))
  const [busy,setBusy]=useState(false), [error,setError]=useState('')
  async function submitEvent(e:FormEvent) {
    e.preventDefault();setError('')
    const eventYear=Number(when), endYear=Number(end), next=[...events]
    const d={...details}
    try {
      if (!name.trim()) throw Error('Enter a name for this event.')
      if (((expense && !oneTime) || kind==='child') && end && (endYear<eventYear || (expense && endYear===eventYear && endMonth<month))) throw Error('The last payment must follow the start.')
      const originalMonth=Number(details.start_month??original?.month??1)
      const edited:PlanEvent={...original,name:name.trim(),type:kind,year:eventYear,month:original && originalMonth===month?original.month:month,probability:Number(chance)/100,details:d}
      if(amountKey && (!original || amount!==originalAmount)) d[amountKey]=Number(amount)
      if('start_month' in d) d.start_month=month
      if(expense) {
        d.expense_name=group.trim()||name.trim()
        if(!original && (events.some(item=>item.type==='expense_change' && item.details?.expense_name===d.expense_name) || plan.expenses?.some(item=>item.name===d.expense_name))) {
          throw Error('A spending item already uses this name. Open that entry to edit it.')
        }
        if(!original)d.goal_name=d.expense_name
        if(!original || category!==originalCategory)d.inflation_category=category
        if(!original || adjust!==originalAdjust)d.inflation_adjusted=adjust
        if(oneTime)d.one_time=true;else delete d.one_time
        if(!original || source!==originalSource)d.funding_account=source||null
        if(endEvent) {
          if(!end) throw Error('Enter the final funded month for the linked end event.')
          if(endYear!==last?.year || endMonth!==last?.month) {
            const stop=shiftMonth(endYear,endMonth,1), endDetails={...endEvent.details,expense_name:d.expense_name}
            if('start_month' in endDetails) endDetails.start_month=stop.month
            next[endIndex]={...endEvent,...stop,details:endDetails}
          }
          delete d.end_year;delete d.end_month
        } else if(end && !oneTime) {d.end_year=endYear;d.end_month=endMonth}
        else {delete d.end_year;delete d.end_month}
      } else if(purchase) {
        d.asset_name=group.trim()||name.trim();d.source_asset=source
        if(assetValue==='')delete d.asset_value;else d.asset_value=Number(assetValue)
        if(financed) d.financing={principal:Number(principal),annual_rate:Number(rate)/100,term_months:Number(term)}
        else delete d.financing
      } else if(kind==='windfall') {
        if(details.liquidity_year!=null || Number(payYear)!==eventYear) d.liquidity_year=Number(payYear)
        if(!original || tax!==originalTax || source!==originalSource) d.tax_treatment=tax
        if(source) d.target_asset=source;else delete d.target_asset
      } else if(kind==='child') {
        d.name=source.trim()||name.trim()
        if(end) d.end_year=endYear;else delete d.end_year
      } else if(kind==='retirement') {
        if(source) d.owner=source;else delete d.owner
      } else {d[sourceKey]=source.trim()||name.trim()}
      if(index==null) next.push(edited);else next[index]=edited
      setBusy(true);await save({...plan,life_events:next})
    } catch (reason){setError(errorText(reason))}
    finally{setBusy(false)}
  }
  return <form className="goal-editor" onSubmit={submitEvent}>
    <h3>{original?'Edit':'Add'} {kindLabels[kind].toLowerCase()}</h3>
    <div className="goal-fields">
      <label className="goal-wide">Event name<input autoFocus required value={name} onChange={e=>setName(e.target.value)}/></label>
      <label>Start year<input type="number" required min={1} max={9999} value={when} onChange={e=>{
        const value=e.target.value
        if(payYear===when)setPayYear(value)
        if(end===when)setEnd(value)
        setWhen(value)
      }}/></label>
      <Month label="Start month" value={month} set={setMonth}/>
      {expense && <label>Payment schedule<select aria-label="Payment schedule" value={oneTime?'once':'annual'} disabled={Boolean(endEvent)} onChange={e=>setOneTime(e.target.value==='once')}><option value="annual">Recurring annual cost</option><option value="once">One-time payment</option></select></label>}
      {amountKey && !(original && kind==='income_change' && details.new_amount==null) && <label>{purchase?'Purchase price':kind==='windfall'?'Payout amount':kind==='income_change'?'Annual income':oneTime?'Payment amount':'Annual cost'} ($)<input type="number" required min={kind==='windfall'?undefined:0} step="any" value={amount} onChange={e=>setAmount(e.target.value)}/></label>}
      {expense && <><label>Funding source<select aria-label="Funding source" value={source} onChange={e=>setSource(e.target.value)}><option value="">Household cash flow</option>{liquid.map(a=><option key={a.name}>{a.name}</option>)}</select></label>
        {!oneTime && <><label>Final payment year<input type="number" min={Number(when)} max={9999} value={end} onChange={e=>setEnd(e.target.value)}/></label>
        <Month label="Final payment month" value={endMonth} set={setEndMonth}/></>}
        <label>Expense name<input readOnly={Boolean(original && details.expense_name)} value={group} placeholder={name} onChange={e=>setGroup(e.target.value)}/></label>
        {!oneTime && <><label>Inflation category<input required value={category} onChange={e=>setCategory(e.target.value)} list="goal-inflation-categories"/><datalist id="goal-inflation-categories"><option value="general"/><option value="education"/><option value="healthcare"/></datalist></label>
        <label className="goal-check"><input type="checkbox" checked={adjust} onChange={e=>setAdjust(e.target.checked)}/>Adjust annual cost for inflation after it starts</label></>}</>}
      {purchase && <><label>Cash account<select aria-label="Cash account" value={source} required onChange={e=>setSource(e.target.value)}><option value="">Select cash account</option>{cash.map(a=><option key={a.name}>{a.name}</option>)}</select></label>
        <label>Purchased asset name<input value={group} placeholder={name} onChange={e=>setGroup(e.target.value)}/></label>
        <label>Retained asset value ($)<input type="number" min="0" max={Number(amount)} step="any" value={assetValue} placeholder={amount} onChange={e=>setAssetValue(e.target.value)}/></label>
        <label className="goal-check"><input type="checkbox" checked={financed} onChange={e=>setFinanced(e.target.checked)}/>Use planned financing</label>
        {financed && <><label>Financed principal ($)<input required type="number" step="any" min=".01" max={Number(amount)} value={principal} onChange={e=>setPrincipal(e.target.value)}/></label>
          <label>Loan annual rate (%)<input required type="number" min="0" max="100" step="any" value={rate} onChange={e=>setRate(e.target.value)}/></label>
          <label>Loan term (months)<input required type="number" min="1" max="1200" value={term} onChange={e=>setTerm(e.target.value)}/></label></>}
      </>}
      {kind==='windfall' && <><label>Spendable in year<input required type="number" min={Number(when)} max="9999" value={payYear} onChange={e=>setPayYear(e.target.value)}/></label>
        <label>Payout destination<select aria-label="Payout destination" value={source} onChange={e=>setSource(e.target.value)}><option value="">Household budget</option>{liquid.map(a=><option key={a.name}>{a.name}</option>)}</select></label>
        <label>Tax treatment<select aria-label="Tax treatment" value={tax} onChange={e=>setTax(e.target.value)}><option value="net">After tax</option><option value="wages">Wages</option><option value="ordinary_income">Ordinary income</option><option value="capital_gains">Capital gains</option></select></label></>}
      {original && kind==='income_change' && details.new_amount==null && <p>This event ends an existing income source.</p>}
      {kind==='income_change' && <label>Income source<input value={source} placeholder={name} onChange={e=>setSource(e.target.value)} list="goal-income-sources"/><datalist id="goal-income-sources">{plan.income_sources?.map(x=><option key={x.name} value={x.name}/>)}</datalist></label>}
      {kind==='child' && <><label>Child spending item<input value={source} placeholder={name} onChange={e=>setSource(e.target.value)}/></label><label>Last year of spending<input type="number" value={end} min={Number(when)} onChange={e=>setEnd(e.target.value)}/></label></>}
      {kind==='retirement' && <label>Whose earned income ends?<select aria-label="Whose earned income ends?" value={source} onChange={e=>setSource(e.target.value)}><option value="">All household members</option>{[plan.person,...plan.household_members??[]].map(p=><option key={p.name}>{p.name}</option>)}</select></label>}
      <label>Event probability (%)<input type="number" min="0" max="100" required step="any" value={chance} onChange={e=>setChance(e.target.value)}/></label>
    </div>
    {expense && <p className="hint">{oneTime?'The full payment falls in the selected month.':'Annual cost is in dollars of the first payment year. Partial years are prorated by month.'} A named account pays first. Household cash flow covers any remainder.</p>}
    <div className="goal-actions"><button className="primary" disabled={busy}>{busy?'Saving…':'Save event'}</button><button type="button" onClick={cancel}>Cancel</button></div>
    {error && <p role="alert" className="error">{error}</p>}
  </form>
}
