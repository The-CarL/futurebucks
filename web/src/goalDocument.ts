import { submit, type Decision, type Scenario } from './api'

export type EventKind = 'expense_change'|'asset_purchase'|'windfall'|'income_change'|'child'|'retirement'
export type PlanEvent = {name:string; type:EventKind; year:number; month?:number; probability?:number; details?: Record<string, unknown>}
export type Member = {name:string; birth_year:number; retirement_age?:number}
export type PlanAsset = {name:string; type:string; liquid?:boolean; market_exposed?:boolean; is_primary_residence?:boolean}
export type OpeningLoan = {name:string; balance:number; annual_rate:number; remaining_months:number; collateral_asset?:string}
export type PlanExpense = {name:string;amount:number;goal_name?:string|null;funding_account?:string|null;inflation_category?:string;
  inflation_adjusted?:boolean;start_year?:number|null;start_month?:number;end_year?:number|null;end_month?:number}
export type PlanDocument = {name:string; person:Member; household_members?:Member[]; assets?:PlanAsset[];
  liabilities?:OpeningLoan[]; life_events?:PlanEvent[]; start_year?:number; projection_end_age?:number;
  expenses?:PlanExpense[]; income_sources?:{name:string}[]}
export type DocumentEnvelope = {filename:string;source:'sample'|'saved';revision:string;document:PlanDocument}
export const kindLabels:Record<EventKind,string> = {expense_change:'Expense goal',asset_purchase:'Purchase',windfall:'Equity or windfall',income_change:'Income change',child:'Child',retirement:'Retirement event'}

export async function resolvePreviewPurchase(scenario:Scenario, decision:Decision) {
  const result = await submit<{filename:string}>('/api/plans/purchase-decisions',{
    filename:scenario.filename,source:scenario.source,revision:scenario.revision,decision,
  })
  return result.filename
}

// Recurring expense changes inherit the previously effective expense settings.
export function priorExpenseTerms(plan:PlanDocument,index:number) {
  const events=plan.life_events??[], current=events[index]
  if(current?.type!=='expense_change')return {}
  const name=current.details?.expense_name??'New Expense'
  const base=plan.expenses?.find(expense=>expense.name===name)
  const terms:Record<string,unknown>={...base}
  const date=(event:PlanEvent)=>event.year*12+(event.month??1)
  const sequence=events.map((event,i)=>({event,i})).filter(({event,i})=>event.type==='expense_change' &&
    (event.details?.expense_name??'New Expense')===name && !event.details?.one_time && (event.probability??1)>0 &&
    (date(event)<date(current) || (date(event)===date(current) && i<index)))
  for(const {event} of sequence.sort((a,b)=>date(a.event)-date(b.event) || a.i-b.i)) {
    for(const key of ['funding_account','goal_name','inflation_category','inflation_adjusted']){
      if(event.details && key in event.details)terms[key]=event.details[key]
    }
  }
  return terms
}

export function expenseEndIndex(events:PlanEvent[], index:number) {
  const event=events[index]
  if (event?.type!=='expense_change' || event.details?.one_time || event.details?.end_year!=null || Number(event.details?.new_amount??0)<=0) return -1
  const date=(item:PlanEvent)=>item.year*12+Number(item.details?.start_month??item.month??1)
  const next=events.map((item,i)=>({item,i})).filter(({item,i})=>i!==index &&
    item.type==='expense_change' && !item.details?.one_time && item.details?.expense_name===event.details?.expense_name &&
    date(item)>date(event)).sort((a,b)=>date(a.item)-date(b.item))[0]
  return next && Number(next.item.details?.new_amount??0)===0 && (next.item.probability??1)===1 ? next.i : -1
}

export function shiftMonth(year:number,month:number,offset:number) {
  const months=year*12+month-1+offset
  return {year:Math.floor(months/12),month:months%12+1}
}
export type GoalRow = {name:string;kind:'expense'|'purchase';cost:number;source_account?:string|null;
  from_account:number;from_household:number;unfunded:number;source_gap:number;planned_financing:number;gap_financing:number}
type LoanActivity = {opening_balance:number;borrowed:number;principal_paid:number;interest_paid:number;closing_balance:number}
export type GoalReport = {revision:string;stopped_at:string|null;years:{year:number;goals:GoalRow[];loans:Record<string,LoanActivity>}[]}
