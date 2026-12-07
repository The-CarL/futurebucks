import type {Preview} from './api'

export type CashYear = Preview['years'][number]
export const categories = [
  {key:'income', label:'Household income', color:'#257254', spending:false},
  {key:'withdrawals', label:'Account withdrawals', color:'#64a38c', spending:false},
  {key:'living', label:'Living costs & healthcare', color:'#79598d', spending:true},
  {key:'goals', label:'Goal expenses', color:'#bc754a', spending:true},
  {key:'debt', label:'Debt payments', color:'#a44947', spending:true},
  {key:'taxes', label:'Taxes', color:'#405b7d', spending:true},
  {key:'shortfall', label:'New shortfall debt', color:'#8b6f32', spending:false},
  {key:'savings', label:'Savings contributions', color:'#5e708a', spending:false},
  {key:'funding', label:'Purchase funding', color:'#497c91', spending:false},
  {key:'purchases', label:'Asset purchases', color:'#986b75', spending:true},
] as const

const sum=(record:Record<string,number>)=>Object.values(record).reduce((total,value)=>total+value,0)

export function cashFlowTotals(point:CashYear):Record<typeof categories[number]['key'],number> {
  const cash=point.cash_flow
  const costs=sum(cash.spending)+cash.healthcare
  const loanPayments=Object.values(cash.loans).reduce((total,loan)=>total+loan.principal_paid+loan.interest_paid,0)
  const goalExpenses=cash.goal_funding.filter(g=>g.kind==='expense').reduce((total,g)=>total+g.cost,0)
  const purchases=cash.goal_funding.filter(g=>g.kind==='purchase')
  return {
    income:sum(cash.income), withdrawals:sum(cash.withdrawals), living:-(costs-goalExpenses), goals:-goalExpenses,
    debt:-(loanPayments+cash.shortfall_repaid), taxes:-sum(cash.taxes), shortfall:cash.new_shortfall,
    savings:-sum(cash.contributions), funding:purchases.reduce((total,g)=>total+g.from_account+g.planned_financing+g.gap_financing,0),
    purchases:-purchases.reduce((total,g)=>total+g.cost,0),
  }
}
