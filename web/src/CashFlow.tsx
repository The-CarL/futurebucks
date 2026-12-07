import { useMemo, useState } from 'react'
import { dollars, type Dollars, type Preview } from './api'
import CashFlowChart from './CashFlowChart'
import {cashFlowTotals} from './cashFlowSeries'
import YearExplanation from './YearExplanation'

function Breakdown({title,items,divisor}:{title:string;items: [string,number][];divisor:number}) {
  const rows=items.filter(([,v])=>Math.abs(v)>.000001)
  if (!rows.length) return null
  return <div className="cash-breakdown"><h3>{title}</h3><dl>{rows.map(([key,value])=>
    <div key={key}><dt>{key}</dt><dd>{dollars.format(value/divisor)}</dd></div>)}</dl></div>
}

export default function CashFlow({preview,year,onYear,onGoals,onOverview,basis,setBasis,headingRef}:{
  preview:Preview;year:number;onYear:(y:number)=>void;onGoals:()=>void;onOverview:()=>void;
  basis:Dollars;setBasis:(basis:Dollars)=>void;headingRef:(node:HTMLHeadingElement|null)=>void
}) {
  const [spendingOnly,setSpendingOnly]=useState(false)
  const [zoom,setZoom]=useState(false)
  const rows=preview.years
  const point=rows.find(row=>row.year===year)??rows[0]
  const retirement=preview.health.primary_retirement_year
  const focused=zoom && Math.abs(year-retirement)<=5
  const visible=useMemo(()=>focused?rows.filter(r=>Math.abs(r.year-retirement)<=5):rows,[rows,focused,retirement])
  if(!point) return <section className="work-panel"><h2 id="cash-year-heading" ref={headingRef} tabIndex={-1}>Cash flow projection stopped</h2>
    <p>{preview.failure?.event_name??'A planned purchase'} exceeded available funding{preview.failure?' in '+preview.failure.year:''}.</p>
    <button onClick={onOverview}>Review purchase decision</button></section>
  const c=point.cash_flow
  const divisor=basis==='real'?point.price_index:1
  const units=basis==='real'?preview.base_year+' dollars':'nominal dollars'
  const amounts=cashFlowTotals(point)
  const firstShortfall=rows.find(row=>row.cash_flow.new_shortfall>0.005)
  function inspectShortfall(target:number) {
    if(Math.abs(target-retirement)>5)setZoom(false)
    onYear(target)
    const heading=document.getElementById('cash-year-heading')
    heading?.focus({preventScroll:true})
    heading?.scrollIntoView({block:'start'})
  }
  return <section className="work-panel"><div className="work-heading"><div><h2>Lifetime cash flow</h2>
    <p>{spendingOnly?'Annual spending by purpose, including purchases, debt service and taxes.':'Above zero shows income, withdrawals and borrowing. Below zero shows spending, taxes, debt payments and savings.'}</p></div>
    <fieldset className="segmented"><legend className="sr-only">Cash-flow dollar basis</legend>
      {(['real','nominal'] as const).map(value=><button key={value} aria-pressed={value===basis} onClick={()=>setBasis(value)}>{value==='real'?'Start-year $':'Nominal $'}</button>)}</fieldset></div>
    <div className="cash-controls"><fieldset className="segmented"><legend className="sr-only">Chart contents</legend>
      <button aria-pressed={!spendingOnly} onClick={()=>setSpendingOnly(false)}>Sources &amp; uses</button>
      <button aria-pressed={spendingOnly} onClick={()=>setSpendingOnly(true)}>Spending by purpose</button></fieldset>
      {rows.some(r=>r.year===retirement) && rows.length>11 && <button aria-pressed={focused} onClick={()=>{
        setZoom(!focused);if(!focused && Math.abs(year-retirement)>5)onYear(retirement)
      }}>{focused?'Show full timeline':'Around retirement'}</button>}</div>
    {firstShortfall && <div className="cash-shortfall"><strong>Spending shortfall begins in {firstShortfall.year}</strong>
      <span>The plan starts borrowing to cover its budget.</span>
      <button type="button" onClick={()=>inspectShortfall(firstShortfall.year)}>Inspect {firstShortfall.year}</button></div>}
    <CashFlowChart rows={visible} year={point.year} onYear={onYear} basis={basis} units={units} spendingOnly={spendingOnly}/>
    <div className="cash-inspect"><h2 id="cash-year-heading" ref={headingRef} tabIndex={-1}>Inside {point.year}</h2><label>Inspect cash-flow year<select value={point.year} onChange={e=>{const next=Number(e.target.value);if(Math.abs(next-retirement)>5)setZoom(false);onYear(next)}}>
      {rows.map(r=><option key={r.year}>{r.year}</option>)}</select></label><button type="button" onClick={onGoals}>Edit this year’s events</button></div>
    {divisor!=null && divisor>0 ? <>
    {point.year===retirement && <p className="hint">{preview.health.primary_name} reaches their retirement target in {retirement}. Earned income with no earlier end date continues through the retirement year.</p>}
    <div className="cash-facts">{[['Household income',amounts.income],['Budget withdrawals',amounts.withdrawals],['Expenses & debt payments',-(amounts.living+amounts.goals+amounts.debt)],['Taxes',-amounts.taxes],...(amounts.purchases?[['Asset purchases',-amounts.purchases]]:[])].map(([name,amount])=>
      <div key={name}><span>{name}</span><strong>{dollars.format(Number(amount)/divisor)}</strong></div>)}</div>
    {c.new_shortfall>0 && <p className="notice"><strong>Unfunded spending</strong> · {dollars.format(c.new_shortfall/divisor)} added to shortfall debt in {point.year}.</p>}
    {c.goal_funding.length>0 && <div className="goal-funding"><h3>How this year’s goals are funded</h3>
      <div className="table-scroll" role="region" aria-label={'Goal funding in '+units} tabIndex={0}><table><caption>{point.year} · {units}</caption><thead><tr>{['Goal','Cost','From account','Household cash flow','Financing','Unfunded'].map(x=><th key={x}>{x}</th>)}</tr></thead>
      <tbody>{c.goal_funding.map((g,i)=><tr key={i}><th scope="row">{g.name}</th><td>{dollars.format(g.cost/divisor)}</td>
        <td>{g.source_account&&g.source_account+' · '}{dollars.format(g.from_account/divisor)}</td><td>{dollars.format(g.from_household/divisor)}</td>
        <td>{dollars.format((g.planned_financing+g.gap_financing)/divisor)}</td><td>{dollars.format(g.unfunded/divisor)}</td></tr>)}</tbody></table></div>
      <p className="hint">Expense goals are included in spending. Purchase funding includes direct account payments and new borrowing.</p></div>}
    <div className="cash-details">
      <Breakdown title="Income sources" items={Object.entries(c.income)} divisor={divisor}/>
      <Breakdown title="Withdrawals by account" items={Object.entries(c.withdrawals)} divisor={divisor}/>
      <Breakdown title="Household and goal spending" items={Object.entries(c.spending)} divisor={divisor}/>
      <Breakdown title="Healthcare" items={[['Healthcare costs',c.healthcare]]} divisor={divisor}/>
      <Breakdown title="Taxes" items={Object.entries(c.taxes)} divisor={divisor}/>
      <Breakdown title="Loan payments" items={Object.entries(c.loans).flatMap(([name,v]):[string,number][]=>[[name+' · Principal',v.principal_paid],[name+' · Interest',v.interest_paid]])} divisor={divisor}/>
      <Breakdown title="Contributions by account" items={Object.entries(c.contributions)} divisor={divisor}/>
      <Breakdown title="Included in portfolio draws" items={Object.entries(c.required_distributions).map(([name,v])=>['Required distribution · '+name,v])} divisor={divisor}/>
      <Breakdown title="Shortfall debt" items={[['New debt',c.new_shortfall],['Repaid',c.shortfall_repaid]]} divisor={divisor}/>
    </div></> : <p>Inflation-adjusted values are unavailable for this year. Choose nominal dollars.</p>}
    <YearExplanation point={point} basis={basis} baseYear={preview.base_year}/>
  </section>
}
