import { useMemo, useState } from 'react'
import { dollars, integer, type Dollars, type Health, type HealthAmounts } from './api'
import TraceChart, { type ChartEvent, type Series } from './TraceChart'

export type HealthCase = { health: Health; label: string; alternative: boolean }
type CalendarEvent = ChartEvent & { key: string; month?: number | null; caseLabel?: string }
const percent = new Intl.NumberFormat('en-US', { style: 'percent', maximumFractionDigits: 1 })

export function fraction(count: number, total: number) {
  return total > 0 ? percent.format(count / total) : '—'
}
export function ageAt(health: Health, year: number) { return year - health.primary_birth_year }
export function fireTiming(health: Health) {
  return health.completed === 0 ? 'No completed paths' : health.fire_year == null ? 'Not reached' : String(health.fire_year)
}
export function collectEvents(cases: HealthCase[], monteCarlo: boolean): CalendarEvent[] {
  const collected = new Map<string, CalendarEvent>()
  for (const c of cases) {
    const occurrences = new Map<string,number>()
    function record(event: Omit<CalendarEvent,'key'|'alternative'|'caseLabel'>) {
      const identity = JSON.stringify([event.year,event.month,event.kind,event.label,event.detail])
      const occurrence = occurrences.get(identity) ?? 0
      occurrences.set(identity,occurrence+1)
      const key = identity+'#'+occurrence
      const shared = collected.get(key)
      if (shared) { shared.caseLabel = 'Both cases'; return }
      collected.set(key, {...event,key,alternative:c.alternative,caseLabel:cases.length>1 ? c.label : undefined})
    }
    const h = c.health
    for (const e of h.events) {
      const detail = e.probability < 1 ? `${fraction(e.probability,1)} assumed event probability` : undefined
      record({year:e.year,month:e.month,kind:e.kind,label:e.label,detail})
    }
    if (h.first_draw_year != null) {
      record({year:h.first_draw_year,kind:'draw',label:monteCarlo?'Median first portfolio draw':'First portfolio draw',
        detail:monteCarlo?`Median first withdrawal year among ${integer.format(h.drawing_paths??0)} completed paths that ever drew.`:'First gross portfolio withdrawal, including required distributions.'})
    }
    if (h.fire_year != null && h.fire_reached_paths > 0) {
      record({year:h.fire_year,kind:'fire',label:monteCarlo ? 'Median first FIRE pass' : 'First FIRE pass',
        detail:monteCarlo ? `${integer.format(h.fire_reached_paths)} of ${integer.format(h.completed)} completed paths reached FIRE. Timing is the median among those paths.` : 'The projected capital passes the spending and account-access screen.'})
    }
  }
  return [...collected.values()].sort((a,b)=>a.year-b.year || (a.month??0)-(b.month??0))
}

function eventDate(e: CalendarEvent) {
  return e.month ? `${e.year} · ${new Intl.DateTimeFormat('en-US',{month:'short',timeZone:'UTC'}).format(new Date(Date.UTC(2000,e.month-1)))}` : String(e.year)
}
export function EventTimeline({events,year,years,chooseYear}: {
  events: CalendarEvent[]; year: number|undefined; years: Set<number>; chooseYear: (year:number)=>void
}) {
  if (!events.length) return null
  const current = events.filter(e=>e.year === year)
  return <section className="timeline" aria-label="Life event timeline">
    <div className="timeline-focus">
      <span className="time-flag">{year ?? 'Plan'} <span>life events</span></span>
      {current.length ? <ul>{current.map(e=><li key={e.key}>{e.label}{e.caseLabel && <small> · {e.caseLabel}</small>}{e.detail && <small> · {e.detail}</small>}</li>)}</ul>
        : <p>No recorded milestone or scheduled event this year.</p>}
    </div>
    <details><summary>Explore the full timeline <span>{events.length} entries</span></summary>
      <ol className="calendar-list">{events.map(e=><li key={e.key}>
        {years.has(e.year) ? <button type="button" aria-current={e.year===year?"date":undefined} aria-label={`Inspect ${e.year}, ${e.label}`} onClick={()=>chooseYear(e.year)}>{eventDate(e)}</button>
          : <span>{eventDate(e)}</span>}
        <div><strong>{e.label}</strong>{e.caseLabel && <small>{e.caseLabel}</small>}{e.detail && <p>{e.detail}</p>}</div>
      </li>)}</ol>
    </details>
  </section>
}

export type ChartWindow = readonly [number,number] | null
export function windowSeries(series: Series[], window: ChartWindow): Series[] {
  if (!window) return series
  return series.map(line=>{
    const first = line.years.findIndex(year=>year>=window[0])
    const after = line.years.findIndex(year=>year>window[1])
    const start = first<0 ? line.years.length : first
    const end = after<0 ? line.years.length : after
    return {...line,years:line.years.slice(start,end),median:line.median.slice(start,end),
      lower:line.lower?.slice(start,end),upper:line.upper?.slice(start,end)}
  })
}

function healthSeries(cases: HealthCase[], basis: Dollars, field: 'withdrawals'|'fire_capital'|'fire_target', mc: boolean): Series[] {
  const metric = {withdrawals:'Portfolio withdrawals',fire_capital:'Eligible capital',fire_target:'25× spending target'}[field]
  return cases.map(c=>({
    label:(cases.length>1 ? c.label+' · ' : '')+metric+(mc ? ' (mean)' : ''),
    years:c.health.years.map(row=>row.year),
    median:c.health.years.map(row=>row[basis]?.[field] ?? null),
    alternative:c.alternative, role:field==='fire_target'?'target':undefined,
  }))
}

type AmountKey = Exclude<keyof HealthAmounts,'withdrawals_by_account'>
function YearTable({cases,year,basis,rows,mc}: {cases:HealthCase[];year:number;basis:Dollars;rows:[string,AmountKey][];mc:boolean}) {
  const points = cases.map(c=>c.health.years.find(p=>p.year===year)?.[basis])
  return <table className="health-table"><caption>{year} · {mc ? 'Mean across completed paths' : 'Projected amounts'}</caption>
    <thead><tr><th scope="col">Measure</th>{cases.map(c=><th scope="col" key={c.label}>{c.label}</th>)}</tr></thead>
    <tbody>{rows.map(([label,key])=><tr key={key}><th scope="row">{label}</th>{points.map((values,i)=><td key={cases[i].label}>
      {values?.[key]==null?'—':dollars.format(values[key])}</td>)}</tr>)}</tbody>
  </table>
}

export function SeriesLegend({series, bars=false}: {series:Series[];bars?:boolean}) {
  return <div className="legend">{series.map(line=><span key={line.label}><i className={[line.alternative?'alternative':'',line.role==='target'?'target':'',bars?'bars':''].join(' ')}/>{line.label}</span>)}</div>
}
function FundingSummary({cases,mc}: {cases:HealthCase[];mc:boolean}) {
  return <div className="funding-summary">
    {cases.map(({health:h,label})=><div key={label}><strong>{cases.length>1?label+' · ':''}Spending funded through {h.projection_end_year}</strong>
      <p>{mc ? `${fraction(h.funded_paths,h.attempted)} · ${integer.format(h.funded_paths)} of ${integer.format(h.attempted)} attempted paths covered spending throughout the projection.`
        : h.completed === 0 ? 'The projection stopped at a purchase.' : h.funded_paths ? 'The projection covered spending in every year.' : 'The projection incurred a spending shortfall.'}</p>
      {h.projection_end_year < h.lifetime_year && <p>The projection ends before the household lifetime horizon in {h.lifetime_year}.</p>}
    </div>)}
  </div>
}

function FireSummary({cases,mc}: {cases:HealthCase[];mc:boolean}) {
  return <div className="funding-summary">{cases.map(({health:h,label})=><div key={label}>
    <strong>{cases.length>1?label+' · ':''}{mc?'FIRE screen by retirement':'First FIRE screen pass'}</strong>
    <p>{h.completed===0?'No paths reached the end of the projection.':
      mc ? h.fire_by_retirement_paths==null ? 'The retirement target is outside the simulated years.' :
        `${fraction(h.fire_by_retirement_paths,h.completed)} · ${integer.format(h.fire_by_retirement_paths)} of ${integer.format(h.completed)} completed paths passed by ${h.primary_retirement_year}.`
      : h.fire_year==null ? `The screen did not pass through ${h.projection_end_year}.`
      : `${h.fire_year} · ${h.primary_name}, age ${ageAt(h,h.fire_year)}.`}</p>
    {mc && h.completed>0 && <p>{h.fire_year==null?'No completed path reached the FIRE screen.':
      `Median first pass in ${h.fire_year} among ${integer.format(h.fire_reached_paths)} paths that reached it.`}</p>}
  </div>)}</div>
}

export function HealthSections({cases,year,basis,unit,mc,events,window,chooseYear}: {
  cases:HealthCase[];year:number;basis:Dollars;unit:string;mc:boolean;events:ChartEvent[];window:ChartWindow;chooseYear:(year:number)=>void
}) {
  const draws = useMemo(()=>windowSeries(healthSeries(cases,basis,'withdrawals',mc),window),[cases,basis,mc,window])
  const fire = useMemo(()=>windowSeries([...healthSeries(cases,basis,'fire_capital',mc),...healthSeries(cases,basis,'fire_target',mc)],window),[cases,basis,mc,window])
  const sourceRows = cases[0].health.years.find(p=>p.year===year)?.[basis]?.withdrawals_by_account
  const active = (series: Series[])=>series.some(s=>s.median.some(value=>value!=null))
  return <div className="health-grid">
    <section className="health-panel" aria-labelledby="draw-heading"><h2 id="draw-heading">Cash flow &amp; withdrawals</h2>
      <p className="chart-description">Portfolio withdrawals for the annual budget, including required distributions{mc?' · Mean across completed paths':''} · {unit}</p>
      <div className="draw-start">{cases.map(c=>{
        const first=c.health.years.find(p=>p.year===c.health.first_draw_year)
        return <div key={c.label}><strong>{cases.length>1 ? c.label+' · ' : ''}{mc?'Median first draw among drawing paths':'First portfolio draw'}</strong>
          {first ? <p><button className="year-link" onClick={()=>chooseYear(first.year)}>{first.year}</button>
            {' · '}{first[basis] ? dollars.format(first[basis].withdrawals) : 'Amount unavailable'}{mc?` mean withdrawal in ${first.year} across all completed paths`:''}</p>
            : <p>{c.health.drawing_paths==null?'First draw timing unavailable in this run.':c.health.completed ? 'No portfolio withdrawals in the projection.' : 'No completed paths.'}</p>}
          {mc && c.health.drawing_paths!=null && <small>{integer.format(c.health.drawing_paths)} of {integer.format(c.health.completed)} completed paths drew at least once.</small>}
        </div>
      })}</div>
      {active(draws) && <><TraceChart kind="withdrawals" series={draws} year={year} unit={unit} chooseYear={chooseYear} events={events} birthYear={cases[0].health.primary_birth_year} retirementYear={cases[0].health.primary_retirement_year}/>
        <SeriesLegend series={draws} bars/></>}
      <YearTable {...{cases,year,basis,mc}} rows={[
        ['Income before portfolio draws','income'],['Spending including debt payments','spending'],['Taxes','taxes'],
        ['Gross portfolio withdrawals','withdrawals'],['From retirement accounts and HSAs','retirement_withdrawals'],
        ['Of retirement draws, required distributions','required_distributions'],
      ]}/>
      {!mc && sourceRows && Object.keys(sourceRows).length>0 && <details className="report-details"><summary>Withdrawals by account in {year}</summary>
        <dl className="account-draws">{Object.entries(sourceRows).map(([name,value])=><div key={name}><dt>{name}</dt><dd>{dollars.format(value)}</dd></div>)}</dl>
      </details>}
      <FundingSummary cases={cases} mc={mc}/>
    </section>
    <section className="health-panel" aria-labelledby="fire-heading"><h2 id="fire-heading">FIRE readiness</h2>
      <p className="chart-description">Eligible post-tax capital and the 25× spending benchmark{mc?' · Mean across completed paths':''} · {unit}</p>
      {active(fire) && <><TraceChart kind="fire" series={fire} year={year} unit={unit} chooseYear={chooseYear} events={events} birthYear={cases[0].health.primary_birth_year} retirementYear={cases[0].health.primary_retirement_year}/>
        <SeriesLegend series={fire}/></>}
      <YearTable {...{cases,year,basis,mc}} rows={[
        ['Eligible post-tax capital','fire_capital'],['25× annual spending target','fire_target'],['Accessible bridge capital','bridge_capital'],
      ]}/>
      <p className="financial-note">The FIRE screen checks whether accessible investments can cover spending until each retirement account becomes available.</p>
      <FireSummary cases={cases} mc={mc}/>
    </section>
  </div>
}

export function LegacyHealth({onReplay}: {onReplay:()=>Promise<void>}) {
  const [busy,setBusy]=useState(false)
  const [error,setError]=useState('')
  async function replay() {
    setBusy(true);setError('')
    try { await onReplay() }
    catch(reason) { setError(reason instanceof Error?reason.message:'Could not replay the saved run.') }
    finally { setBusy(false) }
  }
  return <section className="legacy-health"><div><h3>Health details for this saved run</h3>
    <p>This run predates the timeline, withdrawal and FIRE reports. Replay its saved inputs and seed to calculate them.</p></div>
    <button type="button" disabled={busy} onClick={replay}>{busy?'Starting…':'Analyze saved inputs'}</button>
    {error && <p className="error" role="alert">{error}</p>}
  </section>
}
