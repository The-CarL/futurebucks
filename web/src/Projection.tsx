import { useCallback, useMemo, useState } from 'react'
import { comparisonLabel, dollars, integer, money, type Arm, type Decision, type Dollars, type Preview, type RunDetail } from './api'
import TraceChart, { type Series } from './TraceChart'
import { Findings, LoanHistory } from './Findings'
import { ageAt, collectEvents, EventTimeline, fireTiming, fraction, HealthSections, LegacyHealth, windowSeries, type ChartWindow, type HealthCase } from './HealthReport'
import YearExplanation from './YearExplanation'

const fmt = (value: number | null | undefined) => value == null ? '—' : money.format(value)
type Props = { preview: Preview | null; run: RunDetail | null; onDecision: (choice: Decision) => Promise<void>; onReplay: () => Promise<void>;
  basis:Dollars; setBasis:(basis:Dollars)=>void;
  focusYear:number|null; onYear:(year:number)=>void; onInspect?:(view:'goals'|'cash',year:number)=>void }

function seriesFor(arm: Arm, basis: Dollars, label: string, alternative: boolean): Series {
  return {label, alternative, years:arm.years.map(point => point.year),
    median:arm.years.map(point => point[basis]?.p50 ?? null),
    lower:arm.years.map(point => point[basis]?.p10 ?? null),
    upper:arm.years.map(point => point[basis]?.p90 ?? null)}
}

function Coverage({arm, label, index}: {arm: Arm; label: string; index: number}) {
  const current = arm.years[index]
  return <div className="coverage">
    <strong>{label}</strong>
    <p>{integer.format(arm.completed)} of {integer.format(arm.attempted)} paths completed · {integer.format(arm.stopped)} stopped.</p>
    {current && <p>{integer.format(current.shortfall_paths)} of {integer.format(arm.completed)} completed paths had a spending shortfall by {current.year}. {integer.format(current.stopped_this_year)} paths stopped in {current.year}.</p>}
  </div>
}

export default function Projection({ preview, run, onDecision, onReplay, basis, setBasis, focusYear:selectedYear, onYear:setSelectedYear, onInspect }: Props) {
  const result = run?.result
  const baseline = result?.baseline
  const alternate = result?.comparison
  const available = baseline?.years ?? preview?.years ?? []
  const health = baseline?.health ?? preview?.health
  const cases = useMemo<HealthCase[]>(() => {
    if (!health) return []
    const entries = [{health,label:baseline ? 'Baseline' : 'Projection',alternative:false}]
    if (alternate?.health) entries.push({health:alternate.health,label:'Alternative',alternative:true})
    return entries
  },[health,baseline,alternate])
  const events=useMemo(()=>collectEvents(cases,Boolean(baseline)),[cases,baseline])
  const projectedYears = useMemo(()=>new Set(available.map(row=>row.year)),[available])
  const retirement = health?.primary_retirement_year
  const [aroundRetirement,setAroundRetirement] = useState(false)
  const firstYear = available[0]?.year
  const lastYear = available.at(-1)?.year
  const retirementWindow = useMemo<ChartWindow>(()=>{
    if (retirement==null || firstYear==null || lastYear==null || retirement<firstYear || retirement>lastYear) return null
    const start=Math.max(firstYear,retirement-5), end=Math.min(lastYear,retirement+5)
    return start===firstYear && end===lastYear ? null : [start,end]
  },[retirement,firstYear,lastYear])
  const chartWindow = aroundRetirement ? retirementWindow : null
  const chartEvents = useMemo(()=>chartWindow ? events.filter(e=>e.year>=chartWindow[0] && e.year<=chartWindow[1]) : events,[events,chartWindow])
  const chooseYear = useCallback((value:number)=>{
    if (chartWindow && (value<chartWindow[0] || value>chartWindow[1])) setAroundRetirement(false)
    setSelectedYear(value)
  },[chartWindow,setSelectedYear])
  const inspect = selectedYear ?? (retirement!=null && projectedYears.has(retirement) ? retirement : available.at(-1)?.year)
  const index = Math.max(0,available.findIndex(point=>point.year===inspect))
  const year = available[index]?.year
  const baseYear = result?.base_year ?? preview?.base_year
  const units = basis === 'real' ? `${baseYear ?? 'Start-year'} dollars` : 'Nominal dollars'
  const series = useMemo((): Series[] => {
    if (baseline) {
      const list = [seriesFor(baseline,basis,'Baseline median',false)]
      if (alternate) list.push(seriesFor(alternate,basis,'Alternative median',true))
      return list
    }
    return preview ? [{ label:'Scenario projection', years:preview.years.map(point => point.year),
      median:preview.years.map(point => point[basis]) }] : []
  }, [baseline, alternate, basis, preview])
  const chartSeries=useMemo(()=>windowSeries(series,chartWindow),[series,chartWindow])
  const current = baseline?.years[index]?.[basis]
  const compare = alternate?.years[index]?.[basis]
  const difference = current && compare ? compare.p50-current.p50 : null
  const hasChart = series.some(line => line.median.some(value => value !== null))
  const hero = baseline ? current?.p50 : preview?.years[index]?.[basis]
  const shortfall = preview?.years.find(point=>point.cash_flow.new_shortfall>0)
  const shortfallDivisor=basis==='real'?shortfall?.price_index:1

  return <section className="projection" aria-label="Household financial health">
    <div className="chart-heading"><div><h2>Net worth over time</h2>
      <p className="subtle">{baseline ? alternate ? 'Matched-path comparison' : 'Monte Carlo simulation' : 'Deterministic projection'}</p></div>
      <fieldset className="segmented"><legend className="sr-only">Dollar basis</legend>
        {(['real','nominal'] as const).map(value => <button type="button" key={value} aria-pressed={basis===value}
          onClick={() => setBasis(value)}>{value==='real' ? 'Start-year $' : 'Nominal $'}</button>)}
      </fieldset>
    </div>
    {preview && <Findings items={preview.purchase_findings??(preview.failure?[preview.failure]:[])} label="Projection" onDecision={onDecision}/>}
    {shortfall && <div className="budget-warning"><strong>First spending shortfall · {shortfall.year}</strong>
      <p>{shortfallDivisor!=null && shortfallDivisor>0 ? dollars.format(shortfall.cash_flow.new_shortfall/shortfallDivisor)+' in '+units+' of spending is unfunded.' : 'The budget exceeds available funding.'}</p>
      {onInspect && <button onClick={()=>onInspect('cash',shortfall.year)}>Inspect cash flow in {shortfall.year}</button>}</div>}
    {baseline && <Findings items={baseline.funding_findings} label="Baseline" onDecision={onDecision}/>}
    {alternate && <Findings items={alternate.funding_findings} label="Alternative" onDecision={onDecision}/>}
    {run && !health && <LegacyHealth onReplay={onReplay}/>}
    {available.length > 0 && <>
      <div className="projection-header">
      <div className="year-readout">
        <div><span>{baseline ? 'Baseline median' : 'Projected net worth'} · {year}</span>
          <strong>{fmt(hero)}</strong>
          {health?.years[index]?.[basis] && <small>{fmt(health.years[index][basis]?.bridge_capital)} accessible after estimated tax{baseline?' · mean':''}</small>}</div>
        <label>Inspect year<select aria-label="Inspect year" value={year} onChange={event=>chooseYear(Number(event.target.value))}>
          {available.map(point=><option key={point.year} value={point.year}>{point.year}{health ? ' · age '+ageAt(health,point.year) : ''}</option>)}</select></label>
      </div>
      {health && <div className="outlook-facts">
        <div><span>{health.primary_name}’s retirement target</span>
          {projectedYears.has(health.primary_retirement_year)
            ? <button className="fact-year" onClick={()=>chooseYear(health.primary_retirement_year)}>{health.primary_retirement_year}</button>
            : <strong>{health.primary_retirement_year}</strong>}
          <small>Age {ageAt(health,health.primary_retirement_year)}</small>
        </div>
        <div><span>{baseline ? 'Median first FIRE pass' : 'First FIRE pass'}</span>
          {health.fire_year!=null && projectedYears.has(health.fire_year)
            ? <button className="fact-year" onClick={()=>chooseYear(health.fire_year!)}>{health.fire_year}</button>
            : <strong className="fact-word">{fireTiming(health)}</strong>}
          <small>{baseline ? integer.format(health.fire_reached_paths)+' of '+integer.format(health.completed)+' completed paths reached FIRE'
            : health.fire_year!=null ? 'Age '+ageAt(health,health.fire_year) : 'Through '+health.projection_end_year}</small>
        </div>
        <div><span>Spending funded through {health.projection_end_year}</span>
          <strong className="fact-word">{baseline ? fraction(health.funded_paths,health.attempted) : health.completed===0?'Purchase stop':health.funded_paths?'Fully funded':'Shortfall'}</strong>
          <small>{baseline ? integer.format(health.funded_paths)+' of '+integer.format(health.attempted)+' attempted paths' : 'Across all projected years'}</small>
        </div>
      </div>}
      </div>
      <div className="chart-tools"><p className="axis-unit">Net worth · {units}</p>
        {retirementWindow && <fieldset className="segmented window-control"><legend className="sr-only">Chart time window</legend>
          <button aria-pressed={!chartWindow} onClick={()=>setAroundRetirement(false)}>Full projection</button>
          <button aria-pressed={Boolean(chartWindow)} onClick={()=>{
            setAroundRetirement(true)
            if (inspect==null || inspect<retirementWindow[0] || inspect>retirementWindow[1]) setSelectedYear(retirement!)
          }}>Around retirement · {retirementWindow[0]}–{retirementWindow[1]}</button>
        </fieldset>}
      </div>
      {hasChart && year !== undefined ? <TraceChart kind="wealth" series={chartSeries} year={year} unit={units} chooseYear={chooseYear} events={chartEvents} birthYear={health?.primary_birth_year} retirementYear={health?.primary_retirement_year}/>
        : <p className="notice">{basis==='real' && series.length && baseline?.completed ? 'Inflation-adjusted values are unavailable for these paths.' : 'No paths contributed net-worth values.'}</p>}
      {hasChart && <div className="legend"><span><i/>{baseline ? 'Baseline median' : 'Scenario projection'}</span>
        {alternate && <span><i className="alternative"/>Alternative median</span>}
        {baseline && <span><i className="band"/>Middle 80% of completed paths</span>}</div>}
      {baseline && <div className="metric-row">
        <div><span>Baseline range · {year}</span><strong>{fmt(current?.p10)} – {fmt(current?.p90)}</strong></div>
        {alternate && <><div><span>Alternative median</span><strong>{fmt(compare?.p50)}</strong></div>
          <div><span>Difference in medians</span><strong>{difference !== null && difference>0 ? '+' : ''}{fmt(difference)}</strong></div>
          <div><span>Alternative range</span><strong>{fmt(compare?.p10)} – {fmt(compare?.p90)}</strong></div></>}
      </div>}
    </>}
    <EventTimeline events={events} year={year} years={projectedYears} chooseYear={chooseYear}/>
    {onInspect && year!=null && <div className="year-actions">
      <button onClick={()=>onInspect('cash',year)}>Trace cash flow in {year}</button>
      <button onClick={()=>onInspect('goals',year)}>Edit goals &amp; events in {year}</button>
    </div>}
    {health && year!=null && <>
      <HealthSections cases={cases} year={year} basis={basis} unit={units} mc={Boolean(baseline)} events={chartEvents} window={chartWindow} chooseYear={chooseYear}/>
      {!run && preview?.years[index] && <YearExplanation point={preview.years[index]} basis={basis} baseYear={preview.base_year}/>}
    </>}
    {baseline && <section className="run-basis">
      <h3>What the range includes</h3><p>Each year’s band covers the 10th to 90th percentiles among paths that completed the full projection. A purchase stop excludes that path from every chart year.</p>
      <Coverage arm={baseline} label="Baseline" index={index}/>
      {alternate && <><Coverage arm={alternate} label="Alternative" index={index}/>
        <p>{comparisonLabel(run?.comparison)}. Each case uses the same random draws and its own set of completed paths.</p></>}
      <LoanHistory arm={baseline} label="Baseline" />{alternate && <LoanHistory arm={alternate} label="Alternative" />}
    </section>}
    {run && <details className="report-details"><summary>Run inputs and provenance</summary>
      <dl className="provenance"><dt>Scenario</dt><dd>{run.filename}</dd><dt>Random seed</dt><dd>{run.seed}</dd>
        <dt>Engine revision</dt><dd>{run.engine_revision}</dd><dt>Scenario revision</dt><dd>{run.revision}</dd>
        {run.parent_id && <><dt>Parent run</dt><dd>{run.parent_id}</dd></>}
        {run.purchase_decision && <><dt>Purchase decision</dt><dd>{run.purchase_decision.action}
          {run.purchase_decision.loan_name && ' · '+run.purchase_decision.loan_name}</dd></>}
      </dl><a href={'/api/runs/'+encodeURIComponent(run.id)+'/scenario'} download={run.filename}>Download this run’s scenario</a>
    </details>}
    {hasChart && <details className="report-details"><summary>Annual values in {units}</summary>
      <div className="table-scroll" role="region" aria-label="Annual wealth projections" tabIndex={0}><table><thead><tr><th>Year</th>{series.map(line=><th key={line.label}>{line.label}</th>)}</tr></thead>
        <tbody>{available.map((point,i)=><tr key={point.year}><td>{point.year}</td>{series.map(line=><td key={line.label}>
          {line.median[i] == null ? '—' : dollars.format(line.median[i])}</td>)}</tr>)}</tbody></table></div>
    </details>}
  </section>
}
