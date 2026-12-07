import { useState, type FormEvent } from 'react'
import { dollars, errorText, integer, type Arm, type Decision, type Finding } from './api'

type OnDecision = (choice: Decision) => Promise<void>

function PurchaseDecision({ finding, onDecision, projection }: { finding: Finding; onDecision: OnDecision; projection:boolean }) {
  const [choice, setChoice] = useState('')
  const [name, setName] = useState('')
  const [apr, setApr] = useState('')
  const [months, setMonths] = useState('')
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')
  async function decide(event: FormEvent) {
    event.preventDefault()
    if (busy || !choice || choice === 'stop') return
    setError(''); setBusy(true)
    try {
      await onDecision(choice === 'finance'
        ? { event_index:finding.event_index, action:'finance', loan_name:name.trim(), annual_rate:Number(apr)/100, term_months:Number(months) }
        : { event_index:finding.event_index, action:'remove' })
    } catch (reason) { setError(errorText(reason)) }
    finally { setBusy(false) }
  }
  return <form className="decision" onSubmit={decide}>
    <label>Purchase decision<select aria-label="Purchase decision" value={choice} onChange={event => {setChoice(event.target.value); setError('')}}>
      <option value="">Choose an action…</option><option value="stop">Stop here</option>
      <option value="remove">Remove the purchase</option><option value="finance">Finance the gap</option>
    </select></label>
    {choice === 'stop' && <p role="status">{projection?'The projection stops at this purchase.':'This run keeps its recorded funding stops.'}</p>}
    {choice === 'finance' && <div className="loan-inputs">
      <label>New loan name<input required maxLength={160} pattern=".*\S.*" value={name} onChange={event => setName(event.target.value)} /></label>
      <label>Annual rate (%)<input required type="number" min="0" max="100" step="any" value={apr} onChange={event => setApr(event.target.value)} /></label>
      <label>Term (months)<input required type="number" min="1" max="1200" step="1" value={months} onChange={event => setMonths(event.target.value)} /></label>
    </div>}
    {(choice === 'remove' || choice === 'finance') && <button type="submit" disabled={busy}>{busy ? 'Submitting…' : projection ? 'Save as a new scenario' : 'Rerun with this decision'}</button>}
    {error && <p className="error" role="alert">{error}</p>}
  </form>
}

export function Findings({ items, label, onDecision }: {
  items: Finding[]; label: string; onDecision?: OnDecision
}) {
  if (!items.length) return null
  return <section className="findings"><h3>Purchase funding · {label}</h3>
    {items.map(item => <article key={[item.event_index,item.action,item.loan_name].join(':')}>
      <strong>{item.action === 'stop' || item.median_funding_gap>0 ? 'Major funding finding · ' : ''}{item.event_name}</strong>
      <p>{item.month}/{item.year} · {dollars.format(item.median_funding_gap)} {label==='Projection'?'funding gap':'median funding gap'} in purchase-year dollars
        {label !== 'Projection' && <> · {integer.format(item.path_count)} affected paths</>}.</p>
      {item.action === 'stop'
        ? onDecision ? <PurchaseDecision finding={item} onDecision={onDecision} projection={label==='Projection'}/> : <p>Funding rules stop this projection. Run a simulation to review purchase decisions.</p>
        : <p>{item.loan_name ? 'Financed through ' + item.loan_name : item.action === 'skip' || item.action === 'skipped'
          ? label==='Projection'?'Purchase skipped in this projection.':'Purchase skipped on affected paths.' : item.action}</p>}
    </article>)}
  </section>
}

export function LoanHistory({ arm, label }: {arm: Arm; label: string}) {
  return <>{Object.entries(arm.gap_loan_history ?? {}).map(([name, rows]) =>
    <details className="report-details" key={name}><summary>{name} · {label} loan history</summary>
      <p className="hint">Nominal dollars. Mean yearly payments include all completed paths. Median balances include paths still owing.</p>
      <div className="table-scroll"><table><thead><tr><th>Year</th><th>New loans</th><th>Median balance</th><th>Mean principal paid</th><th>Mean interest paid</th></tr></thead>
        <tbody>{rows.filter(row => row.originated_paths || row.paths_with_closing_balance || row.mean_principal_paid || row.mean_interest_paid).map(row =>
          <tr key={row.year}><td>{row.year}</td><td>{row.originated_paths}</td><td>{row.median_balance_among_outstanding == null ? '—' : dollars.format(row.median_balance_among_outstanding)}</td>
            <td>{dollars.format(row.mean_principal_paid)}</td><td>{dollars.format(row.mean_interest_paid)}</td></tr>)}</tbody></table></div>
    </details>)}</>
}
