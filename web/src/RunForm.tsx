import { useState, type FormEvent } from 'react'
import { errorText, type RunRequest, type Scenario } from './api'

export default function RunForm({ scenario, busy, onRun }: {
  scenario: Scenario; busy: boolean; onRun: (request: RunRequest) => Promise<void>
}) {
  const [paths, setPaths] = useState(String(scenario.paths ?? 1000))
  const [seed, setSeed] = useState(scenario.seed == null ? '' : String(scenario.seed))
  const [kind, setKind] = useState('baseline')
  const [assetName, setAssetName] = useState(scenario.assets[0]?.name ?? '')
  const asset = scenario.assets.find(item => item.name === assetName)
  const [change, setChange] = useState('')
  const [delay, setDelay] = useState('2')
  const [events, setEvents] = useState<number[]>([])
  const [error, setError] = useState('')

  async function handleSubmit(event: FormEvent) {
    event.preventDefault()
    setError('')
    let comparison: RunRequest['comparison'] = null
    if (kind === 'asset_return' && asset) {
      comparison = { kind, asset_name: asset.name, mean: Number(change) / 100 }
    } else if (kind === 'equity_delay') {
      if (!events.length) { setError('Select at least one payout to delay.'); return }
      comparison = { kind, event_indices: events, years: Number(delay) }
    }
    try {
      await onRun({ filename: scenario.filename, source: scenario.source, revision: scenario.revision,
        paths: Number(paths), seed: seed.trim() ? Number(seed) : null, comparison })
    } catch (reason) { setError(errorText(reason)) }
  }
  return <form className="settings" onSubmit={handleSubmit}>
    <h2>Plan a simulation</h2>
    <label>Analysis
      <select aria-label="Analysis" value={kind} onChange={event => setKind(event.target.value)}>
        <option value="baseline">Baseline simulation</option>
        {scenario.assets.length > 0 && <option value="asset_return">Compare investment returns</option>}
        {scenario.equity_events.length > 0 && <option value="equity_delay">Compare payout timing</option>}
      </select>
    </label>
    {kind === 'asset_return' && asset && <div className="assumption">
      <label>Investment<select aria-label="Investment" value={asset.name} onChange={event => {setAssetName(event.target.value); setChange('')}}>
        {scenario.assets.map(item => <option key={item.name}>{item.name}</option>)}
      </select></label>
      <label>Alternative annual return (%)<input type="number" step="any" min="-99.999999" required
        value={change} onChange={event => setChange(event.target.value)} /></label>
      <p className="hint">Saved mean return · {(asset.mean * 100).toLocaleString(undefined,{maximumFractionDigits:4})}%</p>
    </div>}
    {kind === 'equity_delay' && <div className="assumption">
      <label>Payout delay (years)<input type="number" min="1" step="1" required
        value={delay} onChange={event => setDelay(event.target.value)} /></label>
      <fieldset><legend>Payouts to delay</legend><p className="hint">Select the employer-equity payments or other payouts to move.</p><div className="checks">
        {scenario.equity_events.map(item => <label key={item.index}>
          <input type="checkbox" checked={events.includes(item.index)} onChange={event => setEvents(current =>
            event.target.checked ? [...current, item.index] : current.filter(index => index !== item.index))} />
          <span>{item.name} <small>{item.liquidity_year}</small></span>
        </label>)}
      </div></fieldset>
    </div>}
    <div className="field-pair">
      <label>Paths per case<input type="number" min="10" max="100000" step="1" required
        value={paths} onChange={event => setPaths(event.target.value)} /></label>
      <label>Random seed<input type="number" min="0" max={Number.MAX_SAFE_INTEGER} step="1" placeholder="Automatic"
        value={seed} onChange={event => setSeed(event.target.value)} /></label>
    </div>
    <p className="hint">{kind === 'baseline' ? 'Use the same seed to reproduce a run.' : 'Both cases use matching random draws.'}</p>
    {error && <p className="error" role="alert">{error}</p>}
    <button className="primary" type="submit" disabled={busy}>{busy ? 'Submitting…' : kind === 'baseline' ? 'Run simulation' : 'Run comparison'} <span aria-hidden="true">→</span></button>
  </form>
}
