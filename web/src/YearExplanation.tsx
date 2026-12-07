import { dollars, type Dollars, type Preview } from './api'

type PreviewYear = Preview['years'][number]

export default function YearExplanation({ point, basis, baseYear }: {
  point: PreviewYear; basis: Dollars; baseYear: number
}) {
  const ledger = point.reconciliation
  const divisor = basis === 'real' ? point.price_index : 1
  if (!ledger || divisor == null || divisor <= 0) return null
  const movements: [string, number][] = [
    ['Household income', ledger.external_income],
    ['Investment gains or losses', ledger.investment_growth],
    ['Purchases and other asset changes', ledger.event_change],
    ['Spending and interest', -ledger.spending],
    ['Taxes', -ledger.taxes],
  ]
  const values = [ledger.opening, ledger.closing, ...movements.map(([, value]) => value)]
  if (values.some(value => !Number.isFinite(value / divisor))) return null
  const amount = (value: number) => dollars.format(value / divisor)

  return <details className="report-details">
    <summary>What changed net worth in {point.year}?</summary>
    <div className="table-scroll"><table>
      <caption>{basis === 'real' ? `All entries in ${baseYear} dollars at the selected year’s price index.` : 'Nominal dollars.'}</caption>
      <tbody>
        <tr><th scope="row">Opening net worth</th><td>{amount(ledger.opening)}</td></tr>
        {movements.map(([label, value]) => <tr key={label}><th scope="row">{label}</th>
          <td>{value > 0 ? '+' : ''}{amount(value)}</td></tr>)}
        <tr><th scope="row">Closing net worth</th><td><strong>{amount(ledger.closing)}</strong></td></tr>
      </tbody>
    </table></div>
    <p className="hint">Withdrawals move money between household accounts. The spending and tax rows capture what leaves the household.</p>
  </details>
}
