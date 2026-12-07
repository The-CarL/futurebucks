import { useEffect, useState } from 'react'
import type { components, paths } from './api.generated'

export type Scenario = components['schemas']['ScenarioSummary']
export type Run = components['schemas']['RunSummary']
export type RunDetail = components['schemas']['RunDetail']
export type Preview = components['schemas']['PreviewResult']
export type RunRequest = paths['/api/runs']['post']['requestBody']['content']['application/json']
export type Decision = paths['/api/runs/{run_id}/purchase-decisions']['post']['requestBody']['content']['application/json']
export type Result = NonNullable<RunDetail['result']>
export type Arm = Result['baseline']
export type Finding = NonNullable<Preview['failure']>
export type Dollars = 'real' | 'nominal'

export function scenarioKey(scenario: Pick<Scenario, 'source' | 'filename'>) {
  return scenario.source + '/' + scenario.filename
}

export function errorText(reason: unknown) {
  return reason instanceof Error ? reason.message : 'The request failed.'
}

async function request<T>(url: string, options: RequestInit): Promise<T> {
  const response = await fetch(url, options)
  if (!response.ok) {
    const body = await response.json().catch(() => null)
    const detail = body?.detail
    const message = typeof detail === 'string' ? detail : Array.isArray(detail)
      ? detail.map((issue: { msg: string }) => issue.msg).join('. ')
      : response.statusText
    throw new Error(message || 'The local planner could not complete the request.')
  }
  return response.json() as Promise<T>
}

export function submit<T>(url: string, payload: unknown) {
  return request<T>(url, {
    method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(payload),
  })
}

type Resource<T> = { url: string; value: T | null; error: string | null }

export function useResource<T>(url: string | null, refresh: number, poll?: (data: T) => boolean) {
  const [state, setState] = useState<Resource<T> | null>(null)
  useEffect(() => {
    if (!url) return
    const controller = new AbortController()
    let timer: ReturnType<typeof setTimeout>
    async function load() {
      try {
        const data = await request<T>(url!, { signal: controller.signal })
        if (controller.signal.aborted) return
        setState({ url: url!, value: data, error: null })
        if (poll?.(data)) timer = setTimeout(load, 1000)
      } catch (error) {
        if (controller.signal.aborted) return
        setState(previous => ({
          url: url!, value: previous?.url === url ? previous.value : null, error: errorText(error),
        }))
        if (poll) timer = setTimeout(load, 4000)
      }
    }
    void load()
    return () => { controller.abort(); clearTimeout(timer) }
  }, [url, refresh, poll])
  return state && state.url === url ? state : { value: null, error: null }
}

export const pending = (run: Run) => run.status === 'running' || run.status === 'queued'
export const pollHistory = (runs: Run[]) => runs.some(pending)
export const money = new Intl.NumberFormat('en-US', {
  style: 'currency', currency: 'USD', notation: 'compact', maximumSignificantDigits: 3,
})
export const dollars = new Intl.NumberFormat('en-US', {
  style: 'currency', currency: 'USD', maximumFractionDigits: 0,
})
export const integer = new Intl.NumberFormat('en-US')
export const when = new Intl.DateTimeFormat(undefined, {dateStyle: 'medium', timeStyle: 'short'})
export function comparisonLabel(change: Run['comparison']) {
  if (change?.kind === 'asset_return') return `${change.asset_name} return at ${+(change.mean * 100).toFixed(3)}%`
  if (change?.kind === 'equity_delay') return `${change.event_indices.length} payout${change.event_indices.length === 1 ? '' : 's'} delayed ${change.years}y`
  return 'Baseline simulation'
}

export type Health = NonNullable<Preview['health']>
export type HealthAmounts = NonNullable<Health['years'][number]['nominal']>
