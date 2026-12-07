type ComparisonKey='reference'|'alternative'|'analysis'|'pair'

export function comparisonParam(key:ComparisonKey) {
  return new URLSearchParams(window.location.search).get(key)
}

export function setComparisonParams(values:Partial<Record<ComparisonKey,string|null>>) {
  const url=new URL(window.location.href)
  for(const [key,value] of Object.entries(values)) {
    if(value) url.searchParams.set(key,value)
    else url.searchParams.delete(key)
  }
  window.history.replaceState(window.history.state,'',url)
}
