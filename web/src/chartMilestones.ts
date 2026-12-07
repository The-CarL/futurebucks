import type { Annotations, Data, Shape } from 'plotly.js'
import type { Series } from './TraceChart'

export type ChartEvent = {
  year: number
  label: string
  kind: string
  alternative?: boolean
  caseLabel?: string
  detail?: string
}

const fire = '#70518a'
const retirement = '#a4542b'

function eventStyle(kind: string) {
  switch (kind) {
    case 'fire': return {color: fire, symbol: 'diamond', priority: 10}
    case 'draw': return {color: '#1a6252', symbol: 'triangle-down', priority: 9}
    case 'retirement':
    case 'retirement_event': return {color: retirement, symbol: 'square', priority: 8}
    case 'child': return {color: '#406c99', symbol: 'circle', priority: 6}
    case 'asset_purchase': return {color: '#466a8a', symbol: 'circle', priority: 5}
    case 'expense_change': return {color: '#526985', symbol: 'circle', priority: 4}
    case 'social_security': return {color: '#597348', symbol: 'triangle-up', priority: 4}
    case 'liquidity': return {color: '#39716c', symbol: 'circle', priority: 3}
    default: return {color: '#52685b', symbol: 'circle', priority: 2}
  }
}

function safeText(value: string) {
  return value.replaceAll('&', '&amp;').replaceAll('<', '&lt;').replaceAll('>', '&gt;')
}

function shortLabel(events: ChartEvent[]) {
  const milestones = events.filter(event=>eventStyle(event.kind).priority>=8)
  const chosen = milestones.length ? milestones : events.slice(0,1)
  const lines = chosen.map(event => {
    let label = event.label.replace(/^(.*?) reaches retirement age (\d+)$/, '$1 · retirement at $2')
    if (event.kind === 'fire') label = /median/i.test(label) ? 'Median first FIRE pass' : 'First FIRE pass'
    if (event.kind === 'draw') label = /median/i.test(label) ? 'Median first portfolio draw' : 'First portfolio draw'
    if (event.kind === 'retirement_event') label = label.split(' · ')[0]
    // The inspector retains full event names when a long custom title needs shortening.
    if (label.length > 32) label = label.slice(0,31).replace(/\s+\S*$/, '') + '…'
    return label + (event.alternative ? ' (alt.)' : '')
  })
  return [...new Set(lines)].join('\n')
}

type EventGroup = {
  year: number
  label: string
  kind: string
  color: string
  symbol: string
  priority: number
  value: number | null
}

function groupEvents(events: ChartEvent[], series: Series[], firstYear: number, lastYear: number) {
  const byYear = new Map<number, ChartEvent[]>()
  for (const event of events) {
    if (event.year < firstYear || event.year > lastYear) continue
    const entries = byYear.get(event.year) ?? []
    entries.push(event)
    byYear.set(event.year, entries)
  }
  const groups: EventGroup[] = []
  for (const [year, entries] of byYear) {
    entries.sort((a, b) => eventStyle(b.kind).priority - eventStyle(a.kind).priority)
    const first = entries[0]
    const arm = series.find(item => !!item.alternative === !!first.alternative) ?? series[0]
    const index = arm.years.indexOf(year)
    groups.push({year,label:shortLabel(entries),kind:first.kind,
      ...eventStyle(first.kind), value: arm.median[index] ?? null})
  }
  return groups
}

export function milestoneLayers(
  events: ChartEvent[], series: Series[], width: number, firstYear: number, lastYear: number,
  kind: 'wealth'|'withdrawals'|'fire',
) {
  const hero = kind === 'wealth'
  const visibleEvents = hero ? events : events.filter(e=>e.kind===(kind==='withdrawals'?'draw':'fire'))
  const groups = groupEvents(visibleEvents, series, firstYear, lastYear)
  const markers: Data[] = []
  const shapes: Partial<Shape>[] = []
  const annotations: Partial<Annotations>[] = []
  if (!hero) {
    for (const event of events.filter(e=>e.kind.startsWith('retirement') && e.year>=firstYear && e.year<=lastYear)) {
      shapes.push({type:'line', x0:event.year, x1:event.year, yref:'paper', y0:0, y1:1,
        layer:'below', line:{color:'#c6aa97',width:1,dash:'dot'}})
    }
  }
  const byArm = series.some(item=>item.alternative)
    ? [false,true].map(alternative=>groupEvents(visibleEvents.filter(event=>!!event.alternative===alternative),
      series,firstYear,lastYear)) : [groups]
  for (const points of byArm) {
    if (!points.some(point=>point.value !== null)) continue
    markers.push({type:'scatter', mode:'markers', name:'Events',
      x:points.map(point=>point.year), y:points.map(point=>point.value),
      marker:{size:points.map(point => point.priority >= 8 ? 11 : 8),
        symbol:points.map(point => point.symbol), color:points.map(point => point.color),
        line:{color:'#fffefa',width:1.5}}, showlegend:false, cliponaxis:false})
  }

  // Reserve horizontal space for the printed label, independent of the event's exact year.
  // Markers remain inspectable when nearby labels would collide.
  const lanes: {left:number; right:number}[][] = [[], [], []]
  const heights = [0,0,0]
  const captions: {event:EventGroup; lines:string[]; lane:number; shift:number}[] = []
  const size = width < 440 ? 12 : 13
  const measure = document.createElement('canvas').getContext('2d')
  if (measure) measure.font = size + 'px "DM Sans Variable", system-ui, sans-serif'
  const limit = Math.max(3, Math.min(10, Math.floor(width / 90)))
  const shown: EventGroup[] = []
  const available = groups.slice()
  while (available.length && shown.length < limit) {
    const score = (g: EventGroup) => {
      const alreadyRepresented = shown.some(other => other.kind === g.kind)
      return g.priority * 10 - (alreadyRepresented && g.priority < 8 ? 28 : 0)
    }
    available.sort((a,b)=>score(b)-score(a) || a.year-b.year)
    const event = available.shift()!
    const x = width * (event.year - firstYear + 0.5) / (lastYear - firstYear + 1)
    const lines = event.label.split('\n')
    const firstLine = event.year + ' · ' + lines[0]
    const printed = [firstLine,...lines.slice(1)]
    const span = Math.min(width,Math.max(...printed.map(s=>measure?.measureText(s).width ?? s.length*6.6))+16)
    const center = Math.max(span/2, Math.min(width-span/2, x))
    const left = center - span/2
    const right = center + span/2
    const lane = lanes.findIndex((row,i) => (i<2 || event.priority>=8) &&
      row.every(range => right+6 < range.left || left-6 > range.right))
    if (lane === -1) continue
    shown.push(event)
    lanes[lane].push({left,right})
    heights[lane] = Math.max(heights[lane],Math.ceil(size*1.4)*lines.length+10)
    captions.push({event,lines,lane,shift:center-x})
    shapes.push({type:'line',x0:event.year,x1:event.year,yref:'paper',y0:0,y1:1,
      layer:'below',line:{color:event.priority >= 8 ? '#ad9989' : '#cdd6cc',width:1,dash:'dot'}})
  }
  for (const {event,lines,lane,shift} of captions) {
    const background = event.kind === 'fire' ? '#f2ecf7' : event.kind === 'draw' ? '#e7f2ea'
      : event.kind.startsWith('retirement') ? '#f9ede1' : '#f1f5f1'
    annotations.push({xref:'x',x:event.year,yref:'paper',y:1,yanchor:'bottom',xanchor:'center',
      xshift:shift,yshift:6+heights.slice(0,lane).reduce((sum,h)=>sum+h,0),
      showarrow:false,text:'<b>'+event.year+'</b> · '+lines.map(safeText).join('<br>'),
      font:{color:event.color,size},bgcolor:background,bordercolor:'#c8d5ca',borderwidth:1,borderpad:3,
      captureevents:true})
  }
  return {markers, shapes, annotations, space:heights.reduce((sum,h)=>sum+h,0)}
}
