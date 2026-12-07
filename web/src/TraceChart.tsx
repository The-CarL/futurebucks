import { useEffect, useRef, useState, type PointerEvent as ReactPointerEvent } from 'react'
import type { Data, Layout } from 'plotly.js'
import { milestoneLayers, type ChartEvent } from './chartMilestones'
import { dollars } from './api'
import './healthCharts.css'

export type { ChartEvent }
export type Series = {
  label: string
  years: number[]
  median: (number | null)[]
  lower?: (number | null)[]
  upper?: (number | null)[]
  alternative?: boolean
  role?: 'target' | 'required'
}
type ChartKind = 'wealth' | 'withdrawals' | 'fire'
type Props = {
  series: Series[]
  year: number
  unit: string
  chooseYear: (year: number) => void
  kind?: ChartKind
  events?: ChartEvent[]
  birthYear?: number
  retirementYear?: number
}
const noEvents: ChartEvent[] = []
const chartNames = {
  wealth:'Household net worth and milestones', withdrawals:'Annual portfolio withdrawals',
  fire:'Investable FIRE capital and spending target',
}

function financialTraces(series: Series[], kind: ChartKind): Data[] {
  return series.flatMap(({years,median,lower,upper,label,alternative,role}) => {
    const color = role === 'target' ? (alternative ? '#a57da8' : '#72528c')
      : alternative ? '#9e5b2b' : '#237052'
    const base = {x:years,name:label,showlegend:false}
    if (kind === 'withdrawals' && !role) {
      return [{...base, type:'bar', y:median, marker:{color:alternative ? '#ac764c' : '#4a856d'},
        offsetgroup:alternative ? 'alternative':'baseline'}]
    }
    const output: Data[] = []
    if (lower && upper) {
      for (const [index, values] of [lower, upper].entries()) {
        output.push({...base,
          type:'scatter', mode:'lines', y:values, line:{width:0},
          fill:index === 1 ? 'tonexty' : 'none',
          fillcolor:alternative ? 'rgba(172,100,48,.12)' : 'rgba(67,150,108,.19)',
          name:label + (index === 0 ? ' · P10' : ' · P90'),
        })
      }
    }
    const fill = kind === 'wealth' && !lower && series.length === 1
    const dash = role === 'target' ? (alternative ? 'dot' : 'dashdot')
      : alternative ? 'dash' : 'solid'
    output.push({...base,type:'scatter',mode:years.length === 1 ? 'lines+markers' : 'lines',y:median,
      line:{color,width:role==='target' ? 2 : 2.8,dash},
      fill:fill ? 'tozeroy' : 'none',fillcolor:'rgba(87,153,106,.09)'})
    return output
  })
}

function yearTicks(years: number[], width: number) {
  const first = years[0], last = years[years.length - 1]
  const goal = Math.max(2, Math.min(9, Math.floor(width / 65)))
  const spacing = (last - first) / (goal - 1)
  const tick = [1, 2, 5, 10, 20, 25, 50, 100].find(step => step >= spacing) ?? 100
  const values = [first]
  for (let year = Math.ceil(first / tick) * tick; year < last; year += tick) {
    if (year - first >= spacing * .65 && last - year >= spacing * .65 && year !== first) values.push(year)
  }
  if (first !== last) values.push(last)
  return values
}

type PreviewPoint = {year:number; rightHalf:boolean; x:number; top:number; height:number}
function YearCard({point,selected,unit,birthYear,series,events}:{
  point:PreviewPoint;selected:number;unit:string;birthYear?:number;series:Series[];events:ChartEvent[]
}) {
  const entries=events.filter(event=>event.year===point.year)
  return <div className={'trace-readout '+(point.rightHalf?'trace-readout-left':'trace-readout-right')} role="tooltip">
    <div className="trace-readout-title"><strong>{point.year}</strong><span>{selected===point.year?'Selected year':'Year preview'}
      {birthYear!=null && ' · Age '+(point.year-birthYear)}</span></div>
    <div className="trace-readout-units">{unit}</div>
    <dl>{series.map((line,i)=>{
      const index=line.years.indexOf(point.year)
      const value=line.median[index], low=line.lower?.[index], high=line.upper?.[index]
      return <div key={i}><dt>{line.label}</dt><dd>{value==null?'—':dollars.format(value)}</dd>
        {low!=null && high!=null && <dd className="trace-band">P10–P90 · {dollars.format(low)} to {dollars.format(high)}</dd>}
      </div>
    })}</dl>
    {entries.length>0 && <ul>{entries.map((event,i)=><li key={i}>{event.label}{event.caseLabel && ' · '+event.caseLabel}
        {event.detail && <small>{event.detail}</small>}</li>)}</ul>}
  </div>
}

export default function TraceChart({series,year,unit,chooseYear,kind='wealth',events=noEvents,birthYear,retirementYear}: Props) {
  const host = useRef<HTMLDivElement>(null)
  const handler = useRef(chooseYear)
  const selectedYear = useRef(year)
  const moveMarker = useRef<((value:number)=>void) | null>(null)
  const [width,setWidth] = useState(0)
  const [error,setError] = useState('')
  const [preview,setPreview]=useState<PreviewPoint|null>(null)
  const press=useRef<{x:number;y:number;id:number;point:PreviewPoint}|null>(null)
  const hitYear=useRef<(e:ReactPointerEvent<HTMLDivElement>)=>PreviewPoint|null>(()=>null)
  const show=(point:PreviewPoint|null)=>setPreview(previous=>point?.year===previous?.year?previous:point)
  useEffect(()=>{
    // Plotly places a drag cover over the document before pointerup, even on a click.
    const release=(e:PointerEvent)=>{
      const start=press.current
      if(!start || e.pointerId!==start.id) return
      press.current=null
      if(Math.hypot(e.clientX-start.x,e.clientY-start.y)>8) return
      handler.current(start.point.year)
      setPreview(start.point)
    }
    document.addEventListener('pointerup',release,true)
    return ()=>document.removeEventListener('pointerup',release,true)
  },[])
  const previewOpen=preview!==null
  useEffect(()=>{
    if(!previewOpen) return
    const escape=(e:KeyboardEvent)=>{if(e.key==='Escape')setPreview(null)}
    const outside=(e:PointerEvent)=>{
      if(e.target instanceof Node && !host.current?.parentElement?.contains(e.target))setPreview(null)
    }
    // Relayout replaces the clicked SVG element, so mouseleave alone can miss the next exit.
    document.addEventListener('pointermove',outside,true)
    document.addEventListener('pointerdown',outside,true)
    document.addEventListener('keydown',escape)
    return ()=>{
      document.removeEventListener('pointermove',outside,true)
      document.removeEventListener('pointerdown',outside,true)
      document.removeEventListener('keydown',escape)
    }
  },[previewOpen])
  useEffect(() => { handler.current = chooseYear }, [chooseYear])
  useEffect(() => {
    selectedYear.current = year
    moveMarker.current?.(year)
  }, [year])
  useEffect(() => {
    const node = host.current
    if (!node) return
    setWidth(node.clientWidth)
    const resize = new ResizeObserver(() => setWidth(node.clientWidth))
    resize.observe(node)
    return () => resize.disconnect()
  }, [])

  useEffect(() => {
    const node = host.current
    const years = series[0]?.years
    if (!node || !width || !years?.length) return
    let closed = false
    let loaded: typeof import('plotly.js-basic-dist-min') | undefined
    const compact = width < 480
    const left = compact ? 52 : 65
    // Reserve the full last year label even on a narrow sixty-year chart.
    const right = 20
    const firstYear = years[0], lastYear = years[years.length-1]
    const {markers,shapes,annotations,space} = milestoneLayers(
      events,series,Math.max(1,width-left-right),firstYear,lastYear,kind)
    if (retirementYear !== undefined && retirementYear <= lastYear) {
      const start = Math.max(firstYear - .5, retirementYear)
      shapes.unshift({type:'rect',x0:start,x1:lastYear+.5,yref:'paper',y0:0,y1:1,
        layer:'below',line:{width:0},fillcolor:'rgba(177,131,85,.075)'})
      const phaseWidth = (width-left-right)*(lastYear+.5-start)/(lastYear-firstYear+1)
      if (kind==='wealth' && phaseWidth > 130) {
        annotations.push({xref:'x',x:(start+lastYear+.5)/2,yref:'paper',y:0,yanchor:'bottom',yshift:6,
          showarrow:false,text:'From retirement target',font:{size:10,color:'#78573c'},bgcolor:'#fbf6ed',
          borderpad:2,captureevents:false})
      }
    }
    const initialYear = selectedYear.current
    const zeroDraw = kind === 'withdrawals' && series.some(s=>s.median.some(v=>v===0)) &&
      series.every(s=>s.median.every(v=>v===null || v===0))
    if (zeroDraw) {
      annotations.push({xref:'paper',x:.5,yref:'paper',y:.5,showarrow:false,
        text:'No portfolio withdrawals in these years',font:{size:12,color:'#51665b'}})
    }
    const initialShapes: Partial<Layout>['shapes'] = [...shapes, {
      type:'line',x0:initialYear,x1:initialYear,yref:'paper',y0:0,y1:1,
      layer:'below',line:{color:'#6a7b70',width:1.5,dash:'dash'},
    }]
    const layout: Partial<Layout> = {
      width, autosize:true, margin:{l:left,r:right,t:space+10,b:30},
      paper_bgcolor:'transparent',plot_bgcolor:'transparent',
      font:{family:'"DM Sans Variable", system-ui, sans-serif',size:12,color:'#4d6256'},
      xaxis:{type:'linear',range:[firstYear-.5,lastYear+.5],tickformat:'d',tickmode:'array',tickvals:yearTicks(years,width-left-right),
        showgrid:false,zeroline:false,fixedrange:true,showline:true,linecolor:'#cfdbd1',ticks:'outside',ticklen:4},
      yaxis:{tickprefix:'$',tickformat:'~s',nticks:kind==='wealth' ? 6 : 4,gridcolor:'#e0e7df',
        zerolinecolor:'#a9b8ab',fixedrange:true,rangemode:'tozero',
        ...(zeroDraw ? {range:[0,1],tickmode:'array' as const,tickvals:[0]} : {})},
      hovermode:false,
      barmode:'group',bargap:kind==='withdrawals' ? .14 : .2,annotations,shapes:initialShapes,
    }
    import('plotly.js-basic-dist-min').then(async plotly => {
      if (closed) return
      loaded = plotly
      await plotly.react(node,[...financialTraces(series,kind),...markers],layout,
        {displayModeBar:false,displaylogo:false,responsive:false})
      if (closed) return
      setError('')
      moveMarker.current = value => {
        const prefix = 'shapes[' + shapes.length + ']'
        void plotly.relayout(node,{[prefix+'.x0']:value,[prefix+'.x1']:value})
          .catch(reason => { if (!closed) setError(String(reason)) })
      }
      if (initialYear !== selectedYear.current) moveMarker.current(selectedYear.current)
      // Use a single calendar year for every series and milestone, even when events are sparse.
      hitYear.current=event=>{
        const box=node.getBoundingClientRect()
        const x=event.clientX-box.left, y=event.clientY-box.top, top=space+10, bottom=30
        const plotWidth=box.width-left-right
        const annotation=event.target instanceof Element?event.target.closest('.annotation'):null
        const annotationIndex=annotation?.getAttribute('data-index')
        const label=annotationIndex!=null?annotations[Number(annotationIndex)]:undefined
        let value:number
        if(label?.captureevents && typeof label.x==='number') value=label.x
        else {
          if(plotWidth<=0 || x<left || x>box.width-right || y<top || y>box.height-bottom) return null
          value=Math.min(lastYear,Math.floor(firstYear+(x-left)/plotWidth*(lastYear-firstYear+1)))
        }
        if(!years.includes(value)) return null
        const center=left+(value-firstYear+.5)/(lastYear-firstYear+1)*plotWidth
        return {year:value,rightHalf:center>box.width/2,x:center,top,height:box.height-top-bottom}
      }
    }).catch(reason=>{if (!closed) setError(String(reason))})
    return () => {
      closed = true
      moveMarker.current = null
      hitYear.current=()=>null
      press.current=null
      setPreview(null)
      loaded?.purge(node)
    }
  }, [series,events,kind,birthYear,retirementYear,width])
  return <div className={'trace-frame'+(width<480?' trace-frame-compact':'')}
    onPointerLeave={e=>{if(e.pointerType!=='touch')show(null)}}>
    {error && <p role="alert">The chart could not render. Use the year selector to inspect the values.</p>}
    <div ref={host} onPointerMoveCapture={e=>{if(e.pointerType!=='touch')show(hitYear.current(e))}}
      onPointerDownCapture={e=>{
        const point=hitYear.current(e)
        if(e.button===0 && point)press.current={x:e.clientX,y:e.clientY,id:e.pointerId,point}
      }}
      onPointerCancelCapture={()=>{press.current=null;show(null)}}
      className={'plot health-plot health-plot-'+kind} role="img"
      aria-label={chartNames[kind]+' in '+unit+'. Use the year selector to inspect annual values.'}/>
    {preview && <>
      <i aria-hidden="true" className="trace-guide" style={{left:preview.x,top:preview.top,height:preview.height}}/>
      <YearCard point={preview} selected={year} unit={unit} birthYear={birthYear} series={series} events={events}/>
    </>}
  </div>
}
