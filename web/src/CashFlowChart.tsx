import {useMemo, useRef, useState, type KeyboardEvent, type PointerEvent} from 'react'
import type {Data, Layout} from 'plotly.js'
import {dollars, type Dollars} from './api'
import {categories, cashFlowTotals, type CashYear} from './cashFlowSeries'
import PlanningPlot from './PlanningPlot'

type Props={rows:CashYear[]; year:number; onYear:(year:number)=>void; basis:Dollars; units:string; spendingOnly:boolean}
const margin={l:56,r:14,t:22,b:32,autoexpand:false}
const surfaceStyle={top:margin.t,bottom:margin.b,left:margin.l,right:margin.r}
const visibleAmount=(amount:number|null)=>amount!==null && Math.abs(amount)>=0.5

export default function CashFlowChart({rows,year,onYear,basis,units,spendingOnly}:Props) {
  const [hover,setHover]=useState<number|null>(null)
  const startTouch=useRef<{x:number;y:number}|null>(null)
  const first=rows[0].year, last=rows[rows.length-1].year
  const layers=useMemo(()=>{
    const years=rows.map(row=>({amounts:cashFlowTotals(row),divisor:basis==='real'?row.price_index:1}))
    return categories.filter(category=>!spendingOnly || category.spending).map(category=>({
      ...category,values:years.map(({amounts,divisor})=>divisor && divisor>0 ? amounts[category.key]*(spendingOnly?-1:1)/divisor:null),
    })).filter(category=>category.values.some(amount=>amount!==null && amount!==0))
  },[rows,basis,spendingOnly])
  const data=useMemo<Data[]>(()=>layers.map(layer=>({type:'bar',x:rows.map(r=>r.year),y:layer.values,
    name:layer.label,marker:{color:layer.color},hoverinfo:'skip'})),[layers,rows])
  const layout=useMemo<Partial<Layout>>(()=>({
    margin,barmode:'relative',bargap:.15,hovermode:false,dragmode:false,
    xaxis:{range:[first-.5,last+.5],tickformat:'d',fixedrange:true,showgrid:false,dtick:last-first<=3?1:undefined},
    yaxis:{tickformat:'$~s',fixedrange:true,gridcolor:'#dbe2d8',zerolinecolor:'#455e50'},
  }),[first,last])
  const previewing=hover!==null && hover!==year && rows.some(row=>row.year===hover)
  const shown=previewing?hover:year
  const index=rows.findIndex(row=>row.year===shown)
  const entries=layers.filter(layer=>visibleAmount(layer.values[index]))
  const yearAt=(event:PointerEvent<HTMLDivElement>)=>{
    const rect=event.currentTarget.getBoundingClientRect()
    const column=Math.floor((event.clientX-rect.left)/rect.width*rows.length)
    return rows[Math.max(0,Math.min(rows.length-1,column))].year
  }
  function choose(value:number){setHover(null);onYear(value)}
  function key(event:KeyboardEvent<HTMLDivElement>) {
    const index=rows.findIndex(row=>row.year===year)
    const next={ArrowLeft:index-1,ArrowDown:index-1,ArrowRight:index+1,ArrowUp:index+1,Home:0,End:rows.length-1}[event.key]
    if(event.key==='Escape'){setHover(null);return}
    if(next===undefined)return
    event.preventDefault()
    choose(rows[Math.max(0,Math.min(rows.length-1,next))].year)
  }
  function pointerUp(event:PointerEvent<HTMLDivElement>) {
    if(!event.isPrimary || event.button!==0)return
    const start=startTouch.current
    startTouch.current=null
    if(!start || Math.hypot(event.clientX-start.x,event.clientY-start.y)>8)return
    choose(yearAt(event))
  }
  const position=(value:number)=>(value-first+.5)/(last-first+1)*100+'%'
  if(!layers.length)return <p className="notice">No {spendingOnly?'spending':'cash flows'} to plot in this period in {units}.</p>
  return <div className="cash-chart">
    <div className="cash-chart-main">
      <p className="axis-unit">{spendingOnly?'Annual spending':'Annual cash flow'} · {units}</p>
      <div className="cash-plot-wrap">
        <PlanningPlot data={data} layout={layout} label={'Annual cash flow in '+units}/>
        <div className="cash-year-surface" style={surfaceStyle} role="slider" tabIndex={0} aria-label="Cash flow chart year"
          aria-valuenow={year} aria-valuemin={first} aria-valuemax={last} aria-valuetext={'Selected year '+year}
          aria-describedby="cash-chart-directions" onKeyDown={key} onBlur={()=>setHover(null)}
          onPointerMove={event=>{if(event.pointerType==='mouse' && !event.buttons)setHover(yearAt(event))}}
          onPointerDown={event=>{if(event.isPrimary)startTouch.current={x:event.clientX,y:event.clientY}}}
          onPointerUp={pointerUp} onPointerCancel={()=>{startTouch.current=null;setHover(null)}} onPointerLeave={()=>{startTouch.current=null;setHover(null)}}>
          <span className="cash-selected-line" aria-hidden="true" style={{left:position(year)}}><span>{year}</span></span>
          {previewing && <span className="cash-preview-column" style={{left:position(shown),width:100/rows.length+'%'}}/>}
        </div>
      </div>
      <div className="cash-legend">{layers.map(layer=><span key={layer.key}><i style={{backgroundColor:layer.color}}/>{layer.label}</span>)}</div>
    </div>
    <section className="cash-chart-details" aria-label="Cash flow chart details">
      <div className="cash-chart-year"><h3>{previewing?'Preview':'Selected'} · {shown}</h3>
        <div className="cash-year-step"><button type="button" aria-label="Previous cash-flow year" disabled={year<=first} onClick={()=>choose(year-1)}>‹</button>
          <button type="button" aria-label="Next cash-flow year" disabled={year>=last} onClick={()=>choose(year+1)}>›</button></div>
      </div>
      <p className="cash-chart-unit">{units}</p>
      {entries.length>0 ? <dl>{entries.map(layer=><div key={layer.key}>
        <dt><i style={{backgroundColor:layer.color}}/>{layer.label}</dt><dd>{dollars.format(layer.values[index]!)}</dd>
      </div>)}</dl> : <p className="hint">{basis==='real' && !rows[index]?.price_index?'Inflation-adjusted values unavailable.':'No amounts round to a dollar.'}</p>}
      <p id="cash-chart-directions" className="cash-chart-tip">{previewing?'Year details below stay on '+year+' until you select another year.':'Select a bar to inspect that year. With the chart focused, use the arrow keys to change years.'}</p>
    </section>
  </div>
}
