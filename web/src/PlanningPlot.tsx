import { useEffect, useRef, useState } from 'react'
import type { Data, Layout, PlotlyHTMLElement } from 'plotly.js'

export default function PlanningPlot({data, layout, label}: {
  data: Data[]; layout: Partial<Layout>; label: string
}) {
  const host = useRef<HTMLDivElement>(null)
  const [error,setError]=useState(false)
  useEffect(()=>{
    const node=host.current
    if (!node) return
    let closed=false
    let graph: PlotlyHTMLElement | undefined
    let library: typeof import('plotly.js-basic-dist-min') | undefined
    const observer=new ResizeObserver(()=>{
      if (graph && library && !closed) void library.Plots.resize(graph)
    })
    observer.observe(node)
    import('plotly.js-basic-dist-min').then(async plotly=>{
      if (closed) return
      library=plotly
      const result=await plotly.react(node,data,{
        autosize:true,paper_bgcolor:'transparent',plot_bgcolor:'transparent',
        font:{family:'DM Sans Variable, sans-serif',size:12,color:'#40574a'},
        margin:{l:59,r:16,t:12,b:34},showlegend:false,hovermode:'x unified',
        hoverlabel:{bgcolor:'#fffefa',bordercolor:'#748578',font:{color:'#213e30'}},...layout,
      },{displayModeBar:false, responsive:false})
      if (closed) return
      graph=result
      setError(false)
    }).catch(()=>{if(!closed)setError(true)})
    return ()=>{
      closed=true
      observer.disconnect()
      library?.purge(node)
    }
  },[data,layout])
  return <>{error && <p role="alert">Chart unavailable. The figures are listed below.</p>}
    <div className="planning-plot" role="img" aria-label={label} ref={host}/></>
}
