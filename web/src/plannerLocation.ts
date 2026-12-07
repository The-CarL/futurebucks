import { useCallback, useEffect, useState } from 'react'
import type { Dollars } from './api'

export const sections = [
  ['overview','Overview'], ['cash','Cash flow'], ['goals','Goals & events'],
  ['scenarios','Scenarios'], ['experiments','Sensitivity & Monte Carlo'], ['progress','Actual progress'],
] as const

export type Section = typeof sections[number][0]
type ExperimentTab = 'sensitivity'|'stress'|'monte'
type Location = {
  section: Section; history: boolean; scenario: string; run: string|null; year: number|null
  basis: Dollars; scenarioTab: 'edit'|'compare'; experimentTab: ExperimentTab
}

function readRoute():Location {
  const query = new URLSearchParams(window.location.search)
  const filename = query.get('scenario')
  const source = query.get('source')==='sample'?'sample':'saved'
  const run=query.get('run')||null
  const year = query.get('year')
  const tool = query.get('tool')
  return {
    section: run?'overview':sections.find(([value])=>value===query.get('view'))?.[0]??'overview',
    history: query.get('page')==='history', scenario:filename?source+'/'+filename:'',
    run, year:year&&/^\d{4}$/.test(year)?Number(year):null,
    basis:query.get('basis')==='nominal'?'nominal':'real',
    scenarioTab:query.get('tab')==='compare'?'compare':'edit',
    experimentTab:tool==='stress'||tool==='monte'?tool:'sensitivity',
  }
}

export function usePlannerLocation() {
  const [route,setRoute]=useState(readRoute)
  useEffect(()=>{
    const restore=()=>setRoute(readRoute())
    window.addEventListener('popstate',restore)
    return ()=>window.removeEventListener('popstate',restore)
  },[])
  const go=useCallback((changes:Partial<Location>,mode:'push'|'replace'='push')=>{
    const previous=readRoute()
    const next={...previous,...changes}
    const url=new URL(window.location.href)
    if (previous.section!==next.section || previous.history!==next.history || previous.run!==next.run || previous.scenario!==next.scenario) url.hash=''
    const params=url.searchParams
    function put(key:string, value:string|null) {
      if(value)params.set(key,value)
      else params.delete(key)
    }
    const slash=next.scenario.indexOf('/')
    put('scenario',slash<0?null:next.scenario.slice(slash+1))
    put('source',next.scenario.startsWith('sample/')?'sample':null)
    put('page',next.history?'history':null)
    put('view',next.section==='overview'?null:next.section)
    put('year',next.year==null?null:String(next.year))
    put('run',next.run)
    put('basis',next.basis==='nominal'?'nominal':null)
    put('tool',next.section==='experiments' && next.experimentTab!=='sensitivity'?next.experimentTab:null)
    const compare=next.section==='scenarios' && next.scenarioTab==='compare'
    put('tab',compare?'compare':null)
    if(!compare || previous.scenario!==next.scenario) {
      for(const name of ['reference','alternative','analysis','pair'])params.delete(name)
    }
    if(url.href!==window.location.href) {
      if(mode==='replace')window.history.replaceState(null,'',url)
      else window.history.pushState(null,'',url)
    }
    setRoute(readRoute())
  },[])
  return [route,go] as const
}

export function clampedYear(value:number,start?:number|null,end?:number|null) {
  return Math.min(end??value,Math.max(start??value,value))
}
