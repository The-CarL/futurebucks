import assert from 'node:assert/strict'

export async function checkExperimentFlows(page, base) {
  const viewport = page.viewportSize()
  try {
    await page.setViewportSize({width:320, height:712})
    await page.goto(base+'/?source=sample&scenario=starter_household.yaml&view=experiments')
    await page.getByRole('button',{name:'Rank assumptions'}).click()
    const ranked = page.getByRole('region',{name:'Sensitivity rankings'})
    await ranked.waitFor()
    const highVisible = await ranked.evaluate(region=>{
      const high = region.querySelector('tbody tr').lastElementChild.getBoundingClientRect()
      return high.width>0 && high.right<=region.getBoundingClientRect().right+1
    })
    assert.ok(highVisible,'Both sensitivity outcomes should be readable together on a phone.')
    await page.getByLabel('Analysis type').selectOption('grid')
    await page.getByRole('button',{name:'Calculate grid'}).click()
    const grid = page.getByRole('region',{name:'Two-assumption sensitivity grid'})
    await grid.waitFor()
    const visibleResults = await grid.evaluate(region=>{
      const box = region.getBoundingClientRect()
      return [...region.querySelector('tbody tr').cells].slice(1).filter(cell=>{
        const rect = cell.getBoundingClientRect()
        return rect.left>=box.left && rect.right<=box.right
      }).length
    })
    assert.ok(visibleResults>=1,'The mobile grid should show numeric results before scrolling.')
    const baselineCell = await grid.getByRole('cell').first().innerText()

    await page.getByRole('button',{name:'Market stress',exact:true}).click()
    await page.getByRole('button',{name:'Run stress test'}).click()
    const stressYear = page.getByLabel('Stress test year')
    await stressYear.waitFor()
    const year = await stressYear.locator('option').last().innerText()
    await stressYear.selectOption(year)

    await page.getByRole('button',{name:'Monte Carlo',exact:true}).click()
    await page.getByRole('combobox',{name:'Analysis',exact:true}).selectOption('asset_return')
    await page.getByLabel('Paths per case').fill('10')
    await page.getByLabel('Random seed').fill('31')
    await page.getByLabel('Alternative annual return').fill('2')
    await page.getByRole('button',{name:'Sensitivity',exact:true}).click()
    assert.equal(await page.getByLabel('Analysis type').inputValue(),'grid')
    assert.equal(await grid.getByRole('cell').first().innerText(),baselineCell)
    await page.getByRole('button',{name:'Market stress',exact:true}).click()
    assert.equal(await stressYear.inputValue(),year)
    await page.getByRole('button',{name:'Monte Carlo',exact:true}).click()
    assert.equal(await page.getByRole('combobox',{name:'Analysis',exact:true}).inputValue(),'asset_return')
    assert.equal(await page.getByLabel('Alternative annual return').inputValue(),'2')
    assert.equal(await page.getByLabel('Paths per case').inputValue(),'10')
    assert.equal(await page.getByLabel('Random seed').inputValue(),'31')
  } finally {
    if(viewport) await page.setViewportSize(viewport)
  }
}
