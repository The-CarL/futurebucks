import assert from 'node:assert/strict'

// The synthetic household spans 2026–2032, with tuition and retirement both starting in 2028.
export async function checkWealthInteractions(page) {
  const chart = page.locator('.health-plot-wealth')
  const frame = chart.locator('..')
  const card = frame.getByRole('tooltip')
  const plot = chart.locator('.nsewdrag')
  const yearControl = page.locator('.year-readout select')
  await plot.waitFor()
  await chart.scrollIntoViewIfNeeded()

  async function preview(year) {
    const box = await plot.boundingBox()
    const x = box.x + box.width * (year - 2025.5) / 7
    const y = box.y + box.height * 0.15
    await page.mouse.move(x, y)
    await card.getByText(String(year), {exact:true}).waitFor()
    return {x,y}
  }

  const prior = await yearControl.inputValue()
  const point = await preview(2027)
  assert.equal(await card.getByText(/College begins/i).count(), 0)
  assert.equal(await yearControl.inputValue(), prior)
  await page.mouse.click(point.x, point.y)
  await page.waitForURL(url=>url.searchParams.get('year')==='2027')

  await preview(2028)
  await card.getByText(/College begins/i).waitFor()
  const withinFrame = await card.evaluate(node=>{
    const cardBounds = node.getBoundingClientRect()
    const frameBounds = node.parentElement.getBoundingClientRect()
    return cardBounds.left >= frameBounds.left && cardBounds.right <= frameBounds.right + 1 &&
      node.scrollWidth <= node.clientWidth
  })
  assert.equal(withinFrame,true)
  await page.keyboard.press('Escape')
  await card.waitFor({state:'hidden'})

  await chart.locator('.annotation').filter({hasText:/retirement at 58/i}).click()
  await page.waitForURL(url=>url.searchParams.get('year')==='2028')
  await page.mouse.move(1,1)
  await card.waitFor({state:'hidden'})
}
