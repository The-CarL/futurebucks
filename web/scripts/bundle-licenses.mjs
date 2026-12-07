import { readFile, writeFile } from 'node:fs/promises'

const packages = [
  'react', 'react-dom', 'scheduler', 'plotly.js-basic-dist-min',
  '@fontsource-variable/dm-sans', '@fontsource/dm-serif-text',
]
const parts = await Promise.all(packages.map(async name => {
  const license = await readFile(new URL(`../node_modules/${name}/LICENSE`, import.meta.url), 'utf8')
  return `${name}\n\n${license.trim()}\n`
}))
await writeFile(new URL('../../src/futurebucks/web_dist/THIRD-PARTY-LICENSES.txt', import.meta.url), parts.join('\n'))
