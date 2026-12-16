import { readFileSync, readdirSync } from 'node:fs'
import { join, sep } from 'node:path'
import { parse } from 'parse5'

// VitePress checks page links. Check the rendered URLs too, including fragments,
// the standalone calculator and references in the theme under the Pages base path.
export function checkLinks({ outDir, site: { base } }) {
  const root = new URL(base, 'https://docs.local')
  const files = new Set(readdirSync(outDir, { recursive: true }).map(path => path.split(sep).join('/')))
  const published = new URL(base, 'https://iamwavecut.github.io')
  const pages = new Map()
  const links = []

  for (const file of files) {
    if (!file.endsWith('.html')) continue
    const ids = new Set()
    pages.set(file, ids)
    function visit(node) {
      for (const { name, value } of node.attrs || []) {
        if (name === 'id') ids.add(value)
        if (name === 'href' || name === 'src') {
          const url = new URL(value, new URL(file, root))
          if (url.href.startsWith(published.href)) {
            url.host = root.host
          }
          if (url.origin === root.origin) links.push({ file, value, url })
        }
      }
      node.childNodes?.forEach(visit)
    }
    visit(parse(readFileSync(join(outDir, file), 'utf8')))
  }

  // These links also ship outside the book, including in the native packages.
  const sources = ['AGENTS.md', '.github/pull_request_template.md', 'build_merge.bat',
    ...readdirSync('../configs').filter(file => file.endsWith('.ini')).map(file => 'configs/' + file),
    ...readdirSync('../scripts').filter(file => /\.(bat|sh|txt)$/.test(file)).map(file => 'scripts/' + file)]
  for (const file of sources) {
    const text = readFileSync('../' + file, 'utf8')
    for (const [value] of text.matchAll(/https:\/\/iamwavecut\.github\.io\/ninfer-all\/[\w./#-]*/g)) {
      const url = new URL(value.replace(/\.$/, ''))
      url.host = root.host
      links.push({ file, value, url })
    }
  }

  const errors = new Set()
  const reachable = new Set(['index.html'])
  const targets = new Map()
  for (const name of pages.keys()) targets.set(name, [])

  for (const { file, value, url } of links) {
    let path = decodeURIComponent(url.pathname.slice(root.pathname.length))
    if (url.pathname.endsWith('/')) path += 'index.html'
    const id = decodeURIComponent(url.hash.slice(1))
    if (pages.has(path)) targets.get(file)?.push(path)
    if (!url.pathname.startsWith(root.pathname) || !files.has(path) ||
        (id && pages.has(path) && !pages.get(path).has(id))) {
      errors.add(`${file} -> ${value}`)
    }
  }
  // A page must be reachable through the rendered book, even with search disabled.
  for (const page of reachable) {
    for (const link of targets.get(page)) reachable.add(link)
  }
  for (const page of pages.keys()) {
    if (page !== '404.html' && !reachable.has(page)) errors.add('Unreachable page: ' + page)
  }
  if (errors.size) throw new Error(`Broken site links:\n${[...errors].join('\n')}`)
  console.log(`Checked ${links.length} internal links and assets on ${pages.size} HTML pages.`)
}
