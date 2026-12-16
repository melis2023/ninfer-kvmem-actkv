import { execFileSync } from 'node:child_process'
import { copyFileSync, mkdirSync, readFileSync, rmSync, statSync, writeFileSync } from 'node:fs'
import { dirname } from 'node:path'

// Keep the repository layout so relative links also work in GitHub's Markdown viewer.
function copy(source, destination) {
  const target = `.content/${destination}`
  mkdirSync(dirname(target), { recursive: true })
  copyFileSync(`../${source}`, target)
}

rmSync('.content', { recursive: true, force: true })
const files = execFileSync('git', [
  'ls-files', '-z', '--cached', '--others', '--exclude-standard', '--',
  'README.md', 'CONTRIBUTING.md', 'CONTRIBUTORS.md',
  ...['bench', 'docs', 'eval', 'examples', 'kernel', 'scripts', 'tests', 'tools']
    .map(dir => `${dir}/*.md`),
  'docs/assets/*.svg'
], { cwd: '..', encoding: 'utf8' })

for (const file of files.split('\0')) {
  if (!file || !statSync(`../${file}`, { throwIfNoEntry: false })?.isFile()) continue
  copy(file, file.replace(/\bREADME\.md$/, 'index.md'))
}
// Keep one entry per date in Git. Give the web edition a navigable timeline.
const changelog = readFileSync('../CHANGELOG', 'utf8')
const intro = readFileSync('../README.md', 'utf8').split("## What's New\n")[1]?.split('\n## ')[0] || ''
const dates = Array.from(changelog.matchAll(/^- \*\*(\d{4}-\d{2}-\d{2}):\*\* /gm), match => match[1])
const highlights = Array.from(intro.matchAll(/^- \*\*(\d{4}-\d{2}-\d{2})\*\* /gm), match => match[1])
if (!dates.length || dates.some((date, index) => index > 0 && date >= dates[index - 1])) {
  throw new Error('Keep one CHANGELOG entry per date in descending order.')
}
if (highlights.join() !== dates.slice(0, 10).join() || !intro.includes('[Full changelog](./CHANGELOG)')) {
  throw new Error("Update What's New in README.md with the ten latest CHANGELOG dates and a link to the full file.")
}
let month
const timeline = changelog.replace(/^- \*\*(\d{4}-\d{2})-(\d{2}):\*\* (.+)$/gm, (_, yearMonth, day, entry) => {
  const section = month === yearMonth ? '' : '\n## ' + yearMonth + '\n'
  month = yearMonth
  return section + '\n### ' + yearMonth + '-' + day + '\n\n' + entry + '\n'
})
writeFileSync('.content/changelog.md', timeline)
copy('docs/config-calculator.html', 'public/docs/config-calculator.html')
copy('site/logo.svg', 'public/logo.svg')
