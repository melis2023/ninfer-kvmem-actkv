import { inBrowser, onContentUpdated } from 'vitepress'
import DefaultTheme from 'vitepress/theme'
import './style.css'

// The router measures the heading before it scrolls. A closed catalog hides that heading.
function revealSection() {
  if (!location.hash) return
  const heading = document.getElementById(decodeURIComponent(location.hash.slice(1)))
  for (let section = heading?.closest('details'); section; section = section.parentElement.closest('details')) {
    section.open = true
  }
}

export default {
  extends: DefaultTheme,
  setup() {
    if (!inBrowser) return
    onContentUpdated(revealSection)
    window.addEventListener('hashchange', revealSection)
  }
}
