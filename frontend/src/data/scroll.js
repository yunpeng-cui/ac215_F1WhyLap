/**
 * Bring the end of a log into view by scrolling the log, never the page.
 *
 * `scrollIntoView` scrolls every scrollable ancestor up to and including the window. On the live
 * page that meant each new commentary line pulled the whole page back up to the commentary, away
 * from whatever the viewer had scrolled down to read. This walks up to the nearest box that
 * scrolls on its own and moves only that; if there is none, it does nothing.
 */
export function scrollToEnd(node) {
  const root = document.scrollingElement || document.documentElement
  for (let el = node?.parentElement; el && el !== document.body && el !== root; el = el.parentElement) {
    const { overflowY } = getComputedStyle(el)
    if ((overflowY === 'auto' || overflowY === 'scroll') && el.scrollHeight > el.clientHeight) {
      el.scrollTo({ top: el.scrollHeight, behavior: 'smooth' })
      return
    }
  }
}
