import { beforeEach, describe, expect, it } from 'vitest'
import { applyTheme, otherTheme, readTheme, saveTheme } from './theme.js'

beforeEach(() => {
  localStorage.clear()
  delete document.documentElement.dataset.theme
  document.head.innerHTML = '<meta name="theme-color" content="#0c0d0f" />'
})

describe('the saved theme', () => {
  it('is dark when nothing was saved', () => {
    expect(readTheme()).toBe('dark')
  })

  it('comes back as it was saved', () => {
    saveTheme('light')
    expect(readTheme()).toBe('light')
    saveTheme('dark')
    expect(readTheme()).toBe('dark')
  })

  it('falls back to dark for a value it does not know', () => {
    // Storage is shared with whatever else ran on this origin, and an old build may have
    // written something else: the page must never end up with a theme it has no colours for.
    localStorage.setItem('whylap-theme', 'solarized')
    expect(readTheme()).toBe('dark')
  })
})

describe('applying a theme', () => {
  it('marks <html>, which is what the stylesheet keys the light palette on', () => {
    applyTheme('light')
    expect(document.documentElement.dataset.theme).toBe('light')
    applyTheme('dark')
    expect(document.documentElement.dataset.theme).toBe('dark')
  })

  it('moves the browser chrome colour with the page background', () => {
    const meta = document.querySelector('meta[name="theme-color"]')
    applyTheme('light')
    expect(meta.getAttribute('content')).toBe('#f5f4ef')
    applyTheme('dark')
    expect(meta.getAttribute('content')).toBe('#0c0d0f')
  })

  it('does not need the meta tag to be there', () => {
    document.head.innerHTML = ''
    expect(() => applyTheme('light')).not.toThrow()
  })
})

it('the other theme of dark is light, and back', () => {
  expect(otherTheme('dark')).toBe('light')
  expect(otherTheme('light')).toBe('dark')
})
