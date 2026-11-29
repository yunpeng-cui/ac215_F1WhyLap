// ESLint (flat config): catches bugs in the React code before it ships. Run with `npm run lint`.
// ESLint's recommended JS rules (undefined names, unused variables, unreachable code, ...) plus the
// two classic React hook rules. eslint-plugin-react-hooks v7's `recommended` preset also turns on
// the React Compiler rules (refs, set-state-in-effect, immutability, ...). This app does not use
// the React Compiler, and satisfying those rules means restructuring the replay/live pages, so
// they are left off for now - see docs/CI_CHANGELOG.md.
import js from '@eslint/js'
import globals from 'globals'
import reactHooks from 'eslint-plugin-react-hooks'
import reactRefresh from 'eslint-plugin-react-refresh'
import { defineConfig, globalIgnores } from 'eslint/config'

export default defineConfig([
  globalIgnores(['dist', 'e2e-results', 'playwright-report', 'test-results']),
  {
    files: ['**/*.{js,jsx}'],
    extends: [js.configs.recommended],
    plugins: { 'react-hooks': reactHooks, 'react-refresh': reactRefresh },
    languageOptions: {
      ecmaVersion: 'latest',
      sourceType: 'module',
      globals: globals.browser,
      parserOptions: { ecmaFeatures: { jsx: true } },
    },
    rules: {
      'react-hooks/rules-of-hooks': 'error', // hooks only at the top level of a component: a real bug if broken
      'react-hooks/exhaustive-deps': 'warn', // missing effect dependencies: worth a look, not always wrong
      // Dev-only: hot reload falls back to a full page reload when a file exports non-components.
      'react-refresh/only-export-components': ['warn', { allowConstantExport: true }],
    },
  },
  // Config files, the Playwright suite and unit tests run in Node, not the browser.
  {
    files: ['*.config.js', 'e2e/**/*.js', '**/*.test.js'],
    languageOptions: { globals: { ...globals.node, ...globals.browser } },
  },
])
