# F1 WhyLap: frontend wireframe

Clickable wireframe for the AC215 project (pre race predictions, lap by lap updates, AI explanations, historical replay).
**All data is mock data generated in the browser.** No model, backend or LLM is connected yet.

## Run it

```bash
cd frontend
npm install
npm run dev        # opens http://localhost:5173
```

Requires Node 20.19+ (Vite 8). `npm run build` makes a static bundle in `dist/`.

## Interfaces

* Interface 1: Overview page to pick a race and see the pre race favourites.
* Interface 2: Pre race forecast of win, podium and finish odds for every driver.
* Interface 3: Race replay that updates predictions lap by lap with timing, tyres and race events.
* Interface 4: Chatbot interface that explains why predictions change.
* Interface 5: Evaluation dashboard for prediction accuracy and explanation trust.
* Interface 6: Data page showing sources and the pipeline.

## How the mock works

* `src/data/mock.js` simulates each race lap by lap (tyre wear, pit stops, Safety Car bunching, rain, hard to pass circuits) and runs a small Monte Carlo "model" on each lap using only the state up to that lap.
* Per lap attributions are an exact counterfactual split of each driver's win probability change (rivals, lap time, pit loss, stops remaining, tyre wear), so the bars always add up to the real change. This mimics what SHAP output from the real model will look like.
* `src/data/chat.js` templates chatbot answers from the same mock state. Swap it for a call to `POST /api/explain` later.

## Wiring to the real backend

Replace the imports from `src/data/mock.js` with fetches to the endpoints listed on the Data page (`/api/races`, `/api/races/{id}/laps/{lap}/predictions`, `/api/races/{id}/laps/{lap}/attributions`, `/api/explain`). Look for `TODO:` boxes in the UI for the spots that need real data.

## Structure

```
frontend/
  index.html
  vite.config.js
  src/
    App.jsx            layout, nav, shared state (race, lap, driver, mode)
    styles.css
    components/        ui.jsx, ProbChart.jsx, ChatPanel.jsx
    pages/             Overview, PreRace, Replay, AskAI, Evaluation, DataPage
    data/              mock.js (simulator + mock metrics), chat.js (LLM placeholder)
```
