// Pre-race model names and the picker's options. Which models exist, and which is the default,
// comes from GET /api/models?task=preRace (the published artifact), never from this file.

// Non-advanced view: only the recommended model and the simplest one, in plain words
export function preRaceModelLabel(model, advanced) {
  if (!model) return ''
  if (advanced) return `${model.name}${model.default ? ' · default' : ''}`
  if (model.default) return 'Recommended'
  return model.id === 'original' ? 'Simple' : model.name
}

export function visiblePreRaceModels(models, advanced, selected) {
  if (advanced) return models
  return models.filter((model) => model.default || model.id === 'original' || model.id === selected)
}

export function PreRaceModelOptions({ models, advanced, selected }) {
  if (!models.length) return <option value="">Loading models…</option>
  return visiblePreRaceModels(models, advanced, selected).map((model) => (
    <option key={model.id} value={model.id}>{preRaceModelLabel(model, advanced)}</option>
  ))
}
