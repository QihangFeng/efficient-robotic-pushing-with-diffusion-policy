import { StrictMode, useEffect, useState } from 'react'
import { createRoot } from 'react-dom/client'

import { AttemptPicker } from './AttemptPicker'
import { EvaluationResults } from './EvaluationResults'
import { Replay } from './Replay'
import type { PlaybackSettings } from './Replay'
import { featuredCases, loadReplay, replayIndex, replayKey, replayLabel } from './replay-data'
import type { ReplayCase, ReplaySummary } from './replay-data'
import './styles.css'

function RecordedReplay({ selected, settings, onSettingsChange }: {
  selected: ReplaySummary
  settings: PlaybackSettings
  onSettingsChange: (settings: PlaybackSettings) => void
}) {
  const [replay, setReplay] = useState<ReplayCase | 'failed' | null>(null)
  const [retry, setRetry] = useState(0)
  const key = replayKey(selected)

  useEffect(() => {
    const request = new AbortController()
    loadReplay(key, request.signal).then(
      (result) => { if (!request.signal.aborted) setReplay(result) },
      () => { if (!request.signal.aborted) setReplay('failed') },
    )
    return () => request.abort()
  }, [key, retry])

  if (replay && replay !== 'failed') {
    return <Replay arena={replayIndex.arena} replay={replay} settings={settings} onSettingsChange={onSettingsChange} />
  }

  return (
    <div className="replay-status" role="status">
      {replay === 'failed' ? (
        <>
          <p>Couldn’t load {replayLabel(selected)}.</p>
          <button type="button" onClick={() => {
            setReplay(null)
            setRetry((count) => count + 1)
          }}>Retry</button>
        </>
      ) : <p>Loading {replayLabel(selected)}…</p>}
    </div>
  )
}

function App() {
  const [selected, setSelected] = useState(featuredCases[0])
  const [settings, setSettings] = useState<PlaybackSettings>({ speed: 1, stepSize: 1 })

  return (
    <main className="page">
      <div className="intro">
        <header className="page-header">
          <h1>PushT experiment replay</h1>
          <p>Watch two recorded runs push the same T-shaped block toward its target.</p>
        </header>

        <AttemptPicker selected={selected} onSelect={setSelected} />
      </div>

      <RecordedReplay key={replayKey(selected)} selected={selected} settings={settings} onSettingsChange={setSettings} />
      <EvaluationResults />
    </main>
  )
}

createRoot(document.getElementById('root')!).render(
  <StrictMode>
    <App />
  </StrictMode>,
)
