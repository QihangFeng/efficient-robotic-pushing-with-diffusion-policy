import { StrictMode, useEffect, useState } from 'react'
import { createRoot } from 'react-dom/client'

import { AttemptPicker } from './AttemptPicker'
import { EvaluationResults } from './EvaluationResults'
import { Replay } from './Replay'
import type { PlaybackSettings } from './Replay'
import { featuredCases, loadReplay, replayIndex, replayKey, replayLabel } from './replay-data'
import type { ReplayCase, ReplaySummary } from './replay-data'
import './styles.css'

type ReplayLoad = {
  selected: ReplaySummary
  replay: ReplayCase | null
  failed: boolean
  requestId: number
}

function App() {
  const [{ selected, replay, failed, requestId }, setLoad] = useState<ReplayLoad>({
    selected: featuredCases[0],
    replay: null,
    failed: false,
    requestId: 0,
  })
  const [settings, setSettings] = useState<PlaybackSettings>({ speed: 1, stepSize: 1 })
  const key = replayKey(selected)
  const displayedKey = replay ? replayKey(replay) : null
  const pending = displayedKey !== key

  useEffect(() => {
    if (!pending) return
    const request = new AbortController()
    loadReplay(key, request.signal).then(
      (result) => {
        if (request.signal.aborted) return
        setLoad((current) => current.requestId === requestId ? { ...current, replay: result } : current)
      },
      () => {
        if (request.signal.aborted) return
        setLoad((current) => current.requestId === requestId ? { ...current, failed: true } : current)
      },
    )
    return () => request.abort()
  }, [key, requestId, pending])

  function selectAttempt(attempt: ReplaySummary) {
    setLoad((current) => {
      if (attempt === current.selected && !current.failed) return current
      return { ...current, selected: attempt, failed: false, requestId: current.requestId + 1 }
    })
  }

  return (
    <main className="page">
      <div className="intro">
        <header className="page-header">
          <h1>PushT experiment replay</h1>
          <p>Compare the original baseline and the fine-tuned adaptive method across 80 matched attempts.</p>
          <a className="replay-link" href="./replay.html">Local replay</a>
        </header>

        <AttemptPicker selected={selected} onSelect={selectAttempt} />
      </div>

      <div className="replay-stage">
        {replay && (
          <div inert={pending}>
            <Replay
              key={displayedKey}
              arena={replayIndex.arena}
              runs={[
                { color: 'baseline', label: 'Original fixed-eight', shortLabel: 'Original', attempt: replay.baseline },
                { color: 'adaptive', label: 'Fine-tuned adaptive', shortLabel: 'Adaptive', attempt: replay.adaptive },
              ]}
              settings={settings}
              onSettingsChange={setSettings}
              suspended={pending}
            />
          </div>
        )}
        {pending && (!replay || failed) && (
          <div className={replay ? 'replay-status replay-status-overlay' : 'replay-status'} role="status">
            <p>{failed ? `Couldn’t load ${replayLabel(selected)}.` : `Loading ${replayLabel(selected)}…`}</p>
            {failed && <button type="button" onClick={() => selectAttempt(selected)}>Retry</button>}
          </div>
        )}
      </div>
      <EvaluationResults />
    </main>
  )
}

createRoot(document.getElementById('root')!).render(
  <StrictMode>
    <App />
  </StrictMode>,
)
