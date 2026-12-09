import { StrictMode, useEffect, useRef, useState } from 'react'
import { createRoot } from 'react-dom/client'

import arena from './arena.json'
import { Replay } from './Replay'
import type { PlaybackSettings } from './Replay'
import { importAttempts } from './local-replay'
import type { ImportedAttempt } from './local-replay'
import type { Arena } from './replay-data'
import './styles.css'

function errorMessage(error: unknown) {
  return error instanceof Error ? error.message : 'Could not load the replay.'
}

function SelectedReplay({ attempt, settings, onSettingsChange }: {
  attempt: ImportedAttempt
  settings: PlaybackSettings
  onSettingsChange: (settings: PlaybackSettings) => void
}) {
  const [replay, setReplay] = useState<Awaited<ReturnType<ImportedAttempt['load']>>>()
  const [error, setError] = useState('')

  useEffect(() => {
    let active = true
    attempt.load().then(
      (result) => { if (active) setReplay(result) },
      (failure) => { if (active) setError(errorMessage(failure)) },
    )
    return () => { active = false }
  }, [attempt])

  if (error) return <div className="replay-status" role="alert"><p>{error}</p></div>
  if (!replay) return <div className="replay-status" role="status"><p>Loading {attempt.label}…</p></div>
  return (
    <div className="replay-stage">
      <Replay arena={arena as Arena} runs={[replay]} settings={settings} onSettingsChange={onSettingsChange} />
    </div>
  )
}

function App() {
  const folderInput = useRef<HTMLInputElement>(null)
  const [{ attempts, importId }, setImport] = useState({ attempts: [] as ImportedAttempt[], importId: 0 })
  const [selected, setSelected] = useState(0)
  const [error, setError] = useState('')
  const [settings, setSettings] = useState<PlaybackSettings>({ speed: 1, stepSize: 1 })
  const attempt = attempts[selected]

  function open(input: HTMLInputElement) {
    const files = Array.from(input.files ?? [])
    input.value = ''
    if (!files.length) return
    setError('')
    try {
      const result = importAttempts(files)
      setSelected(0)
      setImport((previous) => ({ attempts: result, importId: previous.importId + 1 }))
    } catch (failure) {
      setError(errorMessage(failure))
    }
  }

  return (
    <main className="page">
      <div className="intro">
        <header className="page-header">
          <h1>Local PushT replay</h1>
          <p>Browse saved attempts and replay them in your browser.</p>
        </header>
        <div className="case-picker">
          <button type="button" onClick={() => folderInput.current?.click()}><strong>Import from local</strong></button>
          <input type="file" ref={folderInput} hidden webkitdirectory="" onChange={(event) => open(event.currentTarget)} />
        </div>
        {error && <p className="replay-import-error" role="alert">{error}</p>}
        {attempt && (
          <section className="attempt-browser local-attempt-browser" aria-label="Browse saved attempts">
            <label className="attempt-select">
              <span>Attempt</span>
              <select value={selected} onChange={(event) => setSelected(event.currentTarget.selectedIndex)}>
                {attempts.map(({ id, label }, index) => <option key={id} value={index}>{label}</option>)}
              </select>
            </label>
            <div className="attempt-navigation">
              <span className="attempt-position" aria-live="polite">{selected + 1} of {attempts.length}</span>
              <div className="attempt-buttons">
                <button type="button" disabled={selected === 0} onClick={() => setSelected(selected - 1)}>Previous</button>
                <button type="button" disabled={selected === attempts.length - 1} onClick={() => setSelected(selected + 1)}>Next</button>
              </div>
            </div>
          </section>
        )}
      </div>
      {attempt
        ? <SelectedReplay key={`${importId}:${attempt.id}`} attempt={attempt} settings={settings} onSettingsChange={setSettings} />
        : <div className="replay-status"><p>Choose an evaluation folder such as <code>results/example/</code>.</p></div>}
    </main>
  )
}

createRoot(document.getElementById('root')!).render(<StrictMode><App /></StrictMode>)
