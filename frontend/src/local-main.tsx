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
      <div className="attempt-buttons replay-export">
        <button type="button" onClick={replay.save}>Export replay</button>
      </div>
      <Replay arena={arena as Arena} runs={[replay.series]} settings={settings} onSettingsChange={onSettingsChange} />
    </div>
  )
}

function App() {
  const folderInput = useRef<HTMLInputElement>(null)
  const fileInput = useRef<HTMLInputElement>(null)
  const request = useRef(0)
  const [{ attempts, importId }, setImport] = useState({ attempts: [] as ImportedAttempt[], importId: 0 })
  const [selected, setSelected] = useState(0)
  const [error, setError] = useState('')
  const [settings, setSettings] = useState<PlaybackSettings>({ speed: 1, stepSize: 1 })
  const attempt = attempts[selected]

  async function open(input: HTMLInputElement) {
    const files = Array.from(input.files ?? [])
    input.value = ''
    if (!files.length) return
    const importId = ++request.current
    setError('')
    try {
      const result = await importAttempts(files)
      if (importId !== request.current) return
      setSelected(0)
      setImport({ attempts: result, importId })
    } catch (failure) {
      if (importId === request.current) setError(errorMessage(failure))
    }
  }

  return (
    <main className="page">
      <div className="intro">
        <header className="page-header">
          <h1>Local PushT replay</h1>
          <p>Browse saved attempts and replay them in your browser.</p>
        </header>
        <div className="case-picker" role="group" aria-label="Import options">
          <button type="button" onClick={() => folderInput.current?.click()}><strong>Import from local</strong></button>
          <button type="button" onClick={() => fileInput.current?.click()}><strong>Open files</strong></button>
          <input type="file" ref={folderInput} hidden webkitdirectory="" onChange={(event) => void open(event.currentTarget)} />
          <input type="file" ref={fileInput} hidden multiple accept=".json,.gz" onChange={(event) => void open(event.currentTarget)} />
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
        : <div className="replay-status"><p>Choose an evaluation folder such as <code>results/example/</code>, an attempt JSON and its trace, or an exported replay.</p></div>}
    </main>
  )
}

createRoot(document.getElementById('root')!).render(<StrictMode><App /></StrictMode>)
