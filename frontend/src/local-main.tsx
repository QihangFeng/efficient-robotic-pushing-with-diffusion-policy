import { StrictMode, useEffect, useRef, useState } from 'react'
import { createRoot } from 'react-dom/client'

import arena from './arena.json'
import { Replay } from './Replay'
import type { PlaybackSettings } from './Replay'
import { importReplayGroups } from './local-replay'
import type { ImportedReplayGroup } from './local-replay'
import type { Arena, ReplaySeries } from './replay-data'
import './styles.css'

function errorMessage(error: unknown) {
  return error instanceof Error ? error.message : 'Could not load the replay.'
}

type ReplayLoad = {
  groups: ImportedReplayGroup[]
  selected: number
  displayed: { group: ImportedReplayGroup; runs: ReplaySeries[]; requestId: number } | null
  failure: string
  requestId: number
}

function App() {
  const folderInput = useRef<HTMLInputElement>(null)
  const [{ groups, selected, displayed, failure, requestId }, setLoad] = useState<ReplayLoad>({
    groups: [], selected: 0, displayed: null, failure: '', requestId: 0,
  })
  const [importError, setImportError] = useState('')
  const [settings, setSettings] = useState<PlaybackSettings>({ speed: 1, stepSize: 1 })
  const group = groups[selected]
  const pending = group !== undefined && displayed?.group !== group

  useEffect(() => {
    if (!group || !pending) return
    let active = true
    group.load().then(
      (runs) => {
        if (active) setLoad((current) => current.requestId === requestId
          ? { ...current, displayed: { group, runs, requestId } } : current)
      },
      (error) => {
        if (active) setLoad((current) => current.requestId === requestId
          ? { ...current, failure: errorMessage(error) } : current)
      },
    )
    return () => { active = false }
  }, [group, pending, requestId])

  function selectGroup(index: number) {
    setLoad((current) => current.selected === index && !current.failure ? current
      : { ...current, selected: index, failure: '', requestId: current.requestId + 1 })
  }

  function open(input: HTMLInputElement) {
    const files = Array.from(input.files ?? [])
    input.value = ''
    if (!files.length) return
    setImportError('')
    try {
      const result = importReplayGroups(files)
      setLoad((current) => ({
        ...current, groups: result, selected: 0, failure: '', requestId: current.requestId + 1,
      }))
    } catch (error) {
      setImportError(errorMessage(error))
    }
  }

  return (
    <main className="page local-replay">
      <div className="intro">
        <header className="page-header">
          <h1>Local PushT replay</h1>
          <p>Browse saved attempts and replay them in your browser.</p>
        </header>
        <div className="case-picker">
          <button type="button" onClick={() => folderInput.current?.click()}><strong>Import from local</strong></button>
          <input type="file" ref={folderInput} hidden webkitdirectory="" onChange={(event) => open(event.currentTarget)} />
        </div>
        {importError && <p className="replay-import-error" role="alert">{importError}</p>}
        {group && (
          <section className="attempt-browser local-attempt-browser" aria-label="Browse saved replays">
            <label className="attempt-select">
              <span>Scene and draw</span>
              <select value={selected} onChange={(event) => selectGroup(event.currentTarget.selectedIndex)}>
                {groups.map(({ id, label }, index) => <option key={id} value={index}>{label}</option>)}
              </select>
            </label>
            <div className="attempt-navigation">
              <span className="attempt-position" aria-live="polite">{selected + 1} of {groups.length}</span>
              <div className="attempt-buttons">
                <button type="button" disabled={selected === 0} onClick={() => selectGroup(selected - 1)}>Previous</button>
                <button type="button" disabled={selected === groups.length - 1} onClick={() => selectGroup(selected + 1)}>Next</button>
              </div>
            </div>
          </section>
        )}
      </div>
      <div className="replay-stage" aria-busy={pending && !failure}>
        {displayed && (
          <div inert={pending}>
            <Replay
              arena={arena as Arena}
              runs={displayed.runs}
              settings={settings}
              onSettingsChange={setSettings}
              replayId={displayed.requestId}
              suspended={pending}
            />
          </div>
        )}
        {pending && failure && (
          <div className={displayed ? 'replay-status replay-status-overlay' : 'replay-status'}>
            <p role="alert">Couldn’t load {group.label}. {failure}</p>
            <button type="button" onClick={() => selectGroup(selected)}>Retry</button>
          </div>
        )}
        {pending && !displayed && !failure && (
          <div className="replay-status" role="status"><p>Loading {group.label}…</p></div>
        )}
        {!group && <div className="replay-status"><p>Choose an evaluation folder such as <code>results/example/</code>.</p></div>}
      </div>
    </main>
  )
}

createRoot(document.getElementById('root')!).render(<StrictMode><App /></StrictMode>)
