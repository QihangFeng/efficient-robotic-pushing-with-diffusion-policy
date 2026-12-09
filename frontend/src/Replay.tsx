import { useEffect, useId, useState } from 'react'

import type { Arena, Decision, Frame, ReplaySeries } from './replay-data'
import { CoverageTimeline } from './CoverageTimeline'

const MOVEMENTS_PER_SECOND = 30
const SPEEDS = [0.25, 0.5, 1, 2]
const STEP_SIZES = [1, 5, 10]

export type PlaybackSettings = {
  speed: number
  stepSize: number
}

const decisionLabels: Record<Decision['kind'], string> = {
  extend: 'Plan extended',
  trim: 'Queued movements discarded',
  interrupt: 'Plan interrupted',
}

function Board({ arena, frame }: { arena: Arena; frame: Frame }) {
  const gridId = useId()
  const outline = arena.blockOutline.map((point) => point.join(',')).join(' ')
  const [targetX, targetY, targetAngle] = arena.target
  const [blockX, blockY, blockAngle] = frame.block

  return (
    <svg className="board" viewBox={`0 0 ${arena.size} ${arena.size}`} aria-hidden="true">
      <defs>
        <pattern id={gridId} width="64" height="64" patternUnits="userSpaceOnUse">
          <path d="M64 0H0V64" fill="none" stroke="var(--board-grid)" strokeWidth="1.5" />
        </pattern>
      </defs>
      <rect width={arena.size} height={arena.size} fill={`url(#${gridId})`} />
      <polygon className="target" points={outline} transform={`translate(${targetX} ${targetY}) rotate(${targetAngle})`} />
      <polygon className="block" points={outline} transform={`translate(${blockX} ${blockY}) rotate(${blockAngle})`} />
      <circle className="pusher" cx={frame.pusher[0]} cy={frame.pusher[1]} r={arena.pusherRadius} />
    </svg>
  )
}

type RunPanelProps = {
  arena: Arena
  movement: number
  series: ReplaySeries
}

function RunPanel({ arena, movement, series: { attempt, color, label } }: RunPanelProps) {
  const lastMovement = attempt.frames.length - 1
  const shownMovement = Math.min(movement, lastMovement)
  const frame = attempt.frames[shownMovement]
  const predictions = attempt.predictionSteps.filter((step) => step <= shownMovement).length
  const decision = attempt.decisions.find((event) => event.movement === movement)
  const finished = movement >= lastMovement
  const status = finished
    ? (attempt.success ? 'Success' : 'Movement limit')
    : null
  const currentEvent = decision ? decisionLabels[decision.kind] :
    attempt.predictionSteps.includes(movement) ? 'Fresh prediction' : null

  return (
    <section className={`run-panel ${color}`}>
      <header className="run-header">
        <h2><span className="series-dot" />{label}</h2>
        {status && <span className={`result ${attempt.success ? 'success' : ''}`}>{status}</span>}
      </header>
      <Board arena={arena} frame={frame} />
      <dl className="run-metrics">
        <div><dt>Target coverage</dt><dd>{(frame.coverage * 100).toFixed(1)}<small>%</small></dd></div>
        <div><dt>Prediction calls</dt><dd>{predictions}</dd></div>
        <div className="run-movement"><dt>Movement</dt><dd>{shownMovement}</dd></div>
      </dl>
      <p className="run-event">{currentEvent ?? (finished ? 'Final frame' : movement === 0 ? 'Starting scene' : 'Executing plan')}</p>
    </section>
  )
}

export function Replay({ arena, runs, settings, onSettingsChange, suspended = false, replayId }: {
  arena: Arena
  runs: ReplaySeries[]
  settings: PlaybackSettings
  onSettingsChange: (settings: PlaybackSettings) => void
  suspended?: boolean
  replayId?: number
}) {
  const [playback, setPlayback] = useState<{
    replayId: number | undefined
    movement: number
    targetMovement: number | null
  }>({ replayId, movement: 0, targetMovement: null })
  if (playback.replayId !== replayId) setPlayback({ replayId, movement: 0, targetMovement: null })

  const { movement, targetMovement } = playback
  const { speed, stepSize } = settings
  const lastMovement = Math.max(...runs.map(({ attempt }) => attempt.frames.length)) - 1
  const finished = movement === lastMovement
  const running = targetMovement !== null && !suspended

  useEffect(() => {
    if (!running) return
    const timer = window.setInterval(() => {
      setPlayback((current) => {
        const target = current.targetMovement
        if (target === null) return current
        const next = current.movement + Math.sign(target - current.movement)
        return { ...current, movement: next, targetMovement: next === target ? null : target }
      })
    }, 1000 / (MOVEMENTS_PER_SECOND * speed))
    return () => window.clearInterval(timer)
  }, [running, speed])

  function togglePlayback() {
    setPlayback((current) => {
      if (current.targetMovement !== null) return { ...current, targetMovement: null }
      return {
        ...current,
        movement: current.movement === lastMovement ? 0 : current.movement,
        targetMovement: lastMovement,
      }
    })
  }

  function stepBy(offset: number) {
    setPlayback((current) => {
      const target = Math.max(0, Math.min(lastMovement, current.movement + offset))
      if (Math.abs(offset) === 1 || target === current.movement) {
        return { ...current, movement: target, targetMovement: null }
      }
      return { ...current, targetMovement: target }
    })
  }

  return (
    <>
      <div className="transport">
        <div className="transport-main">
          <button type="button" className="play-button" disabled={lastMovement === 0} onClick={togglePlayback}>
            <svg width="18" height="18" viewBox="0 0 20 20" fill="currentColor" aria-hidden="true">
              {running ? <path d="M5.5 4h3v12h-3zm6 0h3v12h-3z" /> : <path d="M6 3.5 16 10 6 16.5z" />}
            </svg>
            {running ? 'Pause' : finished ? 'Replay' : 'Play'}
          </button>
          <label className="scrubber">
            <span>Movement</span>
            <span className="movement-count"><strong>{movement}</strong> / {lastMovement}</span>
            <input
              type="range"
              min="0"
              max={lastMovement}
              value={movement}
              aria-label="Movement"
              onChange={(event) => setPlayback({ replayId, movement: event.currentTarget.valueAsNumber, targetMovement: null })}
            />
          </label>
        </div>
        <div className="transport-tools">
          <label className="playback-setting">
            <span>Speed</span>
            <select value={speed} onChange={(event) => onSettingsChange({ ...settings, speed: Number(event.currentTarget.value) })}>
              {SPEEDS.map((value) => <option key={value} value={value}>{value}×</option>)}
            </select>
          </label>
          <label className="playback-setting">
            <span>Step size</span>
            <select value={stepSize} onChange={(event) => onSettingsChange({ ...settings, stepSize: Number(event.currentTarget.value) })}>
              {STEP_SIZES.map((value) => <option key={value} value={value}>{value} {value === 1 ? 'movement' : 'movements'}</option>)}
            </select>
          </label>
          <div className="step-buttons">
            <button type="button" disabled={movement === 0} onClick={() => stepBy(-stepSize)}>Step back</button>
            <button type="button" disabled={finished} onClick={() => stepBy(stepSize)}>Step forward</button>
          </div>
        </div>
      </div>

      <div className="runs" data-count={runs.length}>
        {runs.map((series) => <RunPanel key={series.label} arena={arena} movement={movement} series={series} />)}
      </div>
      <ul className="legend board-legend" aria-label="Workspace legend">
        <li><span className="swatch target-swatch" />Target</li>
        <li><span className="swatch block-swatch" />T-block</li>
        <li><span className="swatch pusher-swatch" />Pusher</li>
      </ul>

      <CoverageTimeline runs={runs} movement={movement} lastMovement={lastMovement} />
    </>
  )
}
