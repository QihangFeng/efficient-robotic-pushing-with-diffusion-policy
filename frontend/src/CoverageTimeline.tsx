import { Fragment, useMemo } from 'react'

import type { Attempt, ReplaySeries } from './replay-data'

const EVENT_LANE_HEIGHT = 24
const eventLegend = [
  ['prediction', 'Fresh prediction'],
  ['extend', 'Plan extended'],
  ['interrupt', 'Plan interrupted'],
] as const

type EventKind = (typeof eventLegend)[number][0]

function EventTick({ kind, x }: { kind: EventKind; x: number }) {
  const inset = kind === 'prediction' ? 6 : 3
  return <line className={`${kind}-mark`} x1={x} x2={x} y1={inset} y2={EVENT_LANE_HEIGHT - inset} />
}

function coveragePoints(attempt: Attempt) {
  return attempt.frames.map((frame, step) => `${step},${100 - frame.coverage * 100}`).join(' ')
}

export function CoverageTimeline({ runs, movement, lastMovement }: {
  runs: ReplaySeries[]
  movement: number
  lastMovement: number
}) {
  const lines = useMemo(() => runs.map(({ attempt }) => coveragePoints(attempt)), [runs])
  const plotWidth = Math.max(1, lastMovement)

  return (
    <section className="timeline" aria-labelledby="timeline-heading">
      <div className="timeline-header">
        <h2 id="timeline-heading">Coverage and planning events</h2>
        <ul className="legend series-legend" aria-label="Coverage series">
          {runs.map(({ color, label, shortLabel }) => (
            <li key={label} className={color}><span className="series-dot" />{shortLabel}</li>
          ))}
        </ul>
      </div>
      <div className="timeline-plot">
        <div className="coverage-axis" aria-hidden="true"><span>100%</span><span>50%</span><span>0%</span></div>
        <svg className="coverage-chart" viewBox={`0 0 ${plotWidth} 100`} preserveAspectRatio="none" role="img" aria-label="Recorded target coverage by movement. The dashed line marks the 95 percent threshold.">
          <line className="chart-guide" x1="0" x2={plotWidth} y1="50" y2="50" />
          <line className="chart-threshold" x1="0" x2={plotWidth} y1="5" y2="5" />
          {runs.map(({ color, label }, index) => <polyline key={label} className={`coverage-line ${color}`} points={lines[index]} />)}
          <line className="playhead" x1={movement} x2={movement} y1="0" y2="100" />
        </svg>
        {runs.map(({ color, label, shortLabel, attempt }) => (
          <Fragment key={label}>
            <span className={`lane-label ${color}`}>{shortLabel}</span>
            <svg className={`event-lane ${color}`} viewBox={`0 0 ${plotWidth} ${EVENT_LANE_HEIGHT}`} preserveAspectRatio="none" role="img" aria-label={`Planning events for ${shortLabel}`}>
              {attempt.predictionSteps.map((step) => <EventTick key={`prediction-${step}`} kind="prediction" x={step} />)}
              {attempt.decisions.map(({ movement: step, kind }) => (
                kind === 'trim' ? null : <EventTick key={`${kind}-${step}`} kind={kind} x={step} />
              ))}
              <line className="playhead" x1={movement} x2={movement} y1="0" y2={EVENT_LANE_HEIGHT} />
            </svg>
          </Fragment>
        ))}
        <div className="movement-axis" aria-hidden="true"><span>0</span><span>{Math.floor(lastMovement / 2)}</span><span>{lastMovement} movements</span></div>
      </div>
      <ul className="legend event-legend" aria-label="Event markers">
        {eventLegend.map(([kind, label]) => (
          <li key={kind}>
            <svg className="marker-swatch" viewBox={`0 0 4 ${EVENT_LANE_HEIGHT}`} preserveAspectRatio="none" aria-hidden="true">
              <EventTick kind={kind} x={2} />
            </svg>
            {label}
          </li>
        ))}
        <li><span className="threshold-swatch" />95% coverage</li>
      </ul>
    </section>
  )
}
