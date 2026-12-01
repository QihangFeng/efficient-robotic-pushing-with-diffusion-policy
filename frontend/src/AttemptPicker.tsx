import { useState } from 'react'

import { featuredCases, replayIndex, replayKey, replayLabel } from './replay-data'
import type { ReplayOutcome, ReplaySummary } from './replay-data'

const outcomeLabels = {
  all: 'All outcomes',
  gained: 'Gained success',
  lost: 'Lost baseline success',
  both: 'Both succeeded',
  neither: 'Neither succeeded',
} satisfies Record<ReplayOutcome | 'all', string>

type OutcomeFilter = keyof typeof outcomeLabels

function matchingCases(outcome: OutcomeFilter) {
  return outcome === 'all' ? replayIndex.cases : replayIndex.cases.filter((item) => item.outcome === outcome)
}

export function AttemptPicker({ selected, onSelect }: {
  selected: ReplaySummary
  onSelect: (attempt: ReplaySummary) => void
}) {
  const [open, setOpen] = useState(false)
  const [outcome, setOutcome] = useState<OutcomeFilter>('all')
  const matching = matchingCases(outcome)
  const position = matching.indexOf(selected)

  function selectOutcome(next: OutcomeFilter) {
    setOutcome(next)
    const candidates = matchingCases(next)
    if (!candidates.includes(selected)) onSelect(candidates[0])
  }

  return (
    <>
      <div className="case-picker" role="group" aria-label="Replay choices">
        {featuredCases.map((attempt) => (
          <button
            key={replayKey(attempt)}
            type="button"
            aria-pressed={!open && selected === attempt}
            onClick={() => {
              setOutcome('all')
              setOpen(false)
              onSelect(attempt)
            }}
          >
            <strong>{outcomeLabels[attempt.outcome]}</strong>
            <span>{replayLabel(attempt)}</span>
          </button>
        ))}
        <button
          className="browse-toggle"
          type="button"
          aria-expanded={open}
          aria-controls="attempt-browser"
          onClick={() => setOpen(!open)}
        >
          <strong>Browse all</strong>
        </button>
      </div>

      <section className="attempt-browser" id="attempt-browser" aria-label="Browse recorded attempts" hidden={!open}>
        <label className="attempt-select">
          <span>Outcome</span>
          <select value={outcome} onChange={(event) => selectOutcome(event.currentTarget.value as OutcomeFilter)}>
            {Object.entries(outcomeLabels).map(([value, label]) => <option key={value} value={value}>{label}</option>)}
          </select>
        </label>
        <label className="attempt-select">
          <span>Attempt</span>
          <select value={position} onChange={(event) => onSelect(matching[event.currentTarget.selectedIndex])}>
            {matching.map((attempt, index) => <option key={replayKey(attempt)} value={index}>{replayLabel(attempt)}</option>)}
          </select>
        </label>
        <div className="attempt-navigation">
          <span className="attempt-position" aria-live="polite">
            {outcomeLabels[selected.outcome]} · {position + 1} of {matching.length}
          </span>
          <div className="attempt-buttons">
            <button type="button" disabled={position === 0} onClick={() => onSelect(matching[position - 1])}>Previous</button>
            <button type="button" disabled={position === matching.length - 1} onClick={() => onSelect(matching[position + 1])}>Next</button>
          </div>
        </div>
      </section>
    </>
  )
}
