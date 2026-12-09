import type { Decision, Frame, ReplaySeries } from './replay-data'

const TRACE_SUFFIX = '.trace.json.gz'
const attemptName = /^scene-(\d+)-draw-(\d+)-(fixed8|adaptive12)$/
type ReplayColor = ReplaySeries['color']
const configurations: { folders: string[]; label: string; color: ReplayColor }[] = [
  { folders: ['original-fixed-eight', 'baseline'], label: 'Original fixed-eight', color: 'baseline' },
  { folders: ['original-adaptive', 'adaptive-only'], label: 'Original adaptive', color: 'original-adaptive' },
  { folders: ['fine-tuned-fixed-eight', 'fine-tuned-only'], label: 'Fine-tuned fixed-eight', color: 'fine-tuned-fixed-eight' },
  { folders: ['fine-tuned-adaptive', 'combined'], label: 'Fine-tuned adaptive', color: 'adaptive' },
]

type JsonRecord = Record<string, unknown>
type AttemptId = { scene: number; draw: number; method: string }

type ImportedAttempt = {
  identity: AttemptId
  path: string
  label: string
  order: number
  load: (label: string) => Promise<ReplaySeries>
}

export type ImportedReplayGroup = {
  id: string
  label: string
  load: () => Promise<ReplaySeries[]>
}

function object(value: unknown, label: string): JsonRecord {
  if (typeof value !== 'object' || value === null || Array.isArray(value)) throw new Error(`Invalid ${label}.`)
  return value as JsonRecord
}

function number(value: unknown): number {
  if (typeof value !== 'number' || !Number.isFinite(value)) throw new Error('The replay contains an invalid number.')
  return value
}

function point(value: unknown): [number, number] {
  if (!Array.isArray(value) || value.length !== 2) throw new Error('The replay contains an invalid position.')
  return [number(value[0]), number(value[1])]
}

function frame(value: unknown): Frame {
  const state = object(value, 'frame')
  const [x, y] = point(state.block_pos)
  return {
    pusher: point(state.pusher_pos),
    block: [x, y, number(state.block_angle) * 180 / Math.PI],
    coverage: number(state.coverage),
  }
}

function sameAttempt(record: JsonRecord, { scene, draw, method }: AttemptId) {
  return record.scene === scene && record.draw === draw && record.method === method
}

function makeReplay(record: JsonRecord, trace: JsonRecord, id: AttemptId, label: string, color: ReplayColor): ReplaySeries {
  if (!sameAttempt(trace, id) || !Array.isArray(trace.steps) || trace.steps.length !== record.steps || typeof record.success !== 'boolean') {
    throw new Error('The trace and attempt record do not match.')
  }
  const predictionSteps: number[] = []
  const frames = [frame(trace.initial)]
  for (const [index, raw] of trace.steps.entries()) {
    const step = object(raw, 'movement')
    if (step.step !== index + 1 || typeof step.new_prediction !== 'boolean') throw new Error('Invalid movement sequence.')
    if (step.new_prediction) predictionSteps.push(index + 1)
    frames.push(frame(step.after))
  }
  if (predictionSteps.length !== record.model_queries || Math.abs(frames[frames.length - 1].coverage - number(record.final_coverage)) > 1e-12) {
    throw new Error('The trace and attempt metrics do not match.')
  }

  const events = record.events ?? []
  if (!Array.isArray(events)) throw new Error('Invalid events in the attempt record.')
  const decisions: Decision[] = events.map((raw) => {
    const { kind, step } = object(raw, 'event')
    const movement = number(step)
    if (!Number.isInteger(movement) || movement < 1 || movement >= frames.length ||
        (kind !== 'extend' && kind !== 'trim' && kind !== 'interrupt')) {
      throw new Error('Invalid event in the attempt record.')
    }
    return { kind, movement }
  })
  return { color, label, shortLabel: label, attempt: { success: record.success, frames, predictionSteps, decisions } }
}

async function readPair(metricsFile: File, traceFile: File, id: AttemptId, label: string, color: ReplayColor) {
  const [raw, compressed] = await Promise.all([metricsFile.text(), traceFile.arrayBuffer()])
  const record = object(JSON.parse(raw), 'attempt record')
  if (!sameAttempt(record, id)) throw new Error(`Attempt identity differs from ${metricsFile.name}.`)
  const digest = await crypto.subtle.digest('SHA-256', compressed)
  const hash = Array.from(new Uint8Array(digest), (byte) => byte.toString(16).padStart(2, '0')).join('')
  if (hash !== record.trace_sha256) throw new Error(`The trace does not match ${metricsFile.name}.`)
  const decoded = new Blob([compressed]).stream().pipeThrough(new DecompressionStream('gzip'))
  return makeReplay(record, object(await new Response(decoded).json(), 'trace'), id, label, color)
}

export function importReplayGroups(files: File[]): ImportedReplayGroup[] {
  const paths = new Map(files.map((file) => [file.webkitRelativePath || file.name, file]))
  const groups = new Map<string, ImportedAttempt[]>()
  for (const [path, trace] of paths) {
    if (!path.endsWith(TRACE_SUFFIX)) continue
    const stem = path.slice(0, -TRACE_SUFFIX.length)
    const metrics = paths.get(`${stem}.json`)
    const match = attemptName.exec(trace.name.slice(0, -TRACE_SUFFIX.length))
    if (!metrics || !match) continue
    const [, scene, draw, method] = match
    const identity = { scene: Number(scene), draw: Number(draw), method }
    const folder = path.split('/').at(-2) ?? ''
    const index = configurations.findIndex(({ folders }) => folders.includes(folder))
    const fixed = method === 'fixed8'
    const color = configurations[index]?.color ?? (fixed ? 'baseline' : 'adaptive')
    const label = configurations[index]?.label ?? (fixed ? 'Fixed-eight' : 'Adaptive 8/12')
    const id = `${identity.scene}:${identity.draw}`
    const attempt = {
      identity, path: stem, label, order: index === -1 ? (fixed ? 0 : 3) : index,
      load: (title: string) => readPair(metrics, trace, identity, title, color),
    }
    const group = groups.get(id)
    if (group) group.push(attempt)
    else groups.set(id, [attempt])
  }
  if (!groups.size) throw new Error('No saved attempts found. Choose a folder created by evaluate or ablation.')

  return [...groups]
    .sort(([, [a]], [, [b]]) => a.identity.scene - b.identity.scene || a.identity.draw - b.identity.draw)
    .map(([id, attempts]) => {
      const { scene, draw } = attempts[0].identity
      attempts.sort((a, b) => a.order - b.order || a.path.localeCompare(b.path))
      const labels = attempts.map(({ label, path }) =>
        attempts.some((attempt) => attempt.label === label && attempt.path !== path)
          ? `${label} (${path.split('/').slice(0, -1).join('/') || path})`
          : label,
      )
      let pending: Promise<ReplaySeries[]> | undefined
      return {
        id,
        label: [`Scene ${scene}`, `Draw ${draw}`, ...labels].join(' · '),
        load: () => pending ??= Promise.all(attempts.map((attempt, index) => attempt.load(labels[index])))
          .catch((error) => {
            pending = undefined
            throw error
          }),
      }
    })
}
