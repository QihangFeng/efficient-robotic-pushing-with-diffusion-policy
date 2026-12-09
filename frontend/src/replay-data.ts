import data from './data/replay-index.json'

type Point = [x: number, y: number]
type Pose = [x: number, y: number, angle: number]

export type Arena = {
  size: number
  pusherRadius: number
  blockOutline: Point[]
  target: Pose
}

export type Frame = {
  pusher: Point
  block: Pose
  coverage: number
}

export type Decision = {
  movement: number
  kind: 'extend' | 'trim' | 'interrupt'
}

export type Attempt = {
  success: boolean
  frames: Frame[]
  predictionSteps: number[]
  decisions: Decision[]
}

export type ReplaySeries = {
  color: 'baseline' | 'original-adaptive' | 'fine-tuned-fixed-eight' | 'adaptive'
  label: string
  shortLabel: string
  attempt: Attempt
}

export type ReplayCase = {
  scene: number
  draw: number
  baseline: Attempt
  adaptive: Attempt
}

export type ReplayOutcome = 'gained' | 'lost' | 'both' | 'neither'

type ReplayId = Pick<ReplayCase, 'scene' | 'draw'>

export type ReplaySummary = ReplayId & {
  outcome: ReplayOutcome
  featured: boolean
}

// The verified export supplies fixed-length tuples and the outcome for each matched pair.
export const replayIndex = data as unknown as { arena: Arena; cases: ReplaySummary[] }
export const featuredCases = replayIndex.cases.filter((item) => item.featured)

export function replayKey({ scene, draw }: ReplayId) {
  return `scene-${scene}-draw-${draw}`
}

export function replayLabel({ scene, draw }: ReplayId) {
  return `Scene ${scene} · Draw ${draw === 60000 ? 1 : 2}`
}

export async function loadReplay(key: string, signal: AbortSignal): Promise<ReplayCase> {
  const response = await fetch(`${import.meta.env.BASE_URL}replays/${key}.json`, { signal })
  if (!response.ok) throw new Error(`Could not load ${key}`)

  const replay: ReplayCase = await response.json()
  if (replayKey(replay) !== key) throw new Error(`Replay identity differs for ${key}`)
  return replay
}
