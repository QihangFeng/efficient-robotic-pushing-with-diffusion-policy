import { execFileSync } from 'node:child_process'
import { existsSync } from 'node:fs'
import { fileURLToPath } from 'node:url'

const windows = process.platform === 'win32'
const venv = new URL('../../.venv-robotics/', import.meta.url)
const venvPython = fileURLToPath(new URL(windows ? 'Scripts/python.exe' : 'bin/python', venv))
const systemPython = windows ? 'python' : 'python3'
const python = existsSync(venvPython) ? venvPython : systemPython
const exporter = fileURLToPath(new URL('../export_replays.py', import.meta.url))

execFileSync(python, [exporter, ...process.argv.slice(2)], { stdio: 'inherit' })
