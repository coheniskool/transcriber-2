// Runs scan-chart on one chart folder and prints a JSON summary to stdout.
// Usage: node scan.mjs <folder> [--audio]
// Audio files are left out unless --audio is given (scanning them is slow and
// T2 does not use scan-chart's audio checks); the folder is only read.
import { readdirSync, readFileSync, statSync } from 'node:fs'
import { join } from 'node:path'
import { scanChartFolder } from 'scan-chart'

const AUDIO = /\.(ogg|opus|mp3|wav|flac)$/i
const VIDEO = /\.(mp4|avi|webm|mov|mpeg|mpg)$/i

const args = process.argv.slice(2)
const withAudio = args.includes('--audio')
const folder = args.find((a) => !a.startsWith('--'))
if (!folder) {
  console.error('usage: node scan.mjs <folder> [--audio]')
  process.exit(2)
}
const files = []
for (const name of readdirSync(folder)) {
  const p = join(folder, name)
  if (!statSync(p).isFile()) continue
  if (VIDEO.test(name)) continue
  if (AUDIO.test(name) && !withAudio) continue
  files.push({ fileName: name, data: new Uint8Array(readFileSync(p)) })
}
const r = scanChartFolder(files, { includeMd5: false, includeBTrack: false })
const nd = r.notesData
const out = {
  folder,
  audio_scanned: withAudio,
  issues: [
    ...r.folderIssues.filter((i) => withAudio || i.folderIssue !== 'noAudio').map((i) => ({ scope: 'folder', code: i.folderIssue, instrument: null, difficulty: null, description: i.description })),
    ...r.metadataIssues.map((i) => ({ scope: 'metadata', code: i.metadataIssue, instrument: null, difficulty: null, description: i.description })),
    ...(nd ? nd.chartIssues : []).map((i) => ({ scope: 'chart', code: i.noteIssue, instrument: i.instrument, difficulty: i.difficulty, description: i.description })),
  ],
  instruments: nd ? nd.instruments : [],
  drum_type: nd ? nd.drumType : null,
  note_counts: nd ? nd.noteCounts : [],
  tempo_marker_count: nd ? nd.tempoMarkerCount : null,
  effective_length_ms: nd ? nd.effectiveLength : null,
  parsed: nd !== null,
}
process.stdout.write(JSON.stringify(out))
