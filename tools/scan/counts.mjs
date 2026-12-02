// Prints scan-chart's own event counts for one chart file, as JSON, for the S2d cross-check.
// Usage: node counts.mjs <chart-file> <chart|mid> [ini-modifiers.json]
// Read-only. The optional JSON holds IniChartModifiers keys (pro_drums, hopo_frequency, ...).
import { readFileSync } from 'node:fs'
import { parseChartFile, eventTypes, noteFlags, noteTypes } from 'scan-chart'

const [file, format, iniPath] = process.argv.slice(2)
if (!file || !['chart', 'mid'].includes(format)) {
  console.error('usage: node counts.mjs <chart-file> <chart|mid> [ini-modifiers.json]')
  process.exit(2)
}
const ini = iniPath ? JSON.parse(readFileSync(iniPath, 'utf8')) : {}
const p = parseChartFile(new Uint8Array(readFileSync(file)), format, ini)
const FLAGS = ['strum', 'hopo', 'tap', 'doubleKick', 'tom', 'cymbal', 'discoNoflip', 'disco', 'flam', 'ghost', 'accent']
const tracks = p.trackData.map((t) => {
  const events = t.noteEventGroups.flat()
  const c = { gems: events.length, onsets: t.noteEventGroups.length, sustained: 0, open: 0, kick: 0 }
  for (const f of FLAGS) c[f] = 0
  for (const e of events) {
    if (e.length > 0) c.sustained++
    if (e.type === noteTypes.open) c.open++
    if (e.type === noteTypes.kick) c.kick++
    for (const f of FLAGS) if (e.flags & noteFlags[f]) c[f]++
  }
  return {
    instrument: t.instrument,
    difficulty: t.difficulty,
    ...c,
    starPower: t.starPowerSections.length,
    solo: t.soloSections.length,
    flexSingle: t.flexLanes.filter((l) => !l.isDouble).length,
    flexDouble: t.flexLanes.filter((l) => l.isDouble).length,
    freestyle: t.drumFreestyleSections.filter((s) => !s.isCoda).length,
    coda: t.drumFreestyleSections.filter((s) => s.isCoda).length,
  }
})
process.stdout.write(
  JSON.stringify({
    resolution: p.resolution,
    drum_type: p.drumType,
    has_vocals: p.hasVocals,
    has_lyrics: p.hasLyrics,
    tempos: p.tempos.length,
    time_signatures: p.timeSignatures.length,
    sections: p.sections.length,
    tracks,
  }),
)
