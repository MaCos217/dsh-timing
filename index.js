import { execFile } from 'node:child_process'
import { accessSync, constants, readFileSync } from 'node:fs'
import path from 'node:path'
import { fileURLToPath } from 'node:url'
import { defineTool } from '@deepseek-ai/dsh-tools'

const __dirname = path.dirname(fileURLToPath(import.meta.url))
const WRAPPER_SCRIPT = path.join(__dirname, 'dsh_plugin', 'tool_wrapper.py')
const TIMING_SKILL_DIR = path.join(__dirname, 'skills', 'timing')
const TIMING_SKILL_FILE = path.join(TIMING_SKILL_DIR, 'SKILL.md')

const DEFAULT_TIMING_SKILL = {
  name: 'timing',
  description:
    '音游制谱与音频 Timing 分析技能：调用 analyze_song 工具测算 BPM、Offset、变速红线、拍号/Swing/细分/NPS 与骤停演出点，并生成离线交互式 HTML 核验台。',
  whenToUse:
    '当用户使用 /timing 呼出，或要求分析音频 BPM、Offset、变速红线、音游制谱 Timing、生成离线 HTML 核验台时使用。',
  content: '',
}

export const name = 'dsh-timing'
export const inject = ['tools']

function parseSkillMarkdown(raw) {
  const normalized = String(raw || '').replace(/\r\n/g, '\n')
  const match = normalized.match(/^---\n([\s\S]*?)\n---\n?([\s\S]*)$/)
  if (!match) {
    return {
      ...DEFAULT_TIMING_SKILL,
      content: normalized.trim(),
    }
  }

  const meta = {}
  for (const line of match[1].split('\n')) {
    const kv = line.match(/^([A-Za-z0-9_-]+)\s*:\s*(.*)$/)
    if (!kv) continue
    const key = kv[1].trim()
    let val = kv[2].trim()
    if ((val.startsWith('"') && val.endsWith('"')) || (val.startsWith("'") && val.endsWith("'"))) {
      val = val.slice(1, -1)
    }
    meta[key] = val
  }

  return {
    name: meta.name || DEFAULT_TIMING_SKILL.name,
    description: meta.description || DEFAULT_TIMING_SKILL.description,
    whenToUse: meta.whenToUse || meta['when-to-use'] || DEFAULT_TIMING_SKILL.whenToUse,
    content: match[2].trim(),
  }
}

let cachedTimingSkill = undefined
function loadTimingSkill() {
  if (cachedTimingSkill !== undefined) return cachedTimingSkill
  try {
    const raw = readFileSync(TIMING_SKILL_FILE, 'utf8')
    cachedTimingSkill = parseSkillMarkdown(raw)
  } catch {
    cachedTimingSkill = { ...DEFAULT_TIMING_SKILL }
  }
  return cachedTimingSkill
}

function execFileAsync(cmd, args, opts = {}) {
  return new Promise((resolve, reject) => {
    execFile(cmd, args, { maxBuffer: 16 * 1024 * 1024, ...opts }, (err, stdout, stderr) => {
      if (err) {
        err.stdout = stdout
        err.stderr = stderr
        reject(err)
      } else {
        resolve({ stdout, stderr })
      }
    })
  })
}

async function runPythonWrapper(audioPath, outputDir) {
  const candidates = []
  const customPython = process.env.DSH_TIMING_PYTHON || process.env.DSH_SONG_ANALYZER_PYTHON
  if (customPython) {
    candidates.push([customPython, []])
  }
  if (process.platform === 'win32') {
    candidates.push(['py', ['-3']], ['python', []], ['python3', []])
  } else {
    candidates.push(['python3', []], ['python', []])
  }

  const scriptArgs = outputDir ? [WRAPPER_SCRIPT, audioPath, outputDir] : [WRAPPER_SCRIPT, audioPath]
  let lastErr = null

  for (const [bin, prefix] of candidates) {
    try {
      return await execFileAsync(bin, [...prefix, ...scriptArgs], {
        cwd: __dirname,
        env: { ...process.env, PYTHONIOENCODING: 'utf-8' },
      })
    } catch (err) {
      if (err && (err.code === 'ENOENT' || err.code === 'EACCES')) {
        lastErr = err
        continue
      }
      throw err
    }
  }
  throw lastErr || new Error('Python 3 runtime not found. Please install Python 3 and numpy/scipy.')
}

export function apply(ctx) {
  ctx.tools.register(defineTool({
    name: 'analyze_song',
    description:
      'Analyze an audio file for rhythm-game mapping and music production: steady BPM, exact offset, variable tempo timing points, meter/swing/subdivision, NPS bursts, triplet & stop gimmicks, genre & PreviewTime recommendation, and generate a self-contained offline interactive HTML workbench.',
    parameters: {
      audio_path: {
        type: 'string',
        required: true,
        description: 'Absolute or workspace-relative path to the audio file (mp3, wav, flac, ogg, m4a, etc.).',
      },
      output_dir: {
        type: 'string',
        required: false,
        description: 'Optional directory to save the generated HTML workbench and JSON report. Defaults to the audio file directory.',
      },
    },
    output: {
      schema: { type: 'string' },
      render: (_args, value) => [{ type: 'text', text: value }],
    },
    async execute(args) {
      const audioPath = path.resolve(args.audio_path)
      try {
        accessSync(audioPath, constants.R_OK)
      } catch {
        throw new Error(`Audio file not found or unreadable: ${audioPath}`)
      }
      const outputDir = args.output_dir ? path.resolve(args.output_dir) : undefined

      try {
        const { stdout } = await runPythonWrapper(audioPath, outputDir)
        const parsed = JSON.parse(stdout)
        return [
          parsed.summary_markdown,
          '',
          `离线交互式核验台 HTML: ${parsed.html_report_path}`,
          `结构化数据 JSON: ${parsed.json_report_path}`,
        ].join('\n')
      } catch (err) {
        const detail = (err && (err.stderr || err.message)) ? String(err.stderr || err.message).trim() : String(err)
        throw new Error(
          `[dsh-timing] 分析失败：${detail}\n` +
          `请确认已安装 Python 3（pip install numpy scipy）和 ffmpeg/ffprobe，或通过环境变量 DSH_TIMING_PYTHON 指定 Python 路径。`
        )
      }
    },
  }))

  ctx.inject(['skills'], (skillCtx) => {
    skillCtx.effect(() => {
      const skill = loadTimingSkill()
      const dispose = skillCtx.skills.register({
        name: skill.name,
        description: skill.description,
        whenToUse: skill.whenToUse,
        content: skill.content,
        source: name,
        invocation: {
          modelInvocable: true,
          userInvocable: true,
        },
        resourceBase: { kind: 'directory', path: TIMING_SKILL_DIR },
      })
      return () => {
        dispose?.()
      }
    }, 'dsh-timing.skill()')
  })
}
