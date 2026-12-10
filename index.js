import { execFile } from 'node:child_process'
import { accessSync, constants, existsSync, mkdirSync, readFileSync, rmSync } from 'node:fs'
import os from 'node:os'
import path from 'node:path'
import { fileURLToPath } from 'node:url'
import { defineTool } from '@deepseek-ai/dsh-tools'

const __dirname = path.dirname(fileURLToPath(import.meta.url))
const WRAPPER_SCRIPT = path.join(__dirname, 'dsh_plugin', 'tool_wrapper.py')
const REQUIREMENTS_FILE = path.join(__dirname, 'requirements.txt')
const TIMING_SKILL_DIR = path.join(__dirname, 'skills', 'timing')
const TIMING_SKILL_FILE = path.join(TIMING_SKILL_DIR, 'SKILL.md')

const VENV_DIR = path.join(os.homedir(), '.dsh', 'cache', 'dsh-timing-venv')
const VENV_PYTHON = process.platform === 'win32'
  ? path.join(VENV_DIR, 'Scripts', 'python.exe')
  : path.join(VENV_DIR, 'bin', 'python')

const DEPS_CHECK_CODE = 'import numpy, scipy, miniaudio'
const PY3_CHECK_CODE = 'import sys; assert sys.version_info >= (3, 9)'
const CHECK_TIMEOUT_MS = 15_000
const VENV_CREATE_TIMEOUT_MS = 300_000
const PIP_INSTALL_TIMEOUT_MS = 300_000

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

function formatExecError(err) {
  if (!err) return 'Unknown error'
  if (err.killed && err.signal) {
    return `命令执行超时被终止 (${err.signal})`
  }
  const detail = [err.stderr, err.message].filter(Boolean).map((s) => String(s).trim()).find(Boolean)
  return detail || String(err)
}

function getSystemPythonCandidates() {
  if (process.platform === 'win32') {
    return [
      ['py', ['-3.12']],
      ['py', ['-3.11']],
      ['py', ['-3.13']],
      ['py', ['-3']],
      ['python', []],
      ['python3', []],
    ]
  }
  return [
    ['python3', []],
    ['python', []],
  ]
}

async function probePython(bin, prefix, code) {
  try {
    await execFileAsync(bin, [...prefix, '-c', code], {
      cwd: __dirname,
      timeout: CHECK_TIMEOUT_MS,
      env: { ...process.env, PYTHONIOENCODING: 'utf-8' },
    })
    return { ok: true, error: null }
  } catch (err) {
    return { ok: false, error: err }
  }
}

let ensureVenvPromise = null

async function bootstrapPrivateVenv(baseBin, basePrefix, { isCustomBase = false } = {}) {
  mkdirSync(path.dirname(VENV_DIR), { recursive: true })

  let needCreate = !existsSync(VENV_PYTHON)
  if (!needCreate) {
    const pipCheck = await probePython(VENV_PYTHON, [], 'import pip')
    if (!pipCheck.ok) {
      rmSync(VENV_DIR, { recursive: true, force: true })
      needCreate = true
    }
  }

  const baseDesc = [baseBin, ...basePrefix].join(' ')

  if (needCreate) {
    console.error(`[dsh-timing] 正在使用 ${baseDesc} 创建私有虚拟环境：${VENV_DIR} ...`)
    try {
      await execFileAsync(baseBin, [...basePrefix, '-m', 'venv', VENV_DIR], {
        cwd: __dirname,
        timeout: VENV_CREATE_TIMEOUT_MS,
        env: { ...process.env, PYTHONIOENCODING: 'utf-8' },
      })
    } catch (err) {
      rmSync(VENV_DIR, { recursive: true, force: true })
      const hint = isCustomBase
        ? `请确认 DSH_TIMING_PYTHON 指向的解释器包含完整的 venv 模块（推荐 Python 3.12），或先在该解释器中手动执行 pip install -r "${REQUIREMENTS_FILE}"。`
        : `请确认本机已安装完整版 Python 3（推荐 Python 3.12，包含 venv 模块），或通过环境变量 DSH_TIMING_PYTHON 指定已有 Python 解释器。`
      throw new Error(`自动创建私有虚拟环境失败（${VENV_DIR}）：${formatExecError(err)}\n${hint}`)
    }
  }

  console.error(`[dsh-timing] 正在安装 Python 依赖（numpy / scipy / miniaudio），首次运行可能需要 1–3 分钟，请稍候...`)
  try {
    await execFileAsync(
      VENV_PYTHON,
      ['-m', 'pip', 'install', '--disable-pip-version-check', '-r', REQUIREMENTS_FILE],
      {
        cwd: __dirname,
        timeout: PIP_INSTALL_TIMEOUT_MS,
        env: { ...process.env, PYTHONIOENCODING: 'utf-8' },
      },
    )
  } catch (err) {
    const hint = isCustomBase
      ? `请检查网络连接或手动执行 "${VENV_PYTHON}" -m pip install -r "${REQUIREMENTS_FILE}"。`
      : `请检查网络连接或手动执行 "${VENV_PYTHON}" -m pip install -r "${REQUIREMENTS_FILE}"，也可设置 DSH_TIMING_PYTHON 指向已装好依赖的 Python。`
    throw new Error(`自动安装 Python 依赖（numpy / scipy / miniaudio）失败：${formatExecError(err)}\n${hint}`)
  }

  const verify = await probePython(VENV_PYTHON, [], DEPS_CHECK_CODE)
  if (!verify.ok) {
    const hint = isCustomBase
      ? `若在 Windows 11 遇到 Smart App Control 拦截 scipy，建议将 DSH_TIMING_PYTHON 切换为 Python 3.12 后重试。`
      : `若在 Windows 11 遇到 Smart App Control 拦截 scipy，建议安装 Python 3.12 并设置环境变量 DSH_TIMING_PYTHON。`
    throw new Error(`私有虚拟环境依赖校验仍未通过：${formatExecError(verify.error)}\n${hint}`)
  }

  console.error(`[dsh-timing] 私有 Python 环境已就绪：${VENV_PYTHON}`)
  return [VENV_PYTHON, []]
}

async function ensurePrivateVenv(baseBin, basePrefix, opts = {}) {
  if (!ensureVenvPromise) {
    ensureVenvPromise = bootstrapPrivateVenv(baseBin, basePrefix, opts).finally(() => {
      ensureVenvPromise = null
    })
  }
  return ensureVenvPromise
}

async function resolvePythonRuntime() {
  // 1. Explicit user override via environment variable
  const customPython = process.env.DSH_TIMING_PYTHON || process.env.DSH_SONG_ANALYZER_PYTHON
  if (customPython) {
    const depsCheck = await probePython(customPython, [], DEPS_CHECK_CODE)
    if (depsCheck.ok) {
      return [customPython, []]
    }

    const pyCheck = await probePython(customPython, [], PY3_CHECK_CODE)
    if (!pyCheck.ok) {
      throw new Error(
        `环境变量指定的 Python（${customPython}）不可用或版本低于 3.9：${formatExecError(pyCheck.error)}\n` +
        `请检查该路径是否正确，或更换为可用的 Python 3（推荐 Python 3.12）。`
      )
    }

    // Reuse private venv if already healthy, otherwise bootstrap/repair it using customPython as base
    if (existsSync(VENV_PYTHON)) {
      const venvCheck = await probePython(VENV_PYTHON, [], DEPS_CHECK_CODE)
      if (venvCheck.ok) {
        return [VENV_PYTHON, []]
      }
    }
    console.error(`[dsh-timing] 检测到指定解释器（${customPython}）缺少部分依赖，将以它为基座自动配置私有虚拟环境...`)
    return ensurePrivateVenv(customPython, [], { isCustomBase: true })
  }

  // 2. Private plugin virtual environment (~/.dsh/cache/dsh-timing-venv)
  if (existsSync(VENV_PYTHON)) {
    const venvCheck = await probePython(VENV_PYTHON, [], DEPS_CHECK_CODE)
    if (venvCheck.ok) {
      return [VENV_PYTHON, []]
    }
  }

  // 3. System Python candidates (prefer 3.12 / 3.11 / 3.13 on Windows to avoid 3.15 Smart App Control issues)
  let basePython = null
  for (const [bin, prefix] of getSystemPythonCandidates()) {
    const pyCheck = await probePython(bin, prefix, PY3_CHECK_CODE)
    if (!pyCheck.ok) continue
    if (!basePython) {
      basePython = [bin, prefix]
    }
    const depsCheck = await probePython(bin, prefix, DEPS_CHECK_CODE)
    if (depsCheck.ok) {
      return [bin, prefix]
    }
  }

  if (!basePython) {
    throw new Error(
      '未找到可用的 Python 3（>= 3.9）运行环境。请安装 Python 3（Windows 推荐 Python 3.12）并加入系统 PATH，或设置环境变量 DSH_TIMING_PYTHON。'
    )
  }

  // 4. Auto-heal: create private venv and install requirements.txt automatically
  return ensurePrivateVenv(basePython[0], basePython[1])
}

async function runPythonWrapper(audioPath, outputDir) {
  const [bin, prefix] = await resolvePythonRuntime()
  const scriptArgs = outputDir ? [WRAPPER_SCRIPT, audioPath, outputDir] : [WRAPPER_SCRIPT, audioPath]
  return execFileAsync(bin, [...prefix, ...scriptArgs], {
    cwd: __dirname,
    env: { ...process.env, PYTHONIOENCODING: 'utf-8' },
  })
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
        const detail = formatExecError(err)
        throw new Error(
          `[dsh-timing] 分析失败：${detail}\n` +
          `提示：常规 MP3/WAV/FLAC/OGG 无需安装 ffmpeg，首次运行会自动配置私有 Python 环境（${VENV_DIR}）；如需指定自定义解释器可设置环境变量 DSH_TIMING_PYTHON。`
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
