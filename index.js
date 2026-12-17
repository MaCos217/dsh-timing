import { execFile, spawn } from 'node:child_process'
import { randomBytes } from 'node:crypto'
import { accessSync, closeSync, constants, existsSync, mkdirSync, openSync, readFileSync, readSync, rmSync, writeFileSync } from 'node:fs'
import http from 'node:http'
import os from 'node:os'
import path from 'node:path'
import { createInterface } from 'node:readline'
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
const PY3_INFO_CODE = 'import os, sys; assert sys.version_info >= (3, 9); print(os.path.realpath(sys.executable))'
const CHECK_TIMEOUT_MS = 15_000
const VENV_CREATE_TIMEOUT_MS = 300_000
const PIP_INSTALL_TIMEOUT_MS = 300_000
const MIRROR_PROBE_TIMEOUT_MS = 1_500

const PIP_MIRROR_CANDIDATES = [
  'https://pypi.tuna.tsinghua.edu.cn/simple',
  'https://mirrors.aliyun.com/pypi/simple',
  'https://pypi.org/simple',
]

const DEFAULT_TIMING_SKILL = {
  name: 'timing',
  description:
    '音游制谱与音频 Timing 分析技能：常规曲目调用 analyze_song，超高速曲（200–3000 BPM Speedcore/Extratone/混合整活曲）调用 analyze_high_bpm，测算 BPM、Offset、变速红线并生成离线交互式 HTML 核验台。',
  whenToUse:
    '当用户使用 /timing 呼出，或要求分析音频 BPM、Offset、变速红线、超高速 Speedcore/Extratone 测速、音游制谱 Timing、生成离线 HTML 核验台时使用。',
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
      ['py', ['-3.10']],
      ['py', ['-3.14']],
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
    const { stdout } = await execFileAsync(bin, [...prefix, '-c', code], {
      cwd: __dirname,
      timeout: CHECK_TIMEOUT_MS,
      env: { ...process.env, PYTHONIOENCODING: 'utf-8' },
    })
    return { ok: true, stdout: String(stdout || '').trim(), error: null }
  } catch (err) {
    return { ok: false, stdout: '', error: err }
  }
}

async function pickFastestPipIndex() {
  const manual = process.env.DSH_TIMING_PIP_INDEX && process.env.DSH_TIMING_PIP_INDEX.trim()
  if (manual) {
    console.error(`[dsh-timing] 使用环境变量 DSH_TIMING_PIP_INDEX 指定的 PyPI 源：${manual}`)
    return manual
  }

  const probes = PIP_MIRROR_CANDIDATES.map(async (url) => {
    const res = await fetch(url, {
      method: 'HEAD',
      redirect: 'follow',
      signal: AbortSignal.timeout(MIRROR_PROBE_TIMEOUT_MS),
    })
    if (res.status >= 500) {
      throw new Error(`HTTP ${res.status}`)
    }
    return url
  })

  try {
    const fastest = await Promise.any(probes)
    console.error(`[dsh-timing] 已选择最快 PyPI 镜像源：${fastest}`)
    return fastest
  } catch {
    const fallback = PIP_MIRROR_CANDIDATES[PIP_MIRROR_CANDIDATES.length - 1]
    console.error(`[dsh-timing] 镜像源测速超时，回退默认 PyPI 源：${fallback}`)
    return fallback
  }
}

function cleanVenvDir() {
  try {
    rmSync(VENV_DIR, { recursive: true, force: true })
  } catch {
    // ignore cleanup error
  }
}

let ensureVenvPromise = null

async function bootstrapPrivateVenv(candidates, { isCustomBase = false } = {}) {
  mkdirSync(path.dirname(VENV_DIR), { recursive: true })
  const pipIndex = await pickFastestPipIndex()
  const failures = []

  for (let i = 0; i < candidates.length; i++) {
    const [baseBin, basePrefix] = candidates[i]
    const baseDesc = [baseBin, ...basePrefix].join(' ')

    // On retry with another Python candidate, always start from a clean venv
    if (i > 0) {
      cleanVenvDir()
    }

    let needCreate = !existsSync(VENV_PYTHON)
    if (!needCreate) {
      const pipCheck = await probePython(VENV_PYTHON, [], 'import pip')
      if (!pipCheck.ok) {
        cleanVenvDir()
        needCreate = true
      }
    }

    if (needCreate) {
      console.error(`[dsh-timing] 正在使用 ${baseDesc} 创建私有虚拟环境：${VENV_DIR} ...`)
      try {
        await execFileAsync(baseBin, [...basePrefix, '-m', 'venv', VENV_DIR], {
          cwd: __dirname,
          timeout: VENV_CREATE_TIMEOUT_MS,
          env: { ...process.env, PYTHONIOENCODING: 'utf-8' },
        })
      } catch (err) {
        const msg = formatExecError(err)
        failures.push(`${baseDesc} (创建 venv 失败): ${msg}`)
        console.error(`[dsh-timing] ${baseDesc} 创建 venv 失败，清理并尝试下一个 Python 候选...`)
        cleanVenvDir()
        continue
      }
    }

    console.error(`[dsh-timing] 正在安装预编译 Python 依赖（numpy / scipy / miniaudio，源：${pipIndex}），约需 15–30 秒，请稍候...`)
    try {
      await execFileAsync(
        VENV_PYTHON,
        [
          '-m',
          'pip',
          'install',
          '--disable-pip-version-check',
          '--only-binary=:all:',
          '-i',
          pipIndex,
          '-r',
          REQUIREMENTS_FILE,
        ],
        {
          cwd: __dirname,
          timeout: PIP_INSTALL_TIMEOUT_MS,
          env: { ...process.env, PYTHONIOENCODING: 'utf-8' },
        },
      )
    } catch (err) {
      const msg = formatExecError(err)
      failures.push(`${baseDesc} (pip 安装 wheel 失败): ${msg}`)
      if (needCreate) {
        console.error(`[dsh-timing] ${baseDesc} 安装预编译 wheel 失败（可能该 Python 版本暂无成熟 wheel），已清理半成品 venv 并尝试下一个候选...`)
        cleanVenvDir()
      } else {
        console.error(`[dsh-timing] ${baseDesc} 在已有 venv 中安装依赖失败，保留现有 venv 并继续尝试下一个候选...`)
      }
      continue
    }

    const verify = await probePython(VENV_PYTHON, [], DEPS_CHECK_CODE)
    if (!verify.ok) {
      const msg = formatExecError(verify.error)
      failures.push(`${baseDesc} (依赖导入校验失败): ${msg}`)
      if (needCreate) {
        console.error(`[dsh-timing] ${baseDesc} 依赖导入校验未通过，已清理半成品 venv 并尝试下一个候选...`)
        cleanVenvDir()
      } else {
        console.error(`[dsh-timing] ${baseDesc} 依赖导入校验未通过，保留现有 venv 避免误删...`)
      }
      continue
    }

    console.error(`[dsh-timing] 私有 Python 环境已就绪（基座：${baseDesc}）：${VENV_PYTHON}`)
    return [VENV_PYTHON, []]
  }

  const summary = failures.join('\n- ')
  const hint = isCustomBase
    ? `请确认 DSH_TIMING_PYTHON 指向的 Python 版本有可用预编译 wheel（推荐 Python 3.12），或检查网络 / 设置 DSH_TIMING_PIP_INDEX 指定可用 PyPI 镜像源。`
    : `建议安装带成熟预编译 wheel 的 Python 3.12（Windows 推荐），或通过环境变量 DSH_TIMING_PYTHON 指定解释器、DSH_TIMING_PIP_INDEX 指定镜像源。`
  throw new Error(`自动配置私有 Python 环境失败（已尝试 ${candidates.length} 个解释器）：\n- ${summary}\n${hint}`)
}

async function ensurePrivateVenv(candidates, opts = {}) {
  if (!ensureVenvPromise) {
    ensureVenvPromise = bootstrapPrivateVenv(candidates, opts).finally(() => {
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

    const pyCheck = await probePython(customPython, [], PY3_INFO_CODE)
    if (!pyCheck.ok) {
      throw new Error(
        `环境变量指定的 Python（${customPython}）不可用或版本低于 3.9：${formatExecError(pyCheck.error)}\n` +
        `请检查该路径是否正确，或更换为可用的 Python 3（推荐 Python 3.12）。`
      )
    }

    if (existsSync(VENV_PYTHON)) {
      const venvCheck = await probePython(VENV_PYTHON, [], DEPS_CHECK_CODE)
      if (venvCheck.ok) {
        return [VENV_PYTHON, []]
      }
    }
    console.error(`[dsh-timing] 检测到指定解释器（${customPython}）缺少部分依赖，将以它为基座自动配置私有虚拟环境...`)
    return ensurePrivateVenv([[customPython, []]], { isCustomBase: true })
  }

  // 2. Private plugin virtual environment (~/.dsh/cache/dsh-timing-venv)
  if (existsSync(VENV_PYTHON)) {
    const venvCheck = await probePython(VENV_PYTHON, [], DEPS_CHECK_CODE)
    if (venvCheck.ok) {
      return [VENV_PYTHON, []]
    }
  }

  // 3. System Python candidates (prefer stable versions with mature prebuilt scipy wheels)
  const usableCandidates = []
  const seenExecutables = new Set()
  for (const [bin, prefix] of getSystemPythonCandidates()) {
    const pyCheck = await probePython(bin, prefix, PY3_INFO_CODE)
    if (!pyCheck.ok) continue

    const exeKey = (pyCheck.stdout || `${bin}:${prefix.join(' ')}`).toLowerCase()
    if (seenExecutables.has(exeKey)) continue
    seenExecutables.add(exeKey)

    const depsCheck = await probePython(bin, prefix, DEPS_CHECK_CODE)
    if (depsCheck.ok) {
      return [bin, prefix]
    }
    usableCandidates.push([bin, prefix])
  }

  if (usableCandidates.length === 0) {
    throw new Error(
      '未找到可用的 Python 3（>= 3.9）运行环境。请安装 Python 3（Windows 推荐 Python 3.12）并加入系统 PATH，或设置环境变量 DSH_TIMING_PYTHON。'
    )
  }

  // 4. Auto-heal: create private venv with prebuilt wheels, automatically falling back across Python candidates
  return ensurePrivateVenv(usableCandidates)
}

function encodePcm16Wav(channelData, sampleRate) {
  const numChannels = Math.max(1, channelData.length)
  const numFrames = channelData[0]?.length || 0
  const bytesPerSample = 2
  const blockAlign = numChannels * bytesPerSample
  const dataSize = numFrames * blockAlign
  const buf = Buffer.allocUnsafe(44 + dataSize)

  buf.write('RIFF', 0)
  buf.writeUInt32LE(36 + dataSize, 4)
  buf.write('WAVE', 8)
  buf.write('fmt ', 12)
  buf.writeUInt32LE(16, 16) // PCM fmt chunk size
  buf.writeUInt16LE(1, 20) // PCM format
  buf.writeUInt16LE(numChannels, 22)
  buf.writeUInt32LE(sampleRate, 24)
  buf.writeUInt32LE(sampleRate * blockAlign, 28)
  buf.writeUInt16LE(blockAlign, 32)
  buf.writeUInt16LE(16, 34)
  buf.write('data', 36)
  buf.writeUInt32LE(dataSize, 40)

  let offset = 44
  for (let i = 0; i < numFrames; i++) {
    for (let ch = 0; ch < numChannels; ch++) {
      let s = channelData[ch][i] || 0
      if (s > 1) s = 1
      else if (s < -1) s = -1
      buf.writeInt16LE(s < 0 ? Math.round(s * 32768) : Math.round(s * 32767), offset)
      offset += 2
    }
  }
  return buf
}

async function decodeOggToTempWav(audioPath) {
  const { OggVorbisDecoder } = await import('@wasm-audio-decoders/ogg-vorbis')
  const decoder = new OggVorbisDecoder()
  try {
    await decoder.ready
    const raw = readFileSync(audioPath)
    const { channelData, sampleRate, errors } = await decoder.decodeFile(new Uint8Array(raw.buffer, raw.byteOffset, raw.byteLength))
    if (!channelData || !channelData.length || !channelData[0]?.length) {
      const errMsg = errors?.length ? errors.map((e) => e.message || String(e)).join('; ') : 'empty decoded output'
      throw new Error(`WASM OGG 解码失败：${errMsg}`)
    }
    const tmpDir = path.join(os.tmpdir(), `dsh-timing-ogg-${randomBytes(6).toString('hex')}`)
    mkdirSync(tmpDir, { recursive: true })
    const stem = path.basename(audioPath, path.extname(audioPath))
    const wavPath = path.join(tmpDir, `${stem}.wav`)
    writeFileSync(wavPath, encodePcm16Wav(channelData, sampleRate || 44100))
    return { tmpDir, wavPath }
  } finally {
    try {
      decoder.free()
    } catch {
      // ignore wasm free error
    }
  }
}

let cachedHasFfmpeg = null
function hasSystemFfmpeg() {
  if (cachedHasFfmpeg !== null) return cachedHasFfmpeg
  const binName = process.platform === 'win32' ? 'ffmpeg.exe' : 'ffmpeg'
  const pathEnv = process.env.PATH || process.env.Path || ''
  const dirs = pathEnv.split(path.delimiter).filter(Boolean)
  cachedHasFfmpeg = dirs.some((d) => existsSync(path.join(d, binName)))
  return cachedHasFfmpeg
}

function oggHasTheoraStream(audioPath) {
  let fd = null
  try {
    fd = openSync(audioPath, 'r')
    const head = Buffer.allocUnsafe(4096)
    const bytesRead = readSync(fd, head, 0, 4096, 0)
    if (bytesRead <= 0) return false
    const slice = head.subarray(0, bytesRead)
    return slice.includes(Buffer.from('theora')) || slice.toString('latin1').toLowerCase().includes('theora')
  } catch {
    return false
  } finally {
    if (fd !== null) {
      try {
        closeSync(fd)
      } catch {
        // ignore close error
      }
    }
  }
}

const WORKER_IDLE_MS = 5 * 60 * 1000
const WORKER_TASK_TIMEOUT_MS = 180_000
let workerProc = null
let workerRl = null
let workerIdleTimer = null
let workerExitHookRegistered = false
let workerQueue = Promise.resolve()

export function stopPersistentWorker() {
  if (workerIdleTimer) {
    clearTimeout(workerIdleTimer)
    workerIdleTimer = null
  }
  if (workerRl) {
    try {
      workerRl.close()
    } catch {
      // ignore
    }
    workerRl = null
  }
  if (workerProc) {
    try {
      workerProc.kill()
    } catch {
      // ignore
    }
    workerProc = null
  }
}

function resetWorkerIdleTimer() {
  if (workerIdleTimer) clearTimeout(workerIdleTimer)
  workerIdleTimer = setTimeout(() => {
    stopPersistentWorker()
  }, WORKER_IDLE_MS)
  workerIdleTimer.unref?.()
}

function ensurePersistentWorker(bin, prefix) {
  if (workerProc && !workerProc.killed && workerProc.exitCode === null) {
    return { proc: workerProc, rl: workerRl }
  }
  stopPersistentWorker()
  const proc = spawn(bin, [...prefix, WRAPPER_SCRIPT, '--worker'], {
    cwd: __dirname,
    stdio: ['pipe', 'pipe', 'pipe'],
    env: { ...process.env, PYTHONIOENCODING: 'utf-8' },
  })
  proc.unref?.()
  const rl = createInterface({ input: proc.stdout, crlfDelay: Infinity })
  proc.once('exit', () => {
    if (workerProc === proc) {
      stopPersistentWorker()
    }
  })
  if (!workerExitHookRegistered) {
    workerExitHookRegistered = true
    process.once('exit', stopPersistentWorker)
  }
  workerProc = proc
  workerRl = rl
  return { proc, rl }
}

function invokeWorkerOnce(bin, prefix, reqObj) {
  const runTask = () => new Promise((resolve, reject) => {
    let settled = false
    let timer = null
    const { proc, rl } = ensurePersistentWorker(bin, prefix)

    const cleanup = () => {
      if (timer) {
        clearTimeout(timer)
        timer = null
      }
      rl.removeListener('line', onLine)
      proc.removeListener('exit', onExit)
      proc.removeListener('error', onError)
    }

    const onLine = (line) => {
      if (settled) return
      settled = true
      cleanup()
      resetWorkerIdleTimer()
      resolve({ stdout: line, stderr: '' })
    }

    const onExit = (code, signal) => {
      if (settled) return
      settled = true
      cleanup()
      stopPersistentWorker()
      reject(new Error(`Python worker exited unexpectedly (code=${code}, signal=${signal})`))
    }

    const onError = (err) => {
      if (settled) return
      settled = true
      cleanup()
      stopPersistentWorker()
      reject(err)
    }

    timer = setTimeout(() => {
      if (settled) return
      settled = true
      cleanup()
      stopPersistentWorker()
      reject(new Error(`Python worker timed out after ${WORKER_TASK_TIMEOUT_MS}ms`))
    }, WORKER_TASK_TIMEOUT_MS)

    rl.once('line', onLine)
    proc.once('exit', onExit)
    proc.once('error', onError)

    try {
      proc.stdin.write(JSON.stringify(reqObj) + '\n')
    } catch (err) {
      onError(err)
    }
  })

  const next = workerQueue.then(runTask, runTask)
  workerQueue = next.catch(() => {})
  return next
}

async function runPythonWrapper(audioPath, outputDir, { highBpm = false, autoHighBpm = true, minBpm, maxBpm } = {}) {
  const [bin, prefix] = await resolvePythonRuntime()
  const buildArgs = (targetAudio, targetOutDir) => {
    const scriptArgs = [WRAPPER_SCRIPT, targetAudio]
    if (targetOutDir) {
      scriptArgs.push(targetOutDir)
    }
    if (highBpm) {
      scriptArgs.push('--high-bpm')
      if (minBpm !== undefined && minBpm !== null) {
        scriptArgs.push('--min-bpm', String(minBpm))
      }
      if (maxBpm !== undefined && maxBpm !== null) {
        scriptArgs.push('--max-bpm', String(maxBpm))
      }
    } else if (autoHighBpm === false) {
      scriptArgs.push('--no-auto-high-bpm')
    }
    return scriptArgs
  }

  const runTarget = async (targetAudio, targetOutDir) => {
    const reqObj = {
      audio_path: targetAudio,
      output_dir: targetOutDir || null,
      high_bpm: Boolean(highBpm),
      auto_high_bpm: autoHighBpm !== false,
      ...(minBpm !== undefined && minBpm !== null ? { min_bpm: Number(minBpm) } : {}),
      ...(maxBpm !== undefined && maxBpm !== null ? { max_bpm: Number(maxBpm) } : {}),
    }
    try {
      const res = await invokeWorkerOnce(bin, prefix, reqObj)
      const parsed = JSON.parse(res.stdout)
      if (parsed && parsed.ok === false) {
        throw new Error(parsed.error || 'Worker analysis failed')
      }
      return res
    } catch (workerErr) {
      // If the worker returned a real analysis/decode error, propagate it so OGG fallback can handle it;
      // only fall back to one-shot subprocess if the worker process itself crashed/timed out.
      const msg = String(workerErr?.message || '')
      if (!msg.includes('Python worker')) {
        throw workerErr
      }
      return execFileAsync(bin, [...prefix, ...buildArgs(targetAudio, targetOutDir)], {
        cwd: __dirname,
        env: { ...process.env, PYTHONIOENCODING: 'utf-8' },
      })
    }
  }

  const ext = path.extname(audioPath).toLowerCase()
  const isOgg = ext === '.ogg' || ext === '.oga'

  // Fast 4KB header pre-check: only pre-decode Theora-embedded OGG via WASM when system ffmpeg is absent;
  // when ffmpeg is installed, let the persistent Python worker decode directly via ffmpeg pipe (faster & preserves metadata).
  if (isOgg && !hasSystemFfmpeg() && oggHasTheoraStream(audioPath)) {
    let tmpDir = null
    try {
      const decoded = await decodeOggToTempWav(audioPath)
      tmpDir = decoded.tmpDir
      const effectiveOutDir = outputDir || path.dirname(audioPath)
      return await runTarget(decoded.wavPath, effectiveOutDir)
    } finally {
      if (tmpDir) {
        try {
          rmSync(tmpDir, { recursive: true, force: true })
        } catch {
          // ignore temp cleanup error
        }
      }
    }
  }

  try {
    return await runTarget(audioPath, outputDir)
  } catch (err) {
    if (!isOgg) {
      throw err
    }
    // Pure-WASM fallback for non-standard / chained .ogg files (zero native DLLs, safe under Windows WDAC)
    let tmpDir = null
    try {
      console.error(`[dsh-timing] Python 解码 ${path.basename(audioPath)} 失败，正在尝试纯 WASM OGG 回退解码...`)
      const decoded = await decodeOggToTempWav(audioPath)
      tmpDir = decoded.tmpDir
      const effectiveOutDir = outputDir || path.dirname(audioPath)
      return await runTarget(decoded.wavPath, effectiveOutDir)
    } catch {
      throw err
    } finally {
      if (tmpDir) {
        try {
          rmSync(tmpDir, { recursive: true, force: true })
        } catch {
          // ignore temp cleanup error
        }
      }
    }
  }
}

const PREVIEW_WHITELIST = new Map()
const PREVIEW_MAX_ENTRIES = 64
let previewServer = null
let previewServerPort = null
let previewServerPromise = null
let exitHookRegistered = false

export function closePreviewServer() {
  if (previewServer) {
    try {
      previewServer.close()
    } catch {
      // ignore close error
    }
  }
  previewServer = null
  previewServerPort = null
  previewServerPromise = null
  PREVIEW_WHITELIST.clear()
}

function ensurePreviewServer() {
  if (previewServer && previewServerPort) {
    return Promise.resolve(previewServerPort)
  }
  if (previewServerPromise) {
    return previewServerPromise
  }

  previewServerPromise = new Promise((resolve, reject) => {
    const server = http.createServer((req, res) => {
      const method = (req.method || 'GET').toUpperCase()
      if (method !== 'GET' && method !== 'HEAD') {
        res.writeHead(405, { 'Content-Type': 'text/plain; charset=utf-8' })
        res.end('Method Not Allowed')
        return
      }

      let pathname = ''
      try {
        pathname = new URL(req.url || '/', 'http://127.0.0.1').pathname
      } catch {
        res.writeHead(400, { 'Content-Type': 'text/plain; charset=utf-8' })
        res.end('Bad Request')
        return
      }

      const match = pathname.match(/^\/r\/([a-f0-9]{12,24})\/[^/]+\.html$/i)
      if (!match) {
        res.writeHead(404, { 'Content-Type': 'text/plain; charset=utf-8' })
        res.end('Not Found')
        return
      }

      const targetPath = PREVIEW_WHITELIST.get(match[1])
      if (!targetPath || !existsSync(targetPath)) {
        res.writeHead(404, { 'Content-Type': 'text/plain; charset=utf-8' })
        res.end('Report Not Found')
        return
      }

      try {
        const htmlBuf = readFileSync(targetPath)
        res.writeHead(200, {
          'Content-Type': 'text/html; charset=utf-8',
          'Content-Length': htmlBuf.byteLength,
          'Cache-Control': 'no-store',
          'X-Content-Type-Options': 'nosniff',
        })
        if (method === 'HEAD') {
          res.end()
        } else {
          res.end(htmlBuf)
        }
      } catch {
        res.writeHead(500, { 'Content-Type': 'text/plain; charset=utf-8' })
        res.end('Failed to Read Report')
      }
    })

    server.once('error', (err) => {
      previewServerPromise = null
      reject(err)
    })

    server.listen(0, '127.0.0.1', () => {
      const addr = server.address()
      previewServer = server
      previewServerPort = typeof addr === 'object' && addr ? addr.port : null
      server.unref()
      if (!exitHookRegistered) {
        exitHookRegistered = true
        process.once('exit', closePreviewServer)
      }
      resolve(previewServerPort)
    })
  })

  return previewServerPromise
}

export async function registerPreviewReport(htmlPath) {
  if (!htmlPath) return null
  const absPath = path.resolve(htmlPath)
  if (!existsSync(absPath)) return null

  const port = await ensurePreviewServer()
  let id = null
  for (const [existingId, existingPath] of PREVIEW_WHITELIST.entries()) {
    if (existingPath === absPath) {
      id = existingId
      break
    }
  }
  if (!id) {
    id = randomBytes(8).toString('hex')
    PREVIEW_WHITELIST.set(id, absPath)
    if (PREVIEW_WHITELIST.size > PREVIEW_MAX_ENTRIES) {
      const oldestKey = PREVIEW_WHITELIST.keys().next().value
      if (oldestKey) PREVIEW_WHITELIST.delete(oldestKey)
    }
  }

  const encodedName = encodeURIComponent(path.basename(absPath))
  return `http://127.0.0.1:${port}/r/${id}/${encodedName}`
}

async function formatToolResponse(parsed) {
  let previewUrl = null
  try {
    previewUrl = await registerPreviewReport(parsed.html_report_path)
  } catch {
    previewUrl = null
  }

  const lines = []
  if (previewUrl) {
    lines.push(`preview_url: ${previewUrl}`)
  }
  lines.push(`html_path: ${parsed.html_report_path}`)
  lines.push(`json_path: ${parsed.json_report_path}`)
  lines.push('')
  lines.push(parsed.summary_markdown)
  return lines.join('\n')
}

export function apply(ctx) {
  ctx.on?.('dispose', () => {
    closePreviewServer()
    stopPersistentWorker()
  })

  ctx.tools.register(defineTool({
    name: 'analyze_song',
    description:
      'Analyze an audio file for rhythm-game mapping and music production: steady BPM, exact offset, variable tempo timing points, built-in midband modulation auto-routing to 200–3000 BPM high-BPM hybrid mode when ultra-fast Speedcore/Extratone pulses are detected, meter/swing/subdivision, NPS bursts, triplet & stop gimmicks, genre & PreviewTime recommendation, and generate a self-contained offline interactive HTML workbench. If this is the user\'s first time running the plugin, briefly tell them before calling this tool that first run will auto-configure a private Python environment using the fastest PyPI mirror (about 15–30 seconds).',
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
      auto_high_bpm: {
        type: 'boolean',
        description: 'Optional toggle for automatic midband modulation routing to high-BPM hybrid mode (defaults to true). Set to false to strictly stay in regular mode.',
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
      const autoHighBpm = args.auto_high_bpm !== false

      try {
        const { stdout } = await runPythonWrapper(audioPath, outputDir, { autoHighBpm })
        const parsed = JSON.parse(stdout)
        return await formatToolResponse(parsed)
      } catch (err) {
        const detail = formatExecError(err)
        throw new Error(
          `[dsh-timing] 分析失败：${detail}\n` +
          `提示：常规 MP3/WAV/FLAC/OGG 无需安装 ffmpeg，首次运行会自动配置私有 Python 环境（${VENV_DIR}）；如需指定自定义解释器可设置环境变量 DSH_TIMING_PYTHON，如需指定镜像源可设置 DSH_TIMING_PIP_INDEX。`
        )
      }
    },
  }))

  ctx.tools.register(defineTool({
    name: 'analyze_high_bpm',
    description:
      'Dedicated high-BPM audio analyzer (200–3000 BPM) for Speedcore, Splittercore, Extratone, and hybrid gimmick tracks (e.g. Hello (BPM) 2024). Uses 44.1kHz sub-millisecond envelope modulation spectrum + phase-folding offset estimation, fuses high-confidence >=300 BPM segments into regular V2 segments, exports osu!/Phigros RPE/Malody/StepMania timing points, and generates an offline interactive HTML workbench. If this is the user\'s first time running the plugin, briefly tell them before calling this tool that first run will auto-configure a private Python environment using the fastest PyPI mirror (about 15–30 seconds).',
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
      min_bpm: {
        type: 'number',
        description: 'Optional minimum BPM search bound for the high-BPM engine. Defaults to 200.',
      },
      max_bpm: {
        type: 'number',
        description: 'Optional maximum BPM search bound for the high-BPM engine. Defaults to 3000.',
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
      const minBpm = args.min_bpm !== undefined ? Number(args.min_bpm) : undefined
      const maxBpm = args.max_bpm !== undefined ? Number(args.max_bpm) : undefined

      try {
        const { stdout } = await runPythonWrapper(audioPath, outputDir, {
          highBpm: true,
          minBpm: Number.isFinite(minBpm) ? minBpm : undefined,
          maxBpm: Number.isFinite(maxBpm) ? maxBpm : undefined,
        })
        const parsed = JSON.parse(stdout)
        return await formatToolResponse(parsed)
      } catch (err) {
        const detail = formatExecError(err)
        throw new Error(
          `[dsh-timing] 高速 BPM 分析失败：${detail}\n` +
          `提示：常规 MP3/WAV/FLAC/OGG 无需安装 ffmpeg，首次运行会自动配置私有 Python 环境（${VENV_DIR}）；如需指定自定义解释器可设置环境变量 DSH_TIMING_PYTHON，如需指定镜像源可设置 DSH_TIMING_PIP_INDEX。`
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
