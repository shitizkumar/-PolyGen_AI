import assert from 'node:assert/strict'
import { spawn } from 'node:child_process'
import { existsSync } from 'node:fs'
import { mkdtemp, readFile, rm, writeFile } from 'node:fs/promises'
import { createServer } from 'node:net'
import { tmpdir } from 'node:os'
import { dirname, join, resolve } from 'node:path'
import { setTimeout as wait } from 'node:timers/promises'
import { fileURLToPath } from 'node:url'
import { build, preview } from 'vite'

const frontend = fileURLToPath(new URL('..', import.meta.url))
const root = dirname(resolve(frontend))
const temporaryRoot = resolve(tmpdir())
const scratch = await mkdtemp(join(temporaryRoot, 'polygen-browser-'))
const children = []
let server
let devTools

function launch(command, args, options = {}) {
  const child = spawn(command, args, { stdio: 'inherit', windowsHide: true, ...options })
  child.on('error', error => console.error(error.message))
  children.push(child)
  return child
}

async function until(label, op, deadline = Date.now() + 30_000) {
  do {
    const value = await op()
    if (value) return value
    await wait(150)
  } while (Date.now() < deadline)
  throw new Error(`Timed out waiting for ${label}`)
}

async function freePort() {
  const socket = createServer()
  await new Promise((done, fail) => socket.once('error', fail).listen(0, '127.0.0.1', done))
  const { port } = socket.address()
  await new Promise((done, fail) => socket.close(error => error ? fail(error) : done()))
  return port
}

async function connect(url) {
  const ws = new WebSocket(url)
  await new Promise((done, fail) => {
    ws.addEventListener('open', done, { once: true })
    ws.addEventListener('error', fail, { once: true })
  })
  let sequence = 0
  const calls = new Map()
  ws.addEventListener('message', event => {
    const reply = JSON.parse(event.data)
    calls.get(reply.id)?.(reply)
  })
  return {
    close: () => ws.close(),
    async send(method, params = {}) {
      const id = ++sequence
      try {
        return await new Promise((done, fail) => {
          const timeout = setTimeout(() => fail(new Error(`No response to ${method}`)), 10_000)
          calls.set(id, reply => {
            clearTimeout(timeout)
            if (reply.error) fail(new Error(reply.error.message))
            else done(reply.result)
          })
          ws.send(JSON.stringify({ id, method, params }))
        })
      } finally {
        calls.delete(id)
      }
    },
  }
}

try {
  const browser = process.env.POLYGEN_BROWSER
  assert(browser, 'Set POLYGEN_BROWSER to a Chromium, Chrome or Edge executable.')
  const venv = join(root, '.venv', process.platform === 'win32' ? 'Scripts/python.exe' : 'bin/python')
  const python = process.env.POLYGEN_PYTHON || (existsSync(venv) ? venv : 'python')
  const apiPort = await freePort()
  const api = `http://127.0.0.1:${apiPort}`
  const env = Object.fromEntries(Object.entries(process.env).filter(([key]) => !/^(SD_|POLYGEN_)/i.test(key)))
  env.POLYGEN_ARTIFACT_DIR = join(scratch, 'artifacts')
  launch(python, ['-B', '-m', 'uvicorn', 'backend.main:app', '--host', '127.0.0.1',
    '--port', String(apiPort), '--no-access-log'], { cwd: root, env })
  await until('the API', async () => (await fetch(`${api}/health`).catch(() => null))?.ok)

  const outDir = join(scratch, 'dist')
  const bundle = await build({ root: frontend, configLoader: 'native', build: { outDir } })
  const chunks = bundle.output.filter(item => item.type === 'chunk')
  const entry = chunks.find(item => item.isEntry)
  assert(entry && Buffer.byteLength(entry.code) < 260_000, 'Application entry exceeds 260 kB.')
  assert(chunks.every(item => Buffer.byteLength(item.code) < 500_000), 'A JavaScript chunk exceeds 500 kB.')
  server = await preview({
    root: frontend,
    configLoader: 'native',
    build: { outDir },
    preview: {
      host: '127.0.0.1',
      port: 0,
      proxy: { '/api': { target: api, rewrite: path => path.replace(/^\/api/, '') } },
    },
  })
  const url = `http://127.0.0.1:${server.httpServer.address().port}`
  const profile = join(scratch, 'profile')
  const args = [
    '--headless=new', '--no-first-run', '--no-default-browser-check', '--disable-background-networking',
    '--enable-unsafe-swiftshader', '--use-angle=swiftshader', '--remote-debugging-port=0',
    `--user-data-dir=${profile}`, 'about:blank',
  ]
  if (process.env.POLYGEN_BROWSER_NO_SANDBOX === '1') args.unshift('--no-sandbox')
  launch(browser, args, { stdio: 'ignore' })
  const portFile = join(profile, 'DevToolsActivePort')
  const portInfo = await until('Chromium DevTools', () => readFile(portFile, 'utf8').catch(() => null))
  const debug = `http://127.0.0.1:${portInfo.split(/\s/)[0]}`
  const tabs = await (await fetch(`${debug}/json/list`)).json()
  devTools = await connect(tabs.find(tab => tab.type === 'page').webSocketDebuggerUrl)

  const send = (method, params) => devTools.send(method, params)
  const evaluate = async expression => {
    const result = await send('Runtime.evaluate', { expression, returnByValue: true, awaitPromise: true })
    assert(!result.exceptionDetails, result.exceptionDetails?.text)
    return result.result.value
  }
  await send('Page.navigate', { url })
  await until('the production UI', () => evaluate('document.body?.textContent.includes("Backend: Online")'))
  await evaluate('document.querySelector(".viewer").scrollIntoView()')
  await until('the initial viewer canvas', () => evaluate('!!document.querySelector(".viewer canvas")'))
  const loadedChunk = name => evaluate(
    `performance.getEntriesByType("resource").some(entry => entry.name.includes("/assets/${name}-"))`,
  )
  assert.equal(await loadedChunk('ObjModel'), false)
  assert.equal(await loadedChunk('GlbModel'), false)
  const obj = join(scratch, 'triangle.obj')
  await writeFile(obj, 'v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n')
  const { root: documentNode } = await send('DOM.getDocument')
  const { nodeId } = await send('DOM.querySelector', { nodeId: documentNode.nodeId, selector: 'input[type=file]' })
  await send('DOM.setFileInputFiles', { nodeId, files: [obj] })
  await until('the lazy OBJ chunk', () => loadedChunk('ObjModel'))
  assert.equal(await loadedChunk('GlbModel'), false)
  await evaluate('document.querySelector("#texture-prompt").focus()')
  await send('Input.insertText', { text: 'blue ceramic' })
  await until('the enabled submit button', () => evaluate('!document.querySelector("button[type=submit]").disabled'))
  await evaluate('document.querySelector("button[type=submit]").click()')

  const href = await until('the GLB download link', () => evaluate(
    'document.querySelector("a[download]")?.getAttribute("href")',
  ))
  const previewPath = href.split('?')[0]
  await until('GLB preview fetch and canvas', () => evaluate(
    `performance.getEntriesByName(location.origin + ${JSON.stringify(previewPath)}).some(entry => entry.responseStatus === 200)
      && !!document.querySelector(".viewer canvas")`,
  ))
  assert.equal(await loadedChunk('GlbModel'), true)
  await send('Browser.setDownloadBehavior', { behavior: 'allow', downloadPath: scratch })
  await evaluate('document.querySelector("a[download]").click()')
  const downloaded = join(scratch, previewPath.split('/').at(-1))
  const glb = await until('the browser download', () => readFile(downloaded).catch(() => null))
  assert.equal(glb.toString('ascii', 0, 4), 'glTF')
  assert.equal(glb.readUInt32LE(8), glb.length)
  assert.equal(await evaluate('document.querySelector("[role=alert]")?.textContent || ""'), '')
  console.log(`Browser passed: uploaded OBJ, fetched GLB preview and downloaded ${glb.length} bytes.`)
} finally {
  devTools?.close()
  await server?.close()
  await Promise.all(children.map(async child => {
    if (child.exitCode !== null || child.signalCode !== null || !child.pid) return
    await Promise.race([new Promise(done => {
      child.once('exit', done)
      child.kill()
    }), wait(4000)])
  }))
  assert.equal(dirname(scratch), temporaryRoot)
  assert(scratch.startsWith(join(temporaryRoot, 'polygen-browser-')))
  await rm(scratch, { recursive: true, force: true, maxRetries: 8, retryDelay: 250 })
}
