import assert from 'node:assert/strict'
import { spawn } from 'node:child_process'
import { createHash } from 'node:crypto'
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
          const timeout = setTimeout(() => fail(new Error(`No response to ${method}`)), 25_000)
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
    '--enable-unsafe-swiftshader', '--use-angle=swiftshader', '--remote-debugging-port=0', '--window-size=1280,900',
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
    assert(!result.exceptionDetails, result.exceptionDetails?.exception?.description || result.exceptionDetails?.text)
    return result.result.value
  }
  await send('Page.enable')
  await send('Performance.enable')
  await send('Page.addScriptToEvaluateOnNewDocument', { source: `
    window.renderStats = { draws: 0, texturesDeleted: 0 };
    for (const [method, counter] of [
      ["drawElements", "draws"], ["drawArrays", "draws"], ["deleteTexture", "texturesDeleted"],
    ]) {
      const gl = WebGL2RenderingContext.prototype;
      const original = gl[method];
      gl[method] = function (...args) {
        window.renderStats[counter]++;
        const result = original.apply(this, args);
        if (counter === "draws" && window.captureFrame && !this.getParameter(this.DRAW_FRAMEBUFFER_BINDING)) {
          window.captureFrame = false;
          queueMicrotask(() => {
            const width = Math.floor(this.drawingBufferWidth / 2);
            const height = Math.floor(this.drawingBufferHeight / 2);
            const pixels = new Uint8Array(width * height * 4);
            this.readPixels(Math.floor(width / 2), Math.floor(height / 2), width, height,
              this.RGBA, this.UNSIGNED_BYTE, pixels);
            window.framePixels = pixels.toBase64();
          });
        }
        return result;
      };
    }
  ` })
  console.log('Opening production UI in Chromium.')
  await send('Page.navigate', { url })
  await until('the production UI', () => evaluate('document.body?.textContent.includes("Backend: Online")'))
  await evaluate('document.querySelector(".viewer").scrollIntoView()')
  await until('sample WebGL draw', () => evaluate('window.renderStats.draws > 0'))
  const loadedChunk = name => evaluate(
    `performance.getEntriesByType("resource").some(entry => entry.name.includes("/assets/${name}-"))`,
  )
  assert.equal(await loadedChunk('ObjModel'), false)
  assert.equal(await loadedChunk('GlbModel'), false)
  const obj = join(scratch, 'tetrahedron.obj')
  await writeFile(obj, 'v 0 0 0\nv 1 0 0\nv 0 1 0\nv 0 0 1\nf 1 3 2\nf 1 2 4\nf 1 4 3\nf 2 3 4\n')
  const { root: documentNode } = await send('DOM.getDocument')
  const { nodeId } = await send('DOM.querySelector', { nodeId: documentNode.nodeId, selector: 'input[type=file]' })
  const beforeObj = await evaluate('window.renderStats.draws')
  await send('DOM.setFileInputFiles', { nodeId, files: [obj] })
  await until('the lazy OBJ chunk', () => loadedChunk('ObjModel'))
  await until('OBJ WebGL draw', () => evaluate(`window.renderStats.draws > ${beforeObj}`))
  assert.equal(await loadedChunk('GlbModel'), false)
  await evaluate('document.querySelector("#texture-prompt").focus()')
  await send('Input.insertText', { text: 'weathered copper' })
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
  const waitForMaps = count => until(`${count} texture previews`, () => evaluate(
    `document.querySelectorAll(".texture-previews canvas:not([hidden])").length === ${count}`,
  ))
  await waitForMaps(1)
  assert(await evaluate('document.querySelector("#normalStrength").disabled'))
  assert.equal(await evaluate('document.querySelector(".pbr-toggle input").checked'), false)
  const legacyName = decodeURIComponent(previewPath.split('/').at(-1))

  console.log('Generating offline PBR and checking material edits.')
  await evaluate('document.querySelector(".pbr-toggle input").click()')
  const start = await evaluate('performance.now()')
  await evaluate('document.querySelector("button[type=submit]").click()')
  await waitForMaps(4)
  const generationMs = await evaluate(`performance.now() - ${start}`)
  const pbrName = await evaluate('document.querySelector("a[download]").download')
  const previewMs = await evaluate(`performance.now() - performance.getEntriesByName(
    document.querySelector("a[download]").href.split("?")[0]
  ).at(-1).startTime`)
  assert.deepEqual(await evaluate(
    '[...document.querySelectorAll(".texture-previews small")].map(item => item.textContent)',
  ), Array(4).fill('Procedural'))

  const capture = async action => {
    await evaluate('window.framePixels = null; window.captureFrame = true')
    await action()
    const pixels = await until('WebGL framebuffer readback', () => evaluate('window.framePixels'))
    await evaluate('window.framePixels = null')
    return createHash('sha256').update(pixels).digest('hex')
  }
  await evaluate('document.querySelector(".viewer").scrollIntoView({ block: "center" })')
  await wait(400)
  const original = await capture(() => evaluate('document.querySelector(".viewer-toolbar button").click()'))
  let previous = original
  for (const [id, key, expected] of [
    ['roughness', 'Home', '0'], ['metalness', 'Home', '0'], ['normalStrength', 'End', '2'],
  ]) {
    await evaluate(`document.getElementById("${id}").focus({preventScroll:true})`)
    const keyCode = key === 'Home' ? 36 : 35
    const current = await capture(() => send(
      'Input.dispatchKeyEvent', { type: 'keyDown', key, code: key, windowsVirtualKeyCode: keyCode },
    ))
    await send('Input.dispatchKeyEvent', { type: 'keyUp', key, code: key, windowsVirtualKeyCode: keyCode })
    assert.equal(await evaluate(`document.getElementById("${id}").value`), expected)
    assert.notEqual(current, previous, `${id} did not change the rendered model`)
    previous = current
  }
  const reset = await capture(() => evaluate('document.querySelector(".material-heading button").click()'))
  assert.equal(reset, original, 'Reset did not restore the original render')

  const heap = async () => {
    await send('HeapProfiler.collectGarbage')
    const { metrics } = await send('Performance.getMetrics')
    return metrics.find(metric => metric.name === 'JSHeapUsedSize').value
  }
  const heapBefore = await heap()
  const idleDraws = await evaluate('window.renderStats.draws')
  await wait(500)
  assert.equal(await evaluate('window.renderStats.draws'), idleDraws, 'Idle viewer kept drawing')
  const toggleRotation = () => evaluate('document.querySelector(".viewer-toolbar [aria-pressed]").click()')
  await toggleRotation()
  const frameMs = await evaluate(`new Promise(resolve => {
    const intervals = [];
    let previous;
    function frame(now) {
      if (previous !== undefined) intervals.push(now - previous);
      previous = now;
      if (intervals.length === 30) resolve(intervals);
      else requestAnimationFrame(frame);
    }
    requestAnimationFrame(frame);
  })`)
  await toggleRotation()
  const beforeSwitch = await evaluate('window.renderStats.texturesDeleted')
  await until('both generated exports in the list', () => evaluate(
    'document.querySelector("#glb-export").options.length >= 3',
  ))
  for (let cycle = 0; cycle < 3; cycle++) {
    for (const [name, count] of [[legacyName, 1], [pbrName, 4]]) {
      await evaluate(`(() => {
        const select = document.querySelector("#glb-export");
        select.value = ${JSON.stringify(name)};
        select.dispatchEvent(new Event("change", { bubbles: true }));
      })()`)
      await waitForMaps(count)
    }
  }
  await wait(1000)
  const heapAfter = await heap()
  const texturesDeleted = await evaluate(`window.renderStats.texturesDeleted - ${beforeSwitch}`)
  assert(texturesDeleted >= 12, 'Expected WebGL texture disposal on model switches')
  await send('Emulation.setDeviceMetricsOverride', {
    width: 390, height: 844, deviceScaleFactor: 1, mobile: true,
  })
  await until('mobile layout', () => evaluate('window.screen.width === 390'))
  const mobileWidth = await evaluate('document.documentElement.scrollWidth')
  assert(mobileWidth <= 390, `390 px mobile layout overflowed to ${mobileWidth} px`)
  await send('Emulation.clearDeviceMetricsOverride')

  await send('Browser.setDownloadBehavior', { behavior: 'allow', downloadPath: scratch })
  await evaluate('document.querySelector("a[download]").click()')
  const downloaded = join(scratch, pbrName)
  const glb = await until('the browser download', () => readFile(downloaded).catch(() => null))
  assert.equal(glb.toString('ascii', 0, 4), 'glTF')
  assert.equal(glb.readUInt32LE(8), glb.length)
  const json = JSON.parse(glb.toString('utf8', 20, 20 + glb.readUInt32LE(12)))
  assert.equal(json.images.length, 3)
  assert(json.images.every(image => image.bufferView !== undefined && !image.uri))
  assert.equal(await evaluate('document.querySelector("[role=alert]")?.textContent || ""'), '')

  const mode = label => evaluate(`[...document.querySelectorAll(".input-modes button")]
    .find(button => button.textContent === ${JSON.stringify(label)}).click()`)
  await mode('Text-to-3D')
  await until('native text form', () => evaluate(
    'document.querySelector("#text-provider")?.value === "native" && document.querySelector(".texture-form [role=status]").textContent.includes("Offline")',
  ))
  await evaluate('document.querySelector("#shape-prompt").focus()')
  await send('Input.insertText', { text: 'a dragon with feathers' })
  await evaluate('document.querySelector(".texture-form button[type=submit]").click()')
  await until('explicit unsupported prompt error', () => evaluate(
    'document.querySelector("[role=alert]")?.textContent.includes("Unknown object") && !document.querySelector("a[download]")',
  ))
  await evaluate('document.querySelector("#shape-prompt").select()')
  await send('Input.insertText', { text: 'a ceramic lamp on a wooden table beside a blue steel box' })
  await evaluate('document.querySelector(".texture-form button[type=submit]").click()')
  await until('text composition rendered', () => evaluate(
    'document.querySelector(".generation-message")?.textContent.includes("Native composition") && !!document.querySelector("a[download]") && !!document.querySelector(".material-inspector")',
  ))
  await evaluate('document.querySelector(".texture-form button[type=submit]").click()')
  await until('cached composition', () => evaluate(
    'document.querySelector(".generation-message")?.textContent.includes("Cached")',
  ))
  await evaluate(`(() => {
    const selector = document.querySelector("#text-provider");
    selector.value = "shap-e";
    selector.dispatchEvent(new Event("change", { bubbles: true }));
  })()`)
  await until('disabled text inference', () => evaluate(
    'document.querySelector(".texture-form [role=status]").textContent.includes("not configured") && document.querySelector("button[type=submit]").disabled',
  ))
  await mode('Image-to-3D')
  await evaluate(`document.querySelector('[aria-label="Image workflow"] button:first-child').click()`)
  const photo = join(scratch, 'object.png')
  await writeFile(photo, Buffer.from('iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+jRZcAAAAASUVORK5CYII=', 'base64'))
  const imageInput = await send('DOM.querySelector', { nodeId: documentNode.nodeId, selector: '#image-input' })
  await send('DOM.setFileInputFiles', { nodeId: imageInput.nodeId, files: [photo] })
  await until('image preview and explicit inference unavailability', () => evaluate(
    'document.querySelector(".input-previews img")?.naturalWidth === 1 && document.querySelector(".texture-form [role=status]").textContent.includes("unavailable") && document.querySelector("button[type=submit]").disabled',
  ))
  assert.equal(await evaluate('document.querySelector(".viewer canvas")'), null)
  const alternateImages = await evaluate(`(() => {
    const canvas = document.createElement("canvas");
    canvas.width = canvas.height = 8;
    const context = canvas.getContext("2d");
    context.fillStyle = "#675bbc";
    context.fillRect(0, 0, 8, 8);
    return ["image/jpeg", "image/webp"].map(type => canvas.toDataURL(type));
  })()`)
  const photos = [photo]
  for (const [index, extension] of ['jpeg', 'webp'].entries()) {
    assert(alternateImages[index].startsWith(`data:image/${extension};base64,`))
    const path = join(scratch, `object.${extension}`)
    await writeFile(path, Buffer.from(alternateImages[index].split(',')[1], 'base64'))
    photos.push(path)
  }
  await send('DOM.setFileInputFiles', { nodeId: imageInput.nodeId, files: photos })
  await until('JPG, PNG and WebP previews and multi-view status', () => evaluate(`(() => {
    const previews = [...document.querySelectorAll(".input-previews img")];
    return previews.length === 3 && previews.every(image => image.naturalWidth > 0) &&
      document.querySelector(".texture-form [role=status]").textContent.includes("Multi-view") &&
      document.querySelector("button[type=submit]").disabled;
  })()`))

  await evaluate(`document.querySelector('[aria-label="Image workflow"] button:last-child').click()`)
  const hybridPng = await evaluate(`(() => {
    const canvas = document.createElement("canvas");
    canvas.width = canvas.height = 128;
    const context = canvas.getContext("2d");
    context.fillStyle = "#eee";
    context.fillRect(0,0,128,128);
    const gradient = context.createLinearGradient(32,32,96,96);
    gradient.addColorStop(0,"#175784");
    gradient.addColorStop(1,"#b54336");
    context.fillStyle = gradient;
    context.fillRect(32,27,64,74);
    return canvas.toDataURL("image/png").split(",")[1];
  })()`)
  const hybridPhoto = join(scratch, 'hybrid-panel.png')
  await writeFile(hybridPhoto, Buffer.from(hybridPng, 'base64'))
  const hybridInput = await send('DOM.querySelector', {
    nodeId: documentNode.nodeId, selector: '.hybrid-form input[type=file]',
  })
  await send('DOM.setFileInputFiles', { nodeId: hybridInput.nodeId, files: [hybridPhoto] })
  await until('hybrid reference preview', () => evaluate('document.querySelector(".hybrid-form img")?.naturalWidth === 128'))
  await evaluate(`(() => {
    const method = document.querySelector(".hybrid-form select");
    method.value = "extrusion";
    method.dispatchEvent(new Event("change", { bubbles: true }));
  })()`)
  await evaluate('document.querySelector(".hybrid-form button[type=submit]").click()')
  await until('hybrid projected model', () => evaluate(
    'document.querySelector(".generation-message")?.textContent.includes("Hybrid GLB ready") && !!document.querySelector(".material-inspector") && !!document.querySelector(".hybrid-results tr")',
  ))
  const afterScore = await evaluate('document.querySelector(".hybrid-results tbody td").textContent')
  await evaluate('document.querySelector(".hybrid-comparison button:first-child").click()')
  await until('interactive baseline model', () => evaluate(
    'document.querySelector(".hybrid-comparison button:first-child").getAttribute("aria-pressed") === "true" && !!document.querySelector(".material-inspector")',
  ))
  assert(Number(afterScore) > Number(await evaluate('document.querySelector(".hybrid-results tbody td").textContent')))
  await evaluate('document.querySelector(".hybrid-form button[type=submit]").click()')
  await until('hybrid cache reuse', () => evaluate('document.querySelector(".generation-message")?.textContent.includes("from cache")'))
  await until('routing budget and cache dashboard', () => evaluate(
    'document.querySelector(".routing-usage")?.textContent.includes("Selected engine hybrid") && document.querySelector(".routing-usage")?.textContent.includes("Budget charged") && document.querySelector(".routing-usage")?.textContent.includes("Cache hit")',
  ))

  await mode('Native Generation')
  await until('native catalog and form', () => evaluate(
    'document.querySelector(".native-form fieldset")?.disabled === false && document.querySelectorAll(".native-form select").length === 4',
  ))
  const nativeDraws = await evaluate('window.renderStats.draws')
  await evaluate('document.querySelector(".native-form button[type=submit]").click()')
  await until('native GLB preview and download', () => evaluate(
    `document.querySelector(".generation-message")?.textContent.includes("Native procedural GLB ready") &&
      !!document.querySelector("a[download]") && window.renderStats.draws > ${nativeDraws}`,
  ))

  // Simulate absent backend while keeping the production frontend available locally.
  await send('Network.enable')
  await send('Network.setBlockedURLs', { urls: [`${url}/api/*`] })
  assert(await evaluate('fetch("/api/health").then(() => false, () => true)'))
  await mode('Asset Library')
  await until('first fifteen thumbnails of one hundred assets', () => evaluate(
    'document.querySelectorAll(".asset-grid canvas").length === 15 && document.querySelector(".library-pagination").textContent.includes("of 100")',
  ))
  await evaluate('document.querySelector(".library-pagination button:last-child").click()')
  await until('second page of assets', () => evaluate(
    'document.querySelector(".library-pagination span").textContent.includes("16")',
  ))
  await evaluate(`(() => {
    const category = document.querySelector(".library-filters select");
    category.value = "Furniture";
    category.dispatchEvent(new Event("change", { bubbles: true }));
  })()`)
  await until('category filter', () => evaluate(
    'document.querySelector(".library-pagination span")?.textContent.includes("of 23")',
  ))
  await evaluate('document.querySelector(".library-filters input").focus()')
  await send('Input.insertText', { text: 'chair' })
  await until('library search', () => evaluate('document.querySelectorAll(".asset-grid button").length === 2'))
  const drawsBeforeAsset = await evaluate('window.renderStats.draws')
  await evaluate('document.querySelector(".asset-grid button").click()')
  await until('interactive offline asset', () => evaluate(
    `!!document.querySelector(".material-controls input[type=color]") && window.renderStats.draws > ${drawsBeforeAsset}`,
  ))
  await evaluate('document.getElementById("roughness").focus({ preventScroll: true })')
  await send('Input.dispatchKeyEvent', { type: 'keyDown', key: 'Home', code: 'Home', windowsVirtualKeyCode: 36 })
  await send('Input.dispatchKeyEvent', { type: 'keyUp', key: 'Home', code: 'Home', windowsVirtualKeyCode: 36 })
  assert.equal(await evaluate('document.getElementById("roughness").value'), '0')
  await evaluate('document.querySelector(".viewer-panel > .secondary-button").click()')
  const custom = await until('offline customized GLB', () => readFile(join(scratch, 'chair.glb')).catch(() => null))
  assert.equal(custom.toString('ascii', 0, 4), 'glTF')
  const customTree = JSON.parse(custom.toString('utf8', 20, 20 + custom.readUInt32LE(12)))
  assert(customTree.meshes.length > 1)
  assert(customTree.materials.some(material => material.pbrMetallicRoughness.roughnessFactor === 0))
  await send('Emulation.setDeviceMetricsOverride', { width: 390, height: 844, deviceScaleFactor: 1, mobile: true })
  await until('mobile library layout', () => evaluate('window.screen.width === 390'))
  assert(await evaluate('document.documentElement.scrollWidth <= 390'))

  frameMs.sort((a, b) => a - b)
  console.log(JSON.stringify({
    pbrGenerationAndPreviewMs: Math.round(generationMs),
    pbrFetchToPreviewMs: Math.round(previewMs),
    pbrBytes: glb.length,
    autoRotateMedianFrameMs: (frameMs[14] + frameMs[15]) / 2,
    autoRotateP95FrameMs: frameMs[28],
    postGcHeapBeforeBytes: heapBefore,
    postGcHeapAfterThreeSwitchCyclesBytes: heapAfter,
    webglTextureDeletionsDuringSwitches: texturesDeleted,
  }, null, 2))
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
