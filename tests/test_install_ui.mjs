import { dockerCommand, dockerDefaults } from '../web/docker-command.mjs'
import assert from 'node:assert/strict'
import { readFile } from 'node:fs/promises'
import test from 'node:test'
import vm from 'node:vm'

const source = await readFile(new URL('../web/install-releases.js', import.meta.url), 'utf8')
const { installReleases, supportsTarget, usesSnowTensor } = await import('data:text/javascript;base64,' + Buffer.from(source).toString('base64'))
const latestReleases = data => {
  const { stable, dev } = installReleases(data)
  return { stable: stable[0]?.version ?? null, dev }
}
const wheel = { filename: 'snowllm-0.3.9-py3-none-any.whl', yanked: false }
const report = versions => ({ releases: Object.fromEntries(versions.map(version => [version, [wheel]])) })

test('0.4 releases retain their original runtime', () => {
  for (const version of ['0.4.13', '0.4.14.dev1', '0.4.14.dev2', '0.4.14']) assert.equal(usesSnowTensor(version), false)
  for (const version of ['0.5.0.dev1', '0.5.0', '0.5.1.dev1']) assert.equal(usesSnowTensor(version), true)
})

test('Snow Tensor needs only the HIP runtime from the AMD index', async () => {
  const ui = await readFile(new URL('../web/install-ui.js', import.meta.url), 'utf8')
  const context = vm.createContext({ usesSnowTensor })
  vm.runInContext(ui.slice(ui.indexOf('  var RUNTIME_LINE'), ui.indexOf('  var SNOWLLM_LINE')), context)
  assert.equal(context.runtimeCommand('gfx1151', '0.5.0.dev1'),
    'python -m pip install --index-url https://repo.amd.com/rocm/whl-multi-arch/ "rocm-sdk-core==7.14.0"\n')
  assert.match(context.runtimeCommand('gfx1103', '0.4.14.dev2'), /torch\[device-gfx1103\]/)
})

test('other GPU targets require 0.3.19.dev2, including correct dev and final release ordering', () => {
  for (const target of ['gfx1103', 'gfx1150', 'gfx1152', 'gfx1153']) {
    for (const version of [null, 'invalid', '0.3.9.dev99', '0.3.18', '0.3.18.post1', '0.3.19.dev1']) {
      assert.equal(supportsTarget(version, target), false, `${target}: ${version}`)
    }
    for (const version of ['0.3.19.dev2', '0.3.19.dev10', '0.3.19', '0.3.19.post1', '0.3.20.dev1', '0.4.0']) {
      assert.equal(supportsTarget(version, target), true, `${target}: ${version}`)
    }
  }
  for (const version of [null, '0.3.18', '0.3.19.dev1', '0.3.19.dev2']) {
    assert.equal(supportsTarget(version, 'gfx1151'), true)
  }
})

test('dev is hidden when stable catches up or moves past it', () => {
  assert.deepEqual(latestReleases(report([
    '0.3.9.dev1', '0.3.9.dev10', '0.3.9.dev2', '0.3.9', '0.3.8',
  ])), { stable: '0.3.9', dev: null })
  assert.deepEqual(latestReleases(report([
    '0.3.9', '0.3.10.dev2', '0.3.9.dev99', '0.3.10', '0.3.10.post1',
  ])), { stable: '0.3.10.post1', dev: null })
  assert.deepEqual(latestReleases(report([
    '0.3.19.dev4', '0.3.19', '0.3.20',
  ])), { stable: '0.3.20', dev: null })
})

test('newer dev releases remain visible with numeric version ordering', () => {
  assert.deepEqual(latestReleases(report([
    '0.3.9', '0.3.10.dev2', '0.3.10.dev10', '0.3.10.dev9',
  ])), { stable: '0.3.9', dev: '0.3.10.dev10' })
  assert.deepEqual(latestReleases(report([
    '0.3.19', '0.3.20.dev1',
  ])), { stable: '0.3.19', dev: '0.3.20.dev1' })
})

test('unpublished, yanked, prerelease and incompatible artifacts are excluded', () => {
  const data = report(['0.3.9', '0.3.10.dev2', '0.3.11rc1', 'invalid'])
  Object.assign(data.releases, {
    '0.3.12': [],
    '0.3.13': [{ ...wheel, yanked: true }],
    '0.3.14': [{ filename: 'snowllm-0.3.14.tar.gz' }],
    '0.3.15': [{ filename: 'snowllm-0.3.15-cp314-cp314-win_amd64.whl' }],
    '0.3.16.dev1': [null],
  })
  assert.deepEqual(latestReleases(data), { stable: '0.3.9', dev: '0.3.10.dev2' })
  data.releases['0.3.13'].push(wheel)
  assert.equal(latestReleases(data).stable, '0.3.13')
})

test('stable versions are sorted numerically and show the installable wheel upload date', () => {
  const data = report(['0.3.9', '0.3.10.post1', '0.3.10.dev2', '0.3.10'])
  data.releases['0.3.10'] = [
    { ...wheel, yanked: true, upload_time: '2026-01-01T00:00:00' },
    { ...wheel, upload_time_iso_8601: '2026-11-21T23:30:00.000Z' },
  ]
  assert.deepEqual(installReleases(data).stable.map(({ version, date }) => [version, date]),
    [['0.3.10.post1', ''], ['0.3.10', '2026-11-21'], ['0.3.9', '']])
})

test('Sandbox lists only releases with the shared Web UI command', () => {
  const data = report(['0.1.0.dev2', '0.1.0', '0.4.10', '0.4.12', '0.4.13.dev1'])
  const { stable, dev } = installReleases(data, 'snowllm-sandbox')
  assert.deepEqual(stable.map(release => release.version), ['0.4.12', '0.4.10'])
  assert.equal(dev, '0.4.13.dev1')
})

test('missing channels remain empty and invalid metadata fails visibly', () => {
  assert.deepEqual(latestReleases(report(['0.3.9'])), { stable: '0.3.9', dev: null })
  assert.deepEqual(latestReleases(report(['0.3.9.dev1'])), { stable: null, dev: '0.3.9.dev1' })
  assert.deepEqual(latestReleases(report([])), { stable: null, dev: null })
  for (const data of [null, {}, { releases: [] }, { releases: 'invalid' }]) {
    assert.throws(() => latestReleases(data), /Invalid PyPI/)
  }
})

test('the install selector hides superseded dev and switches its commands to stable', async () => {
  const source = await readFile(new URL('../web/install-ui.js', import.meta.url), 'utf8')
  const render = source.slice(source.indexOf('  function releasesFor('),
    source.indexOf('  document.querySelectorAll(".opts[data-axis] .opt")'))
  function button(value) {
    return { dataset: { value }, setAttribute(name, value) { this[name] = value } }
  }
  for (const [versions, target, expected] of [
    [['0.4.2', '0.4.1'], 'gfx1152', 'stable'],
    [['0.4.1', '0.4.0'], 'gfx1152', 'stable'],
    [['0.3.19.dev4', '0.3.19'], 'gfx1151', 'stable'],
    [['0.3.9', '0.3.24'], 'gfx1151', 'stable'],
    [['0.3.19.dev4', '0.3.20'], 'gfx1103', 'stable'],
    [['0.3.18.dev1', '0.3.18'], 'gfx1103', 'stable'],
    [['0.3.19', '0.3.20.dev1'], 'gfx1151', 'dev'],
    [['0.3.20.dev1'], 'gfx1103', 'dev'],
  ]) {
    const channels = ['stable', 'dev'].map(button)
    const script = button('script')
    const versionsById = Object.fromEntries(['stable', 'dev'].map(channel => [
      channel + '-version', { removeAttribute() {} },
    ]))
    for (const id of ['build-row', 'stable-version-row', 'target-row', 'start-cmd', 'copy-start',
      'guides-label', 'docker-guide', 'sandbox-guide', 'windows-guide', 'wsl-guide']) versionsById[id] = { hidden: false }
    const context = vm.createContext({
      releaseCache: new Map([
        ['snowllm', { state: 'ready', ...installReleases(report(versions)) }],
        ['snowllm-sandbox', { state: 'ready', ...installReleases(report(['0.4.10', '0.4.12', '0.4.13.dev1']), 'snowllm-sandbox') }],
      ]),
      displayedReleases: null, supportsTarget,
      Option: function (text, value) { this.textContent = text; this.value = value },
      choice: { channel: 'dev', os: 'linux', how: 'pip', gpu: target, apu: 'ryzen-ai-max' },
      document: {
        querySelectorAll(selector) {
          if (selector.includes('data-axis="channel"')) return channels
          assert.equal(selector, '.opts[data-axis]')
          return [{ dataset: { axis: 'channel' }, querySelectorAll() { return channels } }]
        },
        querySelector() { return script },
        getElementById(id) { return versionsById[id] },
      },
      stableEl: { replaceChildren(...options) { this.options = options } },
      cmdEl: {}, copyBtn: {}, targetEl: {},
      runtimeCommand: () => '', SNOWLLM_LINE: 'python -m pip install --upgrade ', CURL_LINE: 'curl | sh',
      t: key => key,
    })
    vm.runInContext(render + '\nrenderInstall()', context)
    assert.equal(versionsById['guides-label'].textContent, 'install.usefulLink')
    assert.equal(context.choice.channel, expected, versions.join(', '))
    assert.equal(versionsById['stable-version-row'].hidden, expected === 'dev')
    assert.equal(channels[1].hidden, expected !== 'dev')
    if (target === 'gfx1103' && versions.includes('0.3.18')) {
      assert.equal(context.cmdEl.textContent, '')
      assert.equal(context.copyBtn.disabled, true)
    } else if (expected === 'stable') {
      assert.equal(channels[0]['aria-pressed'], 'true')
      assert.match(context.cmdEl.textContent, /snowllm==/)
      assert.doesNotMatch(context.cmdEl.textContent, /--pre/)
      if (versions.includes('0.3.9')) {
        context.choice.version = '0.3.9'
        vm.runInContext('renderInstall()', context)
        assert.equal(context.cmdEl.textContent, '$ python -m pip install --upgrade "snowllm==0.3.9"')
        context.choice.how = 'script'
        vm.runInContext('renderInstall()', context)
        assert.equal(context.cmdEl.textContent, '$ curl | sh -s -- --version 0.3.9')
        context.choice.gpu = 'gfx1103'
        vm.runInContext('renderInstall()', context)
        assert.equal(context.stableEl.value, '0.3.24')
        assert.equal(context.stableEl.options.find(option => option.value === '0.3.9').disabled, true)
        assert.equal(context.cmdEl.textContent, '$ curl | sh -s -- --version 0.3.24 --target gfx1103')
      }
    } else {
      assert.equal(channels[1]['aria-pressed'], 'true')
      assert.match(context.cmdEl.textContent, /--pre snowllm/)
    }
    context.choice.how = 'sandbox'
    context.choice.channel = 'stable'
    vm.runInContext('renderInstall()', context)
    for (const id of ['build-row', 'stable-version-row', 'target-row']) assert.equal(versionsById[id].hidden, false)
    assert.equal(versionsById['docker-guide'].hidden, true)
    assert.equal(versionsById['sandbox-guide'].hidden, false)
    assert.equal(context.stableEl.value, '0.4.12')
    const setup = '\n$ snowllm-sandbox install --target ' + context.choice.gpu
    assert.equal(context.cmdEl.textContent, '$ python -m pip install --upgrade "snowllm-sandbox==0.4.12"' + setup)
    assert.equal(versionsById['start-cmd'].textContent, '$ snowllm webui')
    assert.equal(context.copyBtn.disabled, false)
    context.choice.version = '0.4.10'
    vm.runInContext('renderInstall()', context)
    assert.equal(context.cmdEl.textContent, '$ python -m pip install --upgrade "snowllm-sandbox==0.4.10"' + setup)
    context.choice.channel = 'dev'
    vm.runInContext('renderInstall()', context)
    assert.equal(versionsById['stable-version-row'].hidden, true)
    assert.equal(context.cmdEl.textContent, '$ python -m pip install --upgrade --pre snowllm-sandbox' + setup)
    for (const os of ['windows', 'wsl2']) {
      context.choice.os = os
      context.choice.how = 'script'
      vm.runInContext('renderInstall()', context)
      assert.equal(context.choice.how, os === 'windows' ? 'pip' : 'script')
      for (const id of ['build-row', 'target-row', 'docker-guide']) assert.equal(versionsById[id].hidden, false)
      assert.equal(versionsById['sandbox-guide'].hidden, true)
      assert.equal(versionsById['guides-label'].textContent, 'install.usefulLinks')
      assert.equal(versionsById['windows-guide'].hidden, os !== 'windows')
      assert.equal(versionsById['wsl-guide'].hidden, os !== 'wsl2')
      assert.equal(versionsById['start-cmd'].textContent, context.copyBtn.disabled ? '' : '$ snowllm webui')
    }
  }
})

test('Installation guides appear below the testing note outside the install selector', async () => {
  const html = await readFile(new URL('../web/index.html', import.meta.url), 'utf8')
  assert.doesNotMatch(html, /data-value="docker"|id="docker-options"/)
  const links = html.match(/id="target-note"[^\n]*<\/p>\s*<p class="note" id="install-guides">(.*?)<\/p>/s)
  assert.ok(links)
  assert.doesNotMatch(html, /pkgs\/container/)
  assert.match(links[1], /id="windows-guide" hidden/)
  assert.ok(links[1].includes('id="wsl-guide" hidden>· <a href="/docs/guides/windows-pagefile#wsl2"'))
  assert.ok(links[1].includes('href="/docs/getting-started/installation#container"'))
  assert.match(html, /data-value="sandbox"[^>]*>Sandbox \(Preview\)<\/button>/)
  assert.match(links[1], /id="sandbox-guide" href="\/docs\/guides\/sandbox"[^>]* hidden/)
})

function dockerScript(overrides) {
  const { text, error } = dockerCommand({ ...dockerDefaults, os: 'linux', ...overrides })
  assert.equal(error, undefined)
  return text
}

test('Docker guide pulls and starts the selected version on loopback', () => {
  const command = dockerScript({ version: '0.4.6' })
  const image = 'ghcr.io/snowllm/snowllm:0.4.6'
  assert.ok(command.startsWith('docker pull ' + image + ' &&\ndocker run --rm'))
  assert.ok(command.includes('--device /dev/kfd --device /dev/dri/renderD128'))
  assert.ok(command.includes('-p 127.0.0.1:8000:8000 -p 127.0.0.1:8001:8001'))
  assert.ok(command.includes('"$HOME/models:/root/models"'))
  assert.ok(command.includes(image + ' webui'))
  assert.ok(command.endsWith('--host 0.0.0.0 --admin-host 0.0.0.0'))
})

test('Rootful Docker uses the host user and creates the same directories it mounts', () => {
  const models = "/mnt/Sam's Models/$(date)"
  const command = dockerScript({ currentUser: true, models, config: '/data/settings' })
  assert.ok(command.includes("mkdir -p '/mnt/Sam'\\''s Models/$(date)' '/data/settings'"))
  assert.ok(command.includes("--user \"$(id -u):$(id -g)\" -e HOME=/tmp"))
  assert.ok(command.includes('--group-add "$(stat -c %g /dev/kfd)"'))
  assert.ok(command.includes("'/mnt/Sam'\\''s Models/$(date):/tmp/models'"))
  assert.ok(command.includes("'/data/settings:/tmp/.config/snowllm'"))
})

test('PowerShell uses Windows paths, host ports and no Linux user or device options', () => {
  const command = dockerScript({
    os: 'windows', currentUser: true, apiPort: '9000', uiPort: '9001', models: "D:\\Sam's Models",
  })
  assert.ok(command.includes("docker run --rm `\n"))
  assert.ok(command.includes('-p 127.0.0.1:9000:8000 -p 127.0.0.1:9001:8001'))
  assert.ok(command.includes("'D:\\Sam''s Models:/root/models'"))
  assert.ok(command.includes('"${env:APPDATA}/SnowLLM:/root/.config/snowllm"'))
  assert.doesNotMatch(command, /--device|--user|--group-add|mkdir|&&/)
})

test('Docker guide blocks invalid versions, ports and mount paths before copying', () => {
  for (const [overrides, error] of [
    [{ version: '0.4.7 && echo' }, 'version'], [{ apiPort: '0' }, 'port'],
    [{ uiPort: '65536' }, 'port'], [{ apiPort: '8001' }, 'duplicate'],
    [{ models: '/mnt:/etc' }, 'path'], [{ config: 'relative' }, 'path'],
    [{ os: 'windows', models: 'D:\\Models\nmore' }, 'path'],
  ]) {
    assert.deepEqual(dockerCommand({ ...dockerDefaults, os: 'linux', ...overrides }), { error })
  }
})
