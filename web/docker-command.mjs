export const dockerDefaults = {
  version: '0.4.7', apiPort: '8000', uiPort: '8001', currentUser: false,
}

export const dockerPaths = {
  linux: { models: '$HOME/models', config: '$HOME/.config/snowllm' },
  windows: { models: '${HOME}/models', config: '${env:APPDATA}/SnowLLM' },
}

function validPath(path, windows) {
  if (!path) return true
  if (/[\x00-\x1f]/.test(path)) return false
  return windows ? /^[A-Za-z]:[\\/][^:"<>|?*‘’‚‛]*$/.test(path) : /^\/[^:]*$/.test(path)
}

export function dockerCommand(options) {
  const { os, version, apiPort, uiPort, models, config } = options
  const windows = os === 'windows'
  if (!/^\d+\.\d+\.\d+(?:\.dev\d+)?$/.test(version)) return { error: 'version' }
  for (const port of [apiPort, uiPort]) {
    if (!/^[1-9]\d{0,4}$/.test(port) || Number(port) > 65535) return { error: 'port' }
  }
  if (Number(apiPort) === Number(uiPort)) return { error: 'duplicate' }
  if (!validPath(models, windows) || !validPath(config, windows)) return { error: 'path' }

  const currentUser = !windows && options.currentUser
  const home = currentUser ? '/tmp' : '/root'
  const image = 'ghcr.io/snowllm/snowllm:' + version
  const tokens = []
  const add = (kind, text) => tokens.push({ kind, text })
  const next = () => add('operator', windows ? ' `\n  ' : ' \\\n  ')
  function flag(name, value) {
    add('flag', name)
    if (value) add('value', ' ' + value)
  }
  function path(key, suffix = '') {
    const input = options[key]
    if (!input) return '"' + dockerPaths[os][key] + suffix + '"'
    // Only the built-in paths should expand shell variables.
    const literal = windows ? input.replaceAll("'", "''") : input.replaceAll("'", "'\\''")
    return "'" + literal + suffix + "'"
  }

  add('command', 'docker pull')
  add('image', ' ' + image)
  add('operator', windows ? '\n' : ' &&\n')
  if (currentUser) {
    add('command', 'mkdir')
    flag(' -p', path('models') + ' ' + path('config'))
    add('operator', ' &&\n')
  }
  add('command', 'docker run')
  flag(' --rm')
  if (!windows) {
    next()
    flag('--device', '/dev/kfd')
    flag(' --device', '/dev/dri/renderD128')
  }
  if (currentUser) {
    next()
    flag('--user', '"$(id -u):$(id -g)"')
    flag(' -e', 'HOME=/tmp')
    next()
    flag('--group-add', '"$(stat -c %g /dev/kfd)"')
    next()
    flag('--group-add', '"$(stat -c %g /dev/dri/renderD128)"')
  }
  next()
  flag('-p', '127.0.0.1:' + apiPort + ':8000')
  flag(' -p', '127.0.0.1:' + uiPort + ':8001')
  next()
  flag('-v', path('models', ':' + home + '/models'))
  next()
  flag('-v', path('config', ':' + home + '/.config/snowllm'))
  next()
  add('image', image)
  add('command', ' webui')
  next()
  flag('--host', '0.0.0.0')
  flag(' --admin-host', '0.0.0.0')
  return { tokens, text: tokens.map(token => token.text).join('') }
}
