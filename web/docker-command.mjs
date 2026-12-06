export function dockerCommand(image, os, currentUser = false) {
  const windows = os === 'windows'
  const home = currentUser ? '/tmp' : '/root'
  const args = ['docker run --rm']
  const prepare = []
  if (os === 'linux') args.push('--device /dev/kfd --device /dev/dri/renderD128')
  if (currentUser) {
    prepare.push('mkdir -p "$HOME/models" "$HOME/.config/snowllm"')
    args.push('--user "$(id -u):$(id -g)" -e HOME=/tmp')
    if (os === 'linux') args.push('--group-add "$(stat -c %g /dev/kfd)" --group-add "$(stat -c %g /dev/dri/renderD128)"')
  }
  args.push('-p 127.0.0.1:8000:8000 -p 127.0.0.1:8001:8001')
  args.push(windows ? '-v "${HOME}/models:/root/models" -v "${env:APPDATA}/SnowLLM:/root/.config/snowllm"'
    : `-v "$HOME/models:${home}/models" -v "$HOME/.config/snowllm:${home}/.config/snowllm"`)
  args.push(image + ' webui --host 0.0.0.0 --admin-host 0.0.0.0')
  return [...prepare, args.join(windows ? ' ' : ' \\\n  ')].join(' && \\\n')
}
