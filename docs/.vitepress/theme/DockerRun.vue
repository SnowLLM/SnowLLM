<script setup>
import { computed, onMounted, reactive, ref } from 'vue'
import { dockerCommand, dockerDefaults, dockerPaths } from '../../../web/docker-command.mjs'

const props = defineProps({ zh: Boolean })
const os = ref('linux')
const settings = reactive({ ...dockerDefaults })
const paths = reactive({ linux: { models: '', config: '' }, windows: { models: '', config: '' } })
const windows = computed(() => os.value === 'windows')
const command = computed(() => dockerCommand({ ...settings, ...paths[os.value], os: os.value }))
const url = computed(() => 'http://127.0.0.1:' + settings.uiPort)
const errors = computed(() => ({
  version: props.zh ? `请输入已发布的镜像版本号，例如 ${dockerDefaults.version}。` : `Enter a published version number, such as ${dockerDefaults.version}.`,
  port: props.zh ? '端口号必须是 1 到 65535 之间的整数。' : 'Use a port number from 1 to 65535.',
  duplicate: props.zh ? 'API 和 Web UI 需要使用不同的端口。' : 'Choose different ports for the API and Web UI.',
  path: props.zh ? '请填写主机上的绝对路径，或留空使用默认目录。' : 'Enter absolute paths on the host or leave the fields blank to use the defaults.',
}))

onMounted(() => {
  if (/Windows|Win32|Win64/i.test(navigator.userAgent)) os.value = 'windows'
})

function reset() {
  Object.assign(settings, dockerDefaults)
  paths[os.value] = { models: '', config: '' }
}
</script>

<template>
  <section class="docker" :aria-label="zh ? 'Docker 启动命令' : 'Docker launch command'">
    <div class="settings">
      <div class="toolbar">
        <div class="systems" role="group" :aria-label="zh ? '操作系统' : 'Operating system'">
          <button type="button" :aria-pressed="!windows" @click="os = 'linux'">Linux</button>
          <button type="button" :aria-pressed="windows" @click="os = 'windows'">Windows</button>
        </div>
        <button class="reset" type="button" @click="reset">{{ zh ? '恢复默认值' : 'Reset defaults' }}</button>
      </div>
      <div class="fields">
        <label>{{ zh ? '镜像版本' : 'Image version' }}
          <input name="version" v-model.trim="settings.version" list="docker-versions" spellcheck="false">
          <datalist id="docker-versions">
            <option v-for="version in [dockerDefaults.version, '0.4.6', '0.4.2', '0.4.1']" :key="version" :value="version" />
          </datalist>
        </label>
        <label>{{ zh ? 'API 端口' : 'API port' }}
          <input name="apiPort" v-model.trim="settings.apiPort" inputmode="numeric">
        </label>
        <label>{{ zh ? 'Web UI 端口' : 'Web UI port' }}
          <input name="uiPort" v-model.trim="settings.uiPort" inputmode="numeric">
        </label>
        <label class="path">{{ zh ? '模型目录' : 'Models directory' }}
          <input name="models" v-model="paths[os].models" :placeholder="dockerPaths[os].models" spellcheck="false">
        </label>
        <label class="path">{{ zh ? '配置目录' : 'Configuration directory' }}
          <input name="config" v-model="paths[os].config" :placeholder="dockerPaths[os].config" spellcheck="false">
        </label>
      </div>
      <div v-if="!windows" class="permissions">
        <label><input v-model="settings.currentUser" type="checkbox" aria-describedby="docker-permissions">
          {{ zh ? '以当前用户运行（rootful Docker）' : 'Run as the current user (rootful Docker)' }}
        </label>
        <div id="docker-permissions">
          <template v-if="zh">如果没有配置 rootless Docker，勾选后 SnowLLM 会以你的用户和组身份运行，下载的模型和新建的配置文件都归你所有。请确保你能写入这两个目录。已使用 rootless Docker 时无需勾选。</template>
          <template v-else>With rootful Docker, select this option to run SnowLLM with your user and group IDs so you own downloaded models and new configuration files. Make sure you can write to both directories. Leave it unchecked if you use rootless Docker.</template>
        </div>
      </div>
    </div>
    <div v-if="command.error" class="error" role="alert">{{ errors[command.error] }}</div>
    <template v-else>
      <div :class="['preview', windows ? 'language-powershell' : 'language-bash']">
        <button :key="command.text" class="copy" type="button" :title="zh ? '复制命令' : 'Copy command'" :aria-label="zh ? '复制命令' : 'Copy command'"></button>
        <span class="shell">{{ windows ? 'PowerShell' : 'Bash' }}</span>
        <pre tabindex="0"><code><span v-for="(token, i) in command.tokens" :key="i" :class="token.kind">{{ token.text }}</span></code></pre>
      </div>
      <div class="address">{{ zh ? '启动后打开' : 'After startup, open' }} <a :href="url" target="_blank" rel="noreferrer">{{ url }}</a></div>
    </template>
  </section>
</template>

<style scoped>
.docker {
  border: 1px solid var(--snow-line);
  border-radius: 5px;
  background: var(--snow-panel);
  font-size: var(--fs-note);
  line-height: var(--lh-ui);
  --command: #7044a1;
  --value: #12675c;
  --image: #934516;
  --error: #ad3038;
}
.dark .docker { --command: #ceadff; --value: #89d4c3; --image: #ffbb88; --error: #ff9b9b; }
.settings { padding: 18px; }
.toolbar, .systems, .permissions label { display: flex; align-items: center; }
.toolbar { justify-content: space-between; gap: 8px; flex-wrap: wrap; }
.systems { border-radius: 4px; background: var(--snow-ground); padding: 3px; }
.systems button { padding: 5px 16px; color: var(--snow-muted); border: 1px solid transparent; border-radius: 3px; }
.systems button[aria-pressed="true"] { background: var(--snow-panel); border-color: var(--snow-line); color: var(--snow-accent); font-weight: 600; }
.reset { font-size: var(--fs-code); color: var(--snow-accent); }
.reset:hover { text-decoration: underline; }
.fields { display: grid; grid-template-columns: repeat(6, minmax(0, 1fr)); gap: 12px; margin-top: 16px; }
.fields label { grid-column: span 2; font-size: var(--fs-code); color: var(--snow-muted); }
.fields .path { grid-column: span 3; }
.fields input {
  display: block;
  margin-top: 5px;
  width: 100%;
  padding: 7px 10px;
  border: 1px solid var(--snow-line);
  border-radius: 3px;
  background: var(--snow-ground);
  color: var(--snow-ink);
  font: var(--fs-code)/1.5 var(--mono);
}
.fields input::placeholder { color: var(--snow-faint); }
.docker :focus-visible { outline: 2px solid var(--snow-accent); outline-offset: 2px; }
.permissions {
  margin-top: 16px;
  color: var(--snow-muted);
  font-size: var(--fs-code);
  line-height: 1.65;
}
.permissions label { gap: 8px; font-weight: 500; color: var(--snow-ink); margin-bottom: 4px; cursor: pointer; }
#docker-permissions { padding-left: 24px; }
.permissions input { appearance: auto; accent-color: var(--snow-accent); width: 16px; height: 16px; flex: none; }
.docker div.preview[class*='language-'] { margin: 0; border: none; border-top: 1px solid var(--snow-line); border-radius: 0; }
.preview .shell { display: block; padding: 12px 18px 0; font: 600 var(--fs-code)/1.5 var(--mono); color: var(--snow-muted); }
.docker .preview button.copy { opacity: 1; width: 32px; height: 32px; top: 7px; right: 12px; background-size: 16px; }
.docker .preview pre { padding: 12px 0 16px; }
.docker .preview code { padding: 0 18px; }
.command { color: var(--command); font-weight: 600; }
.flag { color: var(--snow-accent); }
.value { color: var(--value); }
.image { color: var(--image); }
.operator { color: var(--snow-muted); }
.address, .error { padding: 12px 18px; border-top: 1px solid var(--snow-line); overflow-wrap: anywhere; }
.error { color: var(--error); }
@media (max-width: 600px) {
  .settings { padding: 12px; }
  .systems button { padding: 4px 10px; }
  .fields label { grid-column: span 3; }
  .fields label:first-child, .fields .path { grid-column: 1 / -1; }
  .fields input { font-size: 1rem; }
  .docker .preview code { width: 100%; white-space: pre-wrap; overflow-wrap: anywhere; }
}
</style>
