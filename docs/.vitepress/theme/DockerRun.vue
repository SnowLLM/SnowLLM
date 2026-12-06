<script setup>
import { computed, ref } from 'vue'
import { dockerCommand } from '../../../web/docker-command.mjs'
const props = defineProps({ zh: Boolean })
const currentUser = ref(false)
const command = computed(() => dockerCommand('ghcr.io/snowllm/snowllm:0.4.2', 'linux', currentUser.value))
</script>

<template>
  <div class="docker-options">
    <label><input v-model="currentUser" type="checkbox"> {{ props.zh ? '以当前用户运行（rootful Docker）' : 'Run as current user (rootful Docker)' }}</label>
  </div>
  <div class="language-bash vp-adaptive-theme">
    <button class="copy" type="button" :title="zh ? '复制命令' : 'Copy command'" :aria-label="zh ? '复制命令' : 'Copy command'"></button>
    <span class="lang">bash</span>
    <pre><code>{{ command }}</code></pre>
  </div>
</template>

<style scoped>
.docker-options { display: flex; flex-wrap: wrap; gap: 1rem; }
input { appearance: auto; }
</style>
