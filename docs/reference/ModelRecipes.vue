<script setup>
import { computed } from 'vue'
import { data } from './models.data'

const props = defineProps({ chinese: Boolean })
const labels = computed(() => props.chinese
  ? { model: '模型', precision: '格式', input: '输入', recipes: '预设', text: '文本', image: '图片', bundled: '仅内置', variants: n => `${n} 个预设` }
  : { model: 'Model', precision: 'Format', input: 'Input', recipes: 'Presets', text: 'Text', image: 'Images', bundled: 'Bundle only', variants: n => `${n} presets` })
const formatName = format => format === 'BF16 + original auxiliary weights'
  ? (props.chinese ? 'BF16 + 辅助模型' : 'BF16 + auxiliary models') : format
</script>

<template>
  <table class="model-recipes">
    <thead><tr><th>{{ labels.model }}</th><th>{{ labels.precision }}</th><th>{{ labels.input }}</th><th>{{ labels.recipes }}</th></tr></thead>
    <tbody>
      <tr v-for="model in data" :key="model.id" :data-model="model.id">
        <td>{{ model.name }} <small v-if="model.bundledOnly">{{ labels.bundled }}</small></td>
        <td>{{ model.formats.map(formatName).join(', ') }}</td>
        <td>{{ model.inputs.map(input => labels[input] ?? input).join(' / ') }}</td>
        <td>
          <details>
            <summary>{{ labels.variants(model.presets.length) }}</summary>
            <ul><li v-for="preset in model.presets" :key="preset"><code>{{ preset }}</code></li></ul>
          </details>
        </td>
      </tr>
    </tbody>
  </table>
</template>

<style scoped>
.model-recipes td { vertical-align: top; }
.model-recipes small { display: block; color: var(--vp-c-text-2); }
.model-recipes summary { cursor: pointer; white-space: nowrap; color: var(--vp-c-brand-1); }
.model-recipes ul { margin: 10px 0 0; padding-left: 16px; }
.model-recipes code { overflow-wrap: anywhere; }
</style>
