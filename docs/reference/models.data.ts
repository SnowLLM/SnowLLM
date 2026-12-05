import { readFileSync } from 'node:fs'

export default {
  watch: ['../../recipes-v3/*.json'],
  load(files: string[]) {
    return files.map(file => {
      const model = JSON.parse(readFileSync(file, 'utf8'))
      const downloadable = Object.values(model.variants as Record<string, {
        precision: string, modalities: string[], source?: string, local_files?: string[]
      }>).filter(variant => !variant.local_files)
      const inputs = new Set(downloadable.flatMap(variant => variant.modalities))
      if (downloadable.some(variant => variant.source && Object.keys(model.vision_heads?.[variant.source] ?? {}).length)) {
        inputs.add('image')
      }
      const recommended: string[] = model.recommended.candidates ?? [model.recommended.preset]
      const presets = [...new Set([...recommended, ...Object.keys(model.presets)])]
        .map(name => `b/${model.id}:${name}`)
      return {
        id: model.id,
        name: model.model,
        bundledOnly: Boolean(model.bundled_only),
        formats: [...new Set(downloadable.map(variant => variant.precision))],
        inputs: [...inputs],
        presets,
      }
    }).sort((a, b) => a.name.localeCompare(b.name))
  },
}
