import { onBeforeUnmount, onMounted, ref } from 'vue'

// Lebar elemen dalam piksel CSS, diperbarui saat ukurannya berubah.
export function useElementWidth(el) {
  const width = ref(0)
  let observer = null

  onMounted(() => {
    observer = new ResizeObserver(([entry]) => {
      width.value = entry.contentRect.width
    })
    observer.observe(el.value)
  })

  onBeforeUnmount(() => observer?.disconnect())

  return width
}
