<template>
  <!-- Bingkai 1280 × 800 untuk gambar 3.10–3.12; di layar lebih besar bingkai di tengah. -->
  <div class="min-h-screen bg-bg">
    <div data-shot class="mx-auto flex min-h-[800px] max-w-[1280px] flex-col bg-bg">
      <slot name="bar" />
      <slot />
    </div>
  </div>
</template>
