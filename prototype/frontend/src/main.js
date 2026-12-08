import { createApp } from 'vue'
import App from './App.vue'
import router from './router'
import '@fontsource/ibm-plex-sans/400.css'
import '@fontsource/ibm-plex-sans/400-italic.css'
import '@fontsource/ibm-plex-sans/600.css'
import './style.css'

createApp(App).use(router).mount('#app')
