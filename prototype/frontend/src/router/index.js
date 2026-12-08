import { createRouter, createWebHistory } from 'vue-router'
import UploadPage from '../pages/UploadPage.vue'
import ResultPage from '../pages/ResultPage.vue'
import DemoPage from '../pages/DemoPage.vue'
import ReportsPage from '../pages/ReportsPage.vue'

export default createRouter({
  history: createWebHistory(),
  routes: [
    { path: '/', name: 'upload', component: UploadPage },
    { path: '/results/:jobId', name: 'result', component: ResultPage, props: true },
    { path: '/demo', name: 'demo', component: DemoPage },
    { path: '/reports', name: 'reports', component: ReportsPage },
  ],
})
