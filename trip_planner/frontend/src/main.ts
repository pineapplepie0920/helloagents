import { createApp } from 'vue'
import {
  Alert,
  Button,
  ConfigProvider,
  DatePicker,
  Form,
  Input,
  InputNumber,
  Progress,
  Segmented,
  Select,
  Spin,
} from 'ant-design-vue'
import 'ant-design-vue/dist/reset.css'
import App from './App.vue'
import router from './router'
import './styles/base.css'

const app = createApp(App)

for (const component of [
  Alert,
  Button,
  ConfigProvider,
  DatePicker,
  Form,
  Input,
  InputNumber,
  Progress,
  Segmented,
  Select,
  Spin,
]) {
  app.use(component)
}

app.use(router).mount('#app')
