<script setup lang="ts">
import zhCN from 'ant-design-vue/es/locale/zh_CN'
import dayjs from 'dayjs'
import 'dayjs/locale/zh-cn'

dayjs.locale('zh-cn')
</script>

<template>
  <a-config-provider
    :locale="zhCN"
    :theme="{
      token: {
        colorPrimary: '#d96845',
        colorInfo: '#d96845',
        colorSuccess: '#2f7a65',
        colorWarning: '#d99b3d',
        colorText: '#1f302d',
        colorTextSecondary: '#63716e',
        colorBgLayout: '#f4f1e9',
        borderRadius: 12,
        borderRadiusLG: 20,
        fontFamily: `Inter, 'PingFang SC', 'Microsoft YaHei', sans-serif`,
      },
      components: {
        Button: { controlHeight: 44, fontWeight: 600 },
        Input: { controlHeight: 44 },
        Select: { controlHeight: 44 },
        DatePicker: { controlHeight: 44 },
      },
    }"
  >
    <router-view />
  </a-config-provider>
</template>
