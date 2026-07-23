<script setup lang="ts">
import { nextTick, ref, watch } from "vue";
import { Activity, CircleCheck, LoaderCircle, TriangleAlert } from "@lucide/vue";

import type { LogEntry } from "../types";

const props = defineProps<{
  logs: LogEntry[];
  isRunning: boolean;
}>();

const logViewport = ref<HTMLElement | null>(null);

watch(
  () => props.logs.length,
  async () => {
    await nextTick();
    if (logViewport.value) {
      logViewport.value.scrollTop = logViewport.value.scrollHeight;
    }
  },
);
</script>

<template>
  <section class="panel log-panel" aria-labelledby="progress-log-title">
    <header class="panel-header">
      <div>
        <p class="eyebrow">Live trace</p>
        <h2 id="progress-log-title">进度日志</h2>
      </div>
      <span class="live-indicator" :class="{ active: isRunning }">
        <span></span>{{ isRunning ? "LIVE" : "LOG" }}
      </span>
    </header>

    <div ref="logViewport" class="log-viewport" aria-live="polite">
      <div v-if="!logs.length" class="empty-state compact-empty">
        <div class="empty-index">02</div>
        <p>规划、搜索、总结、笔记和报告生成操作会依次记录在这里。</p>
      </div>

      <ol v-else class="log-list">
        <li v-for="entry in logs" :key="entry.id" :class="`log-${entry.level}`">
          <div class="log-marker">
            <CircleCheck v-if="entry.level === 'success'" :size="14" />
            <TriangleAlert v-else-if="entry.level === 'error'" :size="14" />
            <TriangleAlert v-else-if="entry.level === 'warning'" :size="14" />
            <LoaderCircle v-else-if="isRunning && entry.id === logs.at(-1)?.id" :size="14" class="spin" />
            <Activity v-else :size="14" />
          </div>
          <div class="log-content">
            <div class="log-meta">
              <time>{{ entry.time }}</time>
              <span v-if="entry.phase">{{ entry.phase }}</span>
              <span v-if="entry.taskId">TASK {{ String(entry.taskId).padStart(2, "0") }}</span>
            </div>
            <p>{{ entry.message }}</p>
          </div>
        </li>
      </ol>
    </div>
  </section>
</template>
