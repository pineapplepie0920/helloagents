<script setup lang="ts">
import {
  ArrowUpRight,
  CircleCheck,
  Clock3,
  LoaderCircle,
  TriangleAlert,
} from "@lucide/vue";

import type { TaskStatus, TodoItem } from "../types";

defineProps<{
  tasks: TodoItem[];
  activeTaskId: number | null;
}>();

const statusLabels: Record<TaskStatus, string> = {
  pending: "等待中",
  in_progress: "研究中",
  completed: "已完成",
  failed: "失败",
};
</script>

<template>
  <section class="panel task-panel" aria-labelledby="task-list-title">
    <header class="panel-header">
      <div>
        <p class="eyebrow">Research plan</p>
        <h2 id="task-list-title">任务列表</h2>
      </div>
      <span class="panel-count">{{ tasks.length || "—" }}</span>
    </header>

    <div v-if="!tasks.length" class="empty-state compact-empty">
      <div class="empty-index">01</div>
      <p>提交研究主题后，规划 Agent 会把问题拆分成清晰的子任务。</p>
    </div>

    <ol v-else class="task-list">
      <li
        v-for="task in tasks"
        :key="task.id"
        class="task-card"
        :class="[`is-${task.status}`, { 'is-active': activeTaskId === task.id }]"
      >
        <div class="task-card-topline">
          <span class="task-number">{{ String(task.id).padStart(2, "0") }}</span>
          <span class="status-chip" :class="`status-${task.status}`">
            <LoaderCircle v-if="task.status === 'in_progress'" :size="13" class="spin" />
            <CircleCheck v-else-if="task.status === 'completed'" :size="13" />
            <TriangleAlert v-else-if="task.status === 'failed'" :size="13" />
            <Clock3 v-else :size="13" />
            {{ statusLabels[task.status] }}
          </span>
        </div>
        <h3>{{ task.title }}</h3>
        <p class="task-intent">{{ task.intent }}</p>
        <p class="task-query">“{{ task.query }}”</p>

        <details v-if="task.summary" class="task-details">
          <summary>查看任务总结</summary>
          <p>{{ task.summary }}</p>
        </details>

        <div v-if="task.sources_summary.length" class="task-sources">
          <p>{{ task.sources_summary.length }} 个来源</p>
          <a
            v-for="source in task.sources_summary"
            :key="source.url"
            :href="source.url"
            target="_blank"
            rel="noopener noreferrer"
            :title="source.title"
          >
            <span>{{ source.title || source.url }}</span>
            <ArrowUpRight :size="12" />
          </a>
        </div>
      </li>
    </ol>
  </section>
</template>
