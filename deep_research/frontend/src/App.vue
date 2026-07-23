<script setup lang="ts">
import { computed, ref } from "vue";
import {
  ArrowRight,
  CircleCheck,
  Database,
  FileText,
  ListChecks,
  LoaderCircle,
  Network,
  Search,
  Square,
} from "@lucide/vue";

import MarkdownReport from "./components/MarkdownReport.vue";
import ProgressLog from "./components/ProgressLog.vue";
import TaskList from "./components/TaskList.vue";
import { useResearch } from "./composables/useResearch";

const suggestions = [
  "开源大模型在企业知识管理中的应用与风险",
  "AI Agent 评测体系的现状与发展趋势",
  "多模态模型在医学影像中的最新进展",
];

const topic = ref("");
const {
  state,
  tasks,
  logs,
  report,
  errorMessage,
  currentMessage,
  elapsedSeconds,
  completedCount,
  sourceCount,
  progress,
  isRunning,
  activeTaskId,
  startResearch,
  cancelResearch,
} = useResearch();

const stateLabel = computed(() => {
  const labels = {
    idle: "READY",
    running: "RESEARCHING",
    completed: "COMPLETE",
    error: "ERROR",
    cancelled: "CANCELLED",
  } as const;
  return labels[state.value];
});

const elapsedLabel = computed(() => {
  const minutes = Math.floor(elapsedSeconds.value / 60);
  const seconds = elapsedSeconds.value % 60;
  return `${String(minutes).padStart(2, "0")}:${String(seconds).padStart(2, "0")}`;
});

function submitResearch() {
  void startResearch(topic.value);
}

function useSuggestion(suggestion: string) {
  if (isRunning.value) return;
  topic.value = suggestion;
}
</script>

<template>
  <div class="app-shell">
    <header class="topbar">
      <a class="brand" href="#top" aria-label="Deep Research 首页">
        <span class="brand-mark"><Network :size="20" /></span>
        <span>
          <strong>DEEP RESEARCH</strong>
          <small>by HelloAgents</small>
        </span>
      </a>
      <div class="system-state" :class="`state-${state}`">
        <span></span>{{ stateLabel }}
      </div>
    </header>

    <main id="top">
      <section class="hero">
        <div class="hero-copy">
          <p class="section-kicker">自主规划 · 多源检索 · 引用可追溯</p>
          <h1>把一个问题，<br /><em>研究到底。</em></h1>
          <p class="hero-description">
            输入研究主题，Agent 会拆解任务、检索资料、逐项总结，最终交付一份带来源引用的结构化报告。
          </p>
        </div>

        <form class="research-composer" @submit.prevent="submitResearch">
          <label for="research-topic">你想深入研究什么？</label>
          <div class="composer-field">
            <Search :size="20" aria-hidden="true" />
            <textarea
              id="research-topic"
              v-model="topic"
              rows="2"
              maxlength="2000"
              :disabled="isRunning"
              placeholder="例如：研究 AI Agent 在企业研发流程中的落地现状、核心挑战与未来趋势"
              @keydown.meta.enter.prevent="submitResearch"
              @keydown.ctrl.enter.prevent="submitResearch"
            ></textarea>
          </div>
          <div class="composer-footer">
            <span class="keyboard-hint">⌘ / Ctrl + Enter 提交</span>
            <button
              v-if="!isRunning"
              type="submit"
              class="primary-button"
              :disabled="!topic.trim()"
            >
              开始研究<ArrowRight :size="18" />
            </button>
            <button v-else type="button" class="cancel-button" @click="cancelResearch">
              <Square :size="15" fill="currentColor" />停止研究
            </button>
          </div>
        </form>

        <div class="suggestions" aria-label="研究主题示例">
          <span>试试这些主题</span>
          <button
            v-for="suggestion in suggestions"
            :key="suggestion"
            type="button"
            :disabled="isRunning"
            @click="useSuggestion(suggestion)"
          >
            {{ suggestion }}
          </button>
        </div>
      </section>

      <section v-if="state !== 'idle'" class="progress-deck" aria-live="polite">
        <div class="progress-copy">
          <LoaderCircle v-if="isRunning" :size="18" class="spin" />
          <CircleCheck v-else-if="state === 'completed'" :size="18" />
          <span v-else class="progress-dot"></span>
          <div>
            <strong>{{ currentMessage }}</strong>
            <span>{{ progress }}% · {{ elapsedLabel }}</span>
          </div>
        </div>
        <div class="progress-track" role="progressbar" :aria-valuenow="progress" aria-valuemin="0" aria-valuemax="100">
          <span :style="{ width: `${progress}%` }"></span>
        </div>
        <dl class="metrics">
          <div><dt><ListChecks :size="15" />任务</dt><dd>{{ completedCount }}/{{ tasks.length }}</dd></div>
          <div><dt><Database :size="15" />来源</dt><dd>{{ sourceCount }}</dd></div>
          <div><dt><FileText :size="15" />报告</dt><dd>{{ report ? "READY" : "—" }}</dd></div>
        </dl>
      </section>

      <div v-if="errorMessage" class="error-banner" role="alert">
        <strong>研究未完成</strong>
        <span>{{ errorMessage }}</span>
      </div>

      <section class="workspace" aria-label="研究工作台">
        <TaskList :tasks="tasks" :active-task-id="activeTaskId" />
        <ProgressLog :logs="logs" :is-running="isRunning" />
        <MarkdownReport :report="report" :is-running="isRunning" />
      </section>
    </main>

    <footer>
      <span>HELLOAGENTS / DEEP RESEARCH</span>
      <span>来源透明 · 过程可见 · 报告可导出</span>
    </footer>
  </div>
</template>
