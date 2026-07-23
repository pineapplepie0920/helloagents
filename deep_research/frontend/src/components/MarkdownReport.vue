<script setup lang="ts">
import { computed, ref } from "vue";
import { BookOpen, Check, Copy, Download, LoaderCircle } from "@lucide/vue";
import DOMPurify from "dompurify";
import { marked } from "marked";

const props = defineProps<{
  report: string;
  isRunning: boolean;
}>();

const copied = ref(false);
const renderedReport = computed(() => {
  if (!props.report) return "";
  const html = marked.parse(props.report, { async: false, gfm: true }) as string;
  return DOMPurify.sanitize(html, { USE_PROFILES: { html: true } });
});

async function copyReport() {
  if (!props.report) return;
  await navigator.clipboard.writeText(props.report);
  copied.value = true;
  window.setTimeout(() => (copied.value = false), 1600);
}

function downloadReport() {
  if (!props.report) return;
  const blob = new Blob([props.report], { type: "text/markdown;charset=utf-8" });
  const url = URL.createObjectURL(blob);
  const anchor = document.createElement("a");
  anchor.href = url;
  anchor.download = `deep-research-${new Date().toISOString().slice(0, 10)}.md`;
  anchor.click();
  URL.revokeObjectURL(url);
}
</script>

<template>
  <section class="panel report-panel" aria-labelledby="final-report-title">
    <header class="panel-header report-header">
      <div>
        <p class="eyebrow">Research output</p>
        <h2 id="final-report-title">最终报告</h2>
      </div>
      <div v-if="report" class="report-actions">
        <button type="button" class="icon-button" @click="copyReport">
          <Check v-if="copied" :size="16" />
          <Copy v-else :size="16" />
          {{ copied ? "已复制" : "复制" }}
        </button>
        <button type="button" class="icon-button" @click="downloadReport">
          <Download :size="16" />下载
        </button>
      </div>
    </header>

    <article v-if="report" class="markdown-body" v-html="renderedReport"></article>

    <div v-else-if="isRunning" class="report-loading" aria-live="polite">
      <LoaderCircle :size="24" class="spin" />
      <div>
        <strong>报告正在形成</strong>
        <p>所有子任务完成后，系统会整合总结与来源引用。</p>
      </div>
      <div class="loading-lines" aria-hidden="true">
        <span></span><span></span><span></span><span></span><span></span>
      </div>
    </div>

    <div v-else class="empty-state report-empty">
      <BookOpen :size="32" stroke-width="1.5" />
      <div class="empty-index">03</div>
      <h3>一份可追溯的研究报告</h3>
      <p>最终报告会以结构化 Markdown 呈现，并保留每个子任务的来源引用。</p>
    </div>
  </section>
</template>
