import { computed, onUnmounted, ref } from "vue";

import type {
  LogEntry,
  LogLevel,
  ResearchEvent,
  ResearchState,
  TodoItem,
} from "../types";

const apiBaseUrl = (import.meta.env.VITE_API_BASE_URL || "/api").replace(/\/$/, "");

export function useResearch() {
  const state = ref<ResearchState>("idle");
  const tasks = ref<TodoItem[]>([]);
  const logs = ref<LogEntry[]>([]);
  const report = ref("");
  const errorMessage = ref("");
  const currentMessage = ref("等待研究主题");
  const elapsedSeconds = ref(0);

  let logSequence = 0;
  let abortController: AbortController | null = null;
  let elapsedTimer: ReturnType<typeof setInterval> | null = null;

  const completedCount = computed(
    () => tasks.value.filter((task) => task.status === "completed").length,
  );
  const sourceCount = computed(() =>
    tasks.value.reduce((total, task) => total + task.sources_summary.length, 0),
  );
  const progress = computed(() => {
    if (state.value === "completed") return 100;
    if (state.value === "idle") return 0;
    if (!tasks.value.length) return state.value === "running" ? 6 : 0;
    const taskShare = (completedCount.value / tasks.value.length) * 84;
    return Math.min(96, Math.round(8 + taskShare + (report.value ? 4 : 0)));
  });
  const isRunning = computed(() => state.value === "running");
  const activeTaskId = computed(
    () => tasks.value.find((task) => task.status === "in_progress")?.id ?? null,
  );

  function pushLog(
    message: string,
    level: LogLevel = "info",
    phase?: string,
    taskId?: number,
  ) {
    logs.value.push({
      id: ++logSequence,
      time: new Date().toLocaleTimeString("zh-CN", {
        hour: "2-digit",
        minute: "2-digit",
        second: "2-digit",
        hour12: false,
      }),
      message,
      level,
      phase,
      taskId,
    });
  }

  function updateTask(task: TodoItem) {
    const index = tasks.value.findIndex((item) => item.id === task.id);
    if (index === -1) {
      tasks.value.push(task);
    } else {
      tasks.value[index] = task;
    }
  }

  function processEvent(event: ResearchEvent): boolean {
    if (event.message) currentMessage.value = event.message;

    switch (event.type) {
      case "status":
        if (event.message) pushLog(event.message, "info", event.phase);
        break;
      case "tasks":
        tasks.value = event.tasks ?? [];
        pushLog(`研究计划已生成，共 ${tasks.value.length} 个子任务`, "success", "plan");
        break;
      case "task_started":
        if (event.task) updateTask(event.task);
        pushLog(event.message ?? "子任务开始执行", "info", "task", event.task?.id);
        break;
      case "operation":
        pushLog(
          event.message ?? "正在执行研究操作",
          event.level ?? "info",
          event.phase,
          event.task_id,
        );
        break;
      case "task_completed":
        if (event.task) updateTask(event.task);
        pushLog(
          `子任务完成：${event.task?.title ?? "未命名任务"}`,
          "success",
          "task",
          event.task?.id,
        );
        break;
      case "task_failed":
        if (event.task) updateTask(event.task);
        pushLog(event.message ?? "子任务执行失败", "error", "task", event.task?.id);
        break;
      case "report":
        report.value = event.content ?? "";
        pushLog("最终报告生成完成", "success", "report");
        break;
      case "complete":
        if (event.result) {
          report.value = event.result.report_markdown;
          tasks.value = event.result.todo_items;
        }
        state.value = "completed";
        currentMessage.value = "研究已完成";
        pushLog("全部研究工作已完成", "success", "complete");
        stopElapsedTimer();
        return true;
      case "error":
        state.value = "error";
        errorMessage.value = event.detail ?? "研究过程中发生错误";
        currentMessage.value = "研究失败";
        pushLog(errorMessage.value, "error", "error");
        stopElapsedTimer();
        return true;
      default:
        pushLog(`收到未知事件：${event.type}`, "warning");
    }
    return false;
  }

  async function startResearch(topic: string) {
    const normalizedTopic = topic.trim();
    if (!normalizedTopic || state.value === "running") return;

    resetResearch();
    state.value = "running";
    currentMessage.value = "正在连接研究服务";
    pushLog(`开始研究：${normalizedTopic}`, "info", "start");
    startElapsedTimer();
    abortController = new AbortController();

    let terminalEventReceived = false;
    try {
      const response = await fetch(`${apiBaseUrl}/research/stream`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ topic: normalizedTopic }),
        signal: abortController.signal,
      });

      if (!response.ok) {
        let detail = `研究服务返回 ${response.status}`;
        try {
          const payload = (await response.json()) as { detail?: string };
          if (payload.detail) detail = payload.detail;
        } catch {
          // Keep the safe status-based message when the body is not JSON.
        }
        if (response.status === 503) {
          detail = "研究服务尚未配置，请检查模型与搜索服务密钥";
        }
        throw new Error(detail);
      }
      if (!response.body) throw new Error("浏览器不支持流式响应");

      const reader = response.body.getReader();
      const decoder = new TextDecoder();
      let buffer = "";

      while (true) {
        const { value, done } = await reader.read();
        buffer += decoder.decode(value, { stream: !done });
        const drained = drainEventBuffer(buffer, done);
        buffer = drained.remaining;
        terminalEventReceived = drained.terminal || terminalEventReceived;
        if (done) break;
      }

      if (!terminalEventReceived && state.value === "running") {
        throw new Error("研究连接提前结束，请重试");
      }
    } catch (error) {
      if (error instanceof DOMException && error.name === "AbortError") {
        if ((state.value as ResearchState) !== "cancelled") {
          state.value = "cancelled";
          currentMessage.value = "研究已取消";
          pushLog("用户取消了本次研究", "warning", "cancel");
        }
      } else if ((state.value as ResearchState) !== "error") {
        state.value = "error";
        errorMessage.value = error instanceof Error ? error.message : "研究失败";
        currentMessage.value = "研究失败";
        pushLog(errorMessage.value, "error", "error");
      }
    } finally {
      abortController = null;
      stopElapsedTimer();
    }
  }

  function drainEventBuffer(
    initialBuffer: string,
    flush: boolean,
  ): { remaining: string; terminal: boolean } {
    let workingBuffer = initialBuffer;
    let terminal = false;
    while (true) {
      const boundary = /\r?\n\r?\n/.exec(workingBuffer);
      if (!boundary) break;
      const block = workingBuffer.slice(0, boundary.index);
      workingBuffer = workingBuffer.slice(boundary.index + boundary[0].length);
      const event = parseEventBlock(block);
      if (event) {
        terminal = processEvent(event) || terminal;
      }
    }
    if (flush && workingBuffer.trim()) {
      const event = parseEventBlock(workingBuffer);
      if (event) {
        workingBuffer = "";
        terminal = processEvent(event) || terminal;
      }
    }
    return { remaining: workingBuffer, terminal };
  }

  function parseEventBlock(block: string): ResearchEvent | null {
    const data = block
      .split(/\r?\n/)
      .filter((line) => line.startsWith("data:"))
      .map((line) => line.slice(5).trimStart())
      .join("\n");
    if (!data) return null;
    try {
      return JSON.parse(data) as ResearchEvent;
    } catch {
      pushLog("收到无法解析的进度事件", "warning", "stream");
      return null;
    }
  }

  function cancelResearch() {
    if (!abortController) return;
    state.value = "cancelled";
    currentMessage.value = "研究已取消";
    pushLog("用户取消了本次研究", "warning", "cancel");
    abortController.abort();
  }

  function resetResearch() {
    tasks.value = [];
    logs.value = [];
    report.value = "";
    errorMessage.value = "";
    elapsedSeconds.value = 0;
    currentMessage.value = "等待研究主题";
    state.value = "idle";
    logSequence = 0;
  }

  function startElapsedTimer() {
    stopElapsedTimer();
    const startedAt = Date.now();
    elapsedTimer = setInterval(() => {
      elapsedSeconds.value = Math.floor((Date.now() - startedAt) / 1000);
    }, 1000);
  }

  function stopElapsedTimer() {
    if (elapsedTimer) clearInterval(elapsedTimer);
    elapsedTimer = null;
  }

  onUnmounted(() => {
    abortController?.abort();
    stopElapsedTimer();
  });

  return {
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
    resetResearch,
  };
}
