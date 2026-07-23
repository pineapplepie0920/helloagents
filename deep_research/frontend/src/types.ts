export type TaskStatus = "pending" | "in_progress" | "completed" | "failed";
export type ResearchState = "idle" | "running" | "completed" | "error" | "cancelled";
export type LogLevel = "info" | "success" | "warning" | "error";

export interface SourceSummary {
  title: string;
  url: string;
}

export interface TodoItem {
  id: number;
  title: string;
  intent: string;
  query: string;
  status: TaskStatus;
  summary: string;
  sources_summary: SourceSummary[];
  note_id: string | null;
  note_path: string | null;
}

export interface ResearchResult {
  report_markdown: string;
  todo_items: TodoItem[];
}

export interface ResearchEvent {
  type: string;
  message?: string;
  phase?: string;
  level?: LogLevel;
  task_id?: number;
  tasks?: TodoItem[];
  task?: TodoItem;
  content?: string;
  result?: ResearchResult;
  detail?: string;
}

export interface LogEntry {
  id: number;
  time: string;
  message: string;
  level: LogLevel;
  phase?: string;
  taskId?: number;
}
