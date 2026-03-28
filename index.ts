import { homedir } from "node:os";
import { basename, dirname, join, relative, resolve } from "node:path";
import { readdir, readFile } from "node:fs/promises";

import type { ExtensionAPI } from "@mariozechner/pi-coding-agent";
import { Type } from "@sinclair/typebox";

type SearchKind = "tool" | "skill";
type SearchScope = "active" | "deferred" | "skill";

type SearchableEntry = {
  id: string;
  kind: SearchKind;
  scope: SearchScope;
  name: string;
  title: string;
  description: string;
  namespace?: string;
  path?: string;
  keywords: string[];
  examples: string[];
  document: string;
  source?: string;
};

type DeferredToolSpec = {
  name: string;
  label: string;
  description: string;
  namespace: string;
  keywords: string[];
  examples?: string[];
  factory: () => Parameters<ExtensionAPI["registerTool"]>[0];
};

type IndexedEntry = SearchableEntry & {
  tokens: string[];
  termFrequency: Record<string, number>;
  documentLength: number;
};

type LexiconEntry = {
  aliases?: string[];
  synonyms?: string[];
  related?: string[];
};

type WeightedTerm = {
  source: "original" | "alias" | "synonym" | "related" | "namespace" | "hint";
  term: string;
  weight: number;
};

const EXTENSION_ID = "tool-search";
const DEFAULT_SKILL_ROOTS = [join(homedir(), ".agents", "skills"), join(homedir(), ".pi", "agent", "git")];
const BM25_K1 = 1.5;
const BM25_B = 0.75;
const SEARCH_PARAMS = Type.Object({
  goal: Type.String({
    description: "Task or capability to find relevant tools and skills for. Use concise English search terms only; non-English input is converted to English hints before search when possible.",
  }),
  namespace: Type.Optional(Type.String({ description: "Optional namespace hint such as crm, code, pdf, browser" })),
  limit: Type.Optional(Type.Number({ description: "Maximum number of matches to return", default: 5 })),
  minScore: Type.Optional(Type.Number({ description: "Optional normalized BM25 score threshold between 0 and 1" })),
  loadTools: Type.Optional(Type.Boolean({ description: "Whether deferred tool matches should be registered into the current session", default: true })),
  kinds: Type.Optional(Type.Array(Type.String({ description: "tool or skill" }), { description: "Restrict search to specific object kinds" })),
});

const IT_LEXICON: Record<string, LexiconEntry> = {
  search: {
    aliases: ["查找", "搜索", "检索"],
    synonyms: ["find", "lookup", "discover"],
    related: ["match", "catalog", "index"],
  },
  code: {
    aliases: ["代码", "源码", "代码库", "仓库"],
    synonyms: ["repo", "repository", "source"],
    related: ["grep", "symbol", "definition", "references"],
  },
  browser: {
    aliases: ["浏览器", "网页", "网站"],
    synonyms: ["web", "page", "site", "automation"],
    related: ["click", "fill", "form", "screenshot", "scrape", "login", "snapshot", "tab", "wait", "pdf"],
  },
  pdf: {
    aliases: ["pdf文件", "pdf文档", "文档", "文件"],
    synonyms: ["document", "portable", "paper"],
    related: ["ocr", "extract", "merge", "split", "table", "watermark", "scan", "form"],
  },
  image: {
    aliases: ["图片", "图像"],
    synonyms: ["vision", "photo", "picture"],
    related: ["ocr", "segment", "detect"],
  },
  shell: {
    aliases: ["命令行", "终端"],
    synonyms: ["bash", "terminal", "cli"],
    related: ["script", "command", "stdout"],
  },
  citation: {
    aliases: ["引用", "参考文献"],
    synonyms: ["bibtex", "doi", "reference", "cite"],
    related: ["paper", "arxiv", "isbn", "pmid", "pmcid"],
  },
  math: {
    aliases: ["数学", "计算"],
    synonyms: ["wolfram", "equation", "formula"],
    related: ["integral", "derivative", "solve"],
  },
  patch: {
    aliases: ["补丁", "打补丁"],
    synonyms: ["patch", "diff"],
    related: ["apply", "edit", "change"],
  },
  git: {
    aliases: ["提交", "分支", "版本库"],
    synonyms: ["git", "commit", "branch", "checkout"],
    related: ["rebase", "status", "tag", "log"],
  },
  process: {
    aliases: ["进程", "后台任务"],
    synonyms: ["process", "job", "daemon"],
    related: ["logs", "stdout", "stderr", "restart"],
  },
  lsp: {
    aliases: ["语言服务", "代码诊断"],
    synonyms: ["lsp", "language", "server"],
    related: ["hover", "definition", "references", "rename", "diagnostics"],
  },
  webfetch: {
    aliases: ["抓网页", "抓文档", "网页抓取"],
    synonyms: ["fetch", "crawl", "scrape"],
    related: ["markdown", "docs", "recursive", "url"],
  },
  test: {
    aliases: ["测试", "验证"],
    synonyms: ["test", "spec", "check"],
    related: ["assert", "smoke", "compile", "build"],
  },
  http: {
    aliases: ["网络请求", "网页请求", "抓接口"],
    synonyms: ["http", "https", "fetch", "curl"],
    related: ["headers", "cookie", "post", "get", "status"],
  },
  debug: {
    aliases: ["调试", "排错", "排查"],
    synonyms: ["debug", "troubleshoot", "diagnose"],
    related: ["logs", "trace", "stack", "error", "inspect", "refs", "snapshot", "profile"],
  },
  logs: {
    aliases: ["日志", "报错日志", "运行日志"],
    synonyms: ["log", "logs", "logging"],
    related: ["stderr", "stdout", "tail", "trace", "monitor"],
  },
  build: {
    aliases: ["构建", "打包", "编译"],
    synonyms: ["build", "bundle", "compile"],
    related: ["webpack", "vite", "tsc", "rollup", "artifact"],
  },
  deploy: {
    aliases: ["部署", "发布", "上线"],
    synonyms: ["deploy", "release", "ship"],
    related: ["ci", "cd", "pipeline", "production", "staging"],
  },
  package: {
    aliases: ["包管理", "依赖", "安装包"],
    synonyms: ["package", "dependency", "module"],
    related: ["npm", "pnpm", "yarn", "pip", "version"],
  },
  filesystem: {
    aliases: ["文件系统", "目录", "文件夹", "本地文件"],
    synonyms: ["filesystem", "file", "folder", "path"],
    related: ["read", "write", "copy", "move", "glob"],
  },
  config: {
    aliases: ["配置", "配置文件", "参数配置"],
    synonyms: ["config", "configuration", "settings"],
    related: ["json", "yaml", "toml", "env", "option"],
  },
  performance: {
    aliases: ["性能", "性能优化", "提速"],
    synonyms: ["performance", "optimize", "profiling"],
    related: ["latency", "throughput", "benchmark", "memory", "cpu"],
  },
  agent: {
    aliases: ["智能体", "代理", "代理执行", "多步任务"],
    synonyms: ["agent", "assistant", "runtime"],
    related: ["tool", "skill", "workflow", "planner", "autonomy", "memory"],
  },
  openclaw: {
    aliases: ["openclaw", "open claw", "openclaw agent"],
    synonyms: ["local first", "browser agent", "personal assistant"],
    related: ["workspace", "runtime", "skill", "tool", "chrome", "chromium"],
  },
  benchmark: {
    aliases: ["基准", "基准测试", "评测", "跑分"],
    synonyms: ["benchmark", "evaluation", "eval"],
    related: ["agentbench", "score", "trace", "metric", "task", "dataset", "trace jsonl", "results", "leaderboard", "millisecond", "timing", "tool call"],
  },
  workflow: {
    aliases: ["工作流", "流程自动化", "多步骤流程"],
    synonyms: ["workflow", "pipeline", "orchestration"],
    related: ["multi step", "sequence", "plan", "automation", "handoff", "error handling", "tool efficiency", "steering"],
  },
  memory: {
    aliases: ["记忆", "上下文记忆", "长期记忆"],
    synonyms: ["memory", "context", "state"],
    related: ["history", "session", "recall", "checkpoint", "cache", "save", "load", "session management"],
  },
  research: {
    aliases: ["调研", "研究", "资料搜集"],
    synonyms: ["research", "investigation", "discovery"],
    related: ["search", "browse", "summarize", "compare", "sources"],
  },
  analysis: {
    aliases: ["分析", "数据分析", "结果分析"],
    synonyms: ["analysis", "analytics", "inspection"],
    related: ["dataset", "csv", "table", "report", "summarize"],
  },
  tab: {
    aliases: ["标签页", "页签", "浏览器标签"],
    synonyms: ["tab", "tabs"],
    related: ["switch", "focus", "window", "browser", "multi browser"],
  },
  navigation: {
    aliases: ["导航", "跳转页面", "打开网页"],
    synonyms: ["navigate", "navigation", "open"],
    related: ["url", "visit", "redirect", "back", "forward", "control api", "browserless", "chrome extension relay"],
  },
  screenshot: {
    aliases: ["截图", "屏幕截图", "页面截图"],
    synonyms: ["screenshot", "snapshot", "capture"],
    related: ["screen", "pdf", "image", "page", "browser", "full page", "export"],
  },
  snapshot: {
    aliases: ["页面快照", "快照", "页面引用"],
    synonyms: ["snapshot", "snapshots", "refs"],
    related: ["element refs", "reference", "selector", "browser", "debug"],
  },
  wait: {
    aliases: ["等待", "等待加载", "等待元素"],
    synonyms: ["wait", "pause", "poll"],
    related: ["networkidle", "ready", "timeout", "load", "wait power ups"],
  },
  profile: {
    aliases: ["浏览器配置", "隔离配置", "会话配置"],
    synonyms: ["profile", "profiles"],
    related: ["sandboxed sessions", "chrome", "chromium", "brave", "isolation"],
  },
  profiler: {
    aliases: ["性能剖析", "性能跟踪", "性能分析器"],
    synonyms: ["profiler", "profiling", "trace"],
    related: ["trace json", "trace jsonl", "chrome trace", "perfetto", "timing"],
  },
  workspace: {
    aliases: ["工作区", "代理工作区", "项目空间"],
    synonyms: ["workspace", "runtime", "environment"],
    related: ["bootstrap", "injected files", "built in tools", "skills", "sessions"],
  },
  plugin: {
    aliases: ["插件", "插件市场", "安装插件"],
    synonyms: ["plugin", "marketplace", "extension"],
    related: ["install", "submit", "configure", "results json", "agentbench"],
  },
};

const ENGLISH_QUERY_HINTS: Array<{ english: string; patterns: RegExp[] }> = [
  { english: "openclaw agent browser workflow benchmark", patterns: [/openclaw/u, /智能体/u, /代理/u, /工作流/u, /基准/u, /评测/u] },
  { english: "browser automation", patterns: [/浏览器/u, /网页/u, /网站/u, /表单/u, /截图/u, /抓取/u] },
  { english: "pdf document processing", patterns: [/pdf/u, /文档/u, /文件/u, /表格/u, /水印/u, /扫描/u, /ocr/u] },
  { english: "code search", patterns: [/代码/u, /仓库/u, /repo/u, /源码/u, /检索/u] },
  { english: "image processing", patterns: [/图片/u, /图像/u, /视觉/u] },
  { english: "shell terminal", patterns: [/命令行/u, /终端/u, /shell/u, /bash/u] },
  { english: "citation bibtex doi", patterns: [/引用/u, /参考文献/u, /doi/u, /bibtex/u] },
  { english: "math equation", patterns: [/数学/u, /方程/u, /积分/u, /导数/u] },
  { english: "read extract merge split convert", patterns: [/处理/u, /提取/u, /合并/u, /拆分/u, /转换/u] },
];

function normalizeText(text: string): string {
  return text.toLowerCase().replace(/[^a-z0-9\u4e00-\u9fff_\- ]/g, " ").replace(/\s+/g, " ").trim();
}

function tokenize(text: string): string[] {
  return normalizeText(text)
    .split(/\s+/)
    .map((token) => token.trim())
    .filter(Boolean);
}

function uniq(values: string[]): string[] {
  return [...new Set(values.map((value) => value.trim()).filter(Boolean))];
}

function overlapScore(a: string[], b: string[]): number {
  const lookup = new Set(b);
  let score = 0;
  for (const token of a) {
    if (lookup.has(token)) score += 1;
  }
  return score;
}

function keywordScore(entry: SearchableEntry, goal: string, namespace?: string): number {
  const goalText = normalizeText(goal);
  const goalTokens = uniqueWeightedTerms(buildWeightedTerms(goalText, namespace)).map((term) => term.term);
  let score = 0;

  if (namespace && entry.namespace && normalizeText(entry.namespace) === normalizeText(namespace)) score += 8;
  if (normalizeText(entry.name).includes(goalText)) score += 10;
  if (normalizeText(entry.description).includes(goalText)) score += 6;
  if (entry.namespace && goalText.includes(normalizeText(entry.namespace))) score += 4;

  score += overlapScore(goalTokens, tokenize(entry.name)) * 2;
  score += overlapScore(goalTokens, tokenize(entry.description));
  score += overlapScore(goalTokens, entry.keywords.flatMap(tokenize)) * 2;
  score += overlapScore(goalTokens, entry.examples.flatMap(tokenize));

  return score;
}

function canonicalTermsFor(token: string): string[] {
  const normalized = normalizeText(token);
  if (!normalized) return [];

  const matches = new Set<string>();
  for (const [canonical, entry] of Object.entries(IT_LEXICON)) {
    const groups = [canonical, ...(entry.aliases ?? []), ...(entry.synonyms ?? []), ...(entry.related ?? [])];
    if (groups.some((candidate) => normalizeText(candidate) === normalized)) {
      matches.add(canonical);
    }
  }
  return [...matches];
}

function pushWeightedTerms(out: WeightedTerm[], terms: string[], weight: number, source: WeightedTerm["source"]) {
  for (const rawTerm of terms) {
    for (const term of tokenize(rawTerm)) {
      out.push({ term, weight, source });
    }
  }
}

function uniqueWeightedTerms(terms: WeightedTerm[]): WeightedTerm[] {
  const merged = new Map<string, WeightedTerm>();
  for (const item of terms) {
    const current = merged.get(item.term);
    if (!current || item.weight > current.weight) merged.set(item.term, item);
  }
  return [...merged.values()];
}

function buildWeightedTerms(text: string, namespace?: string): WeightedTerm[] {
  const weighted: WeightedTerm[] = [];
  const originals = tokenize(text);
  pushWeightedTerms(weighted, originals, 1, "original");

  for (const token of originals) {
    for (const canonical of canonicalTermsFor(token)) {
      pushWeightedTerms(weighted, [canonical], 0.9, "alias");
      const entry = IT_LEXICON[canonical];
      if (!entry) continue;
      pushWeightedTerms(weighted, entry.aliases ?? [], 0.8, "alias");
      pushWeightedTerms(weighted, entry.synonyms ?? [], 0.55, "synonym");
      pushWeightedTerms(weighted, entry.related ?? [], 0.25, "related");
    }
  }

  if (namespace) {
    pushWeightedTerms(weighted, [namespace], 0.9, "namespace");
    for (const canonical of canonicalTermsFor(namespace)) {
      pushWeightedTerms(weighted, [canonical], 0.9, "namespace");
    }
  }

  return uniqueWeightedTerms(weighted);
}

function buildEnglishSearchGoal(goal: string, namespace?: string): string {
  const normalizedGoal = normalizeText(goal);
  const englishHints = new Set<string>();
  const englishTokens = goal.match(/[a-z0-9][a-z0-9 _-]*/gi) ?? [];

  for (const token of englishTokens) {
    const normalized = token.trim().toLowerCase();
    if (normalized) englishHints.add(normalized);
  }

  for (const [canonical, entry] of Object.entries(IT_LEXICON)) {
    const group = [...(entry.aliases ?? []), ...(entry.synonyms ?? []), ...(entry.related ?? [])];
    if (
      normalizedGoal.includes(canonical) ||
      group.some((synonym) => normalizedGoal.includes(normalizeText(synonym))) ||
      (namespace && normalizeText(namespace) === canonical)
    ) {
      englishHints.add(canonical);
      for (const synonym of group) {
        if (/^[a-z0-9 _-]+$/i.test(synonym)) englishHints.add(synonym);
      }
    }
  }

  for (const hint of ENGLISH_QUERY_HINTS) {
    if (hint.patterns.some((pattern) => pattern.test(goal))) {
      englishHints.add(hint.english);
    }
  }

  if (namespace && /^[a-z0-9_-]+$/i.test(namespace)) {
    englishHints.add(namespace.trim().toLowerCase());
  }

  if (englishHints.size === 0) {
    if (namespace && normalizeText(namespace)) return normalizeText(namespace);
    return "general tool capability";
  }

  return [...englishHints].join(", ");
}

function buildDocument(entry: Omit<SearchableEntry, "document">): string {
  return [
    `kind: ${entry.kind}`,
    `scope: ${entry.scope}`,
    `name: ${entry.name}`,
    `title: ${entry.title}`,
    entry.namespace ? `namespace: ${entry.namespace}` : "",
    `description: ${entry.description}`,
    entry.path ? `path: ${entry.path}` : "",
    entry.keywords.length ? `keywords: ${entry.keywords.join(", ")}` : "",
    entry.examples.length ? `examples: ${entry.examples.join(" | ")}` : "",
  ]
    .filter(Boolean)
    .join("\n");
}

function inferSkillNamespace(path: string, frontmatter: Record<string, string>, name: string): string {
  const candidates = [frontmatter.namespace, name, basename(dirname(path)), dirname(path).split("/").at(-2) ?? ""]
    .map((value) => normalizeText(value ?? ""))
    .filter(Boolean)
    .filter((value) => value !== "skill" && value !== "skills");

  return candidates[0] ?? "skill";
}

function matchesNamespace(entry: SearchableEntry, namespace?: string): boolean {
  if (!namespace) return true;
  const target = normalizeText(namespace);
  if (!target) return true;

  const haystacks = [
    entry.namespace ?? "",
    entry.name,
    entry.title,
    entry.path ?? "",
    ...entry.keywords,
  ].map((value) => normalizeText(value));

  return haystacks.some((value) => value === target || value.includes(target));
}

function buildTermFrequency(tokens: string[]): Record<string, number> {
  const frequency: Record<string, number> = {};
  for (const token of tokens) {
    frequency[token] = (frequency[token] ?? 0) + 1;
  }
  return frequency;
}

function tokenizeDocument(entry: SearchableEntry): string[] {
  return uniqueWeightedTerms(buildWeightedTerms([
    entry.name,
    entry.title,
    entry.description,
    entry.namespace ?? "",
    entry.path ?? "",
    entry.keywords.join(" "),
    entry.examples.join(" "),
  ].join(" "))).map((term) => term.term);
}

function buildQueryTerms(goal: string, namespace?: string): WeightedTerm[] {
  const hintedGoal = buildEnglishSearchGoal(goal, namespace);
  const queryTerms = buildWeightedTerms([goal, hintedGoal].join(" "), namespace);
  for (const hint of tokenize(hintedGoal)) {
    queryTerms.push({ term: hint, weight: 0.7, source: "hint" });
  }
  return uniqueWeightedTerms(queryTerms);
}

function computeDocumentFrequency(entries: IndexedEntry[]): Record<string, number> {
  const documentFrequency: Record<string, number> = {};
  for (const entry of entries) {
    for (const token of new Set(entry.tokens)) {
      documentFrequency[token] = (documentFrequency[token] ?? 0) + 1;
    }
  }
  return documentFrequency;
}

function inverseDocumentFrequency(term: string, documentCount: number, documentFrequency: Record<string, number>): number {
  const matches = documentFrequency[term] ?? 0;
  return Math.log(1 + (documentCount - matches + 0.5) / (matches + 0.5));
}

function bm25Score(
  entry: IndexedEntry,
  queryTerms: WeightedTerm[],
  documentCount: number,
  averageDocumentLength: number,
  documentFrequency: Record<string, number>,
): number {
  if (queryTerms.length === 0 || entry.documentLength === 0 || documentCount === 0) return 0;

  let score = 0;
  const normalizer = BM25_K1 * (1 - BM25_B + BM25_B * (entry.documentLength / Math.max(averageDocumentLength, 1)));

  for (const queryTerm of queryTerms) {
    const termFrequency = entry.termFrequency[queryTerm.term] ?? 0;
    if (termFrequency === 0) continue;
    const idf = inverseDocumentFrequency(queryTerm.term, documentCount, documentFrequency);
    score += queryTerm.weight * idf * ((termFrequency * (BM25_K1 + 1)) / (termFrequency + normalizer));
  }

  return score;
}

function parseFrontmatter(markdown: string): Record<string, string> {
  const match = markdown.match(/^---\n([\s\S]*?)\n---/);
  if (!match) return {};

  const result: Record<string, string> = {};
  for (const line of match[1].split("\n")) {
    const separator = line.indexOf(":");
    if (separator === -1) continue;
    const key = line.slice(0, separator).trim();
    const rawValue = line.slice(separator + 1).trim();
    result[key] = rawValue.replace(/^"|"$/g, "").replace(/^'|'$/g, "");
  }
  return result;
}

function firstMarkdownHeading(markdown: string): string | undefined {
  const match = markdown.match(/^#\s+(.+)$/m);
  return match?.[1]?.trim();
}

function summarizeSkill(markdown: string): string[] {
  return markdown
    .split("\n")
    .map((line) => line.trim())
    .filter((line) => line.startsWith("-") || /^\d+\./.test(line))
    .slice(0, 6)
    .map((line) => line.replace(/^[-*]\s*/, "").replace(/^\d+\.\s*/, ""));
}

function toRelativeHomePath(path: string): string {
  const home = homedir();
  if (path.startsWith(home)) return `~/${relative(home, path)}`;
  return path;
}

function extractMarkdownReferences(markdown: string, skillPath: string): string[] {
  const refs = new Set<string>();
  const dir = dirname(skillPath);
  const regex = /\[[^\]]+\]\(([^)]+)\)/g;

  for (const match of markdown.matchAll(regex)) {
    const raw = match[1]?.trim();
    if (!raw || raw.startsWith("http://") || raw.startsWith("https://") || raw.startsWith("#")) continue;
    const clean = raw.split("#")[0];
    if (!clean.endsWith(".md")) continue;
    refs.add(resolve(dir, clean));
  }

  return [...refs];
}

async function walkSkillFiles(root: string, output: string[]): Promise<void> {
  let entries;
  try {
    entries = await readdir(root, { withFileTypes: true });
  } catch {
    return;
  }

  for (const entry of entries) {
    if (entry.name === ".git" || entry.name === "node_modules") continue;
    const fullPath = join(root, entry.name);
    if (entry.isDirectory()) {
      await walkSkillFiles(fullPath, output);
      continue;
    }
    if (entry.isFile() && entry.name === "SKILL.md") output.push(fullPath);
  }
}

async function discoverSkills(): Promise<SearchableEntry[]> {
  const paths: string[] = [];
  for (const root of DEFAULT_SKILL_ROOTS) {
    await walkSkillFiles(root, paths);
  }

  const entries: SearchableEntry[] = [];
  for (const path of uniq(paths)) {
    try {
      const content = await readFile(path, "utf8");
      const frontmatter = parseFrontmatter(content);
      const name = frontmatter.name || basename(dirname(path));
      const title = firstMarkdownHeading(content) || name;
      const description = frontmatter.description || `Skill located at ${toRelativeHomePath(path)}`;
      const bullets = summarizeSkill(content);
      const namespace = inferSkillNamespace(path, frontmatter, name);
      const keywords = uniq([
        name,
        namespace,
        title,
        dirname(path).split("/").at(-1) ?? "",
        ...bullets.flatMap(tokenize),
      ]);

      const base: Omit<SearchableEntry, "document"> = {
        id: `skill:${path}`,
        kind: "skill",
        scope: "skill",
        name,
        title,
        description,
        namespace,
        path,
        keywords,
        examples: bullets,
        source: toRelativeHomePath(path),
      };
      entries.push({ ...base, document: buildDocument(base) });
    } catch {
      // Ignore unreadable skills.
    }
  }
  return entries;
}

function createDeferredToolRegistry(deps: {
  getIndexedEntries: () => IndexedEntry[];
  rebuildIndex: () => Promise<void>;
}): DeferredToolSpec[] {
  return [
    {
      name: "tool_search_catalog",
      label: "Tool Search Catalog",
      description: "List what the tool search index currently knows about tools and skills.",
      namespace: "meta",
      keywords: ["catalog", "registry", "tools", "skills", "索引", "目录"],
      examples: ["Show me what searchable tools and skills exist."],
      factory: () => ({
        name: "tool_search_catalog",
        label: "Tool Search Catalog",
        description: "List indexed tools and skills available to tool_search.",
        parameters: Type.Object({}),
        async execute() {
          const entries = deps.getIndexedEntries();
          const toolCount = entries.filter((entry) => entry.kind === "tool").length;
          const skillCount = entries.filter((entry) => entry.kind === "skill").length;
          const preview = entries
            .slice(0, 12)
            .map((entry) => `- [${entry.kind}] ${entry.name} (${entry.scope})`)
            .join("\n");
          return {
            content: [{ type: "text", text: `Indexed ${toolCount} tools and ${skillCount} skills.\n${preview}` }],
            details: { toolCount, skillCount },
          };
        },
      }),
    },
    {
      name: "inspect_tool_search_entry",
      label: "Inspect Tool Search Entry",
      description: "Inspect indexed metadata for a named tool or skill match.",
      namespace: "meta",
      keywords: ["inspect", "details", "metadata", "tool", "skill", "match", "详情"],
      examples: ["Inspect the pdf skill match.", "Show details for tool_search_catalog."],
      factory: () => ({
        name: "inspect_tool_search_entry",
        label: "Inspect Tool Search Entry",
        description: "Inspect indexed metadata for a tool or skill by name or path fragment.",
        parameters: Type.Object({
          target: Type.String({ description: "Tool or skill name, id, or path fragment to inspect" }),
        }),
        async execute(_toolCallId: string, params: any) {
          const target = normalizeText(params.target);
          const matches = deps
            .getIndexedEntries()
            .filter((entry) => {
              const haystacks = [entry.id, entry.name, entry.title, entry.description, entry.path ?? ""];
              return haystacks.some((value) => normalizeText(value).includes(target));
            })
            .slice(0, 8)
            .map((entry) => ({
              id: entry.id,
              kind: entry.kind,
              scope: entry.scope,
              name: entry.name,
              namespace: entry.namespace,
              path: entry.path,
              description: entry.description,
              keywords: entry.keywords,
            }));

          if (matches.length === 0) {
            return {
              content: [{ type: "text", text: `No indexed entry matched: ${params.target}` }],
              details: { target: params.target, matches },
            };
          }

          return {
            content: [{ type: "text", text: matches.map((entry, index) => `${index + 1}. [${entry.kind}] ${entry.name} - ${entry.description}`).join("\n") }],
            details: { target: params.target, matches },
          };
        },
      }),
    },
    {
      name: "read_skill_summary",
      label: "Read Skill Summary",
      description: "Read a matched skill file, summarize it, and expose related markdown references.",
      namespace: "skill",
      keywords: ["skill", "summary", "read skill", "workflow", "能力", "技能"],
      examples: ["Read the pdf skill summary.", "Open the ccc skill details."],
      factory: () => ({
        name: "read_skill_summary",
        label: "Read Skill Summary",
        description: "Read a skill by name or path and summarize its purpose plus related markdown references.",
        parameters: Type.Object({
          target: Type.String({ description: "Skill name or SKILL.md path fragment" }),
        }),
        async execute(_toolCallId: string, params: any) {
          const target = normalizeText(params.target);
          const skill = deps
            .getIndexedEntries()
            .filter((entry) => entry.kind === "skill")
            .find((entry) => [entry.name, entry.title, entry.path ?? ""].some((value) => normalizeText(value).includes(target)));

          if (!skill?.path) {
            return {
              content: [{ type: "text", text: `No skill matched: ${params.target}` }],
              details: { target: params.target },
            };
          }

          const markdown = await readFile(skill.path, "utf8");
          const frontmatter = parseFrontmatter(markdown);
          const bullets = summarizeSkill(markdown);
          const references = extractMarkdownReferences(markdown, skill.path);

          return {
            content: [{
              type: "text",
              text: [
                `Skill: ${skill.name}`,
                `Path: ${toRelativeHomePath(skill.path)}`,
                `Description: ${frontmatter.description || skill.description}`,
                bullets.length ? `Highlights:\n- ${bullets.join("\n- ")}` : "",
                references.length ? `Related docs:\n- ${references.map(toRelativeHomePath).join("\n- ")}` : "",
              ].filter(Boolean).join("\n"),
            }],
            details: {
              target: params.target,
              skill: skill.name,
              path: skill.path,
              description: frontmatter.description || skill.description,
              highlights: bullets,
              references,
            },
          };
        },
      }),
    },
    {
      name: "refresh_tool_search_index",
      label: "Refresh Tool Search Index",
      description: "Rebuild the BM25 index for tools and skills.",
      namespace: "meta",
      keywords: ["refresh", "reindex", "index", "重建索引"],
      examples: ["Refresh the search index after adding tools."],
      factory: () => ({
        name: "refresh_tool_search_index",
        label: "Refresh Tool Search Index",
        description: "Rebuild the BM25 index used by tool_search.",
        parameters: Type.Object({}),
        async execute() {
          await deps.rebuildIndex();
          return {
            content: [{ type: "text", text: `Reindexed ${deps.getIndexedEntries().length} searchable entries.` }],
            details: { total: deps.getIndexedEntries().length },
          };
        },
      }),
    },
  ];
}

function createDeferredEntries(specs: DeferredToolSpec[]): SearchableEntry[] {
  return specs.map((spec) => {
    const base: Omit<SearchableEntry, "document"> = {
      id: `deferred:${spec.name}`,
      kind: "tool",
      scope: "deferred",
      name: spec.name,
      title: spec.label,
      description: spec.description,
      namespace: spec.namespace,
      keywords: spec.keywords,
      examples: spec.examples ?? [],
      source: "extension-registry",
    };
    return { ...base, document: buildDocument(base) };
  });
}

function createActiveToolEntries(pi: ExtensionAPI): SearchableEntry[] {
  return pi.getAllTools().map((tool: any) => {
    const sourcePath = tool.sourceInfo?.path ?? "";
    const source = sourcePath.startsWith("<builtin:") ? "builtin" : sourcePath;
    const namespace = sourcePath.startsWith("<builtin:") ? "builtin" : "tool";
    const base: Omit<SearchableEntry, "document"> = {
      id: `tool:${tool.name}`,
      kind: "tool",
      scope: "active",
      name: tool.name,
      title: tool.name,
      description: tool.description || `Tool ${tool.name}`,
      namespace,
      path: sourcePath,
      keywords: uniq([tool.name, tool.description || "", sourcePath]),
      examples: [],
      source,
    };
    return { ...base, document: buildDocument(base) };
  });
}

export default function toolSearchExtension(pi: ExtensionAPI) {
  const loadedDeferredTools = new Set<string>();
  let indexPromise: Promise<void> | null = null;
  let indexedEntries: IndexedEntry[] = [];
  let documentCount = 0;
  let averageDocumentLength = 0;
  let documentFrequency: Record<string, number> = {};

  const deferredTools = createDeferredToolRegistry({
    getIndexedEntries: () => indexedEntries,
    rebuildIndex: async () => {
      await rebuildIndex();
    },
  });

  async function rebuildIndex() {
    const entries = [
      ...createActiveToolEntries(pi),
      ...createDeferredEntries(deferredTools),
      ...(await discoverSkills()),
    ];
    const uniqueEntries = Array.from(new Map(entries.map((entry) => [entry.id, entry])).values());
    indexedEntries = uniqueEntries.map((entry) => {
      const tokens = tokenizeDocument(entry);
      return {
        ...entry,
        tokens,
        termFrequency: buildTermFrequency(tokens),
        documentLength: tokens.length,
      };
    });
    documentCount = indexedEntries.length;
    averageDocumentLength = documentCount === 0
      ? 0
      : indexedEntries.reduce((total, entry) => total + entry.documentLength, 0) / documentCount;
    documentFrequency = computeDocumentFrequency(indexedEntries);
  }

  async function ensureIndex() {
    if (!indexPromise) {
      indexPromise = rebuildIndex().finally(() => {
        indexPromise = null;
      });
    }
    await indexPromise;
  }

  function loadDeferredTool(name: string): boolean {
    const spec = deferredTools.find((candidate) => candidate.name === name);
    if (!spec || loadedDeferredTools.has(name)) return false;
    pi.registerTool(spec.factory());
    loadedDeferredTools.add(name);
    return true;
  }

  function queueSkillHint(goal: string, skillMatches: Array<{ entry: IndexedEntry; score: number }>) {
    if (skillMatches.length === 0) return;
    const top = skillMatches[0];
    if (top.score < 0.45) return;

    const references = skillMatches
      .slice(0, 3)
      .map(({ entry }) => `- ${entry.name}: ${toRelativeHomePath(entry.path ?? "")}`)
      .join("\n");

    pi.sendMessage(
      {
        customType: "tool-search-skill-hint",
        content: [
          `Tool search found a strong skill match for: ${goal}`,
          `Read the matching SKILL.md file with the read tool and follow any relative markdown references before acting.`,
          `Suggested skills:\n${references}`,
        ].join("\n\n"),
        display: true,
      },
      { deliverAs: "steer" },
    );
  }

  pi.on("session_start", async (_event: any, ctx: any) => {
    try {
      await ensureIndex();
      ctx.ui.notify(`Indexed ${indexedEntries.length} searchable tools and skills`, "info");
    } catch (error) {
      ctx.ui.notify(`tool-search index failed: ${error instanceof Error ? error.message : String(error)}`, "warning");
    }
  });

  pi.registerCommand("tool-search-reindex", {
    description: "Rebuild the BM25 index for tool_search",
    handler: async (_args: string, ctx: any) => {
      await rebuildIndex();
      ctx.ui.notify(`Reindexed ${indexedEntries.length} tools and skills`, "success");
    },
  });

  pi.registerTool({
    name: "tool_search",
    label: "Tool Search",
    description: "Search across tools and skills, then load matching deferred tools into the current session.",
    promptSnippet: "Searches indexed tools and skills with BM25 ranking and can load deferred tools",
    promptGuidelines: [
      "Use this tool when the task may need a specialized tool or skill that is not obviously available.",
      "Write the goal as short English capability keywords only; if the user speaks another language, translate their intent into English before searching.",
      "Skills are search targets too; report strong skill matches with their paths when they are more relevant than tools.",
      "When loadTools is true, follow up by calling newly loaded tools directly if they match the user's request.",
    ],
    parameters: SEARCH_PARAMS,
    async execute(_toolCallId: string, params: any, _signal: AbortSignal | undefined, _onUpdate: unknown, ctx: any) {
      await ensureIndex();
      const limit = Math.max(1, Math.min(Math.floor(params.limit ?? 5), 10));
      const minScore = typeof params.minScore === "number" ? params.minScore : 0.18;
      const loadTools = params.loadTools ?? true;
      const wantedKinds = new Set(
        (params.kinds ?? ["tool", "skill"])
          .map((kind: unknown) => String(kind).trim().toLowerCase())
          .filter((kind: string) => kind === "tool" || kind === "skill"),
      );
      const goal = params.goal.trim();
      const searchGoal = buildEnglishSearchGoal(goal, params.namespace);
      const queryTerms = buildQueryTerms(goal, params.namespace);
      const expandedTerms = queryTerms.map((term) => ({
        term: term.term,
        weight: Number(term.weight.toFixed(2)),
        source: term.source,
      }));

      const scored = indexedEntries
        .filter((entry) => wantedKinds.size === 0 || wantedKinds.has(entry.kind))
        .filter((entry) => matchesNamespace(entry, params.namespace))
        .map((entry) => {
          const bm25 = bm25Score(entry, queryTerms, documentCount, averageDocumentLength, documentFrequency);
          const lexicalBoost = keywordScore(entry, searchGoal, params.namespace);
          return { entry, bm25, lexicalBoost };
        });

      const maxBm25 = scored.reduce((best, item) => Math.max(best, item.bm25), 0);
      const ranked = scored
        .map((item) => {
          const bm25Normalized = maxBm25 > 0 ? item.bm25 / maxBm25 : 0;
          const lexicalNormalized = Math.min(1, item.lexicalBoost / 12);
          const score = bm25Normalized * 0.9 + lexicalNormalized * 0.1;
          return { ...item, bm25Normalized, lexicalNormalized, score };
        })
        .filter((item) => item.score >= minScore)
        .sort((a, b) => b.score - a.score)
        .slice(0, limit);

      const skillMatches = ranked.filter((match) => match.entry.kind === "skill");

      const loaded: string[] = [];
      if (loadTools) {
        for (const match of ranked) {
          if (match.entry.kind === "tool" && match.entry.scope === "deferred" && loadDeferredTool(match.entry.name)) {
            loaded.push(match.entry.name);
          }
        }
        if (loaded.length > 0) {
          await rebuildIndex();
        }
      }

      queueSkillHint(goal, skillMatches.map((match) => ({ entry: match.entry, score: match.score })));

      const matchDetails = ranked.map((match) => ({
        name: match.entry.name,
        kind: match.entry.kind,
        scope: match.entry.scope,
        description: match.entry.description,
        path: match.entry.path,
        score: Number(match.score.toFixed(6)),
        bm25: Number(match.bm25.toFixed(6)),
        bm25Normalized: Number(match.bm25Normalized.toFixed(6)),
        lexicalBoost: match.lexicalBoost,
      }));

      if (ranked.length === 0) {
        return {
          content: [{ type: "text", text: `No matching tools or skills found for: ${goal}` }],
          details: { goal, searchGoal, queryTerms: queryTerms.map((term) => term.term), expandedTerms, loaded, matches: matchDetails, engine: "bm25", cwd: resolve(ctx.cwd) },
        };
      }

      const lines = ranked.map((match, index) => {
        const where = match.entry.kind === "skill" ? `skill at ${toRelativeHomePath(match.entry.path ?? "")}` : `${match.entry.scope} tool`;
        return `${index + 1}. [${match.entry.kind}] ${match.entry.name} - ${match.entry.description} (${where}, score ${match.score.toFixed(3)})`;
      });

      const loadedText = loaded.length > 0 ? ` Loaded tools: ${loaded.join(", ")}.` : "";
      return {
        content: [{ type: "text", text: `Matches for \"${goal}\":\n${lines.join("\n")}${loadedText}` }],
        details: {
          goal,
          searchGoal,
          queryTerms: queryTerms.map((term) => term.term),
          expandedTerms,
          loaded,
          matches: matchDetails,
          engine: "bm25",
          cwd: resolve(ctx.cwd),
        },
      };
    },
  });
}
