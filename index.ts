import { homedir } from "node:os";
import { basename, dirname, join, relative, resolve } from "node:path";
import { readdir, readFile } from "node:fs/promises";

import type { ExtensionAPI } from "@mariozechner/pi-coding-agent";
import { Type } from "@sinclair/typebox";
import { pipeline } from "@xenova/transformers";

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
  vector: number[];
};

type FeatureExtractor = (input: string | string[], options?: Record<string, unknown>) => Promise<unknown>;

const EXTENSION_ID = "tool-search";
const DEFAULT_MODEL = process.env.PI_TOOL_SEARCH_MODEL ?? "Xenova/all-MiniLM-L6-v2";
const DEFAULT_SKILL_ROOTS = [join(homedir(), ".agents", "skills"), join(homedir(), ".pi", "agent", "git")];
const SEARCH_PARAMS = Type.Object({
  goal: Type.String({
    description: "Task or capability to find relevant tools and skills for. Use concise English search terms only; non-English input is converted to English hints before search when possible.",
  }),
  namespace: Type.Optional(Type.String({ description: "Optional namespace hint such as crm, code, pdf, browser" })),
  limit: Type.Optional(Type.Number({ description: "Maximum number of matches to return", default: 5 })),
  minScore: Type.Optional(Type.Number({ description: "Optional cosine score threshold between 0 and 1" })),
  loadTools: Type.Optional(Type.Boolean({ description: "Whether deferred tool matches should be registered into the current session", default: true })),
  kinds: Type.Optional(Type.Array(Type.String({ description: "tool or skill" }), { description: "Restrict search to specific object kinds" })),
});

const FALLBACK_SYNONYMS: Record<string, string[]> = {
  search: ["find", "lookup", "discover", "检索", "查找", "搜索"],
  code: ["repo", "source", "代码", "代码库"],
  browser: ["web", "page", "site", "网站", "网页", "浏览器"],
  pdf: ["document", "paper", "文件", "文档", "pdf文件", "pdf文档"],
  image: ["vision", "图片", "图像"],
  shell: ["bash", "terminal", "命令行", "终端"],
  citation: ["bibtex", "doi", "引用", "参考文献"],
  math: ["wolfram", "equation", "数学", "计算"],
};

const ENGLISH_QUERY_HINTS: Array<{ english: string; patterns: RegExp[] }> = [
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
  const goalTokens = expandTokens(tokenize(goalText));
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

function expandTokens(tokens: string[]): string[] {
  const out = new Set(tokens);
  for (const token of tokens) {
    for (const [canonical, group] of Object.entries(FALLBACK_SYNONYMS)) {
      if (token === canonical || group.includes(token)) {
        out.add(canonical);
        for (const synonym of group) out.add(synonym);
      }
    }
  }
  return [...out];
}

function buildEnglishSearchGoal(goal: string, namespace?: string): string {
  const normalizedGoal = normalizeText(goal);
  const englishHints = new Set<string>();
  const englishTokens = goal.match(/[a-z0-9][a-z0-9 _-]*/gi) ?? [];

  for (const token of englishTokens) {
    const normalized = token.trim().toLowerCase();
    if (normalized) englishHints.add(normalized);
  }

  for (const [canonical, group] of Object.entries(FALLBACK_SYNONYMS)) {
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

function cosineSimilarity(a: number[], b: number[]): number {
  let dot = 0;
  let normA = 0;
  let normB = 0;
  const length = Math.min(a.length, b.length);

  for (let i = 0; i < length; i += 1) {
    dot += a[i] * b[i];
    normA += a[i] * a[i];
    normB += b[i] * b[i];
  }

  if (!normA || !normB) return 0;
  return dot / (Math.sqrt(normA) * Math.sqrt(normB));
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
      description: "Rebuild the semantic index for tools and skills.",
      namespace: "meta",
      keywords: ["refresh", "reindex", "index", "重建索引"],
      examples: ["Refresh the search index after adding tools."],
      factory: () => ({
        name: "refresh_tool_search_index",
        label: "Refresh Tool Search Index",
        description: "Rebuild the semantic index used by tool_search.",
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

async function encodeMany(model: FeatureExtractor, documents: string[]): Promise<number[][]> {
  if (documents.length === 0) return [];
  const encoded = await model(documents, { pooling: "mean", normalize: true });
  return tensorToMatrix(encoded, documents.length);
}

async function encodeOne(model: FeatureExtractor, document: string): Promise<number[]> {
  const encoded = await model(document, { pooling: "mean", normalize: true });
  const rows = tensorToMatrix(encoded, 1);
  return rows[0] ?? [];
}

function tensorToMatrix(tensor: unknown, rowsHint: number): number[][] {
  if (!tensor) return [];

  const asAny = tensor as {
    data?: Float32Array | number[];
    dims?: number[];
    tolist?: () => unknown;
  };

  if (typeof asAny.tolist === "function") {
    const list = asAny.tolist();
    if (Array.isArray(list) && Array.isArray(list[0])) {
      return (list as unknown[][]).map((row) => row.map((value) => Number(value)));
    }
    if (Array.isArray(list)) {
      return [list.map((value) => Number(value))];
    }
  }

  const data = asAny.data ? Array.from(asAny.data as ArrayLike<number>).map(Number) : [];
  const dims = asAny.dims ?? [];

  if (dims.length === 2 && dims[0] > 0 && dims[1] > 0) {
    const [rowCount, width] = dims;
    const matrix: number[][] = [];
    for (let row = 0; row < rowCount; row += 1) {
      matrix.push(data.slice(row * width, (row + 1) * width));
    }
    return matrix;
  }

  if (rowsHint > 1 && data.length > 0) {
    const width = Math.floor(data.length / rowsHint);
    if (width > 0) {
      const matrix: number[][] = [];
      for (let row = 0; row < rowsHint; row += 1) {
        matrix.push(data.slice(row * width, (row + 1) * width));
      }
      return matrix;
    }
  }

  return data.length ? [data] : [];
}

export default function toolSearchExtension(pi: ExtensionAPI) {
  const loadedDeferredTools = new Set<string>();
  let modelPromise: Promise<FeatureExtractor> | null = null;
  let indexPromise: Promise<void> | null = null;
  let indexedEntries: IndexedEntry[] = [];

  const deferredTools = createDeferredToolRegistry({
    getIndexedEntries: () => indexedEntries,
    rebuildIndex: async () => {
      await rebuildIndex();
    },
  });

  async function getModel() {
    if (!modelPromise) {
      modelPromise = pipeline("feature-extraction", DEFAULT_MODEL) as Promise<FeatureExtractor>;
    }
    return modelPromise;
  }

  async function rebuildIndex() {
    const model = await getModel();
    const entries = [
      ...createActiveToolEntries(pi),
      ...createDeferredEntries(deferredTools),
      ...(await discoverSkills()),
    ];
    const uniqueEntries = Array.from(new Map(entries.map((entry) => [entry.id, entry])).values());
    const vectors = await encodeMany(model, uniqueEntries.map((entry) => entry.document));
    indexedEntries = uniqueEntries.map((entry, index) => ({ ...entry, vector: vectors[index] ?? [] }));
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
    if (top.score < 0.58) return;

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
    description: "Rebuild the semantic index for tool_search",
    handler: async (_args: string, ctx: any) => {
      await rebuildIndex();
      ctx.ui.notify(`Reindexed ${indexedEntries.length} tools and skills`, "success");
    },
  });

  pi.registerTool({
    name: "tool_search",
    label: "Tool Search",
    description: "Search across tools and skills, then load matching deferred tools into the current session.",
    promptSnippet: "Searches indexed tools and skills by semantic similarity and can load deferred tools",
    promptGuidelines: [
      "Use this tool when the task may need a specialized tool or skill that is not obviously available.",
      "Write the goal as short English capability keywords only; if the user speaks another language, translate their intent into English before searching.",
      "Skills are search targets too; report strong skill matches with their paths when they are more relevant than tools.",
      "When loadTools is true, follow up by calling newly loaded tools directly if they match the user's request.",
    ],
    parameters: SEARCH_PARAMS,
    async execute(_toolCallId: string, params: any, _signal: AbortSignal | undefined, _onUpdate: unknown, ctx: any) {
      await ensureIndex();
      const model = await getModel();
      const limit = Math.max(1, Math.min(Math.floor(params.limit ?? 5), 10));
      const minScore = typeof params.minScore === "number" ? params.minScore : 0.42;
      const loadTools = params.loadTools ?? true;
      const wantedKinds = new Set(
        (params.kinds ?? ["tool", "skill"])
          .map((kind: unknown) => String(kind).trim().toLowerCase())
          .filter((kind: string) => kind === "tool" || kind === "skill"),
      );
      const goal = params.goal.trim();
      const searchGoal = buildEnglishSearchGoal(goal, params.namespace);
      const queryVector = await encodeOne(model, searchGoal);

      const ranked = indexedEntries
        .filter((entry) => wantedKinds.size === 0 || wantedKinds.has(entry.kind))
        .filter((entry) => matchesNamespace(entry, params.namespace))
        .map((entry) => {
          const semantic = cosineSimilarity(queryVector, entry.vector);
          const lexical = keywordScore(entry, searchGoal, params.namespace);
          const lexicalNormalized = Math.min(1, lexical / 12);
          const score = semantic * 0.85 + lexicalNormalized * 0.15;
          return { entry, semantic, lexical, score };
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
        semantic: Number(match.semantic.toFixed(6)),
        lexical: match.lexical,
      }));

      if (ranked.length === 0) {
        return {
          content: [{ type: "text", text: `No matching tools or skills found for: ${goal}` }],
          details: { goal, searchGoal, loaded, matches: matchDetails, model: DEFAULT_MODEL, cwd: resolve(ctx.cwd) },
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
          loaded,
          matches: matchDetails,
          model: DEFAULT_MODEL,
          cwd: resolve(ctx.cwd),
        },
      };
    },
  });
}
