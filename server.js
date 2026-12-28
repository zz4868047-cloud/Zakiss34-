import crypto from "node:crypto";
import path from "node:path";
import express from "express";
import {
  AGENTS,
  availableProviders,
  callWithFailover,
  embedText,
  generateAiSuggestions,
  getProviderDetails,
  probeProvider,
  runChat,
  runLearningCycle,
} from "./lib/engine.js";
import { getOrchestratorBlueprint, runEvolutionCycle } from "./lib/orchestrator.js";
import {
  addKnowledge,
  attachCacheMessageId,
  clearSemanticCache,
  consolidateMemory,
  createAutoBackupSnapshot,
  deleteKnowledge,
  enqueueTopics,
  enqueueWorkerTask,
  exportKnowledgeBackup,
  getEvolutionCycles,
  getLearningStatus,
  getSchedulerState,
  getSystemMetrics,
  importKnowledgeBackup,
  listAutoBackups,
  listKnowledge,
  listSuggestions,
  listWorkers,
  logEvent,
  recordFeedback,
  registerWorker,
  removeWorker,
  rollbackPlaybook,
  runAutoMaintenance,
  runInternalSelfTest,
  saveConversation,
  searchKnowledgeHybrid,
  stripEmbedding,
  updateKnowledge,
  updateSchedulerState,
  updateSuggestionStatus,
} from "./lib/storage.js";

const app = express();
app.use(express.json({ limit: "2mb" }));

const PORT = Number(process.env.PORT) || 3000;
const HOST = "0.0.0.0";
const PUBLIC_DIR = path.resolve(process.cwd(), "public");

app.use(express.static(PUBLIC_DIR));

function isAdminAuthorized(req) {
  const expected = process.env.OMNI_ADMIN_TOKEN || "";
  const supplied = String(req.headers["x-omni-admin-token"] || "");
  if (!expected || !supplied) return false;
  const a = Buffer.from(expected, "utf8");
  const b = Buffer.from(supplied, "utf8");
  if (a.length !== b.length) return false;
  return crypto.timingSafeEqual(a, b);
}

// ---------------- AUTONOMOUS DAILY/PERIODIC SCHEDULER ----------------

let schedulerTimer = null;
let evolutionBusy = false;
let learningBusy = false;

function scheduleNextTick(customDelayMs = null) {
  if (schedulerTimer) {
    clearTimeout(schedulerTimer);
    schedulerTimer = null;
  }
  const sched = getSchedulerState();
  if (!sched.enabled) {
    updateSchedulerState({ status: "paused", nextRunAt: null });
    return;
  }
  if (availableProviders().length === 0) {
    updateSchedulerState({
      status: "waiting_for_provider",
      nextRunAt: null,
      lastError: null,
    });
    schedulerTimer = setTimeout(() => scheduleNextTick(), 30_000);
    return;
  }

  const delayMs =
    customDelayMs != null
      ? customDelayMs
      : Math.max(5, Number(sched.intervalMinutes) || 60) * 60 * 1000;

  updateSchedulerState({
    nextRunAt: new Date(Date.now() + delayMs).toISOString(),
    status: "scheduled",
  });

  schedulerTimer = setTimeout(async () => {
    const cur = getSchedulerState();
    if (!cur.enabled || availableProviders().length === 0) {
      scheduleNextTick();
      return;
    }
    if (cur.runsToday >= cur.dailyLimit) {
      updateSchedulerState({
        status: "daily_limit_reached",
        lastError: null,
      });
      scheduleNextTick(15 * 60 * 1000);
      return;
    }
    if (evolutionBusy || learningBusy) {
      scheduleNextTick(60_000);
      return;
    }

    evolutionBusy = true;
    updateSchedulerState({ status: "running", lastError: null });
    try {
      await runEvolutionCycle({ useWebSearch: cur.useWebSearch, trigger: "scheduler" });
      const nextSched = updateSchedulerState({
        lastRunAt: new Date().toISOString(),
        incrementRun: true,
        status: "scheduled",
        lastError: null,
      });
      if (nextSched.runsToday % 3 === 0) {
        runAutoMaintenance();
      }
      scheduleNextTick();
    } catch (err) {
      const msg = String(err?.message || err).slice(0, 240);
      updateSchedulerState({
        lastError: msg,
        status: "error_backoff",
      });
      logEvent("scheduler_error", msg);
      // Back off safely on error (10 minutes) instead of hammering APIs
      scheduleNextTick(10 * 60 * 1000);
    } finally {
      evolutionBusy = false;
    }
  }, delayMs);
}

// ---------------- STATUS ----------------

app.get("/api/status", (_req, res) => {
  const metrics = getSystemMetrics();
  const learning = getLearningStatus();
  const blueprint = getOrchestratorBlueprint();
  res.json({
    status: "ONLINE",
    providers: availableProviders(),
    providerDetails: blueprint.providers,
    memories: metrics.totalKnowledge,
    verifiedMemories: metrics.verifiedKnowledge,
    embeddingsCount: metrics.embeddingsCount,
    correctionsCount: metrics.correctionsCount,
    learningCycles: learning.totalLearningRuns,
    evolutionCycles: metrics.stats.totalEvolutionCycles,
    playbookUpgrades: metrics.stats.totalPlaybookUpgrades,
    scheduler: getSchedulerState(),
    agents: Object.keys(AGENTS),
    metrics,
  });
});

// ---------------- CHAT ----------------

app.post("/api/chat", async (req, res) => {
  const data = req.body && typeof req.body === "object" ? req.body : {};
  const message = String(data.message ?? "").trim();
  const session = String(data.session ?? "default").slice(0, 100);
  const teamMode = Boolean(data.teamMode);
  const forceSearch = Boolean(data.forceSearch);
  const preferredProvider = data.provider ? String(data.provider).trim() : null;

  if (!message) {
    return res.status(400).json({ error: "اكتب رسالة أولاً" });
  }
  if (message.length > 12000) {
    return res.status(400).json({ error: "الرسالة طويلة جداً (الحد 12000 حرف)" });
  }

  if (message === "/help") {
    return res.json({
      answer:
        "الأوامر المتاحة:\n/help — عرض المساعدة\n/status — حالة المحرك والتطور والذاكرة\n/teach نص المعرفة — حفظ معلومة موثّقة مباشرة في ذاكرة OMNI",
      agent: "OMNI",
      provider: "system",
    });
  }

  if (message === "/status") {
    const metrics = getSystemMetrics();
    return res.json({
      answer: JSON.stringify(
        {
          providers: availableProviders(),
          knowledge: metrics.totalKnowledge,
          verified: metrics.verifiedKnowledge,
          embeddings: metrics.embeddingsCount,
          evolutionCycles: metrics.stats.totalEvolutionCycles,
          playbookUpgrades: metrics.stats.totalPlaybookUpgrades,
          scheduler: getSchedulerState().status,
        },
        null,
        2,
      ),
      agent: "OMNI",
      provider: "system",
    });
  }

  if (message.startsWith("/teach ")) {
    const content = message.slice(7).trim();
    if (content.length < 12) {
      return res.status(400).json({ error: "أضف معلومة أطول (12 حرفاً على الأقل)." });
    }
    const embedding = await embedText(content);
    const saved = addKnowledge({
      content,
      topic: "تعليم مباشر",
      agent: "المستخدم",
      source: "user_teach",
      confidence: 0.98,
      verified: true,
      tags: ["يدوي"],
      embedding,
    });
    if (!saved.added && saved.reason === "secret_detected") {
      return res.status(400).json({ error: "تم رفض الحفظ لاحتواء النص على سر أو مفتاح محتمل." });
    }
    return res.json({
      answer: saved.added
        ? "تم حفظ المعلومة الموثّقة وفهرستها في ذاكرة OMNI الدائمة بنجاح."
        : "هذه المعلومة موجودة مسبقاً في ذاكرة OMNI.",
      agent: "المستخدم",
      provider: "memory",
      learned_items: saved.added ? 1 : 0,
    });
  }

  saveConversation({ session, role: "user", content: message });

  try {
    const result = await runChat({
      message,
      session,
      teamMode,
      forceSearch,
      preferredProvider,
    });

    const assistantMsg = saveConversation({
      session,
      role: "assistant",
      content: result.answer,
      agent: result.agent,
      provider: result.provider,
      model: result.model,
      recalledIds: result.recalled.map((r) => r.id),
      learnedCount: result.learnedCount,
      sources: result.sources,
    });

    if (result.cacheId) {
      attachCacheMessageId(result.cacheId, assistantMsg.id);
    }

    return res.json({
      id: assistantMsg.id,
      answer: result.answer,
      agent: result.agent,
      provider: result.provider,
      model: result.model,
      recalledCount: result.recalled.length,
      recalled: result.recalled.map((r) => ({
        id: r.id,
        topic: r.topic,
        content: r.content.slice(0, 180),
        verified: r.verified,
        isCorrection: r.isCorrection,
        relevance: r.relevance,
      })),
      learned_items: result.learnedCount,
      sources: result.sources,
      grounded: result.grounded,
      cacheHit: Boolean(result.cacheHit),
      cacheSimilarity: result.cacheSimilarity || null,
      complexity: result.complexity || "standard",
    });
  } catch (err) {
    logEvent("chat_error", String(err?.message || err));
    return res.status(502).json({
      error: `تعذر الحصول على رد: ${err?.message || "خطأ غير معروف"}`,
    });
  }
});

// ---------------- FEEDBACK & SELF-CORRECTION ----------------

app.post("/api/feedback", async (req, res) => {
  const body = req.body && typeof req.body === "object" ? req.body : {};
  const messageId = Number(body.messageId);
  const rating = body.rating === "up" || body.rating === "down" ? body.rating : null;
  const correction = String(body.correction || "").trim();

  if (!messageId || !rating) {
    return res.status(400).json({ ok: false, error: "بيانات التقييم غير مكتملة" });
  }

  const updated = recordFeedback({ messageId, rating, correction });
  if (!updated) {
    return res.status(404).json({ ok: false, error: "الرسالة غير موجودة" });
  }

  let correctionSaved = false;
  if (updated.savedCorrection) {
    const embedding = await embedText(updated.savedCorrection);
    const saved = addKnowledge({
      content: updated.savedCorrection,
      topic: "تصحيح المستخدم",
      agent: "المستخدم",
      source: "user_correction",
      confidence: 1.0,
      verified: true,
      isCorrection: true,
      tags: ["تصحيح", "أولوية"],
      embedding,
    });
    correctionSaved = saved.added;
    logEvent("user_correction", `msg=${messageId} saved=${correctionSaved}`);
  }

  return res.json({ ok: true, rating, correctionSaved });
});

// ---------------- KNOWLEDGE VAULT ----------------

app.get("/api/knowledge", (req, res) => {
  const query = String(req.query.q ?? "");
  const filter = String(req.query.filter ?? "all");
  const topic = String(req.query.topic ?? "");
  const limit = Number(req.query.limit) || 100;
  const items = listKnowledge({ query, filter, topic, limit });
  res.json({ ok: true, items, metrics: getSystemMetrics() });
});

app.post("/api/knowledge", async (req, res) => {
  const body = req.body && typeof req.body === "object" ? req.body : {};
  const content = String(body.content ?? "").trim();
  const topic = String(body.topic ?? "إضافة يدوية").trim() || "إضافة يدوية";
  const tags = Array.isArray(body.tags)
    ? body.tags
    : String(body.tags || "")
        .split(",")
        .map((s) => s.trim())
        .filter(Boolean);
  const verified = body.verified !== false;

  if (content.length < 12) {
    return res.status(400).json({ ok: false, error: "النص قصير جداً (12 حرفاً على الأقل)" });
  }

  const embedding = await embedText(content);
  const result = addKnowledge({
    content,
    topic,
    agent: "المستخدم",
    source: "manual",
    confidence: verified ? 0.98 : 0.75,
    verified,
    tags,
    embedding,
  });

  if (!result.added) {
    const msg =
      result.reason === "secret_detected"
        ? "تم رفض النص لاحتوائه على سر محتمل"
        : "هذه المعلومة مسجلة مسبقاً أو مشابهة جداً لمعلومة موجودة";
    return res.status(409).json({ ok: false, error: msg });
  }

  logEvent("knowledge_added", topic);
  res.json({ ok: true, item: stripEmbedding(result.item) });
});

app.patch("/api/knowledge/:id", (req, res) => {
  try {
    const updated = updateKnowledge(req.params.id, req.body || {});
    if (!updated) return res.status(404).json({ ok: false, error: "غير موجود" });
    res.json({ ok: true, item: updated });
  } catch (err) {
    res.status(400).json({ ok: false, error: err?.message || "تعذر التحديث" });
  }
});

app.delete("/api/knowledge/:id", (req, res) => {
  const removed = deleteKnowledge(req.params.id);
  if (!removed) return res.status(404).json({ ok: false, error: "غير موجود" });
  res.json({ ok: true });
});

app.post("/api/memory/consolidate", (_req, res) => {
  const removed = consolidateMemory();
  logEvent("memory_consolidated", `removed=${removed}`);
  res.json({ ok: true, removed, metrics: getSystemMetrics() });
});

app.get("/api/knowledge/export", (_req, res) => {
  res.setHeader("Content-Disposition", 'attachment; filename="omni-memory-backup.json"');
  res.json(exportKnowledgeBackup());
});

app.post("/api/knowledge/import", (req, res) => {
  try {
    const result = importKnowledgeBackup(req.body);
    res.json({ ok: true, ...result });
  } catch (err) {
    res.status(400).json({ ok: false, error: err?.message || "فشل الاستيراد" });
  }
});

// ---------------- AUTONOMOUS MULTI-MODEL EVOLUTION ----------------

app.get("/api/evolution/status", (_req, res) => {
  res.json({
    ok: true,
    busy: evolutionBusy,
    scheduler: getSchedulerState(),
    blueprint: getOrchestratorBlueprint(),
    cycles: getEvolutionCycles(20),
    metrics: getSystemMetrics(),
  });
});

app.post("/api/evolution/run", async (req, res) => {
  if (evolutionBusy || learningBusy) {
    return res.status(429).json({
      ok: false,
      error: "توجد دورة تطور أو تعلم قيد التنفيذ حالياً.",
    });
  }
  const body = req.body && typeof req.body === "object" ? req.body : {};
  const topic = String(body.topic ?? "").trim().slice(0, 200);
  const useWebSearch = body.useWebSearch !== false;

  evolutionBusy = true;
  updateSchedulerState({ status: "running", lastError: null });
  try {
    const cycle = await runEvolutionCycle({ topic, useWebSearch, trigger: "manual" });
    updateSchedulerState({
      lastRunAt: new Date().toISOString(),
      incrementRun: true,
      lastError: null,
    });
    scheduleNextTick();
    res.json({
      ok: true,
      cycle,
      scheduler: getSchedulerState(),
      blueprint: getOrchestratorBlueprint(),
      metrics: getSystemMetrics(),
    });
  } catch (err) {
    const msg = String(err?.message || err);
    updateSchedulerState({ lastError: msg.slice(0, 240) });
    scheduleNextTick();
    res.status(502).json({ ok: false, error: `تعذر تنفيذ دورة التطور: ${msg}` });
  } finally {
    evolutionBusy = false;
  }
});

app.post("/api/evolution/scheduler", (req, res) => {
  const body = req.body && typeof req.body === "object" ? req.body : {};
  const updated = updateSchedulerState({
    enabled: typeof body.enabled === "boolean" ? body.enabled : undefined,
    intervalMinutes: body.intervalMinutes,
    dailyLimit: body.dailyLimit,
    useWebSearch: typeof body.useWebSearch === "boolean" ? body.useWebSearch : undefined,
  });
  scheduleNextTick();
  logEvent("scheduler_updated", `enabled=${updated.enabled} every=${updated.intervalMinutes}m limit=${updated.dailyLimit}`);
  res.json({ ok: true, scheduler: getSchedulerState() });
});

app.post("/api/playbooks/:agent/rollback", (req, res) => {
  const agent = String(req.params.agent || "").trim();
  const targetVersion = req.body?.version ?? null;
  const restored = rollbackPlaybook(agent, targetVersion);
  if (!restored) {
    return res.status(400).json({ ok: false, error: "لا توجد نسخة سابقة متاحة للتراجع." });
  }
  res.json({ ok: true, agent, playbook: restored });
});

// ---------------- ACCELERATED SELF-LEARNING ----------------

app.get("/api/learn/status", (_req, res) => {
  res.json({ ok: true, ...getLearningStatus(), metrics: getSystemMetrics() });
});

app.post("/api/learn/cycle", async (req, res) => {
  if (learningBusy || evolutionBusy) {
    return res.status(429).json({
      ok: false,
      error: "توجد دورة تعلم قيد التنفيذ حالياً، انتظر لحظة.",
    });
  }

  const body = req.body && typeof req.body === "object" ? req.body : {};
  const topic = String(body.topic ?? "").trim().slice(0, 200);
  const useWebSearch = body.useWebSearch !== false;

  learningBusy = true;
  try {
    const cycle = await runLearningCycle({ topic, useWebSearch });
    res.json({
      ok: true,
      cycle,
      status: getLearningStatus(),
      metrics: getSystemMetrics(),
    });
  } catch (err) {
    logEvent("learning_error", String(err?.message || err));
    res.status(502).json({
      ok: false,
      error: `فشلت دورة التعلم: ${err?.message || "خطأ غير معروف"}`,
    });
  } finally {
    learningBusy = false;
  }
});

// ---------------- MAINTENANCE, CACHE, BACKUPS & SELF-TEST ----------------

app.post("/api/maintenance/run", (_req, res) => {
  res.json(runAutoMaintenance());
});

app.post("/api/cache/clear", (_req, res) => {
  const removed = clearSemanticCache();
  logEvent("cache_cleared", `removed=${removed}`);
  res.json({ ok: true, removed });
});

app.get("/api/backups", (_req, res) => {
  res.json({ ok: true, backups: listAutoBackups() });
});

app.post("/api/backups/create", (_req, res) => {
  res.json(createAutoBackupSnapshot("manual"));
});

app.post("/api/selftest", (_req, res) => {
  const result = runInternalSelfTest();
  logEvent("selftest_run", `${result.passed}/${result.total}`);
  res.json(result);
});

// ---------------- SUGGESTIONS & ROADMAP ----------------

app.get("/api/suggestions", (req, res) => {
  const category = String(req.query.category || "all");
  const status = String(req.query.status || "all");
  res.json({
    ok: true,
    items: listSuggestions({ category, status }),
    metrics: getSystemMetrics(),
  });
});

app.post("/api/suggestions/generate", async (req, res) => {
  try {
    const focus = String(req.body?.focus || "").trim().slice(0, 180);
    const result = await generateAiSuggestions(focus);
    res.json({ ok: true, ...result, items: listSuggestions() });
  } catch (err) {
    res.status(502).json({ ok: false, error: `تعذر توليد اقتراحات: ${err?.message || err}` });
  }
});

app.post("/api/suggestions/:id/queue", (req, res) => {
  const id = String(req.params.id || "");
  const all = listSuggestions();
  const found = all.find((s) => s.id === id);
  if (!found) return res.status(404).json({ ok: false, error: "الاقتراح غير موجود" });
  updateSuggestionStatus(id, "queued");
  enqueueTopics([found.title]);
  logEvent("suggestion_queued", found.title);
  res.json({ ok: true, item: { ...found, status: "queued" } });
});

// ---------------- AUTHORIZED WORKERS & TASK QUEUE ----------------

app.get("/api/workers", (_req, res) => {
  res.json({ ok: true, ...listWorkers() });
});

app.post("/api/workers", (req, res) => {
  try {
    const worker = registerWorker(req.body || {});
    res.json({ ok: true, worker });
  } catch (err) {
    res.status(400).json({ ok: false, error: err?.message || "بيانات العامل غير صالحة" });
  }
});

app.delete("/api/workers/:id", (req, res) => {
  const removed = removeWorker(req.params.id);
  if (!removed) return res.status(404).json({ ok: false, error: "العامل غير موجود" });
  res.json({ ok: true });
});

app.post("/api/workers/tasks", (req, res) => {
  const title = String(req.body?.title || "").trim();
  if (!title) return res.status(400).json({ ok: false, error: "عنوان المهمة مطلوب" });
  const task = enqueueWorkerTask({
    title,
    kind: req.body?.kind || "research",
    payload: req.body?.payload || "",
  });
  res.json({ ok: true, task });
});

// ---------------- PROVIDER DIAGNOSTICS ----------------

app.post("/api/providers/test", async (req, res) => {
  const providerId = String(req.body?.provider || "").trim().toLowerCase();
  if (providerId) {
    const probe = await probeProvider(providerId);
    return res.json({ ok: true, results: [probe] });
  }
  const results = await Promise.all(getProviderDetails().map((p) => probeProvider(p.id)));
  res.json({ ok: true, results });
});

// ---------------- COMPATIBILITY ROUTES ----------------

app.get("/api/omni/final/status", (_req, res) => {
  const metrics = getSystemMetrics();
  const learning = getLearningStatus();
  res.json({
    ok: true,
    providers_available: availableProviders(),
    shared_memory: {
      shared_memories: metrics.totalKnowledge,
      verified: metrics.verifiedKnowledge,
      embeddings: metrics.embeddingsCount,
    },
    daily_learning: {
      total_learning_runs: learning.totalLearningRuns,
      total_evolution_cycles: metrics.stats.totalEvolutionCycles,
      playbook_upgrades: metrics.stats.totalPlaybookUpgrades,
      scheduler: getSchedulerState().status,
    },
    telegram: false,
  });
});

app.post("/api/omni/final/chat", async (req, res) => {
  const body = req.body && typeof req.body === "object" ? req.body : {};
  const message = String(body.message ?? "").trim();
  if (!message) return res.status(400).json({ ok: false, error: "message is required" });
  try {
    if (body.remember === false) {
      const result = await callWithFailover("أنت OMNI، المساعد الموحد للمشروع.", message, {
        preferredProvider: body.provider || null,
      });
      return res.json({ ok: true, provider: result.provider, model: result.model, answer: result.text });
    }
    const result = await runChat({ message, session: String(body.session || "api") });
    return res.json({ ok: true, ...result });
  } catch (err) {
    return res.status(502).json({ ok: false, error: String(err?.message || err) });
  }
});

app.get("/api/omni/final/memory", async (req, res) => {
  const query = String(req.query.q ?? "").slice(0, 1000);
  if (!query.trim()) return res.json({ ok: true, memories: listKnowledge({ limit: 20 }) });
  const embedding = await embedText(query);
  res.json({ ok: true, memories: searchKnowledgeHybrid(query, embedding, 20) });
});

app.post("/api/omni/final/learning", async (req, res) => {
  if (!isAdminAuthorized(req)) {
    return res.status(401).json({ ok: false, error: "Unauthorized: admin token required" });
  }
  const body = req.body && typeof req.body === "object" ? req.body : {};
  if (body.confirm_learning !== true) {
    return res.status(400).json({ ok: false, error: "Explicit learning confirmation required" });
  }
  try {
    const cycle = await runLearningCycle({ topic: body.topic || "", useWebSearch: body.useWebSearch !== false });
    res.json({ ok: true, learning_result: cycle });
  } catch (err) {
    res.status(500).json({ ok: false, error: String(err?.message || err) });
  }
});

app.post("/api/omni/final/evolve", async (req, res) => {
  if (!isAdminAuthorized(req)) {
    return res.status(401).json({ ok: false, error: "Unauthorized: admin token required" });
  }
  try {
    const cycle = await runEvolutionCycle({
      topic: req.body?.objective || "",
      useWebSearch: req.body?.useWebSearch !== false,
      trigger: "api",
    });
    res.json({ ok: true, evolution_result: cycle });
  } catch (err) {
    res.status(500).json({ ok: false, error: String(err?.message || err) });
  }
});

app.get("/", (_req, res) => {
  res.sendFile(path.join(PUBLIC_DIR, "index.html"));
});

app.listen(PORT, HOST, () => {
  const metrics = getSystemMetrics();
  console.log("=============================================");
  console.log("OMNI UNIFIED ENGINE v4 (Autonomous Multi-Model Orchestrator)");
  console.log("Agents:", Object.keys(AGENTS).join(", "));
  console.log("Providers:", availableProviders().join(", ") || "NONE");
  console.log(`Knowledge: ${metrics.totalKnowledge} | Evolution Cycles: ${metrics.stats.totalEvolutionCycles}`);
  console.log(`Listening on http://${HOST}:${PORT}`);
  console.log("=============================================");
  scheduleNextTick();
});
