import crypto from "node:crypto";
import path from "node:path";
import express from "express";
import {
  AGENTS,
  availableProviders,
  callWithFailover,
  embedText,
  getProviderDetails,
  probeProvider,
  runChat,
  runLearningCycle,
} from "./lib/engine.js";
import {
  addKnowledge,
  deleteKnowledge,
  exportKnowledgeBackup,
  getLearningStatus,
  getSystemMetrics,
  importKnowledgeBackup,
  listKnowledge,
  logEvent,
  recordFeedback,
  saveConversation,
  searchKnowledgeHybrid,
  stripEmbedding,
  updateKnowledge,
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

// ---------------- STATUS ----------------

app.get("/api/status", (_req, res) => {
  const metrics = getSystemMetrics();
  const learning = getLearningStatus();
  res.json({
    status: "ONLINE",
    providers: availableProviders(),
    providerDetails: getProviderDetails(),
    memories: metrics.totalKnowledge,
    verifiedMemories: metrics.verifiedKnowledge,
    embeddingsCount: metrics.embeddingsCount,
    correctionsCount: metrics.correctionsCount,
    learningCycles: learning.totalLearningRuns,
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
        "الأوامر المتاحة:\n/help — عرض المساعدة\n/status — حالة المحرك والذاكرة\n/teach نص المعرفة — حفظ معلومة موثقة مباشرة في ذاكرة OMNI",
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
          learningCycles: metrics.stats.totalLearningCycles,
          agents: Object.keys(AGENTS),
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

  return res.json({
    ok: true,
    rating,
    correctionSaved,
  });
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

// ---------------- ACCELERATED SELF-LEARNING ----------------

app.get("/api/learn/status", (_req, res) => {
  res.json({ ok: true, ...getLearningStatus(), metrics: getSystemMetrics() });
});

let learningBusy = false;

app.post("/api/learn/cycle", async (req, res) => {
  if (learningBusy) {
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

// ---------------- PROVIDER DIAGNOSTICS ----------------

app.post("/api/providers/test", async (req, res) => {
  const providerId = String(req.body?.provider || "").trim().toLowerCase();
  if (providerId) {
    const probe = await probeProvider(providerId);
    return res.json({ ok: true, results: [probe] });
  }
  const results = await Promise.all(
    getProviderDetails().map((p) => probeProvider(p.id)),
  );
  res.json({ ok: true, results });
});

// ---------------- LEGACY / COMPATIBILITY ROUTES ----------------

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
    shared_memory_error: null,
    daily_learning: {
      total_learning_runs: learning.totalLearningRuns,
      completed_days: Object.keys(learning.dailyCompleted).length,
      queue_length: learning.topicQueue.length,
    },
    daily_learning_error: null,
    connected_components: [
      "lib.engine (@google/genai Interactions + Embeddings + Search Grounding)",
      "lib.storage (persistent semantic vault)",
      "accelerated_learning_engine",
      "multi_agent_team_orchestrator",
    ],
    telegram: false,
  });
});

app.post("/api/omni/final/chat", async (req, res) => {
  const body = req.body && typeof req.body === "object" ? req.body : {};
  const message = String(body.message ?? "").trim();
  if (!message) {
    return res.status(400).json({ ok: false, error: "message is required" });
  }
  try {
    if (body.remember === false) {
      const result = await callWithFailover(
        "أنت OMNI، المساعد الموحد للمشروع.",
        message,
        { preferredProvider: body.provider || null },
      );
      return res.json({
        ok: true,
        provider: result.provider,
        model: result.model,
        agent: String(body.agent || "OMNI"),
        answer: result.text,
        memory_saved: false,
      });
    }
    const result = await runChat({
      message,
      session: String(body.session || "api"),
      preferredProvider: body.provider || null,
    });
    return res.json({
      ok: true,
      provider: result.provider,
      model: result.model,
      agent: result.agent,
      answer: result.answer,
      memory_saved: result.learnedCount > 0,
      learned_items: result.learnedCount,
      sources: result.sources,
    });
  } catch (err) {
    return res.status(502).json({
      ok: false,
      error: String(err?.message || err),
    });
  }
});

app.get("/api/omni/final/memory", async (req, res) => {
  const query = String(req.query.q ?? "").slice(0, 1000);
  if (!query.trim()) {
    return res.json({ ok: true, memories: listKnowledge({ limit: 20 }) });
  }
  const embedding = await embedText(query);
  res.json({ ok: true, memories: searchKnowledgeHybrid(query, embedding, 20) });
});

app.post("/api/omni/final/learning", async (req, res) => {
  if (!isAdminAuthorized(req)) {
    return res
      .status(401)
      .json({ ok: false, error: "Unauthorized: admin token required" });
  }
  const body = req.body && typeof req.body === "object" ? req.body : {};
  if (body.confirm_learning !== true) {
    return res
      .status(400)
      .json({ ok: false, error: "Explicit learning confirmation required" });
  }
  try {
    const cycle = await runLearningCycle({
      topic: body.topic || "",
      useWebSearch: body.useWebSearch !== false,
    });
    res.json({ ok: true, learning_result: cycle });
  } catch (err) {
    res.status(500).json({ ok: false, error: String(err?.message || err) });
  }
});

app.post("/api/omni/final/evolve", (req, res) => {
  if (!isAdminAuthorized(req)) {
    return res
      .status(401)
      .json({ ok: false, error: "Unauthorized: admin token required" });
  }
  return res.status(501).json({ ok: false, error: "Self-code evolution is disabled in web runtime" });
});

app.get("/", (_req, res) => {
  res.sendFile(path.join(PUBLIC_DIR, "index.html"));
});

app.listen(PORT, HOST, () => {
  const metrics = getSystemMetrics();
  console.log("=============================================");
  console.log("OMNI UNIFIED ENGINE v2 (Node.js / @google/genai)");
  console.log("Agents:", Object.keys(AGENTS).join(", "));
  console.log("Providers:", availableProviders().join(", ") || "NONE");
  console.log(`Knowledge Loaded: ${metrics.totalKnowledge} (${metrics.verifiedKnowledge} verified)`);
  console.log(`Listening on http://${HOST}:${PORT}`);
  console.log("=============================================");
});
