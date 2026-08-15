// @ts-nocheck
import React, { useState, useRef, useMemo, useEffect } from "react";
import { LineChart, Line, XAxis, YAxis, CartesianGrid, Tooltip, ResponsiveContainer, ReferenceLine } from "recharts";
import { Activity, Brain, Moon, Heart, X, ChevronRight, RotateCcw, Sparkles, AlertTriangle, PlayCircle, Volume2, VolumeX, Check, Menu, PauseCircle, Clock, Copy, Download, ShieldCheck, Trash2 } from "lucide-react";

// ---------- Audio & haptic cues ----------
// Short synthesized tones via Web Audio — no audio files, so nothing to fetch
// and nothing that can 404 in a sandboxed environment. navigator.vibrate is
// wrapped defensively: sandboxed iframes commonly ignore it silently, so it's
// treated as a bonus layered on top of sound, never depended on alone.
// Cues are gated by a module-level flag rather than threaded through props,
// since the tests that need them (reaction time, digit span, pulse, etc.) are
// nested several components deep and used stand-alone in a few places.
let CUES_ENABLED = false;
function setCuesEnabled(v) { CUES_ENABLED = v; }

let _audioCtx = null;
function getAudioCtx() {
  if (typeof window === "undefined") return null;
  try {
    if (!_audioCtx) _audioCtx = new (window.AudioContext || window.webkitAudioContext)();
    if (_audioCtx.state === "suspended") _audioCtx.resume().catch(() => {});
    return _audioCtx;
  } catch (e) {
    return null;
  }
}

function playTone({ freq = 440, duration = 0.12, type = "sine", gain = 0.07 } = {}) {
  const ctx = getAudioCtx();
  if (!ctx) return;
  try {
    const osc = ctx.createOscillator();
    const g = ctx.createGain();
    osc.type = type;
    osc.frequency.setValueAtTime(freq, ctx.currentTime);
    g.gain.setValueAtTime(0, ctx.currentTime);
    g.gain.linearRampToValueAtTime(gain, ctx.currentTime + 0.008);
    g.gain.exponentialRampToValueAtTime(0.0001, ctx.currentTime + duration);
    osc.connect(g).connect(ctx.destination);
    osc.start();
    osc.stop(ctx.currentTime + duration + 0.02);
  } catch (e) { /* ignore — never let a cue break the app */ }
}

function vibrate(pattern) {
  try {
    if (typeof navigator !== "undefined" && navigator.vibrate) navigator.vibrate(pattern);
  } catch (e) { /* silently ignored — sandboxed iframes often block this */ }
}

const cue = {
  tick: () => { if (!CUES_ENABLED) return; playTone({ freq: 720, duration: 0.05, type: "sine", gain: 0.045 }); },
  go: () => { if (!CUES_ENABLED) return; playTone({ freq: 880, duration: 0.15, type: "sine", gain: 0.09 }); vibrate(40); },
  tooSoon: () => { if (!CUES_ENABLED) return; playTone({ freq: 160, duration: 0.22, type: "sawtooth", gain: 0.06 }); vibrate([30, 40, 30]); },
  tap: () => { if (!CUES_ENABLED) return; playTone({ freq: 300, duration: 0.035, type: "square", gain: 0.035 }); vibrate(8); },
  select: () => { if (!CUES_ENABLED) return; playTone({ freq: 500, duration: 0.05, type: "sine", gain: 0.045 }); },
  success: () => {
    if (!CUES_ENABLED) return;
    playTone({ freq: 523.25, duration: 0.1, type: "sine", gain: 0.08 });
    setTimeout(() => playTone({ freq: 784, duration: 0.16, type: "sine", gain: 0.08 }), 90);
    vibrate(25);
  },
  alert: () => {
    if (!CUES_ENABLED) return;
    playTone({ freq: 220, duration: 0.18, type: "triangle", gain: 0.09 });
    setTimeout(() => playTone({ freq: 196, duration: 0.22, type: "triangle", gain: 0.09 }), 160);
    vibrate([50, 60, 50]);
  },
};

// ---------- Z-score engine ----------
function mean(arr) { return arr.reduce((a, b) => a + b, 0) / arr.length; }
function std(arr) {
  const m = mean(arr);
  const variance = arr.reduce((a, b) => a + (b - m) ** 2, 0) / Math.max(arr.length - 1, 1);
  return Math.sqrt(variance) || 1;
}
function zScore(value, baselineArr) {
  const m = mean(baselineArr);
  const s = std(baselineArr);
  return (value - m) / s;
}

const BASELINE_SESSIONS = 4;

function computeStatus(maxAbsZ) {
  if (maxAbsZ < 1.0) return { label: "BASELINE", color: "#2DD4BF", glow: "rgba(45,212,191,0.35)" };
  if (maxAbsZ < 2.0) return { label: "DEVIATING", color: "#F5A623", glow: "rgba(245,166,35,0.35)" };
  return { label: "SIGNIFICANT DEVIATION", color: "#F2545B", glow: "rgba(242,84,91,0.4)" };
}

// Signal convergence — deliberately NOT framed as "confidence," since this is not
// model confidence or a probability estimate. It's a transparent count of how many
// independently-measured signals moved together on the current session, and how far.
function computeConvergence(zs) {
  const magnitudes = zs.map(Math.abs);
  const deviatingCount = magnitudes.filter(z => z >= 1.0).length;
  const avgMagnitude = mean(magnitudes);
  const level = deviatingCount >= 4 ? "HIGH" : deviatingCount >= 2 ? "MODERATE" : "LOW";
  return { level, deviatingCount, avgMagnitude, total: zs.length };
}

// Plain-language read of a deviation magnitude — shared by the sigma sandbox and
// every inspector panel so the same number always gets the same explanation.
function bandDescription(absZ) {
  if (absZ < 1.0) return "Within the normal day-to-day noise seen across your baseline sessions.";
  if (absZ < 2.0) return "A bigger jump than your typical day-to-day variation — worth watching.";
  return "An outlier far outside your normal range — unlikely to happen by chance alone.";
}

// Simple linear regression (least squares) — used for the counterfactual trajectory
// and for per-domain recovery velocity. Deliberately not a fancier model: it's
// auditable, and that matters more than sophistication for an explainability panel.
function linearRegression(points) {
  const n = points.length;
  if (n < 2) return { slope: 0, intercept: points[0]?.y ?? 0 };
  const sumX = points.reduce((a, p) => a + p.x, 0);
  const sumY = points.reduce((a, p) => a + p.y, 0);
  const sumXY = points.reduce((a, p) => a + p.x * p.y, 0);
  const sumXX = points.reduce((a, p) => a + p.x * p.x, 0);
  const denom = (n * sumXX - sumX * sumX) || 1;
  const slope = (n * sumXY - sumX * sumY) / denom;
  const intercept = (sumY - slope * sumX) / n;
  return { slope, intercept };
}

function buildCounterfactual(enrichedSessions, horizonDays = 4) {
  const points = enrichedSessions.map(s => ({ x: s.day, y: s.maxAbsZ }));
  const { slope, intercept } = linearRegression(points);
  const lastDay = points[points.length - 1]?.x ?? 0;
  const lastZ = points[points.length - 1]?.y ?? 0;
  const projected = [];
  const restored = [];
  for (let i = 1; i <= horizonDays; i++) {
    const d = lastDay + i;
    const continuedVal = Math.max(0, slope * d + intercept);
    // "restored" path: reverts toward 0 exponentially, modeling a return to baseline
    const restoredVal = Math.max(0, lastZ * Math.pow(0.55, i));
    projected.push({ day: d, continued: Number(continuedVal.toFixed(2)) });
    restored.push({ day: d, restored: Number(restoredVal.toFixed(2)) });
  }
  return { slope, projected, restored, trendDirection: slope > 0.05 ? "worsening" : slope < -0.05 ? "improving" : "flat" };
}

// Plain-text equivalent of the recovery timeline chart, for screen readers —
// recharts renders to canvas/SVG with no built-in text alternative.
function timelineTextSummary(enrichedSessions) {
  if (!enrichedSessions.length) return "";
  const first = enrichedSessions[0];
  const last = enrichedSessions[enrichedSessions.length - 1];
  const peak = enrichedSessions.reduce((a, b) => (b.maxAbsZ > a.maxAbsZ ? b : a));
  return `Deviation across ${enrichedSessions.length} logged days, from day ${first.day} to day ${last.day}. Peak deviation was ${peak.maxAbsZ.toFixed(1)} sigma on day ${peak.day}. Most recent reading: ${last.maxAbsZ.toFixed(1)} sigma, ${last.status.label.toLowerCase()}.`;
}

// ---------- Domain-level recovery modeling ----------
// A single "how far off are you" number is a personalized z-score dashboard.
// What makes MIRROR a recovery model rather than a deviation detector is
// tracking *trajectory per physiological domain* and surfacing when domains
// disagree — e.g. reaction time normalizing while visuospatial memory lags.
const DOMAINS = {
  cognition: { label: "Cognition", sub: "reaction · working memory · recall", keys: ["zRt", "zDigit", "zWord", "zCorsi"], icon: Brain },
  cardiac: { label: "Cardiac", sub: "heart rate · pulse variability", keys: ["zHr", "zHrv"], icon: Heart },
  sleep: { label: "Sleep", sub: "duration vs. your norm", keys: ["zSleep"], icon: Moon },
  wellbeing: { label: "Wellbeing", sub: "mood · energy, self-reported", keys: ["zMood", "zEnergy"], icon: Sparkles },
};

// ---------- Signal metadata ----------
// Single source of truth for every trackable signal: which raw field and z-score
// it maps to, its unit, its icon, and a plain-language explanation of what it
// measures. Every tappable surface in the app (metric rows, WHY panel, twin card,
// day snapshots) reads from this instead of maintaining its own copy.
const SIGNAL_META = {
  zRt: {
    key: "reactionTimeMs", label: "Reaction time", unit: " ms", icon: Activity, domain: "cognition",
    what: "How quickly you respond to an unpredictable visual cue — a direct read on processing speed and attention. Higher than your baseline is the concerning direction.",
  },
  zDigit: {
    key: "digitSpanScore", label: "Digit span", unit: "", icon: Brain, domain: "cognition",
    what: "Verbal working memory — how many digits you can hold and repeat back in order, the same principle behind WAIS-style digit span testing. Lower than your baseline is the concerning direction.",
  },
  zWord: {
    key: "wordRecallScore", label: "Word recognition", unit: "%", icon: Brain, domain: "cognition",
    what: "Short-term verbal memory — recognizing which words you studied moments earlier out of a longer list. Lower than your baseline is the concerning direction.",
  },
  zCorsi: {
    key: "corsiScore", label: "Spatial span", unit: "", icon: Brain, domain: "cognition",
    what: "Visuospatial working memory — repeating a spatial sequence back in order, independent of language. Lower than your baseline is the concerning direction.",
  },
  zHr: {
    key: "heartRateBpm", label: "Heart rate", unit: " bpm", icon: Heart, domain: "cardiac",
    what: "Resting heart rate. Elevated relative to your own norm can reflect autonomic stress, illness, or poor recovery. Higher than your baseline is the concerning direction.",
  },
  zHrv: {
    key: "hrvMs", label: "Pulse variability", unit: " ms", icon: Heart, domain: "cardiac",
    what: "A tap-timed proxy for heart rate variability. Lower variability generally tracks with higher sympathetic (stress) load. This is a prototype signal, not clinical HRV — lower than your baseline is the concerning direction.",
  },
  zSleep: {
    key: "sleepHours", label: "Sleep", unit: "h", icon: Moon, domain: "sleep",
    what: "Hours slept the previous night, compared with your own baseline sleep pattern. Lower than your baseline is the concerning direction.",
  },
  zMood: {
    key: "moodScore", label: "Mood", unit: "/10", icon: Sparkles, domain: "wellbeing",
    what: "A quick self-rating of overall mood right now. This is subjective, not a clinical instrument — it's tracked as one input among several, never on its own. Lower than your baseline is the concerning direction.",
  },
  zEnergy: {
    key: "energyScore", label: "Energy", unit: "/10", icon: Sparkles, domain: "wellbeing",
    what: "A quick self-rating of energy and fatigue right now. Subjective, self-reported, and read alongside your other signals rather than in isolation. Lower than your baseline is the concerning direction.",
  },
};

function domainMagnitude(session, keys) {
  return mean(keys.map(k => Math.abs(session[k] ?? 0)));
}

function buildDomainSeries(enrichedSessions) {
  const out = {};
  Object.entries(DOMAINS).forEach(([domainKey, { keys }]) => {
    out[domainKey] = enrichedSessions.map(s => ({ day: s.day, mag: domainMagnitude(s, keys) }));
  });
  return out;
}

function domainVelocity(series) {
  if (series.length < 2) return 0;
  const { slope } = linearRegression(series.map(p => ({ x: p.day, y: p.mag })));
  return slope;
}

// Discordance: domains genuinely moving in opposite directions, not just noise.
function detectDiscordance(velocities) {
  const entries = Object.entries(velocities);
  const improving = entries.filter(([, v]) => v < -0.08);
  const worsening = entries.filter(([, v]) => v > 0.08);
  if (improving.length > 0 && worsening.length > 0) {
    return {
      nonUniform: true,
      improving: improving.map(([k]) => DOMAINS[k].label),
      worsening: worsening.map(([k]) => DOMAINS[k].label),
    };
  }
  return { nonUniform: false };
}

// Which single signal is furthest from baseline right now — used to call out
// non-uniform recovery (e.g. cognition normalizing while a spatial signal lags).
function mostPersistentDeviation(latest) {
  const entries = Object.entries(SIGNAL_META).map(([zKey, meta]) => ({ zKey, meta, z: latest[zKey] ?? 0 }));
  return entries.reduce((a, b) => (Math.abs(b.z) > Math.abs(a.z) ? b : a));
}

// ---------- Plain-language layer (progressive disclosure) ----------
// The technical numbers (σ, convergence, velocity) stay — a clinician or judge
// can always tap through to them — but the first thing anyone reads should be a
// sentence, not a stat. These translate the same computed values used elsewhere
// into one human headline and one human detail line, so nothing here is invented
// separately from the numbers underneath it.
function plainStateSummary(twinState, hasBaseline, persistent, domainsInvolved) {
  if (!hasBaseline) return "Still learning your normal — a few more check-ins to go.";
  if (twinState.label === "BASELINE") return "Closer to your usual self.";
  if (twinState.label === "RECOVERING") {
    return domainsInvolved > 1
      ? "Several signals are trending back toward your usual range."
      : "Trending back toward your usual range.";
  }
  if (twinState.label === "WORSENING") return "Moving further from your usual range than recent days.";
  // DEVIATING or SIGNIFICANT DEVIATION with a flat/unknown trend
  if (persistent) {
    const domainWord = SIGNAL_META[persistent.zKey]?.domain === "cognition" ? "cognition" : SIGNAL_META[persistent.zKey]?.domain ?? "signals";
    return `Your ${domainWord} is outside your usual range today.`;
  }
  return "Outside your usual range today.";
}

function plainConvergenceSummary(convergence, persistent) {
  if (!convergence || convergence.deviatingCount === 0) return "Nothing stands out from your baseline today.";
  const who = persistent ? SIGNAL_META[persistent.zKey]?.label ?? "One signal" : "A signal";
  if (convergence.deviatingCount === 1) return `${who} changed on its own today — nothing else moved with it.`;
  return `${who} and ${convergence.deviatingCount - 1} other signal${convergence.deviatingCount - 1 > 1 ? "s" : ""} changed together today.`;
}

function buildNextStep(latest, hasBaseline, trendDirection, convergence) {
  if (!latest) return null;
  const symptomTotal = latest.symptomTotal ?? 0;

  if (latest.status?.label === "SIGNIFICANT DEVIATION" || symptomTotal >= 18) {
    return {
      tone: "alert",
      title: "Pause and bring in human support",
      body: "Several readings are substantially different from your usual range. Reduce demanding activity and consider contacting a qualified clinician or trusted person today.",
      action: "Recheck only when you feel ready — MIRROR cannot determine whether you are safe to return to activity.",
    };
  }
  if (trendDirection === "worsening") {
    return {
      tone: "caution",
      title: "Lower today's load",
      body: "Your recent pattern is moving further from your usual range. Keep the next block of activity gentle and avoid stacking demanding tasks.",
      action: "Rest, hydrate, and check in again later or tomorrow if symptoms continue.",
    };
  }
  if (!hasBaseline) {
    return {
      tone: "steady",
      title: "Keep building your personal baseline",
      body: `MIRROR has ${Math.min(4, latest.day)} of 4 calibration sessions. A few consistent check-ins will make future changes easier to interpret.`,
      action: "Use the quick check-in when you can, without trying to perform differently for the test.",
    };
  }
  if (latest.status?.label === "DEVIATING" || convergence?.deviatingCount >= 2) {
    return {
      tone: "caution",
      title: "Pace yourself, then recheck",
      body: "Some signals are outside your usual range today. Treat this as a reason to be gentler with your workload, not as a diagnosis.",
      action: "Choose one lower-demand activity and see whether your next check-in moves closer to baseline.",
    };
  }
  return {
    tone: "steady",
    title: "Keep your usual rhythm",
    body: "Today's readings are close to your personal range. Continue with your normal pacing and pay attention to how you feel.",
    action: "MIRROR works best as a pattern over time — a single check-in should not make decisions for you.",
  };
}

function buildRecoverySummary({ latest, historySessions, hasBaseline, redFlagEvents }) {
  if (!latest) return "";
  const trend = historySessions.length >= 2 ? buildCounterfactual(historySessions, 1).trendDirection : "not enough sessions";
  const lines = [
    "MIRROR — PERSONAL RECOVERY SUMMARY",
    "Measured against the user's own baseline, not a population norm.",
    "",
    `Sessions covered: Day ${historySessions[0]?.day ?? latest.day} to Day ${latest.day} (${historySessions.length} logged)`,
    `Current reading: ${latest.status?.label ?? "CALIBRATING"}${hasBaseline ? ` · ${latest.maxAbsZ.toFixed(1)}σ from personal baseline` : ""}`,
    `Recent direction: ${trend}`,
    `Baseline: ${hasBaseline ? "Established after 4 sessions" : "Still calibrating"}`,
  ];

  if (hasBaseline) {
    const highlights = Object.entries(SIGNAL_META)
      .map(([zKey, meta]) => ({ meta, z: latest[zKey] ?? 0 }))
      .sort((a, b) => Math.abs(b.z) - Math.abs(a.z))
      .slice(0, 3);
    lines.push("", "Largest current changes:");
    highlights.forEach(({ meta, z }) => {
      lines.push(`- ${meta.label}: ${z >= 0 ? "+" : ""}${z.toFixed(1)}σ from baseline`);
    });
  }

  if (latest.symptomTotal !== undefined) {
    lines.push("", `Self-reported symptoms: ${latest.symptomTotal}/${SYMPTOM_MAX}`);
  }
  if (redFlagEvents.length > 0) {
    lines.push("", `Safety flags logged: ${redFlagEvents.length}`);
    redFlagEvents.forEach((event, index) => {
      lines.push(`- Safety event ${index + 1} around Day ${event.day}: ${event.items.join(", ")}`);
    });
  } else {
    lines.push("", "Safety flags logged: none");
  }

  lines.push(
    "",
    "This summary is a communication aid, not a diagnosis or medical clearance.",
    "Significant or worsening changes should be discussed with a qualified clinician.",
  );
  return lines.join("\n");
}

// The twin's headline state isn't just current magnitude — it factors in direction.
// A session that's still 1.8σ off baseline but trending down reads as RECOVERING,
// not DEVIATING; that distinction is the whole point of tracking a trajectory.
function computeTwinState(status, trendDirection, hasBaseline) {
  if (!hasBaseline) return { label: "CALIBRATING", color: "#6B7785", glow: "rgba(107,119,133,0.3)" };
  if (status.label === "BASELINE" || trendDirection === undefined) return status;
  if (trendDirection === "improving") return { label: "RECOVERING", color: "#2DD4BF", glow: "rgba(45,212,191,0.35)" };
  if (trendDirection === "worsening") return { label: "WORSENING", color: "#F2545B", glow: "rgba(242,84,91,0.4)" };
  return status;
}

// ---------- Inspector data builders ----------
// Every tappable surface in the app funnels into one of these, so the sheet that
// opens always has a consistent shape: label, current value, a plain-language
// "what this measures," and — where there's enough data — a small history chart.
function buildSignalInspectionByKey(zKey, session, historySessions, back) {
  const meta = SIGNAL_META[zKey];
  const z = session[zKey] ?? 0;
  const absZ = Math.abs(z);
  const status = computeStatus(absZ);
  return {
    kind: "signal",
    zKey,
    icon: meta.icon,
    color: status.color,
    label: meta.label,
    value: `${session[meta.key]}${meta.unit}`,
    z,
    band: status.label,
    bandNote: bandDescription(absZ),
    what: meta.what,
    history: (historySessions || []).map(s => ({ day: s.day, value: s[meta.key] })),
    back,
  };
}

function buildDomainInspection(domainKey, series, velocity, latestMag) {
  const meta = DOMAINS[domainKey];
  const color = velocity < -0.05 ? "#2DD4BF" : velocity > 0.05 ? "#F2545B" : "#6B7785";
  const band = velocity < -0.05 ? "RECOVERING" : velocity > 0.05 ? "WORSENING" : "STEADY";
  return {
    kind: "domain",
    icon: meta.icon,
    color,
    label: meta.label,
    subtitle: meta.sub,
    value: `${latestMag.toFixed(1)}σ now`,
    band,
    bandNote: series.length >= 2
      ? `Trending ${velocity >= 0 ? "+" : ""}${velocity.toFixed(2)}σ per day.`
      : "Need at least two sessions to estimate a trend.",
    what: `Combined deviation across ${meta.sub}, tracked as its own trajectory instead of folded into one blended score — so recovery that's uneven across systems stays visible.`,
    history: series.map(p => ({ day: p.day, value: p.mag })),
  };
}

function buildCompositeInspection(latest, historySessions, convergence) {
  return {
    kind: "composite",
    icon: Activity,
    color: latest.status.color,
    label: "Overall deviation",
    value: `${latest.maxAbsZ.toFixed(1)}σ`,
    band: latest.status.label,
    bandNote: bandDescription(latest.maxAbsZ),
    what: `The largest single-signal deviation from your baseline this session.${convergence ? ` ${convergence.deviatingCount} of ${convergence.total} signals moved together, averaging ${convergence.avgMagnitude.toFixed(1)}σ.` : ""}`,
    history: (historySessions || []).map(s => ({ day: s.day, value: s.maxAbsZ })),
  };
}

function buildVelocityInspection(trend, historySessions) {
  const slope = trend?.slope ?? 0;
  return {
    kind: "velocity",
    icon: Activity,
    color: slope > 0.05 ? "#F2545B" : slope < -0.05 ? "#2DD4BF" : "#6B7785",
    label: "Recovery velocity",
    value: `${slope >= 0 ? "+" : ""}${slope.toFixed(2)}σ/day`,
    what: "The slope of a straight-line fit through your recent overall-deviation sessions — a simple, auditable trend rather than a black-box forecast. Negative means you're moving back toward baseline; positive means deviation is growing.",
    history: (historySessions || []).map(s => ({ day: s.day, value: s.maxAbsZ })),
  };
}

function buildDaySnapshotInspection(session, historySessions) {
  const signals = Object.entries(SIGNAL_META)
    .map(([zKey, meta]) => ({ zKey, meta, z: session[zKey] ?? 0, value: `${session[meta.key]}${meta.unit}` }))
    .sort((a, b) => Math.abs(b.z) - Math.abs(a.z));
  return {
    kind: "day",
    label: `Day ${session.day} snapshot`,
    value: `${session.maxAbsZ.toFixed(1)}σ · ${session.status.label}`,
    color: session.status.color,
    signals,
    session,
    historySessions: historySessions || [session],
    hasSymptoms: session.symptomTotal !== undefined,
  };
}

// ---------- Assessment framing ----------
// Every timed test gets the same three-part frame — what it measures, roughly
// how long it takes, and a comfort tip — followed by the same completion
// confirmation. Repeating one consistent pattern is what makes the battery read
// as a deliberate clinical instrument rather than a set of unrelated mini-games.
function AssessmentIntro({ title, duration, what, tip, onBegin }) {
  return (
    <div className="assess-intro">
      <div className="assess-intro-head">
        <span className="assess-intro-title">{title}</span>
        <span className="assess-intro-duration">~{duration}</span>
      </div>
      <p className="assess-intro-what">{what}</p>
      {tip && <p className="assess-intro-tip">{tip}</p>}
      <button className="btn btn-primary" onClick={onBegin}>Begin <ChevronRight size={16} /></button>
    </div>
  );
}

function AssessmentComplete({ label }) {
  return (
    <div className="assess-complete">
      <span className="assess-complete-check"><Check size={15} /></span>
      <span>{label}</span>
    </div>
  );
}

// ---------- Reaction Time Test ----------
// A single tap has enormous trial-to-trial variance from motor noise alone —
// one mistimed tap could read as a multi-sigma "deviation" with nothing to do
// with concussion. So this runs RT_TRIALS taps, then discards the fastest and
// slowest before averaging the rest — the same trimmed-mean approach used to
// keep a couple of outlier trials from swinging a whole session's z-score.
// The trimming is shown, not hidden: the ladder below marks exactly which
// two trials got dropped and why, in keeping with the app's own "auditable,
// not black-box" stance on the regression and forecast panels.
const RT_TRIALS = 5;
const RT_TRIM = 1; // drop this many from each end (fastest + slowest)

function trimmedAverage(trials) {
  const sorted = [...trials].sort((a, b) => a - b);
  const kept = sorted.slice(RT_TRIM, sorted.length - RT_TRIM);
  const droppedLow = sorted.slice(0, RT_TRIM);
  const droppedHigh = sorted.slice(sorted.length - RT_TRIM);
  const avg = Math.round(mean(kept));
  return { avg, kept, droppedLow, droppedHigh };
}

function ReactionTimeTest({ onComplete }) {
  const [phase, setPhase] = useState("intro"); // intro, waiting, go, tooSoon, trialResult, settling, done
  const [trials, setTrials] = useState([]);
  const [lastTrial, setLastTrial] = useState(null);
  const [summary, setSummary] = useState(null);
  const startRef = useRef(null);
  const timeoutRef = useRef(null);

  const trialIndex = trials.length; // which trial (0-based) is currently in flight

  const begin = () => {
    setPhase("waiting");
    const delay = 1000 + Math.random() * 2000;
    timeoutRef.current = setTimeout(() => {
      startRef.current = performance.now();
      setPhase("go");
      cue.go();
    }, delay);
  };

  const handleClick = () => {
    if (phase === "idle") { begin(); return; }
    if (phase === "waiting") {
      clearTimeout(timeoutRef.current);
      setPhase("tooSoon");
      cue.tooSoon();
      return;
    }
    if (phase === "go") {
      const rt = Math.round(performance.now() - startRef.current);
      setLastTrial(rt);
      const nextTrials = [...trials, rt];
      setTrials(nextTrials);
      setPhase("trialResult");
      if (nextTrials.length >= RT_TRIALS) {
        setTimeout(() => {
          setPhase("settling");
          setTimeout(() => {
            setSummary(trimmedAverage(nextTrials));
            setPhase("done");
            cue.success();
          }, 900);
        }, 550);
      } else {
        setTimeout(() => begin(), 650);
      }
      return;
    }
    if (phase === "tooSoon") {
      begin();
    }
  };

  const confirm = () => onComplete(summary.avg);

  return (
    <div className="rt-test">
      {phase === "intro" && (
        <AssessmentIntro
          title="Reaction time"
          duration="20 seconds"
          what={`${RT_TRIALS} quick rounds — tap the instant the box turns green. The fastest and slowest rounds are dropped before averaging, so one mistimed tap won't skew your result.`}
          tip="Keep your hand resting near the screen so you're not reaching for it each round."
          onBegin={begin}
        />
      )}
      {phase !== "intro" && (
      <div
        className={`rt-surface rt-${phase}`}
        onClick={phase === "done" ? undefined : handleClick}
        role="button"
        tabIndex={phase === "done" ? -1 : 0}
        onKeyDown={(e) => { if (phase !== "done" && (e.key === "Enter" || e.key === " ")) handleClick(); }}
      >
        {phase === "waiting" && <span>Wait for green&hellip;</span>}
        {phase === "go" && <span>TAP NOW</span>}
        {phase === "tooSoon" && <span>Too soon — tap to retry</span>}
        {phase === "trialResult" && <span className="rt-value">{lastTrial} ms</span>}
        {phase === "settling" && <span className="rt-settling-label">Trimming outliers&hellip;</span>}
        {phase === "done" && summary && (
          <div className="rt-final">
            <span className="rt-final-label">TRIMMED AVERAGE</span>
            <span className="rt-value">{summary.avg} ms</span>
          </div>
        )}
      </div>
      )}

      {trials.length > 0 && (
        <div className="rt-ladder">
          {Array.from({ length: RT_TRIALS }).map((_, i) => {
            const has = i < trials.length;
            const val = trials[i];
            // Determine drop/keep status by rank once trimming has run (matches by sorted
            // position rather than raw value, so duplicate ms readings resolve correctly).
            let status = "pending";
            if (has) status = "logged";
            if (summary && has) {
              const rankedByOrigIndex = trials
                .map((v, origIndex) => ({ v, origIndex }))
                .sort((a, b) => a.v - b.v)
                .findIndex(entry => entry.origIndex === i);
              status = (rankedByOrigIndex < RT_TRIM || rankedByOrigIndex >= trials.length - RT_TRIM) ? "dropped" : "kept";
            }
            return (
              <div key={i} className={`rt-pill rt-pill-${status} ${i === trialIndex && phase !== "done" ? "rt-pill-active" : ""}`}>
                <span className="rt-pill-num">{i + 1}</span>
                <span className="rt-pill-val">{has ? `${val}ms` : "—"}</span>
              </div>
            );
          })}
        </div>
      )}

      {phase === "done" && summary && (
        <>
          <p className="rt-trim-note">
            Fastest ({summary.droppedLow.join(", ")}ms) and slowest ({summary.droppedHigh.join(", ")}ms) trials dropped as motor-noise outliers — the average uses the remaining {summary.kept.length}.
          </p>
          <button className="btn btn-primary" onClick={confirm}>
            Log result <ChevronRight size={16} />
          </button>
        </>
      )}
    </div>
  );
}

// ---------- Cognitive Battery: three clinically-grounded subtests ----------
// Digit Span (verbal working memory — WAIS-style), Word List Recognition
// (short-term verbal memory — the same principle ImPACT's word module uses),
// and Corsi Block Tapping (visuospatial working memory). Testing three separate
// memory systems matters because concussion doesn't degrade them uniformly —
// showing "verbal intact, spatial degraded" is far more clinically meaningful
// than one blended "memory score."

const DIGITS_POOL = "0123456789".split("");
function generateDigitSequence(len) {
  return Array.from({ length: len }, () => DIGITS_POOL[Math.floor(Math.random() * 10)]);
}

function DigitSpanTest({ onComplete }) {
  const [span, setSpan] = useState(3);
  const [phase, setPhase] = useState("intro"); // intro, showing, input, feedback, done
  const [sequence, setSequence] = useState([]);
  const [shownIndex, setShownIndex] = useState(-1);
  const [input, setInput] = useState([]);
  const [longestCorrect, setLongestCorrect] = useState(0);
  const [misses, setMisses] = useState(0);

  const startSpan = (len) => {
    const seq = generateDigitSequence(len);
    setSequence(seq);
    setInput([]);
    setShownIndex(-1);
    setPhase("showing");
    seq.forEach((_, i) => {
      setTimeout(() => { setShownIndex(i); cue.tick(); }, i * 700);
    });
    setTimeout(() => { setShownIndex(-1); setPhase("input"); }, seq.length * 700 + 300);
  };

  const start = () => startSpan(span);

  const pressDigit = (d) => {
    if (input.length >= sequence.length) return;
    setInput(prev => [...prev, d]);
  };
  const backspace = () => setInput(prev => prev.slice(0, -1));

  const submit = () => {
    const correct = input.join("") === sequence.join("");
    if (correct) {
      setLongestCorrect(span);
      setPhase("feedback");
      setTimeout(() => {
        const nextSpan = span + 1;
        if (nextSpan > 9 || misses >= 2) {
          finish(span);
        } else {
          setSpan(nextSpan);
          startSpan(nextSpan);
        }
      }, 700);
    } else {
      const nextMisses = misses + 1;
      setMisses(nextMisses);
      setPhase("feedback");
      setTimeout(() => {
        if (nextMisses >= 2) {
          finish(longestCorrect);
        } else {
          startSpan(span); // retry same length once
        }
      }, 700);
    }
  };

  const finish = (finalSpan) => {
    setPhase("done");
    // score 0-100, normalized against a typical adult span range of 4-9
    const score = Math.round(Math.min(100, Math.max(0, ((finalSpan - 3) / 6) * 100)));
    onComplete(score);
  };

  return (
    <div className="cog-test">
      {phase === "intro" && (
        <AssessmentIntro
          title="Digit span"
          duration="30 seconds"
          what="A sequence of digits appears one at a time. Repeat it back in order — it grows by one digit each round until you miss twice. This is verbal working memory, the same principle behind standard clinical digit-span testing."
          tip="Say the digits silently to yourself as they appear — it helps more than watching alone."
          onBegin={start}
        />
      )}
      {phase === "showing" && (
        <div className="digit-display">
          {shownIndex >= 0 ? sequence[shownIndex] : ""}
        </div>
      )}
      {phase === "input" && (
        <div className="digit-input-area">
          <div className="digit-slots">
            {sequence.map((_, i) => <span key={i} className="digit-slot">{input[i] ?? ""}</span>)}
          </div>
          <div className="keypad">
            {"1234567890".split("").map(d => (
              <button key={d} className="keypad-btn" onClick={() => pressDigit(d)}>{d}</button>
            ))}
            <button className="keypad-btn keypad-wide" onClick={backspace}>⌫</button>
          </div>
          <button className="btn btn-primary" disabled={input.length !== sequence.length} onClick={submit}>
            Submit
          </button>
        </div>
      )}
      {phase === "feedback" && <div className="cog-feedback">span {span}&hellip;</div>}
      {phase === "done" && <AssessmentComplete label={`Digit span recorded — max length ${longestCorrect}.`} />}
    </div>
  );
}

const WORD_BANK = [
  "river", "candle", "orbit", "granite", "whistle", "meadow", "anchor", "velvet",
  "cinder", "harbor", "quartz", "linen", "falcon", "ember", "thistle", "lantern",
  "copper", "willow", "prairie", "compass", "marble", "orchard", "gravel", "tundra",
  "satchel", "beacon", "crimson", "hollow", "ridge", "pebble", "canyon", "cobalt",
  "driftwood", "kettle", "moss", "nettle", "paddle", "quarry", "ravine", "shale",
  "timber", "umber", "violet", "wharf", "yarrow", "zephyr", "basin", "bramble",
  "cascade", "delta", "estuary", "flint", "grove", "heron", "ivory", "juniper",
  "knoll", "lichen", "mica", "nectar", "opal", "plateau", "quill", "sable",
];
function pickWords(n, exclude = []) {
  const pool = WORD_BANK.filter(w => !exclude.includes(w));
  const shuffled = [...pool].sort(() => Math.random() - 0.5);
  return shuffled.slice(0, n);
}

function WordRecallTest({ onComplete }) {
  const [phase, setPhase] = useState("intro"); // intro, study, recognize, done
  const studyWords = useMemo(() => pickWords(6), []);
  const [studyIndex, setStudyIndex] = useState(-1);
  const recognitionList = useMemo(() => {
    const distractors = pickWords(6, studyWords);
    const combined = [...studyWords, ...distractors].map(w => ({ word: w, isTarget: studyWords.includes(w) }));
    return combined.sort(() => Math.random() - 0.5);
  }, [studyWords]);
  const [selected, setSelected] = useState([]);

  const start = () => {
    setPhase("study");
    studyWords.forEach((_, i) => setTimeout(() => { setStudyIndex(i); cue.tick(); }, i * 900));
    setTimeout(() => setPhase("recognize"), studyWords.length * 900 + 400);
  };

  const toggle = (word) => {
    setSelected(prev => prev.includes(word) ? prev.filter(w => w !== word) : [...prev, word]);
  };

  const submit = () => {
    let correct = 0;
    recognitionList.forEach(item => {
      const chosen = selected.includes(item.word);
      if (chosen === item.isTarget) correct++;
    });
    const accuracy = Math.round((correct / recognitionList.length) * 100);
    setPhase("done");
    onComplete(accuracy);
  };

  return (
    <div className="cog-test">
      {phase === "intro" && (
        <AssessmentIntro
          title="Word recognition"
          duration="25 seconds"
          what="Six words appear one at a time. Afterward, you'll pick every word you saw out of a longer list. This tests short-term verbal memory encoding and retrieval, separate from digit span."
          tip="No need to memorize deliberately — just read each word as it appears."
          onBegin={start}
        />
      )}
      {phase === "study" && (
        <div className="word-display">{studyIndex >= 0 ? studyWords[studyIndex] : ""}</div>
      )}
      {phase === "recognize" && (
        <div className="word-recognize">
          <p className="cog-sub">Select the words you saw:</p>
          <div className="word-grid">
            {recognitionList.map(({ word }) => (
              <button
                key={word}
                className={`word-chip ${selected.includes(word) ? "selected" : ""}`}
                onClick={() => toggle(word)}
              >
                {word}
              </button>
            ))}
          </div>
          <button className="btn btn-primary" onClick={submit}>Submit</button>
        </div>
      )}
      {phase === "done" && <AssessmentComplete label="Word recognition recorded." />}
    </div>
  );
}

const CORSI_SIZE = 9;
function generateCorsiSequence(len) {
  const seq = [];
  const used = new Set();
  while (seq.length < len) {
    const idx = Math.floor(Math.random() * CORSI_SIZE);
    if (!used.has(idx)) { used.add(idx); seq.push(idx); }
  }
  return seq;
}

function CorsiTest({ onComplete }) {
  const [span, setSpan] = useState(3);
  const [phase, setPhase] = useState("intro"); // intro, showing, input, feedback, done
  const [sequence, setSequence] = useState([]);
  const [activeCell, setActiveCell] = useState(null);
  const [input, setInput] = useState([]);
  const [longestCorrect, setLongestCorrect] = useState(0);
  const [misses, setMisses] = useState(0);

  const startSpan = (len) => {
    const seq = generateCorsiSequence(len);
    setSequence(seq);
    setInput([]);
    setPhase("showing");
    seq.forEach((cell, i) => {
      setTimeout(() => { setActiveCell(cell); cue.tick(); }, i * 700);
      setTimeout(() => setActiveCell(null), i * 700 + 400);
    });
    setTimeout(() => setPhase("input"), seq.length * 700 + 200);
  };

  const start = () => startSpan(span);

  const pressCell = (idx) => {
    if (input.length >= sequence.length) return;
    setInput(prev => [...prev, idx]);
  };

  const finish = (finalSpan) => {
    setPhase("done");
    const score = Math.round(Math.min(100, Math.max(0, ((finalSpan - 2) / 6) * 100)));
    onComplete(score);
  };

  React.useEffect(() => {
    if (phase === "input" && input.length === sequence.length && sequence.length > 0) {
      const correct = input.every((v, i) => v === sequence[i]);
      setPhase("feedback");
      setTimeout(() => {
        if (correct) {
          setLongestCorrect(span);
          const nextSpan = span + 1;
          if (nextSpan > 8 || misses >= 2) finish(span);
          else { setSpan(nextSpan); startSpan(nextSpan); }
        } else {
          const nextMisses = misses + 1;
          setMisses(nextMisses);
          if (nextMisses >= 2) finish(longestCorrect);
          else startSpan(span);
        }
      }, 600);
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [input]);

  return (
    <div className="cog-test">
      {phase === "intro" && (
        <AssessmentIntro
          title="Spatial span"
          duration="30 seconds"
          what="Cells light up in sequence — tap them back in the same order. The sequence grows each round. This is visuospatial working memory, independent of language, and often the domain that lags behind others during recovery."
          tip="Watch the grid, not your fingers — you'll tap from memory a beat later."
          onBegin={start}
        />
      )}
      {(phase === "showing" || phase === "input" || phase === "feedback") && (
        <div className="mem-grid">
          {Array.from({ length: CORSI_SIZE }).map((_, idx) => (
            <button
              key={idx}
              className={`mem-cell ${activeCell === idx ? "active" : ""} ${input.includes(idx) ? "picked" : ""}`}
              onClick={() => phase === "input" && pressCell(idx)}
              disabled={phase !== "input"}
              aria-label={`Grid cell ${idx + 1}${input.includes(idx) ? ", selected" : ""}`}
            />
          ))}
        </div>
      )}
      {phase === "feedback" && <div className="cog-feedback">span {span}&hellip;</div>}
      {phase === "done" && <AssessmentComplete label={`Spatial span recorded — max length ${longestCorrect}.`} />}
    </div>
  );
}

// ---------- Pulse & Stress (manual-tap HR + variability proxy) ----------
// Camera-based pulse detection (finger over the lens) was considered and
// deliberately not used here — it needs camera permissions this sandboxed
// environment may not grant. Tap-based capture needs no permissions and is
// deterministic, at the cost of precision — which is disclosed to the user
// rather than hidden behind a clean-looking number. This is explicitly a
// prototype signal, not clinical HRV.
const TARGET_TAPS = 12;

function PulseStressTest({ onComplete }) {
  const [phase, setPhase] = useState("intro"); // intro, tapping, retry, done
  const [taps, setTaps] = useState([]);
  const [result, setResult] = useState(null);

  const start = () => { setTaps([]); setPhase("tapping"); };

  const finish = (allTaps) => {
    const intervals = [];
    for (let i = 1; i < allTaps.length; i++) {
      const d = allTaps[i] - allTaps[i - 1];
      if (d > 300 && d < 2000) intervals.push(d); // discard implausible mis-taps
    }
    if (intervals.length < 5) {
      setPhase("retry");
      cue.tooSoon();
      return;
    }
    const avgInterval = mean(intervals);
    const bpm = Math.round(60000 / avgInterval);
    const sdnn = Math.round(std(intervals)); // ms — higher = more variable = generally lower sympathetic load
    setResult({ heartRateBpm: bpm, hrvMs: sdnn });
    setPhase("done");
    cue.success();
  };

  const tap = () => {
    const now = performance.now();
    cue.tap();
    setTaps(prev => {
      const next = [...prev, now];
      if (next.length >= TARGET_TAPS) finish(next);
      return next;
    });
  };

  const confirm = () => onComplete(result);

  return (
    <div className="cog-test">
      {phase === "intro" && (
        <AssessmentIntro
          title="Pulse & stress"
          duration="15 seconds"
          what={`Place two fingers on your wrist or neck pulse point and tap in time with each heartbeat you feel, for about ${TARGET_TAPS} beats. This is a tap-timed proxy for heart rate and beat-to-beat variability — a prototype signal, not clinical HRV.`}
          tip="Sit still for a few seconds first so your pulse settles to a resting rate."
          onBegin={start}
        />
      )}
      {phase === "tapping" && (
        <div className="pulse-tap-area">
          <div className="pulse-progress">
            {Array.from({ length: TARGET_TAPS }).map((_, i) => (
              <span key={i} className={`pulse-dot ${i < taps.length ? "filled" : ""}`} />
            ))}
          </div>
          <button className="pulse-btn" onClick={tap} aria-label={`Log a heartbeat tap — ${taps.length} of ${TARGET_TAPS} logged`}>
            <Heart size={28} />
          </button>
          <p className="cog-sub">{taps.length} / {TARGET_TAPS} beats</p>
        </div>
      )}
      {phase === "retry" && (
        <div className="cog-intro">
          <p>Taps were too irregular to read — try tapping steadily with a clear pulse point.</p>
          <button className="btn btn-primary" onClick={start}>Try again</button>
        </div>
      )}
      {phase === "done" && result && (
        <div className="pulse-result">
          <div className="pulse-result-row"><span>Heart rate</span><strong>{result.heartRateBpm} bpm</strong></div>
          <div className="pulse-result-row"><span>Pulse variability (proxy)</span><strong>{result.hrvMs} ms</strong></div>
          <p className="cog-sub" style={{ textAlign: "left" }}>Prototype signal, not clinical HRV — manual-tap timing tracked against your own baseline rather than absolute norms.</p>
          <button className="btn btn-primary" onClick={confirm}>Log result <ChevronRight size={16} /></button>
        </div>
      )}
    </div>
  );
}

// ---------- Red flag safety check ----------
// Deliberately outside the sigma engine and outside the SCAT5-style severity
// checklist below: this isn't a measurement, it's a hard stop. No z-score, no
// baseline comparison, no cognitive testing while any of these are checked.
// Implemented as one shared overlay (not a step embedded in the check-in panel)
// so the exact same component serves two entry points: the mandatory gate before
// every check-in, and a persistent link in the header for someone who notices a
// red flag between sessions and shouldn't have to start a whole check-in to see it.
const RED_FLAG_ITEMS = [
  { key: "lossOfConsciousness", label: "Lost consciousness, even briefly" },
  { key: "worseningHeadache", label: "Headache that keeps getting worse" },
  { key: "repeatedVomiting", label: "Vomited more than once" },
  { key: "seizure", label: "Had a seizure or convulsion" },
  { key: "increasingConfusion", label: "Increasing confusion or irritability" },
  { key: "slurredSpeech", label: "Slurred speech" },
  { key: "weaknessNumbness", label: "New weakness, numbness, or trouble with coordination" },
  { key: "neckPain", label: "Neck pain or tenderness" },
  { key: "doubleVision", label: "Double vision" },
  { key: "unusualDrowsiness", label: "Unusually drowsy or hard to wake up" },
  { key: "pupilDifference", label: "One pupil looks larger than the other" },
];

function RedFlagCheck({ onClear, onFlagged, onCancel }) {
  const [checked, setChecked] = useState({});
  const anyChecked = Object.values(checked).some(Boolean);

  const toggle = (key) => {
    cue.select();
    setChecked(prev => ({ ...prev, [key]: !prev[key] }));
  };

  const submit = () => {
    if (anyChecked) {
      onFlagged(Object.keys(checked).filter(k => checked[k]));
    } else {
      onClear();
    }
  };

  return (
    <div className="redflag-backdrop">
      <div className="redflag-card" role="dialog" aria-label="Safety check">
        <button className="redflag-cancel" onClick={onCancel} aria-label="Cancel">
          <X size={16} />
        </button>
        <h2 className="redflag-title">Before we start</h2>
        <p className="redflag-sub">Check anything that applies to you right now.</p>
        <div className="redflag-list">
          {RED_FLAG_ITEMS.map(item => (
            <button
              key={item.key}
              type="button"
              className={`redflag-item${checked[item.key] ? " checked" : ""}`}
              onClick={() => toggle(item.key)}
              role="checkbox"
              aria-checked={!!checked[item.key]}
            >
              <span className="redflag-checkbox">{checked[item.key] && "✓"}</span>
              <span>{item.label}</span>
            </button>
          ))}
        </div>
        <button className="btn btn-primary" onClick={submit}>
          {anyChecked ? "Continue" : "None of these — start check-in"}
        </button>
      </div>
    </div>
  );
}

function RedFlagAlert({ flaggedItems, onAcknowledge }) {
  const labels = RED_FLAG_ITEMS.filter(i => flaggedItems.includes(i.key)).map(i => i.label);
  return (
    <div className="redflag-backdrop">
      <div className="redflag-card redflag-alert" role="alert">
        <AlertTriangle size={28} color="#F2545B" />
        <h2>Seek medical care now</h2>
        <p>
          You've indicated {labels.length === 1 ? "a symptom" : "symptoms"} that can signal a
          serious injury and need in-person evaluation right away — not a check-in.
        </p>
        <ul className="redflag-alert-list">
          {labels.map(l => <li key={l}>{l}</li>)}
        </ul>
        <p className="redflag-alert-note">
          Go to an emergency room or call emergency services now. If someone is with you,
          don't be alone until you've been seen.
        </p>
        <p className="redflag-alert-footnote">
          MIRROR cannot evaluate these symptoms and will not run cognitive testing while
          any of these are present. This has been logged as a safety event, separate from
          your baseline measurements.
        </p>
        <button className="btn btn-primary" onClick={onAcknowledge}>I understand</button>
      </div>
    </div>
  );
}

// ---------- Symptom self-report ----------
// Every real concussion protocol (SCAT5, ImPACT's symptom module) pairs objective
// testing with how the person actually feels — MIRROR's objective signals alone
// can't see a headache. This is deliberately kept separate from the sigma engine
// rather than folded in: it's a subjective 0–6 self-rating, not a measurement with
// a baseline standard deviation, so it's tracked as its own trajectory instead of
// being blended into signals that claim statistical grounding.
const SYMPTOM_ITEMS = [
  { key: "headache", label: "Headache" },
  { key: "dizziness", label: "Dizziness" },
  { key: "nausea", label: "Nausea" },
  { key: "lightSensitivity", label: "Light sensitivity" },
  { key: "noiseSensitivity", label: "Noise sensitivity" },
  { key: "fogginess", label: "Don't feel right" },
];
const SYMPTOM_MAX = SYMPTOM_ITEMS.length * 6;

function severityColor(v) {
  if (v <= 1) return "#2DD4BF";
  if (v <= 3) return "#F5A623";
  return "#F2545B";
}
function symptomBand(total) {
  if (total <= 3) return { label: "MINIMAL", color: "#2DD4BF" };
  if (total <= 10) return { label: "MODERATE", color: "#F5A623" };
  return { label: "ELEVATED", color: "#F2545B" };
}

// A stepped severity input, visually distinct from the dot-rows used elsewhere
// in the app (pulse taps, twin segments): seven ascending bars, tallest = most
// severe, so the shape of the row itself communicates the scale before you even
// read a number.
function SeverityMeter({ label, value, onChange }) {
  return (
    <div className="severity-row">
      <div className="severity-row-head">
        <span className="severity-label">{label}</span>
        <span className="severity-value" style={{ color: severityColor(value) }}>{value === 0 ? "None" : value}</span>
      </div>
      <div className="severity-bars" role="radiogroup" aria-label={label}>
        {Array.from({ length: 7 }).map((_, i) => {
          const active = i <= value;
          const color = severityColor(i);
          return (
            <button
              key={i}
              type="button"
              className={`severity-bar${active ? " active" : ""}`}
              style={{ height: `${13 + i * 4}px`, background: active ? color : undefined, boxShadow: active ? `0 0 7px ${color}77` : undefined }}
              onClick={() => onChange(i)}
              role="radio"
              aria-checked={value === i}
              aria-label={`${label}: ${i} of 6`}
            />
          );
        })}
      </div>
    </div>
  );
}

function SymptomStep({ onComplete }) {
  const [scores, setScores] = useState({});
  const total = SYMPTOM_ITEMS.reduce((sum, item) => sum + (scores[item.key] ?? 0), 0);
  const band = symptomBand(total);

  const setScore = (key, val) => {
    cue.select();
    setScores(prev => ({ ...prev, [key]: val }));
  };

  const submit = () => {
    const full = {};
    SYMPTOM_ITEMS.forEach(item => { full[item.key] = scores[item.key] ?? 0; });
    onComplete({ symptomTotal: total, symptoms: full });
  };

  return (
    <div className="symptom-step">
      <div className="symptom-head">
        <div>
          <h2 style={{ margin: 0 }}>Symptom check-in</h2>
          <p className="symptom-sub">Rate each 0 (none) to 6 (severe) — how you feel right now.</p>
        </div>
        <div className="symptom-total-badge" style={{ borderColor: band.color }}>
          <span className="symptom-total-value" style={{ color: band.color }}>{total}</span>
          <span className="symptom-total-max">/{SYMPTOM_MAX}</span>
        </div>
      </div>
      <div className="symptom-list">
        {SYMPTOM_ITEMS.map(item => (
          <SeverityMeter key={item.key} label={item.label} value={scores[item.key] ?? 0} onChange={(v) => setScore(item.key, v)} />
        ))}
      </div>
      <button className="btn btn-primary" onClick={submit}>
        Continue <ChevronRight size={16} />
      </button>
    </div>
  );
}

function buildSymptomInspection(session, historySessions) {
  const total = session.symptomTotal ?? 0;
  const band = symptomBand(total);
  const items = SYMPTOM_ITEMS
    .map(item => ({ key: item.key, label: item.label, value: session.symptoms?.[item.key] ?? 0 }))
    .sort((a, b) => b.value - a.value);
  return {
    kind: "symptom",
    icon: AlertTriangle,
    color: band.color,
    label: "Symptom report",
    value: `${total}/${SYMPTOM_MAX}`,
    band: band.label,
    what: "Self-reported severity across six common concussion symptoms, 0–6 each. This is subjective — it's tracked alongside the sigma measurements above, not blended into them.",
    items,
    history: (historySessions || []).map(s => ({ day: s.day, value: s.symptomTotal ?? 0 })),
  };
}

// ---------- Wearable sync (mock) ----------
// A simulated connection to a wearable device. Real device APIs (HealthKit,
// Bluetooth GATT, vendor SDKs) aren't reachable from this sandboxed environment
// and would need permissions that could silently fail mid-demo — so this models
// the *shape* of a synced reading (connect → settle → stream) instead. Values
// are seeded from the person's own baseline (or sane resting defaults) with
// small noise, the same way a real resting reading would look pulled off a
// wrist device. This is explicitly a simulated connection, disclosed as such.
const WEARABLE_DEVICES = [
  { id: "apple", name: "Apple Health" },
  { id: "garmin", name: "Garmin" },
  { id: "fitbit", name: "Fitbit" },
];

function synthesizeWearableReading(baselineSessions) {
  const hrBase = baselineSessions.length ? mean(baselineSessions.map(s => s.heartRateBpm)) : 66;
  const hrvBase = baselineSessions.length ? mean(baselineSessions.map(s => s.hrvMs)) : 56;
  const heartRateBpm = Math.round(hrBase + (Math.random() - 0.5) * 6);
  const hrvMs = Math.round(Math.max(15, hrvBase + (Math.random() - 0.5) * 8));
  return { heartRateBpm, hrvMs };
}

function WearableSync({ onComplete, baselineSessions }) {
  const [phase, setPhase] = useState("pick"); // pick, connecting, streaming, done
  const [device, setDevice] = useState(null);
  const [reading, setReading] = useState(null);

  const connect = (d) => {
    setDevice(d);
    setPhase("connecting");
    cue.tick();
    setTimeout(() => {
      setPhase("streaming");
      cue.tick();
      setTimeout(() => {
        setReading(synthesizeWearableReading(baselineSessions));
        setPhase("done");
        cue.success();
      }, 1100);
    }, 900);
  };

  const confirm = () => onComplete({ ...reading, pulseSource: "wearable", pulseDevice: device.name });

  return (
    <div className="cog-test">
      {phase === "pick" && (
        <div className="wearable-pick">
          <p className="cog-sub">Connect a device to pull a resting reading instead of tapping it out.</p>
          <div className="wearable-device-list">
            {WEARABLE_DEVICES.map(d => (
              <button key={d.id} className="wearable-device-btn" onClick={() => connect(d)}>
                {d.name}
              </button>
            ))}
          </div>
        </div>
      )}
      {(phase === "connecting" || phase === "streaming") && (
        <div className="wearable-connecting">
          <div className="wearable-spinner" />
          <p className="cog-sub">{phase === "connecting" ? `Connecting to ${device.name}…` : "Reading resting pulse…"}</p>
        </div>
      )}
      {phase === "done" && reading && (
        <div className="pulse-result">
          <div className="pulse-result-row"><span>Heart rate</span><strong>{reading.heartRateBpm} bpm</strong></div>
          <div className="pulse-result-row"><span>Pulse variability</span><strong>{reading.hrvMs} ms</strong></div>
          <p className="cog-sub" style={{ textAlign: "left" }}>Synced from {device.name}. Simulated for this prototype — no real device connection is made.</p>
          <button className="btn btn-primary" onClick={confirm}>Log result <ChevronRight size={16} /></button>
        </div>
      )}
    </div>
  );
}

// Wraps the manual tap test and the wearable-sync mock behind one tab switch,
// so either path produces the same {heartRateBpm, hrvMs} shape downstream.
function PulseStep({ onComplete, baselineSessions }) {
  const [mode, setMode] = useState("manual"); // manual, wearable

  return (
    <>
      <div className="pulse-mode-tabs">
        <button className={`pulse-mode-tab ${mode === "manual" ? "active" : ""}`} onClick={() => setMode("manual")}>
          Manual tap test
        </button>
        <button className={`pulse-mode-tab ${mode === "wearable" ? "active" : ""}`} onClick={() => setMode("wearable")}>
          Sync device
        </button>
      </div>
      {mode === "manual"
        ? <PulseStressTest onComplete={(r) => onComplete({ ...r, pulseSource: "manual" })} />
        : <WearableSync onComplete={onComplete} baselineSessions={baselineSessions} />}
    </>
  );
}

function CognitiveBattery({ onComplete }) {
  const [sub, setSub] = useState(0); // 0 = digit span, 1 = word recall, 2 = corsi
  const [scores, setScores] = useState({});

  const subtests = [
    { key: "digitSpanScore", label: "Digit Span", sub: "verbal working memory", Component: DigitSpanTest },
    { key: "wordRecallScore", label: "Word Recognition", sub: "short-term verbal memory", Component: WordRecallTest },
    { key: "corsiScore", label: "Spatial Span", sub: "visuospatial working memory", Component: CorsiTest },
  ];

  const handleSubComplete = (score) => {
    const key = subtests[sub].key;
    const nextScores = { ...scores, [key]: score };
    setScores(nextScores);
    if (sub + 1 < subtests.length) {
      setSub(sub + 1);
    } else {
      onComplete(nextScores);
    }
  };

  const current = subtests[sub];

  return (
    <div>
      <div className="battery-progress">
        {subtests.map((s, i) => (
          <div key={s.key} className={`battery-pip ${i === sub ? "active" : i < sub ? "done" : ""}`} />
        ))}
      </div>
      <h3 className="battery-title">{current.label}</h3>
      <p className="battery-sub">{current.sub}</p>
      <current.Component onComplete={handleSubComplete} />
    </div>
  );
}

// ---------- Baseline Ring (signature visual) ----------
function BaselineRing({ status, maxAbsZ, sizeLabel, onOpen }) {
  const pct = Math.min(maxAbsZ / 3, 1);
  const circumference = 2 * Math.PI * 70;
  const offset = circumference * (1 - pct);
  return (
    <div
      className={`ring-wrap${onOpen ? " tappable" : ""}`}
      onClick={onOpen}
      role={onOpen ? "button" : undefined}
      tabIndex={onOpen ? 0 : undefined}
      aria-label={onOpen ? "Inspect overall deviation" : undefined}
      onKeyDown={(e) => { if (onOpen && (e.key === "Enter" || e.key === " ")) onOpen(); }}
    >
      <svg width="100%" height="100%" viewBox="0 0 180 180">
        <circle cx="90" cy="90" r="70" className="ring-track" />
        <circle
          cx="90" cy="90" r="70"
          className="ring-progress"
          style={{
            stroke: status.color,
            strokeDasharray: circumference,
            strokeDashoffset: offset,
            filter: `drop-shadow(0 0 8px ${status.glow})`,
          }}
        />
        <circle cx="90" cy="90" r="70" className="ring-scan" style={{ stroke: status.color }} />
      </svg>
      <div className="ring-center">
        <div className="ring-status" style={{ color: status.color }}>{status.label}</div>
        <div className="ring-sub">{sizeLabel}</div>
      </div>
    </div>
  );
}

// ---------- Why Panel (explainability) ----------
function WhyPanel({ latest, historySessions, convergence, onExplain, onInspect }) {
  const signals = Object.entries(SIGNAL_META)
    .map(([zKey, meta]) => ({ zKey, meta, z: latest[zKey] ?? 0 }))
    .sort((a, b) => Math.abs(b.z) - Math.abs(a.z));
  const persistent = mostPersistentDeviation(latest);

  return (
    <div className="why-card">
      <div className="why-header">
        <span className="why-title">WHY</span>
        <div className="why-header-right">
          <span className={`why-convergence-badge why-convergence-${convergence.level.toLowerCase()}`}>{convergence.level} convergence</span>
          <button className="why-explain-btn" onClick={onExplain} aria-label="How this works" title="How this works">
            <Sparkles size={13} />
          </button>
        </div>
      </div>
      <p className="why-plain-summary">{plainConvergenceSummary(convergence, persistent)}</p>
      <p className="why-summary">
        {convergence.deviatingCount === 0
          ? "No signals have moved meaningfully from your baseline."
          : `${convergence.deviatingCount} of ${convergence.total} independent signal${convergence.deviatingCount > 1 ? "s" : ""} moved together, averaging ${convergence.avgMagnitude.toFixed(1)}σ from your personal baseline.`}
      </p>
      <div className="why-signals">
        {signals.map(({ zKey, meta, z }) => {
          const absZ = Math.abs(z);
          const color = absZ < 1 ? "#2DD4BF" : absZ < 2 ? "#F5A623" : "#F2545B";
          const widthPct = Math.min(absZ / 3, 1) * 100;
          return (
            <button
              className="why-signal-row tappable"
              key={zKey}
              onClick={() => onInspect && onInspect(buildSignalInspectionByKey(zKey, latest, historySessions))}
            >
              <span className="why-signal-icon"><meta.icon size={13} /></span>
              <span className="why-signal-label">{meta.label}</span>
              <div className="why-bar-track">
                <div className="why-bar-fill" style={{ width: `${widthPct}%`, background: color }} />
              </div>
              <span className="why-signal-z" style={{ color }}>{z >= 0 ? "+" : ""}{z.toFixed(1)}σ</span>
              <ChevronRight size={13} className="why-signal-chevron" />
            </button>
          );
        })}
      </div>
      <p className="why-footnote">This isn't model confidence — it measures how many independently-measured signals moved together, and how far, not a probability or a diagnosis. MIRROR detects deviation from your own baseline; it does not identify a cause. Tap any signal above for the full picture.</p>
    </div>
  );
}

// ---------- Symptom Panel (dashboard card) ----------
function SymptomPanel({ latest, historySessions, onInspect }) {
  const total = latest.symptomTotal ?? 0;
  const band = symptomBand(total);
  const items = SYMPTOM_ITEMS
    .map(item => ({ ...item, value: latest.symptoms?.[item.key] ?? 0 }))
    .sort((a, b) => b.value - a.value);

  return (
    <button className="symptom-card tappable" onClick={() => onInspect(buildSymptomInspection(latest, historySessions))}>
      <div className="symptom-card-head">
        <span className="symptom-card-title">SELF-REPORTED SYMPTOMS</span>
        <span className="symptom-card-badge" style={{ color: band.color, borderColor: band.color }}>{total}/{SYMPTOM_MAX} · {band.label}</span>
      </div>
      <div className="symptom-card-bars">
        {items.map(item => (
          <div className="symptom-card-bar-row" key={item.key}>
            <span className="symptom-card-bar-label">{item.label}</span>
            <div className="symptom-card-bar-track">
              <div className="symptom-card-bar-fill" style={{ width: `${(item.value / 6) * 100}%`, background: severityColor(item.value) }} />
            </div>
            <span className="symptom-card-bar-value" style={{ color: severityColor(item.value) }}>{item.value}</span>
          </div>
        ))}
      </div>
      <p className="symptom-card-note">Subjective — rated by you, not derived from your sigma baseline. Tap for history.</p>
    </button>
  );
}

// ---------- Domain Velocity Panel ----------
// The core upgrade: instead of one blended number, show *per-domain* trajectory,
// and call out when domains disagree — which is clinically the interesting case.
function DomainVelocityPanel({ enrichedSessions, onInspect }) {
  const domainSeries = useMemo(() => buildDomainSeries(enrichedSessions), [enrichedSessions]);
  const velocities = useMemo(() => {
    const out = {};
    Object.keys(DOMAINS).forEach(k => { out[k] = domainVelocity(domainSeries[k]); });
    return out;
  }, [domainSeries]);
  const discordance = useMemo(() => detectDiscordance(velocities), [velocities]);

  return (
    <div className="domain-card">
      <div className="domain-card-head">
        <h3>Recovery velocity by domain</h3>
        <span className="domain-card-sub">σ/day, negative = returning toward baseline</span>
      </div>

      {discordance.nonUniform && (
        <div className="discordance-banner">
          <AlertTriangle size={15} />
          <div>
            <div className="discordance-title">Recovery is non-uniform</div>
            <div className="discordance-body">
              {discordance.improving.join(" & ")} {discordance.improving.length > 1 ? "are" : "is"} trending toward baseline, while {discordance.worsening.join(" & ")} {discordance.worsening.length > 1 ? "remain" : "remains"} elevated or worsening.
            </div>
          </div>
        </div>
      )}

      <div className="domain-rows">
        {Object.entries(DOMAINS).map(([key, meta]) => {
          const series = domainSeries[key];
          const v = velocities[key];
          const latestMag = series[series.length - 1]?.mag ?? 0;
          const color = v < -0.05 ? "#2DD4BF" : v > 0.05 ? "#F2545B" : "#6B7785";
          const barMax = Math.max(1, ...series.map(p => p.mag));
          return (
            <button
              className="domain-row tappable"
              key={key}
              onClick={() => onInspect && onInspect(buildDomainInspection(key, series, v, latestMag))}
            >
              <div className="domain-row-head">
                <span className="domain-row-label">{meta.label}</span>
                <span className="domain-row-sub">{meta.sub}</span>
              </div>
              <div className="domain-sparkline">
                {series.map((p, i) => (
                  <span
                    key={i}
                    className="domain-bar"
                    style={{ height: `${Math.max(6, (p.mag / barMax) * 100)}%`, background: i === series.length - 1 ? color : "#1D2530" }}
                    title={`Day ${p.day}: ${p.mag.toFixed(2)}σ`}
                  />
                ))}
              </div>
              <div className="domain-row-foot">
                <span>{latestMag.toFixed(1)}σ now</span>
                <span style={{ color }}>{series.length >= 2 ? `${v >= 0 ? "+" : ""}${v.toFixed(2)}σ/day` : "need 2+ sessions"}</span>
              </div>
            </button>
          );
        })}
      </div>
    </div>
  );
}

// ---------- Deviation explainer: burst animation + modal with a live sigma sandbox ----------
function DeviationBurst({ active }) {
  const particles = useMemo(() => Array.from({ length: 16 }).map((_, i) => {
    const angle = (Math.PI * 2 * i) / 16 + (Math.random() - 0.5) * 0.3;
    const dist = 90 + Math.random() * 70;
    const colorPick = i % 3;
    return {
      tx: Math.cos(angle) * dist,
      ty: Math.sin(angle) * dist,
      delay: Math.random() * 0.12,
      color: colorPick === 0 ? "#F2545B" : colorPick === 1 ? "#F5A623" : "#2DD4BF",
    };
  }), []);

  if (!active) return null;

  return (
    <div className="burst-overlay">
      <div className="burst-origin">
        <span className="burst-ring" />
        {particles.map((p, i) => (
          <span
            key={i}
            className="burst-dot"
            style={{
              "--tx": `${p.tx}px`,
              "--ty": `${p.ty}px`,
              animationDelay: `${p.delay}s`,
              background: p.color,
              boxShadow: `0 0 8px ${p.color}`,
            }}
          />
        ))}
      </div>
    </div>
  );
}

// Precomputed normal-distribution curve, plotted once at module scope since it never changes.
const BELL_POINTS = (() => {
  const pts = [];
  for (let x = -3; x <= 3.0001; x += 0.12) {
    const px = ((x + 3) / 6) * 300;
    const pdf = Math.exp(-(x * x) / 2) / Math.sqrt(2 * Math.PI);
    const py = 82 - (pdf / 0.3989) * 66;
    pts.push([px, py]);
  }
  return pts;
})();
const BELL_LINE = BELL_POINTS.map(([x, y], i) => `${i === 0 ? "M" : "L"}${x.toFixed(1)},${y.toFixed(1)}`).join(" ");
const BELL_FILL = `M0,82 ${BELL_POINTS.map(([x, y]) => `L${x.toFixed(1)},${y.toFixed(1)}`).join(" ")} L300,82 Z`;
const sigmaToX = (s) => ((Math.max(-3, Math.min(3, s)) + 3) / 6) * 300;

function SigmaSandbox() {
  const [sigma, setSigma] = useState(0.4);
  const status = computeStatus(Math.abs(sigma));
  const markerX = sigmaToX(sigma);
  const note = bandDescription(Math.abs(sigma));

  return (
    <div className="sandbox">
      <div className="sandbox-label">TRY IT — drag to simulate a signal value</div>
      <svg viewBox="0 0 300 92" className="sandbox-svg">
        <rect x="0" y="0" width="50" height="82" className="zone zone-red" />
        <rect x="50" y="0" width="50" height="82" className="zone zone-amber" />
        <rect x="100" y="0" width="100" height="82" className="zone zone-teal" />
        <rect x="200" y="0" width="50" height="82" className="zone zone-amber" />
        <rect x="250" y="0" width="50" height="82" className="zone zone-red" />
        <path d={BELL_FILL} className="bell-fill" />
        <path d={BELL_LINE} className="bell-line" />
        <line x1={markerX} y1="0" x2={markerX} y2="88" stroke={status.color} strokeWidth="2" />
        <circle cx={markerX} cy="82" r="4" fill={status.color} style={{ filter: `drop-shadow(0 0 6px ${status.glow})` }} />
      </svg>
      <input
        type="range"
        min="-3"
        max="3"
        step="0.1"
        value={sigma}
        onChange={(e) => setSigma(parseFloat(e.target.value))}
        className="sandbox-slider"
        style={{ accentColor: status.color }}
        aria-label="Simulated sigma value"
      />
      <div className="sandbox-readout">
        <span style={{ color: status.color }}>{sigma >= 0 ? "+" : ""}{sigma.toFixed(1)}σ · {status.label}</span>
        <span className="sandbox-note">{note}</span>
      </div>
    </div>
  );
}

function ExplainerModal({ onClose, photoMode }) {
  const steps = [
    {
      icon: <Activity size={16} />,
      title: "1 — Baseline",
      body: "Your first 4 check-ins set a personal average and spread for every signal: reaction time, memory, heart rate, pulse variability, sleep.",
    },
    {
      icon: <Sparkles size={16} />,
      title: "2 — Sigma (σ)",
      body: "Every session after that is converted into standard deviations from your own baseline — not a population norm. 0σ means exactly typical for you.",
    },
    {
      icon: <Brain size={16} />,
      title: "3 — Domain trajectory",
      body: "Cognition, cardiac, and sleep signals are tracked as separate trajectories over time, not one blended score — so recovery that's uneven across domains stays visible instead of averaging out.",
    },
  ];

  return (
    <div className={`explainer-backdrop${photoMode ? " photo-mode" : ""}`} onClick={onClose}>
      <div className="explainer-card" onClick={(e) => e.stopPropagation()}>
        <div className="explainer-head">
          <span className="explainer-eyebrow">HOW MIRROR READS DEVIATION</span>
          <button className="explainer-close" onClick={onClose} aria-label="Close">
            <X size={16} />
          </button>
        </div>
        <div className="explainer-steps">
          {steps.map((s, i) => (
            <div className="explainer-step" key={s.title} style={{ animationDelay: `${i * 0.09 + 0.1}s` }}>
              <span className="explainer-step-icon">{s.icon}</span>
              <div>
                <div className="explainer-step-title">{s.title}</div>
                <div className="explainer-step-body">{s.body}</div>
              </div>
            </div>
          ))}
        </div>
        <SigmaSandbox />
        <p className="explainer-footnote">MIRROR flags deviation from your own history. It never compares you to anyone else, and it never diagnoses.</p>
      </div>
    </div>
  );
}

// ---------- Counterfactual Trajectory ----------
function CounterfactualPanel({ enrichedSessions, onInspectDay }) {
  const { projected, restored, trendDirection } = useMemo(
    () => buildCounterfactual(enrichedSessions, 4),
    [enrichedSessions]
  );

  const chartData = useMemo(() => {
    const history = enrichedSessions.map(s => ({ day: s.day, history: Number(s.maxAbsZ.toFixed(2)) }));
    const proj = projected.map((p, i) => ({
      day: p.day,
      continued: p.continued,
      restored: restored[i].restored,
    }));
    // bridge the history line into the projection so it reads as one continuous chart
    return [...history, ...proj];
  }, [enrichedSessions, projected, restored]);

  const trendLabel = trendDirection === "worsening"
    ? "If your current pattern continues, deviation is trending upward."
    : trendDirection === "improving"
    ? "If your current pattern continues, you're trending back toward baseline."
    : "Your trend is roughly flat at current levels.";

  return (
    <div className="counterfactual-card">
      <h3>If this continues</h3>
      <p className="cf-note">{trendLabel} Projection uses linear regression on your last {enrichedSessions.length} sessions — not a black-box forecast. Tap a solid point to inspect that day.</p>
      <ResponsiveContainer width="100%" height={190}>
        <LineChart data={chartData} margin={{ top: 10, right: 12, left: -20, bottom: 0 }}>
          <CartesianGrid stroke="#1D2530" strokeDasharray="3 3" />
          <XAxis dataKey="day" tick={{ fill: "#6B7785", fontSize: 12 }} tickFormatter={(d) => `D${d}`} />
          <YAxis tick={{ fill: "#6B7785", fontSize: 12 }} domain={[0, 'dataMax + 1']} />
          <Tooltip
            contentStyle={{ background: "#12181F", border: "1px solid #1D2530", borderRadius: 8, fontFamily: "JetBrains Mono, monospace", fontSize: 12 }}
            labelFormatter={(d) => `Day ${d}`}
          />
          <Line
            type="monotone"
            dataKey="history"
            stroke="#E8EDF2"
            strokeWidth={2}
            connectNulls
            dot={(props) => {
              const { cx, cy, payload, index } = props;
              if (payload.history === undefined) return null;
              return (
                <circle
                  key={`cf-dot-${index}`}
                  cx={cx} cy={cy} r={3.5} fill="#E8EDF2"
                  style={{ cursor: onInspectDay ? "pointer" : "default" }}
                  onClick={() => onInspectDay && onInspectDay(index)}
                />
              );
            }}
          />
          <Line type="monotone" dataKey="continued" stroke="#F2545B" strokeWidth={2} strokeDasharray="5 4" dot={false} connectNulls />
          <Line type="monotone" dataKey="restored" stroke="#2DD4BF" strokeWidth={2} strokeDasharray="5 4" dot={false} connectNulls />
        </LineChart>
      </ResponsiveContainer>
      <div className="cf-legend">
        <span><i style={{ background: "#E8EDF2" }} /> measured</span>
        <span><i style={{ background: "#F2545B" }} /> if pattern continues</span>
        <span><i style={{ background: "#2DD4BF" }} /> if baseline restores</span>
      </div>
    </div>
  );
}

// ---------- Digital Twin state card (centerpiece) ----------
function MirrorStateCard({ latest, day, hasBaseline, enrichedSessions, convergence, onInspect }) {
  const hasTrend = enrichedSessions.length >= 2;
  const trend = hasTrend ? buildCounterfactual(enrichedSessions, 1) : null;
  const twinState = computeTwinState(latest.status, trend?.trendDirection, hasBaseline);
  const proximityPct = hasBaseline ? Math.round((1 - Math.min(latest.maxAbsZ / 3, 1)) * 100) : 0;
  const persistent = hasBaseline ? mostPersistentDeviation(latest) : null;
  const segments = 20;
  const filledSegments = Math.round((proximityPct / 100) * segments);

  return (
    <div className="twin-card" style={{ borderColor: twinState.color }}>
      <div className="twin-card-top">
        <div className="twin-pulse" style={{ background: twinState.color, boxShadow: `0 0 12px ${twinState.glow}` }} />
        <span className="twin-state-label">TODAY'S REFLECTION</span>
        <span className="twin-day">Day {day}</span>
      </div>
      <p className="twin-plain-summary">{plainStateSummary(twinState, hasBaseline, persistent, convergence?.deviatingCount ?? 0)}</p>
      <div className="twin-state-badge-row">
        <span className="twin-state-value" style={{ color: twinState.color }}>{twinState.label}</span>
        {hasBaseline && <span className="twin-state-sigma">{latest.maxAbsZ.toFixed(1)}σ from your baseline</span>}
      </div>

      {hasBaseline && (
        <>
          <button
            className="twin-proximity tappable"
            onClick={() => onInspect && onInspect(buildCompositeInspection(latest, enrichedSessions, convergence))}
          >
            <div className="twin-proximity-header">
              <span>Baseline proximity</span>
              <span style={{ color: twinState.color }}>{proximityPct}%</span>
            </div>
            <div className="twin-segments">
              {Array.from({ length: segments }).map((_, i) => (
                <span key={i} className={`twin-segment ${i < filledSegments ? "filled" : ""}`} style={i < filledSegments ? { background: twinState.color, boxShadow: `0 0 6px ${twinState.glow}` } : undefined} />
              ))}
            </div>
          </button>

          <div className="twin-detail-rows">
            <button
              className="twin-detail-row tappable"
              onClick={() => onInspect && hasTrend && onInspect(buildVelocityInspection(trend, enrichedSessions))}
            >
              <span>Recovery velocity</span>
              <span>{hasTrend ? `${trend.slope >= 0 ? "+" : ""}${trend.slope.toFixed(2)}σ/day` : "need 2+ sessions"}</span>
            </button>
            {persistent && (
              <button
                className="twin-detail-row tappable"
                onClick={() => onInspect && onInspect(buildSignalInspectionByKey(persistent.zKey, latest, enrichedSessions))}
              >
                <span>Most persistent deviation</span>
                <span>{persistent.meta.label} ({persistent.z >= 0 ? "+" : ""}{persistent.z.toFixed(1)}σ)</span>
              </button>
            )}
          </div>
        </>
      )}
    </div>
  );
}

function NextStepCard({ latest, hasBaseline, enrichedSessions, convergence }) {
  const trendDirection = enrichedSessions.length >= 2
    ? buildCounterfactual(enrichedSessions, 1).trendDirection
    : undefined;
  const nextStep = buildNextStep(latest, hasBaseline, trendDirection, convergence);
  if (!nextStep) return null;

  return (
    <div className={`next-step-card next-step-${nextStep.tone}`}>
      <div className="next-step-icon">
        {nextStep.tone === "alert" ? <AlertTriangle size={17} /> : <ShieldCheck size={17} />}
      </div>
      <div className="next-step-content">
        <div className="next-step-eyebrow">TODAY'S NEXT STEP</div>
        <h3>{nextStep.title}</h3>
        <p>{nextStep.body}</p>
        <p className="next-step-action">{nextStep.action}</p>
      </div>
    </div>
  );
}

function ShareSummaryCard({ summary }) {
  const [shareState, setShareState] = useState("idle");

  const download = () => {
    try {
      const blob = new Blob([summary], { type: "text/plain;charset=utf-8" });
      const url = URL.createObjectURL(blob);
      const link = document.createElement("a");
      link.href = url;
      link.download = "mirror-recovery-summary.txt";
      document.body.appendChild(link);
      link.click();
      link.remove();
      URL.revokeObjectURL(url);
      setShareState("downloaded");
    } catch (error) {
      setShareState("error");
    }
  };

  const copy = async () => {
    try {
      if (!navigator.clipboard?.writeText) throw new Error("Clipboard unavailable");
      await navigator.clipboard.writeText(summary);
      setShareState("copied");
    } catch (error) {
      setShareState("error");
    }
  };

  return (
    <div className="share-summary-card">
      <div className="share-summary-head">
        <div>
          <div className="share-summary-title">SHAREABLE RECOVERY SUMMARY</div>
          <p className="share-summary-sub">A communication aid for a clinician, caregiver, coach, or trusted person.</p>
        </div>
        <Download size={17} className="share-summary-icon" />
      </div>
      <p className="share-summary-privacy">
        Only your measured trends and safety events are included. Written notes are never added automatically.
      </p>
      <div className="share-summary-actions">
        <button className="btn btn-primary" onClick={download}>
          <Download size={14} /> Download .txt
        </button>
        <button className="btn btn-ghost" onClick={copy}>
          <Copy size={14} /> Copy summary
        </button>
      </div>
      {shareState === "copied" && <p className="share-summary-status success"><Check size={13} /> Copied to clipboard. Share only with someone you trust.</p>}
      {shareState === "downloaded" && <p className="share-summary-status success"><Check size={13} /> Downloaded to this device.</p>}
      {shareState === "error" && <p className="share-summary-status error">Sharing was blocked by this browser. Try Download .txt instead.</p>}
    </div>
  );
}

function DataPrivacyModal({ onClose, onReset }) {
  const [confirming, setConfirming] = useState(false);

  useEffect(() => {
    const onKeyDown = (event) => {
      if (event.key === "Escape") onClose();
    };
    document.addEventListener("keydown", onKeyDown);
    return () => document.removeEventListener("keydown", onKeyDown);
  }, [onClose]);

  return (
    <div className="privacy-backdrop" onClick={onClose}>
      <div
        className="privacy-card"
        onClick={(event) => event.stopPropagation()}
        role="dialog"
        aria-modal="true"
        aria-labelledby="privacy-title"
      >
        <div className="privacy-head">
          <div className="privacy-title-row">
            <ShieldCheck size={18} />
            <h2 id="privacy-title">Data &amp; privacy</h2>
          </div>
          <button className="privacy-close" onClick={onClose} aria-label="Close data and privacy panel">
            <X size={16} />
          </button>
        </div>
        <p className="privacy-lede">MIRROR is designed to support reflection without turning recovery into surveillance.</p>
        <div className="privacy-list">
          <div><Check size={14} /><span>Your check-in history is stored locally in this browser.</span></div>
          <div><Check size={14} /><span>Nothing is shared automatically with a clinician, employer, school, or caregiver.</span></div>
          <div><Check size={14} /><span>Written notes stay on this device unless you explicitly choose the reflection feature.</span></div>
          <div><Check size={14} /><span>Use the summary controls only when you choose to share something with someone you trust.</span></div>
        </div>
        <div className="privacy-delete">
          {!confirming ? (
            <button className="btn btn-danger" onClick={() => setConfirming(true)}>
              <Trash2 size={14} /> Delete all local data
            </button>
          ) : (
            <div className="privacy-confirm">
              <p>This permanently clears your saved sessions and unfinished check-in from this browser.</p>
              <div>
                <button className="btn btn-danger" onClick={onReset}><Trash2 size={14} /> Confirm delete</button>
                <button className="btn btn-ghost" onClick={() => setConfirming(false)}>Keep my data</button>
              </div>
            </div>
          )}
        </div>
        <p className="privacy-footnote">MIRROR is a prototype and not a diagnostic tool. Removing local data cannot undo anything you have already chosen to share outside the app.</p>
      </div>
    </div>
  );
}

// ---------- Timeline scrubber ----------
// Lets a judge (or the user) step back through past sessions to see how the
// dashboard read at that point in time, rather than only ever showing "now."
// Below this many logged days, every day still gets its own tappable dot.
// Past it, tapping through dozens of tiny dots stops being usable, so the
// scrubber switches to a single drag/slide control with a few labeled
// milestones — the current day always among them.
const SCRUBBER_DOT_LIMIT = 20;

function CondensedScrubber({ enrichedSessions, viewedIndex, onScrub }) {
  const last = enrichedSessions.length - 1;
  const trackRef = useRef(null);

  const scrubToClientX = (clientX) => {
    const el = trackRef.current;
    if (!el) return;
    const rect = el.getBoundingClientRect();
    const pct = Math.min(1, Math.max(0, (clientX - rect.left) / rect.width));
    onScrub(Math.round(pct * last));
  };

  const handlePointerDown = (e) => {
    scrubToClientX(e.clientX ?? e.touches?.[0]?.clientX);
    const move = (ev) => scrubToClientX(ev.clientX ?? ev.touches?.[0]?.clientX);
    const up = () => {
      window.removeEventListener("pointermove", move);
      window.removeEventListener("pointerup", up);
      window.removeEventListener("touchmove", move);
      window.removeEventListener("touchend", up);
    };
    window.addEventListener("pointermove", move);
    window.addEventListener("pointerup", up);
    window.addEventListener("touchmove", move);
    window.addEventListener("touchend", up);
  };

  // A handful of evenly-spaced milestone days for labels, always including
  // the very first, the very last, and whichever day is currently viewed.
  const milestoneCount = Math.min(5, enrichedSessions.length);
  const milestones = Array.from({ length: milestoneCount }, (_, i) => {
    const idx = Math.round((i / (milestoneCount - 1 || 1)) * last);
    return enrichedSessions[idx];
  });

  const viewed = enrichedSessions[viewedIndex] || enrichedSessions[last];
  const pct = last > 0 ? (viewedIndex / last) * 100 : 100;

  return (
    <div className="scrubber">
      <div className="scrubber-label">
        TIMELINE — {enrichedSessions.length} days logged · drag to scan, or tap a milestone
      </div>
      <div
        className="scrubber-range-track"
        ref={trackRef}
        onPointerDown={handlePointerDown}
        onTouchStart={handlePointerDown}
        role="slider"
        aria-label="Scrub through logged days"
        aria-valuemin={enrichedSessions[0]?.day}
        aria-valuemax={enrichedSessions[last]?.day}
        aria-valuenow={viewed?.day}
        tabIndex={0}
        onKeyDown={(e) => {
          if (e.key === "ArrowLeft") onScrub(Math.max(0, viewedIndex - 1));
          if (e.key === "ArrowRight") onScrub(Math.min(last, viewedIndex + 1));
        }}
      >
        <div className="scrubber-range-fill" style={{ width: `${pct}%`, background: viewed?.status.color }} />
        <div className="scrubber-range-handle" style={{ left: `${pct}%`, borderColor: viewed?.status.color }} />
      </div>
      <div className="scrubber-milestones">
        {milestones.map((s) => {
          const idx = enrichedSessions.indexOf(s);
          return (
            <button
              key={s.day}
              className={`scrubber-milestone ${idx === viewedIndex ? "active" : ""}`}
              onClick={() => onScrub(idx)}
              style={{ color: idx === viewedIndex ? s.status.color : undefined }}
            >
              Day {s.day}
            </button>
          );
        })}
      </div>
      <p className="scrubber-current">Viewing Day {viewed?.day} — {viewed?.status.label}</p>
    </div>
  );
}

function TimelineScrubber({ enrichedSessions, viewedIndex, onScrub }) {
  if (enrichedSessions.length > SCRUBBER_DOT_LIMIT) {
    return <CondensedScrubber enrichedSessions={enrichedSessions} viewedIndex={viewedIndex} onScrub={onScrub} />;
  }
  return (
    <div className="scrubber">
      <div className="scrubber-label">TIMELINE — tap a day to view that snapshot</div>
      <div className="scrubber-track">
        {enrichedSessions.map((s, i) => (
          <button
            key={s.day}
            className={`scrubber-dot ${i === viewedIndex ? "active" : ""}`}
            style={{ borderColor: s.status.color, background: i === viewedIndex ? s.status.color : "transparent" }}
            onClick={() => onScrub(i)}
            title={`Day ${s.day} — ${s.status.label}`}
          >
            <span className="scrubber-day">D{s.day}</span>
          </button>
        ))}
      </div>
    </div>
  );
}

// ---------- Local persistence ----------
// Reliability, not convenience: someone mid-assessment who closes the browser,
// switches apps, or loses signal should never lose a partly-completed check-in.
// Best-effort — wrapped defensively so a storage failure (private browsing,
// quota, disabled storage) degrades to "no autosave" rather than breaking the app.
const STORAGE_KEY = "mirror_state_v1";
function loadStoredState() {
  try {
    if (typeof window === "undefined" || !window.localStorage) return null;
    const raw = window.localStorage.getItem(STORAGE_KEY);
    return raw ? JSON.parse(raw) : null;
  } catch (e) { return null; }
}
function saveStoredState(state) {
  try {
    if (typeof window === "undefined" || !window.localStorage) return;
    window.localStorage.setItem(STORAGE_KEY, JSON.stringify(state));
  } catch (e) { /* storage unavailable or full — autosave is best-effort */ }
}
function clearStoredState() {
  try {
    if (typeof window !== "undefined" && window.localStorage) window.localStorage.removeItem(STORAGE_KEY);
  } catch (e) { /* nothing to do if storage is unreachable */ }
}

// ---------- Assessment modes ----------
// Splits the daily battery into a short mandatory-feeling check and a longer
// periodic one, rather than making every day a full cognitive battery. Which
// tests belong in which tier — and how often the full one should run — is a
// clinical question; this is the UX shape a neurologist can then tune.
const STEP_META = {
  symptoms: { icon: AlertTriangle, label: "Symptoms" },
  rt: { icon: Activity, label: "Reaction time" },
  battery: { icon: Brain, label: "Cognitive battery" },
  pulse: { icon: Heart, label: "Pulse" },
  sleep: { icon: Moon, label: "Sleep" },
  wellbeing: { icon: Sparkles, label: "Wellbeing" },
};
const ASSESSMENT_MODES = {
  express: {
    label: "Express check-in",
    shortLabel: "Quick check-in",
    duration: "~45 seconds",
    steps: ["symptoms", "rt", "wellbeing"],
    description: "Red flags, symptoms, reaction time, and a quick wellbeing check.",
  },
  full: {
    label: "Full assessment",
    shortLabel: "Full assessment",
    duration: "~5 minutes",
    steps: ["symptoms", "rt", "battery", "pulse", "sleep", "wellbeing"],
    description: "Everything in the express check-in, plus the full cognitive battery, pulse, and sleep.",
  },
};

// ---------- Inspector sheet ----------
// The universal "tap anything" surface. Every clickable element in the dashboard
// — a metric row, the ring, a WHY bar, a domain row, a twin-card detail, a chart
// point — funnels into one of the buildXInspection() helpers above and opens here.
// Day snapshots list every signal for that day and let you drill into any one of
// them; drilling in keeps a "back" link to return to the day view.
function InspectorSheet({ data, onClose, onInspect, photoMode }) {
  const Icon = data.icon;
  return (
    <div className={`inspector-backdrop${photoMode ? " photo-mode" : ""}`} onClick={onClose}>
      <div className="inspector-sheet" onClick={(e) => e.stopPropagation()} role="dialog" aria-label={data.label}>
        <div className="inspector-handle" />
        <div className="inspector-topbar">
          {data.back ? (
            <button className="inspector-back" onClick={() => onInspect(data.back)}>
              <ChevronRight size={14} style={{ transform: "rotate(180deg)" }} /> {data.back.label}
            </button>
          ) : <span />}
          <button className="inspector-close" onClick={onClose} aria-label="Close">
            <X size={16} />
          </button>
        </div>

        <div className="inspector-title-row">
          {Icon && <span className="inspector-icon" style={{ color: data.color, borderColor: data.color }}><Icon size={17} /></span>}
          <div>
            <div className="inspector-label">{data.label}</div>
            {data.subtitle && <div className="inspector-subtitle">{data.subtitle}</div>}
          </div>
        </div>

        {data.kind !== "day" && (
          <div className="inspector-value-row">
            <span className="inspector-value" style={{ color: data.color }}>{data.value}</span>
            {data.band && <span className="inspector-band-badge" style={{ color: data.color, borderColor: data.color }}>{data.band}</span>}
          </div>
        )}

        {data.what && <p className="inspector-what">{data.what}</p>}
        {data.bandNote && <p className="inspector-bandnote">{data.bandNote}</p>}

        {data.history && data.history.length >= 2 && (
          <div className="inspector-sparkline-wrap">
            <div className="inspector-sparkline-label">HISTORY</div>
            <ResponsiveContainer width="100%" height={86}>
              <LineChart data={data.history} margin={{ top: 6, right: 10, left: 10, bottom: 0 }}>
                <XAxis dataKey="day" hide />
                <YAxis hide domain={["auto", "auto"]} />
                <Tooltip
                  contentStyle={{ background: "#12181F", border: "1px solid #1D2530", borderRadius: 8, fontFamily: "JetBrains Mono, monospace", fontSize: 11 }}
                  labelFormatter={(d) => `Day ${d}`}
                />
                <Line type="monotone" dataKey="value" stroke={data.color || "#2DD4BF"} strokeWidth={2} dot={{ r: 2 }} />
              </LineChart>
            </ResponsiveContainer>
          </div>
        )}

        {data.kind === "symptom" && (
          <div className="inspector-symptom-list">
            {data.items.map(item => (
              <div key={item.key} className="inspector-symptom-row">
                <span className="inspector-symptom-label">{item.label}</span>
                <div className="inspector-symptom-track">
                  <div className="inspector-symptom-fill" style={{ width: `${(item.value / 6) * 100}%`, background: severityColor(item.value) }} />
                </div>
                <span className="inspector-symptom-value" style={{ color: severityColor(item.value) }}>{item.value}</span>
              </div>
            ))}
          </div>
        )}

        {data.kind === "day" && data.hasSymptoms && (
          <button
            className="inspector-day-row inspector-symptom-link"
            onClick={() => onInspect({ ...buildSymptomInspection(data.session, data.historySessions), back: data })}
          >
            <span className="inspector-day-row-icon" style={{ color: symptomBand(data.session.symptomTotal).color }}><AlertTriangle size={14} /></span>
            <span className="inspector-day-row-label">Symptom report</span>
            <span className="inspector-day-row-value">{data.session.symptomTotal}/{SYMPTOM_MAX}</span>
            <ChevronRight size={14} className="inspector-day-row-chevron" />
          </button>
        )}

        {data.kind === "day" && (
          <div className="inspector-day-list">
            {data.signals.map(row => {
              const absZ = Math.abs(row.z);
              const color = absZ < 1 ? "#2DD4BF" : absZ < 2 ? "#F5A623" : "#F2545B";
              return (
                <button
                  key={row.zKey}
                  className="inspector-day-row"
                  onClick={() => onInspect({ ...buildSignalInspectionByKey(row.zKey, data.session, data.historySessions), back: data })}
                >
                  <span className="inspector-day-row-icon" style={{ color }}><row.meta.icon size={14} /></span>
                  <span className="inspector-day-row-label">{row.meta.label}</span>
                  <span className="inspector-day-row-value">{row.value}</span>
                  <span className="inspector-day-row-z" style={{ color }}>{row.z >= 0 ? "+" : ""}{row.z.toFixed(1)}σ</span>
                  <ChevronRight size={14} className="inspector-day-row-chevron" />
                </button>
              );
            })}
          </div>
        )}

        <p className="inspector-footnote">Measured against your own baseline, not a population norm.</p>
      </div>
    </div>
  );
}

// ---------- Demo mode data ----------
// Synthesizes a full baseline + injury + partial recovery arc so the product
// can be experienced in under a minute, instead of requiring four real days
// of check-ins before deviation detection activates.
function symptomSet(headache, dizziness, nausea, lightSensitivity, noiseSensitivity, fogginess) {
  const symptoms = { headache, dizziness, nausea, lightSensitivity, noiseSensitivity, fogginess };
  const symptomTotal = Object.values(symptoms).reduce((a, b) => a + b, 0);
  return { symptoms, symptomTotal };
}

function generateDemoSessions() {
  const baseline = [
    { reactionTimeMs: 305, digitSpanScore: 65, wordRecallScore: 88, corsiScore: 62, heartRateBpm: 66, hrvMs: 58, sleepHours: 7.4, moodScore: 7, energyScore: 7, reflectionText: "", ...symptomSet(0, 0, 0, 0, 0, 0) },
    { reactionTimeMs: 298, digitSpanScore: 68, wordRecallScore: 92, corsiScore: 60, heartRateBpm: 64, hrvMs: 61, sleepHours: 7.1, moodScore: 8, energyScore: 7, reflectionText: "Normal day, nothing to note.", ...symptomSet(1, 0, 0, 0, 0, 0) },
    { reactionTimeMs: 312, digitSpanScore: 63, wordRecallScore: 85, corsiScore: 65, heartRateBpm: 67, hrvMs: 55, sleepHours: 7.6, moodScore: 7, energyScore: 8, reflectionText: "", ...symptomSet(0, 0, 0, 1, 0, 0) },
    { reactionTimeMs: 300, digitSpanScore: 66, wordRecallScore: 90, corsiScore: 63, heartRateBpm: 65, hrvMs: 59, sleepHours: 7.3, moodScore: 8, energyScore: 8, reflectionText: "Felt sharp today, good practice.", ...symptomSet(0, 0, 0, 0, 0, 0) },
  ];
  // injury day: sharp hit across cognition + cardiac, sleep disrupted, symptoms spike, mood/energy drop
  const injury = { reactionTimeMs: 460, digitSpanScore: 40, wordRecallScore: 58, corsiScore: 34, heartRateBpm: 84, hrvMs: 32, sleepHours: 4.8, moodScore: 4, energyScore: 3, reflectionText: "Rough one. Foggy, headachy, just want to lie down in a dark room.", ...symptomSet(5, 4, 3, 4, 3, 5) };
  // recovery arc: reaction/verbal recover faster than spatial — the discordant case;
  // symptoms taper down but lag slightly behind the objective cognitive signals, and
  // mood/energy climb back gradually alongside them
  const recovery = [
    { reactionTimeMs: 400, digitSpanScore: 48, wordRecallScore: 66, corsiScore: 36, heartRateBpm: 78, hrvMs: 38, sleepHours: 5.6, moodScore: 5, energyScore: 4, reflectionText: "Still tired and a bit foggy but slightly less than yesterday.", ...symptomSet(4, 3, 2, 3, 2, 4) },
    { reactionTimeMs: 355, digitSpanScore: 56, wordRecallScore: 75, corsiScore: 38, heartRateBpm: 73, hrvMs: 45, sleepHours: 6.3, moodScore: 6, energyScore: 6, reflectionText: "Better. Headache mostly gone, focus improving.", ...symptomSet(2, 2, 1, 2, 1, 2) },
    { reactionTimeMs: 320, digitSpanScore: 62, wordRecallScore: 84, corsiScore: 42, heartRateBpm: 69, hrvMs: 50, sleepHours: 6.9, moodScore: 7, energyScore: 7, reflectionText: "Feeling mostly like myself again today.", ...symptomSet(1, 1, 0, 1, 0, 1) },
  ];
  const all = [...baseline, injury, ...recovery];
  return all.map((s, i) => ({ day: i + 1, ...s }));
}

// ---------- Main App ----------
export default function MirrorApp() {
  // Read once, synchronously, so the very first render already reflects any
  // saved session history or an interrupted in-progress check-in — no flash
  // of a fresh "welcome" screen before storage catches up.
  const storedRef = useRef(loadStoredState());

  const [sessions, setSessions] = useState(() => storedRef.current?.sessions ?? []);
  const [day, setDay] = useState(() => storedRef.current?.day ?? 0);
  const [assessMode, setAssessMode] = useState(() => storedRef.current?.inProgress?.mode ?? "full");
  const [step, setStep] = useState(() => storedRef.current?.inProgress?.step ?? ASSESSMENT_MODES[storedRef.current?.inProgress?.mode ?? "full"].steps[0]);
  const [draft, setDraft] = useState(() => storedRef.current?.inProgress?.draft ?? {});
  const [sessionInProgress, setSessionInProgress] = useState(() => !!storedRef.current?.inProgress);
  const [screen, setScreen] = useState(() => {
    const s = storedRef.current;
    if (s?.inProgress) return "resume";
    if (s?.sessions?.length) return "dashboard";
    return "welcome";
  }); // welcome, resume, session, dashboard
  const [explainerPhase, setExplainerPhase] = useState("closed"); // closed, burst, open
  const [viewedIndex, setViewedIndex] = useState(null);
  const [inspector, setInspector] = useState(null);
  const [photoMode, setPhotoMode] = useState(false);
  const [cuesOn, setCuesOn] = useState(false);
  const [redFlagPhase, setRedFlagPhase] = useState(null); // null, "check", "alert"
  const [redFlagIntent, setRedFlagIntent] = useState("standalone"); // "standalone", "start-session"
  const [redFlagEvents, setRedFlagEvents] = useState([]);
  const [mobileMenuOpen, setMobileMenuOpen] = useState(false);
  const [privacyOpen, setPrivacyOpen] = useState(false);

  const modeSteps = ASSESSMENT_MODES[assessMode].steps;

  // Autosave: any change to in-progress draft/step, or to completed session
  // history, is persisted immediately. inProgress is only kept while
  // sessionInProgress is true, so it survives a Pause but clears once a
  // check-in finishes or is explicitly abandoned.
  useEffect(() => {
    saveStoredState({
      sessions,
      day,
      inProgress: sessionInProgress ? { step, draft, mode: assessMode } : null,
    });
  }, [sessions, day, sessionInProgress, step, draft, assessMode]);

  const toggleCues = () => {
    setCuesOn(prev => {
      const next = !prev;
      setCuesEnabled(next);
      if (next) setTimeout(() => cue.tick(), 0);
      return next;
    });
  };

  const openExplainer = () => {
    cue.select();
    if (photoMode) { setExplainerPhase("open"); return; }
    setExplainerPhase("burst");
    setTimeout(() => setExplainerPhase("open"), 550);
  };
  const closeExplainer = () => setExplainerPhase("closed");

  const openInspector = (data) => { cue.select(); setInspector(data); };
  const closeInspector = () => setInspector(null);

  // Shared by both entry points: the mandatory gate before every check-in, and
  // the always-visible header link for someone who notices a red flag between
  // sessions. No z-score, no baseline — this sits outside the sigma engine.
  const openRedFlagCheck = (intent = "standalone") => {
    cue.select();
    setRedFlagIntent(intent);
    setRedFlagPhase("check");
  };
  const cancelRedFlagCheck = () => setRedFlagPhase(null);
  const clearRedFlagCheck = () => {
    setRedFlagPhase(null);
    if (redFlagIntent === "start-session") {
      setDraft({});
      setStep(ASSESSMENT_MODES[assessMode].steps[0]);
      setSessionInProgress(true);
      setScreen("session");
    }
  };
  const flagRedFlag = (items) => {
    cue.alert();
    setRedFlagEvents(prev => [...prev, { day: day + 1, items }]);
    setRedFlagPhase("alert");
  };
  const acknowledgeRedFlag = () => {
    setRedFlagPhase(null);
    setScreen("welcome");
  };

  const baselineSessions = sessions.slice(0, BASELINE_SESSIONS);
  const hasBaseline = baselineSessions.length >= BASELINE_SESSIONS;

  const enrichedSessions = useMemo(() => {
    if (!hasBaseline) return sessions.map(s => ({ ...s, maxAbsZ: 0, status: computeStatus(0) }));
    const rtBase = baselineSessions.map(s => s.reactionTimeMs);
    const digitBase = baselineSessions.map(s => s.digitSpanScore);
    const wordBase = baselineSessions.map(s => s.wordRecallScore);
    const corsiBase = baselineSessions.map(s => s.corsiScore);
    const hrBase = baselineSessions.map(s => s.heartRateBpm);
    const hrvBase = baselineSessions.map(s => s.hrvMs);
    const sleepBase = baselineSessions.map(s => s.sleepHours);
    const moodBase = baselineSessions.map(s => s.moodScore ?? 6);
    const energyBase = baselineSessions.map(s => s.energyScore ?? 6);
    return sessions.map((s) => {
      const zRt = zScore(s.reactionTimeMs, rtBase);
      const zDigit = -zScore(s.digitSpanScore, digitBase); // lower score = worse, flip sign
      const zWord = -zScore(s.wordRecallScore, wordBase);
      const zCorsi = -zScore(s.corsiScore, corsiBase);
      const zHr = zScore(s.heartRateBpm, hrBase); // elevated resting HR = concerning, no flip
      const zHrv = -zScore(s.hrvMs, hrvBase); // reduced variability = concerning, flip
      const zSleep = -zScore(s.sleepHours, sleepBase);
      const zMood = -zScore(s.moodScore ?? 6, moodBase); // lower mood = worse, flip
      const zEnergy = -zScore(s.energyScore ?? 6, energyBase); // lower energy = worse, flip
      const zs = { zRt, zDigit, zWord, zCorsi, zHr, zHrv, zSleep, zMood, zEnergy };
      const maxAbsZ = Math.max(...Object.values(zs).map(Math.abs));
      return { ...s, ...zs, maxAbsZ, status: computeStatus(maxAbsZ) };
    });
  }, [sessions, hasBaseline, baselineSessions]);

  const effectiveIndex = viewedIndex === null ? enrichedSessions.length - 1 : viewedIndex;
  const latest = enrichedSessions[effectiveIndex];
  const sessionsUpToView = enrichedSessions.slice(0, effectiveIndex + 1);

  const convergence = latest
    ? computeConvergence(Object.keys(SIGNAL_META).map(k => latest[k]))
    : null;

  const recoverySummary = useMemo(
    () => latest
      ? buildRecoverySummary({ latest, historySessions: sessionsUpToView, hasBaseline, redFlagEvents })
      : "",
    [latest, sessionsUpToView, hasBaseline, redFlagEvents],
  );

  // Jump the scrubber to a given session index and open its full day-snapshot inspector.
  const inspectDay = (idx, sourceArray) => {
    const arr = sourceArray || enrichedSessions;
    if (!arr[idx]) return;
    setViewedIndex(idx);
    openInspector(buildDaySnapshotInspection(arr[idx], arr.slice(0, idx + 1)));
  };

  const startSession = (mode = "full") => {
    setAssessMode(mode);
    openRedFlagCheck("start-session");
  };

  const finishSession = (final) => {
    const newSession = { day: day + 1, ...final };
    setSessions(prev => [...prev, newSession]);
    setDay(d => d + 1);
    setViewedIndex(null);
    setSessionInProgress(false);
    setDraft({});
    setScreen("dashboard");
    cue.success();
  };

  // Every step's onComplete funnels through here: merge its result into the
  // draft, then either move to the next step in the chosen mode's list or —
  // if this was the last one — finish the session. This is what lets Express
  // and Full share the same step components with different step sequences.
  const advance = (patch) => {
    const nextDraft = { ...draft, ...patch };
    const idx = modeSteps.indexOf(step);
    if (idx === modeSteps.length - 1) {
      finishSession(nextDraft);
    } else {
      setDraft(nextDraft);
      setStep(modeSteps[idx + 1]);
    }
  };

  // Pause: step out to the dashboard/welcome screen without discarding
  // progress. sessionInProgress stays true, so the autosave keeps it and a
  // "Continue your check-in" banner offers the way back in.
  const pauseSession = () => {
    cue.select();
    setScreen(sessions.length > 0 ? "dashboard" : "welcome");
  };
  const resumeSession = () => setScreen("session");
  const discardSession = () => {
    setDraft({});
    setSessionInProgress(false);
    setScreen(sessions.length > 0 ? "dashboard" : "welcome");
  };

  const injectDeviation = () => {
    // simulate a synthetic "concussion day" for demo purposes
    const fallback = { reactionTimeMs: 420, digitSpanScore: 65, wordRecallScore: 90, corsiScore: 60, heartRateBpm: 68, hrvMs: 55, sleepHours: 7.2, moodScore: 7, energyScore: 7 };
    const base = baselineSessions.length ? baselineSessions : [fallback];
    const rtM = mean(base.map(s => s.reactionTimeMs));
    const digitM = mean(base.map(s => s.digitSpanScore));
    const wordM = mean(base.map(s => s.wordRecallScore));
    const corsiM = mean(base.map(s => s.corsiScore));
    const hrM = mean(base.map(s => s.heartRateBpm));
    const hrvM = mean(base.map(s => s.hrvMs));
    const sleepM = mean(base.map(s => s.sleepHours));
    const moodM = mean(base.map(s => s.moodScore ?? 7));
    const energyM = mean(base.map(s => s.energyScore ?? 7));
    const synthetic = {
      day: day + 1,
      reactionTimeMs: Math.round(rtM * 1.18),
      digitSpanScore: Math.round(digitM * 0.8),
      wordRecallScore: Math.round(wordM * 0.85),
      corsiScore: Math.round(corsiM * 0.78),
      heartRateBpm: Math.round(hrM * 1.14),
      hrvMs: Math.round(hrvM * 0.7),
      sleepHours: Math.round((sleepM * 0.72) * 10) / 10,
      moodScore: Math.max(1, Math.round(moodM * 0.6)),
      energyScore: Math.max(1, Math.round(energyM * 0.55)),
      reflectionText: "Simulated deviation day — not a real entry.",
      ...symptomSet(4, 3, 2, 3, 2, 4),
    };
    setSessions(prev => [...prev, synthetic]);
    setDay(d => d + 1);
    setViewedIndex(null);
    setScreen("dashboard");
    cue.alert();
  };

  const startDemo = () => {
    const demo = generateDemoSessions();
    setSessions(demo);
    setDay(demo.length);
    setViewedIndex(demo.length - 1);
    setScreen("dashboard");
  };

  const reset = () => {
    setSessions([]); setDay(0); setViewedIndex(null); setInspector(null);
    setDraft({}); setSessionInProgress(false); setScreen("welcome"); setRedFlagEvents([]);
    clearStoredState();
    setPrivacyOpen(false);
  };

  return (
    <div className="mirror-root">
      <style>{css}</style>
      <div className={`mirror-content${photoMode ? " photo-mode" : ""}`}>
      <header className="mirror-header">
        <div className="header-top-row">
          <div className="brand">
            <div className="brand-mark" />
            <span>MIRROR</span>
          </div>
          <span className="brand-tag">measured against yourself</span>
          <button
            className="header-menu-btn"
            onClick={() => setMobileMenuOpen(v => !v)}
            aria-expanded={mobileMenuOpen}
            aria-label={mobileMenuOpen ? "Close menu" : "Open menu"}
          >
            {mobileMenuOpen ? <X size={18} /> : <Menu size={18} />}
          </button>
        </div>
        <div className={`header-controls${mobileMenuOpen ? " open" : ""}`}>
          <button className="redflag-link" onClick={() => { setMobileMenuOpen(false); openRedFlagCheck("standalone"); }}>
            Feeling seriously unwell right now?
          </button>
          <div className="header-actions">
            <button
              className={`header-toggle sound-toggle ${cuesOn ? "active" : ""}`}
              onClick={toggleCues}
              aria-pressed={cuesOn}
              title="Short tones and a vibration on key moments — reaction cue, correct/incorrect, results, alerts"
            >
              {cuesOn ? <Volume2 size={13} /> : <VolumeX size={13} />} {cuesOn ? "Sound cues: on" : "Sound cues"}
            </button>
            <button
              className={`header-toggle photo-toggle ${photoMode ? "active" : ""}`}
              onClick={() => setPhotoMode(p => !p)}
              aria-pressed={photoMode}
              title="Dims brightness and turns off glow/flash effects"
            >
              <Moon size={13} /> {photoMode ? "Photophobia mode: on" : "Photophobia mode"}
            </button>
            <button
              className="header-toggle privacy-toggle"
              onClick={() => { setMobileMenuOpen(false); setPrivacyOpen(true); }}
              title="Review local data storage and sharing controls"
            >
              <ShieldCheck size={13} /> Data &amp; privacy
            </button>
          </div>
        </div>
      </header>

      {sessionInProgress && screen !== "session" && screen !== "resume" && (
        <div className="panel resume-banner-wrap">
          <div className="resume-banner">
            <span>You have an unfinished {ASSESSMENT_MODES[assessMode].label.toLowerCase()} in progress.</span>
            <button className="btn btn-primary" onClick={resumeSession}>Continue check-in <ChevronRight size={14} /></button>
          </div>
        </div>
      )}

      {screen === "welcome" && (
        <div className="panel center-panel">
          <h1>Medicine asks whether you're normal. MIRROR asks whether you're yourself.</h1>
          <p className="lede">Establish your personal cognitive baseline. Track how you change. See how — and whether — each system recovers.</p>
          <div className="mode-picker">
            <button className="btn btn-primary btn-lg" onClick={() => startSession("express")}>
              Quick check-in <span className="mode-duration">{ASSESSMENT_MODES.express.duration}</span> <ChevronRight size={18} />
            </button>
            <button className="btn btn-ghost btn-lg" onClick={() => startSession("full")}>
              Full assessment <span className="mode-duration">{ASSESSMENT_MODES.full.duration}</span>
            </button>
          </div>
          <button className="btn btn-ghost" onClick={startDemo}>
            <PlayCircle size={15} /> See a demo recovery
          </button>
          {sessions.length > 0 && (
            <button className="btn btn-ghost" onClick={() => setScreen("dashboard")}>View dashboard</button>
          )}
          <p className="consent-note">MIRROR is not a diagnostic tool. It cannot tell you whether you have a concussion or whether you're safe to return to activity — only a clinician can.</p>
        </div>
      )}

      {screen === "resume" && (
        <div className="panel center-panel">
          <h1>Pick up where you left off?</h1>
          <p className="lede">
            You have an unfinished {ASSESSMENT_MODES[assessMode].label.toLowerCase()} from Day {day + 1} —
            {" "}{modeSteps.indexOf(step)} of {modeSteps.length} steps done.
          </p>
          <button className="btn btn-primary btn-lg" onClick={resumeSession}>
            Continue assessment <ChevronRight size={18} />
          </button>
          <button className="btn btn-ghost" onClick={discardSession}>
            <RotateCcw size={14} /> Start over
          </button>
        </div>
      )}

      {screen === "session" && (
        <div className="panel">
          <div className="session-topbar">
            <div className="step-indicator">
              {modeSteps.map((s, i) => {
                const Icon = STEP_META[s].icon;
                const idx = modeSteps.indexOf(step);
                return (
                  <div key={s} className={`step-dot ${s === step ? "active" : (i < idx ? "done" : "")}`} title={STEP_META[s].label}>
                    <Icon size={14} />
                  </div>
                );
              })}
            </div>
            <div className="session-meta">
              <span className="session-estimate"><Clock size={11} /> {ASSESSMENT_MODES[assessMode].shortLabel}, {ASSESSMENT_MODES[assessMode].duration}</span>
              <button className="session-pause-btn" onClick={pauseSession}>
                <PauseCircle size={13} /> Pause
              </button>
            </div>
          </div>

          {step === "symptoms" && (
            <SymptomStep onComplete={(vals) => advance(vals)} />
          )}
          {step === "rt" && (
            <>
              <h2>Reaction time</h2>
              <ReactionTimeTest onComplete={(rt) => advance({ reactionTimeMs: rt })} />
            </>
          )}
          {step === "battery" && (
            <CognitiveBattery onComplete={(scores) => advance(scores)} />
          )}
          {step === "pulse" && (
            <>
              <h2>Pulse &amp; stress</h2>
              <PulseStep
                onComplete={(vals) => advance(vals)}
                baselineSessions={baselineSessions}
              />
            </>
          )}
          {step === "sleep" && (
            <SleepStep onComplete={(hours) => advance({ sleepHours: hours })} />
          )}
          {step === "wellbeing" && (
            <WellbeingStep onComplete={(vals) => advance(vals)} />
          )}
        </div>
      )}

      {screen === "dashboard" && (
        <div className="panel">
          {latest && (
            <MirrorStateCard
              latest={latest}
              day={latest.day}
              hasBaseline={hasBaseline}
              enrichedSessions={sessionsUpToView}
              convergence={convergence}
              onInspect={hasBaseline ? openInspector : undefined}
            />
          )}

          {latest && (
            <NextStepCard
              latest={latest}
              hasBaseline={hasBaseline}
              enrichedSessions={sessionsUpToView}
              convergence={convergence}
            />
          )}

          {redFlagEvents.length > 0 && (
            <div className="safety-log-card">
              <span className="safety-log-title">SAFETY FLAGS LOGGED</span>
              {redFlagEvents.map((ev, i) => (
                <div className="safety-log-row" key={i}>
                  <span>Around Day {ev.day}</span>
                  <span>{ev.items.length} item{ev.items.length === 1 ? "" : "s"} flagged</span>
                </div>
              ))}
              <p className="safety-log-note">Not part of your sigma baseline — these are logged as safety events, not measurements.</p>
            </div>
          )}

          {!hasBaseline && (
            <p className="baseline-note">
              Establishing baseline — {sessions.length}/{BASELINE_SESSIONS} sessions logged. Deviation detection activates once your baseline is set.
            </p>
          )}

          {hasBaseline && latest && latest.status.label === "SIGNIFICANT DEVIATION" && (
            <div className="care-banner">
              <AlertTriangle size={16} />
              <div>
                <div className="care-banner-title">Consider talking to a clinician</div>
                <div className="care-banner-body">
                  Your current results differ substantially from your baseline. This doesn't tell you why — MIRROR detects deviation, not a cause. Consider discussing these changes with a qualified healthcare professional.
                </div>
              </div>
            </div>
          )}

          {hasBaseline && latest && (
            <p className="tap-hint">Tap any metric, bar, or chart point below for a full breakdown.</p>
          )}

          {latest && (
            <div className="dash-top">
              <BaselineRing
                status={latest.status}
                maxAbsZ={latest.maxAbsZ}
                sizeLabel={hasBaseline ? `${latest.maxAbsZ.toFixed(1)}σ from baseline` : "baseline pending"}
                onOpen={hasBaseline ? () => openInspector(buildCompositeInspection(latest, sessionsUpToView, convergence)) : undefined}
              />
              <div className="dash-metrics">
                {Object.entries(SIGNAL_META).map(([zKey, meta]) => (
                  <MetricRow
                    key={zKey}
                    meta={meta}
                    zKey={zKey}
                    session={latest}
                    history={sessionsUpToView}
                    onInspect={hasBaseline ? openInspector : undefined}
                  />
                ))}
              </div>
            </div>
          )}

          {latest && latest.symptomTotal !== undefined && (
            <SymptomPanel latest={latest} historySessions={sessionsUpToView} onInspect={openInspector} />
          )}

          {sessionsUpToView.length >= 1 && <ReflectionPanel sessions={sessionsUpToView} />}

          {recoverySummary && <ShareSummaryCard summary={recoverySummary} />}

          {sessions.length >= 2 && (
            <TimelineScrubber enrichedSessions={enrichedSessions} viewedIndex={effectiveIndex} onScrub={setViewedIndex} />
          )}

          {hasBaseline && latest && (
            <WhyPanel
              latest={latest}
              historySessions={sessionsUpToView}
              convergence={convergence}
              onExplain={openExplainer}
              onInspect={openInspector}
            />
          )}

          {hasBaseline && sessionsUpToView.length >= 2 && (
            <DomainVelocityPanel enrichedSessions={sessionsUpToView} onInspect={openInspector} />
          )}

          {hasBaseline && sessionsUpToView.length >= 2 && (
            <CounterfactualPanel
              enrichedSessions={sessionsUpToView}
              onInspectDay={(idx) => inspectDay(idx, sessionsUpToView)}
            />
          )}

          {sessions.length >= 2 && (
            <div className="timeline-card">
              <h3>Recovery timeline</h3>
              <div role="img" aria-label={timelineTextSummary(enrichedSessions)}>
              <ResponsiveContainer width="100%" height={200}>
                <LineChart data={enrichedSessions} margin={{ top: 10, right: 12, left: -20, bottom: 0 }}>
                  <CartesianGrid stroke="#1D2530" strokeDasharray="3 3" />
                  <XAxis dataKey="day" tick={{ fill: "#6B7785", fontSize: 12 }} tickFormatter={(d) => `Day ${d}`} />
                  <YAxis tick={{ fill: "#6B7785", fontSize: 12 }} domain={[0, 'dataMax + 1']} />
                  <ReferenceLine y={1} stroke="#F5A623" strokeDasharray="4 4" />
                  <ReferenceLine y={2} stroke="#F2545B" strokeDasharray="4 4" />
                  <Tooltip
                    contentStyle={{ background: "#12181F", border: "1px solid #1D2530", borderRadius: 8, fontFamily: "JetBrains Mono, monospace", fontSize: 12 }}
                    labelFormatter={(d) => `Day ${d}`}
                    formatter={(v) => [`${Number(v).toFixed(2)}σ`, "Deviation"]}
                  />
                  <Line
                    type="monotone"
                    dataKey="maxAbsZ"
                    stroke="#2DD4BF"
                    strokeWidth={2}
                    dot={(props) => {
                      const { cx, cy, index } = props;
                      return (
                        <circle
                          key={`tl-dot-${index}`}
                          cx={cx} cy={cy} r={4} fill="#2DD4BF"
                          style={{ cursor: "pointer" }}
                          onClick={() => inspectDay(index)}
                        />
                      );
                    }}
                  />
                </LineChart>
              </ResponsiveContainer>
              <p className="sr-only">{timelineTextSummary(enrichedSessions)}</p>
              </div>
            </div>
          )}

          <div className="dash-actions">
            <div className="mode-picker mode-picker-inline">
              <button className="btn btn-primary" onClick={() => startSession("express")}>
                Log Day {day + 1} — Quick <span className="mode-duration">{ASSESSMENT_MODES.express.duration}</span> <ChevronRight size={16} />
              </button>
              <button className="btn btn-ghost" onClick={() => startSession("full")}>
                Log Day {day + 1} — Full <span className="mode-duration">{ASSESSMENT_MODES.full.duration}</span>
              </button>
            </div>
            <button className="btn btn-ghost" onClick={injectDeviation}>
              Simulate deviation day
            </button>
            {sessions.length === 0 && (
              <button className="btn btn-ghost" onClick={startDemo}>
                <PlayCircle size={14} /> See a demo recovery
              </button>
            )}
            <button className="btn btn-ghost" onClick={reset}>
              <RotateCcw size={14} /> Reset
            </button>
          </div>

          <p className="disclaimer">MIRROR detects deviation from your personal baseline — it does not diagnose. It cannot determine whether you have a concussion or whether you are safe to return to activity. Significant or worsening deviation should be evaluated by a licensed clinician.</p>
        </div>
      )}
      </div>

      <DeviationBurst active={explainerPhase === "burst"} />
      {explainerPhase === "open" && <ExplainerModal onClose={closeExplainer} photoMode={photoMode} />}
      {inspector && <InspectorSheet data={inspector} onClose={closeInspector} onInspect={openInspector} photoMode={photoMode} />}
      {redFlagPhase === "check" && (
        <RedFlagCheck onClear={clearRedFlagCheck} onFlagged={flagRedFlag} onCancel={cancelRedFlagCheck} />
      )}
      {redFlagPhase === "alert" && (
        <RedFlagAlert
          flaggedItems={redFlagEvents[redFlagEvents.length - 1]?.items || []}
          onAcknowledge={acknowledgeRedFlag}
        />
      )}
      {privacyOpen && <DataPrivacyModal onClose={() => setPrivacyOpen(false)} onReset={reset} />}
    </div>
  );
}

function SleepStep({ onComplete }) {
  const [hours, setHours] = useState(7.0);
  return (
    <>
      <h2>Sleep last night</h2>
      <p className="step-sub">Sleep debt is one of the strongest modifiers of how you'll feel and perform today — compared against your own baseline sleep pattern.</p>
      <div className="sleep-step">
        <div className="sleep-value">{hours.toFixed(1)}h</div>
        <input
          type="range" min="2" max="10" step="0.1" value={hours}
          onChange={(e) => setHours(parseFloat(e.target.value))}
          className="sleep-slider"
          aria-label={`Hours slept: ${hours.toFixed(1)}`}
        />
        <button className="btn btn-primary" onClick={() => onComplete(hours)}>
          Continue <ChevronRight size={16} />
        </button>
      </div>
    </>
  );
}

// ---------- Wellbeing check-in ----------
// Mood and energy are tracked as their own domain rather than folded into the
// physiological signals above — they're self-reported, not measured, and that
// distinction matters for how much weight they should carry. The optional note
// isn't scored at all; it exists only to feed the reflection panel below, and
// is the one piece of a session that leaves the device (see ReflectionPanel).
function WellbeingStep({ onComplete }) {
  const [mood, setMood] = useState(6);
  const [energy, setEnergy] = useState(6);
  const [note, setNote] = useState("");

  const submit = () => {
    cue.select();
    onComplete({ moodScore: mood, energyScore: energy, reflectionText: note.trim() });
  };

  return (
    <div className="wellbeing-step">
      <h2>Mood &amp; energy</h2>
      <p className="wellbeing-sub">Self-reported, not measured — how you'd rate yourself right now.</p>

      <div className="wellbeing-sliders">
        <div className="wellbeing-slider-row">
          <div className="wellbeing-slider-head">
            <span>Mood</span>
            <span className="wellbeing-slider-value">{mood}/10</span>
          </div>
          <input type="range" min="1" max="10" step="1" value={mood} onChange={(e) => setMood(parseInt(e.target.value, 10))} className="wellbeing-slider" aria-label={`Mood: ${mood} of 10`} />
        </div>
        <div className="wellbeing-slider-row">
          <div className="wellbeing-slider-head">
            <span>Energy</span>
            <span className="wellbeing-slider-value">{energy}/10</span>
          </div>
          <input type="range" min="1" max="10" step="1" value={energy} onChange={(e) => setEnergy(parseInt(e.target.value, 10))} className="wellbeing-slider" aria-label={`Energy: ${energy} of 10`} />
        </div>
      </div>

      <div className="wellbeing-note-field">
        <label htmlFor="wellbeing-note">Anything worth noting today? <span className="wellbeing-note-optional">(optional)</span></label>
        <textarea
          id="wellbeing-note"
          className="wellbeing-note-input"
          placeholder="Free text, only used to spot patterns across your own entries — never scored."
          value={note}
          onChange={(e) => setNote(e.target.value)}
          rows={3}
          maxLength={400}
        />
      </div>

      <button className="btn btn-primary" onClick={submit}>
        Complete check-in <ChevronRight size={16} />
      </button>
    </div>
  );
}

// ---------- Reflection panel (Responsible AI) ----------
// Turns free-text notes into a short, plain-language pattern summary. Deliberately
// scoped: only the written notes are sent for analysis — never test scores, z-scores,
// or physiological data — and generation is a manual, user-initiated action rather
// than something that fires automatically. The prompt requires the model to say so
// honestly when there isn't enough material, rather than inventing a pattern.
function ReflectionPanel({ sessions }) {
  const [state, setState] = useState("idle"); // idle, loading, done, error
  const [observations, setObservations] = useState([]);
  const [insufficient, setInsufficient] = useState(false);

  const entries = sessions
    .filter(s => s.reflectionText && s.reflectionText.trim().length > 0)
    .map(s => ({ day: s.day, text: s.reflectionText.trim() }));

  const generate = async () => {
    setState("loading");
    try {
      const prompt = `You are helping someone review free-text notes they wrote for themselves after personal check-ins. Below are their own dated notes, oldest first:

${entries.map(e => `Day ${e.day}: "${e.text}"`).join("\n")}

Write 2-4 short, plain-language observations about patterns across these notes (recurring themes, or how things seem to change over time). Rules:
- Never diagnose, and never name or imply a medical or psychological condition.
- Phrase everything as a pattern to notice, not a conclusion — "you've mentioned X a couple of times" rather than "you are experiencing X."
- Base every observation only on what is actually written above. Do not speculate beyond it.
- If there isn't enough written material to say anything meaningful, say so honestly in the array instead of inventing a pattern.

Respond with ONLY a JSON array of strings — no markdown, no preamble, no explanation. Example: ["observation one", "observation two"]`;

      const response = await fetch("https://api.anthropic.com/v1/messages", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          model: "claude-sonnet-4-6",
          max_tokens: 1000,
          messages: [{ role: "user", content: prompt }],
        }),
      });
      const data = await response.json();
      const text = (data.content || []).map(b => b.text || "").join("\n");
      const cleaned = text.replace(/```json|```/g, "").trim();
      const parsed = JSON.parse(cleaned);
      if (!Array.isArray(parsed) || parsed.length === 0) throw new Error("empty");
      setObservations(parsed);
      setInsufficient(false);
      setState("done");
    } catch (e) {
      setState("error");
    }
  };

  return (
    <div className="reflection-card">
      <div className="reflection-head">
        <span className="reflection-title">REFLECTIONS</span>
        <span className="reflection-count">{entries.length} written note{entries.length === 1 ? "" : "s"}</span>
      </div>

      {entries.length < 2 && (
        <p className="reflection-note-hint">
          Add a short note during check-in on at least two days to unlock pattern reflection — there isn't enough written material yet.
        </p>
      )}

      {entries.length >= 2 && state === "idle" && (
        <button className="btn btn-ghost reflection-generate-btn" onClick={generate}>
          <Sparkles size={14} /> Generate reflection
        </button>
      )}

      {state === "loading" && <p className="reflection-loading">Reading your notes&hellip;</p>}

      {state === "error" && (
        <>
          <p className="reflection-loading">Couldn't generate a reflection right now.</p>
          <button className="btn btn-ghost reflection-generate-btn" onClick={generate}>Try again</button>
        </>
      )}

      {state === "done" && (
        <ul className="reflection-list">
          {observations.map((obs, i) => <li key={i}>{obs}</li>)}
        </ul>
      )}

      <p className="reflection-footnote">
        Only your written notes are sent for this analysis — your test scores and physiological signals never leave this device. These are observations to consider, not a diagnosis.
      </p>
    </div>
  );
}

function MetricRow({ meta, zKey, session, history, onInspect }) {
  const z = session[zKey];
  const color = z === undefined ? "#6B7785" : Math.abs(z) < 1 ? "#2DD4BF" : Math.abs(z) < 2 ? "#F5A623" : "#F2545B";
  const handleClick = () => onInspect && onInspect(buildSignalInspectionByKey(zKey, session, history));
  return (
    <div
      className={`metric-row${onInspect ? " tappable" : ""}`}
      role={onInspect ? "button" : undefined}
      tabIndex={onInspect ? 0 : undefined}
      onClick={onInspect ? handleClick : undefined}
      onKeyDown={(e) => { if (onInspect && (e.key === "Enter" || e.key === " ")) handleClick(); }}
    >
      <span className="metric-icon"><meta.icon size={14} /></span>
      <span className="metric-label">{meta.label}</span>
      <span className="metric-value">{session[meta.key]}{meta.unit}</span>
      {z !== undefined && <span className="metric-z" style={{ color }}>{z >= 0 ? "+" : ""}{z.toFixed(1)}σ</span>}
      {onInspect && <ChevronRight size={14} className="metric-chevron" />}
    </div>
  );
}

const css = `
@import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500;600&family=Inter:wght@400;500&display=swap');

.mirror-root {
  min-height: 100vh;
  background: #0A0E12;
  background-image: radial-gradient(circle at 20% 0%, rgba(45,212,191,0.06), transparent 40%);
  color: #E8EDF2;
  font-family: 'Inter', sans-serif;
  padding: 0 0 48px;
}
.mirror-root * { box-sizing: border-box; }
.sr-only { position: absolute; width: 1px; height: 1px; padding: 0; margin: -1px; overflow: hidden; clip: rect(0, 0, 0, 0); white-space: nowrap; border: 0; }

.mirror-header {
  display: flex; align-items: center; gap: 12px; flex-wrap: wrap;
  padding: 22px 24px; border-bottom: 1px solid #1D2530;
}
.brand { display: flex; align-items: center; gap: 8px; font-family: 'Space Grotesk', sans-serif; font-weight: 700; font-size: 20px; letter-spacing: 0.04em; }
.brand-mark { width: 10px; height: 10px; border-radius: 50%; background: #2DD4BF; box-shadow: 0 0 10px #2DD4BF; }
.brand-tag { font-family: 'JetBrains Mono', monospace; font-size: 11px; color: #6B7785; text-transform: lowercase; }

.panel { max-width: 560px; margin: 0 auto; padding: 40px 24px; }
.center-panel { text-align: center; display: flex; flex-direction: column; align-items: center; gap: 18px; padding-top: 80px; }
.center-panel h1 { font-family: 'Space Grotesk', sans-serif; font-size: 26px; line-height: 1.35; max-width: 440px; margin: 0; }
.lede { color: #9AA5B1; font-size: 15px; max-width: 400px; margin: 0; }

.btn { font-family: 'Inter', sans-serif; font-weight: 500; font-size: 14px; border-radius: 8px; padding: 11px 18px; border: none; cursor: pointer; display: inline-flex; align-items: center; gap: 6px; transition: transform 0.15s ease, opacity 0.15s ease; }
.btn:active { transform: scale(0.97); }
.btn-primary { background: #2DD4BF; color: #0A0E12; font-weight: 600; }
.btn-primary:hover { opacity: 0.9; }
.btn-lg { padding: 14px 24px; font-size: 15px; }
.btn-ghost { background: transparent; color: #9AA5B1; border: 1px solid #1D2530; }
.btn-ghost:hover { border-color: #2DD4BF; color: #E8EDF2; }

.step-indicator { display: flex; gap: 8px; margin-bottom: 28px; }
.step-dot { width: 34px; height: 34px; border-radius: 50%; border: 1px solid #1D2530; display: flex; align-items: center; justify-content: center; color: #4B5563; }
.step-dot.active { border-color: #2DD4BF; color: #2DD4BF; box-shadow: 0 0 12px rgba(45,212,191,0.3); }
.step-dot.done { border-color: #2DD4BF; color: #2DD4BF; opacity: 0.5; }

.panel h2 { font-family: 'Space Grotesk', sans-serif; font-size: 20px; margin: 0 0 18px; }

.rt-test { display: flex; flex-direction: column; align-items: center; gap: 18px; }
.rt-surface { width: 100%; height: 220px; border-radius: 16px; display: flex; align-items: center; justify-content: center; font-family: 'JetBrains Mono', monospace; font-size: 16px; cursor: pointer; user-select: none; transition: background 0.15s ease; border: 1px solid #1D2530; }
.rt-surface:focus-visible { outline: 2px solid #2DD4BF; outline-offset: 3px; }
.rt-idle, .rt-waiting { background: #12181F; color: #9AA5B1; }
.rt-go { background: #2DD4BF; color: #0A0E12; font-weight: 700; font-size: 22px; }
.rt-tooSoon { background: #F2545B; color: #0A0E12; font-weight: 600; }
.rt-result, .rt-trialResult, .rt-done { background: #12181F; border-color: #2DD4BF; }
.rt-value { font-size: 32px; font-weight: 600; color: #2DD4BF; }
.rt-settling-label { font-family: 'JetBrains Mono', monospace; font-size: 13px; color: #6B7785; letter-spacing: 0.03em; }
.rt-settling { background: #12181F; }
.rt-final { display: flex; flex-direction: column; align-items: center; gap: 4px; }
.rt-final-label { font-family: 'JetBrains Mono', monospace; font-size: 10px; letter-spacing: 0.08em; color: #6B7785; }

.rt-ladder { display: flex; gap: 6px; width: 100%; justify-content: center; flex-wrap: wrap; }
.rt-pill { display: flex; flex-direction: column; align-items: center; gap: 3px; padding: 7px 10px; border-radius: 8px; border: 1px solid #1D2530; background: #12181F; min-width: 52px; transition: all 0.35s ease; }
.rt-pill-num { font-family: 'JetBrains Mono', monospace; font-size: 9px; color: #4B5563; letter-spacing: 0.04em; }
.rt-pill-val { font-family: 'JetBrains Mono', monospace; font-size: 12px; color: #6B7785; }
.rt-pill-logged { border-color: #2A3440; }
.rt-pill-logged .rt-pill-val { color: #C4CCD6; }
.rt-pill-active { border-color: #2DD4BF; box-shadow: 0 0 10px rgba(45,212,191,0.25); }
.rt-pill-kept { border-color: #2DD4BF; background: rgba(45,212,191,0.07); }
.rt-pill-kept .rt-pill-val { color: #2DD4BF; font-weight: 600; }
.rt-pill-dropped { opacity: 0.4; }
.rt-pill-dropped .rt-pill-val { color: #6B7785; text-decoration: line-through; }
.rt-trim-note { font-size: 11.5px; color: #6B7785; text-align: center; line-height: 1.5; margin: 0; max-width: 380px; }

.mem-grid { display: grid; grid-template-columns: repeat(3, 56px); grid-template-rows: repeat(3, 56px); gap: 8px; }
.mem-cell { background: #12181F; border: 1px solid #1D2530; border-radius: 8px; transition: background 0.15s ease, box-shadow 0.15s ease; }
.mem-cell:focus-visible { outline: 2px solid #2DD4BF; outline-offset: 2px; }
.mem-cell.active { background: #2DD4BF; box-shadow: 0 0 16px rgba(45,212,191,0.5); }
.mem-cell.picked { border-color: #2DD4BF; }
.mem-cell:disabled { cursor: default; }

.battery-progress { display: flex; gap: 6px; margin-bottom: 14px; }
.battery-pip { width: 28px; height: 4px; border-radius: 2px; background: #1D2530; }
.battery-pip.active { background: #2DD4BF; }
.battery-pip.done { background: #2DD4BF; opacity: 0.4; }
.battery-title { font-family: 'Space Grotesk', sans-serif; font-size: 18px; margin: 0 0 2px; }
.battery-sub { font-family: 'JetBrains Mono', monospace; font-size: 11px; color: #6B7785; margin: 0 0 18px; text-transform: lowercase; }

.cog-test { display: flex; flex-direction: column; align-items: center; gap: 16px; }
.cog-intro p { color: #9AA5B1; font-size: 14px; text-align: center; max-width: 360px; margin: 0; }
.cog-feedback { font-family: 'JetBrains Mono', monospace; font-size: 13px; color: #6B7785; }
.cog-done { color: #2DD4BF; font-family: 'JetBrains Mono', monospace; font-size: 13px; }
.cog-sub { color: #9AA5B1; font-size: 13px; margin: 0 0 10px; }

.assess-intro { width: 100%; display: flex; flex-direction: column; gap: 10px; background: #12181F; border: 1px solid #1D2530; border-radius: 14px; padding: 20px; }
.assess-intro-head { display: flex; justify-content: space-between; align-items: baseline; }
.assess-intro-title { font-family: 'Space Grotesk', sans-serif; font-weight: 700; font-size: 17px; }
.assess-intro-duration { font-family: 'JetBrains Mono', monospace; font-size: 12px; color: #6B7785; }
.assess-intro-what { font-size: 13.5px; color: #C4CCD6; line-height: 1.55; margin: 0; }
.assess-intro-tip { font-size: 12.5px; color: #6B7785; line-height: 1.5; margin: 0; font-style: italic; }
.assess-intro .btn { align-self: flex-start; margin-top: 4px; }
.assess-complete { display: flex; align-items: center; gap: 8px; color: #2DD4BF; font-family: 'JetBrains Mono', monospace; font-size: 13px; animation: assessCompleteIn 0.35s ease; }
.assess-complete-check { width: 22px; height: 22px; border-radius: 50%; background: rgba(45,212,191,0.12); border: 1px solid #2DD4BF; display: flex; align-items: center; justify-content: center; flex-shrink: 0; }
@keyframes assessCompleteIn { from { opacity: 0; transform: translateY(4px); } to { opacity: 1; transform: translateY(0); } }

.digit-display { width: 100%; height: 140px; display: flex; align-items: center; justify-content: center; background: #12181F; border: 1px solid #1D2530; border-radius: 16px; font-family: 'JetBrains Mono', monospace; font-size: 56px; font-weight: 600; color: #2DD4BF; }
.digit-input-area { display: flex; flex-direction: column; align-items: center; gap: 16px; width: 100%; }
.digit-slots { display: flex; gap: 8px; }
.digit-slot { width: 30px; height: 38px; border-bottom: 2px solid #1D2530; display: flex; align-items: center; justify-content: center; font-family: 'JetBrains Mono', monospace; font-size: 18px; color: #E8EDF2; }
.keypad { display: grid; grid-template-columns: repeat(3, 56px); gap: 8px; }
.keypad-btn { width: 56px; height: 48px; background: #12181F; border: 1px solid #1D2530; border-radius: 8px; color: #E8EDF2; font-family: 'JetBrains Mono', monospace; font-size: 16px; cursor: pointer; }
.keypad-btn:hover { border-color: #2DD4BF; }
.keypad-btn:focus-visible { outline: 2px solid #2DD4BF; outline-offset: 2px; }

.word-display { width: 100%; height: 120px; display: flex; align-items: center; justify-content: center; background: #12181F; border: 1px solid #1D2530; border-radius: 16px; font-family: 'Space Grotesk', sans-serif; font-size: 30px; font-weight: 600; color: #2DD4BF; text-transform: capitalize; }
.word-recognize { width: 100%; display: flex; flex-direction: column; align-items: center; gap: 14px; }
.word-grid { display: flex; flex-wrap: wrap; gap: 8px; justify-content: center; }
.word-chip { padding: 9px 14px; background: #12181F; border: 1px solid #1D2530; border-radius: 20px; color: #9AA5B1; font-size: 13px; cursor: pointer; text-transform: capitalize; transition: all 0.15s ease; }
.word-chip.selected { background: rgba(45,212,191,0.12); border-color: #2DD4BF; color: #2DD4BF; }
.word-chip:focus-visible { outline: 2px solid #2DD4BF; outline-offset: 2px; }

.pulse-mode-tabs { display: flex; gap: 8px; margin-bottom: 16px; width: 100%; }
.pulse-mode-tab { flex: 1; padding: 9px 12px; background: #12181F; border: 1px solid #1D2530; border-radius: 8px; color: #6B7785; font-family: 'JetBrains Mono', monospace; font-size: 12px; cursor: pointer; transition: all 0.15s ease; }
.pulse-mode-tab.active { border-color: #2DD4BF; color: #2DD4BF; background: rgba(45,212,191,0.06); }
.pulse-mode-tab:focus-visible { outline: 2px solid #2DD4BF; outline-offset: 2px; }

.wearable-pick { display: flex; flex-direction: column; align-items: center; gap: 14px; width: 100%; }
.wearable-device-list { display: flex; flex-direction: column; gap: 8px; width: 100%; max-width: 280px; }
.wearable-device-btn { padding: 12px 16px; background: #12181F; border: 1px solid #1D2530; border-radius: 8px; color: #E8EDF2; font-size: 14px; cursor: pointer; text-align: left; transition: border-color 0.15s ease; }
.wearable-device-btn:hover { border-color: #2DD4BF; }
.wearable-device-btn:focus-visible { outline: 2px solid #2DD4BF; outline-offset: 2px; }
.wearable-connecting { display: flex; flex-direction: column; align-items: center; gap: 16px; padding: 24px 0; }
.wearable-spinner { width: 40px; height: 40px; border-radius: 50%; border: 2px solid #1D2530; border-top-color: #2DD4BF; animation: spin 0.9s linear infinite; }

.pulse-tap-area { display: flex; flex-direction: column; align-items: center; gap: 18px; }
.pulse-progress { display: flex; gap: 5px; flex-wrap: wrap; justify-content: center; max-width: 260px; }
.pulse-dot { width: 10px; height: 10px; border-radius: 50%; background: #1D2530; }
.pulse-dot.filled { background: #F2545B; box-shadow: 0 0 8px rgba(242,84,91,0.5); }
.pulse-btn { width: 100px; height: 100px; border-radius: 50%; background: #12181F; border: 2px solid #F2545B; color: #F2545B; display: flex; align-items: center; justify-content: center; cursor: pointer; transition: transform 0.08s ease; }
.pulse-btn:focus-visible { outline: 2px solid #F2545B; outline-offset: 3px; }
.pulse-btn:active { transform: scale(0.9); background: rgba(242,84,91,0.15); }
.pulse-result { display: flex; flex-direction: column; gap: 10px; width: 100%; }
.pulse-result-row { display: flex; justify-content: space-between; font-size: 14px; background: #12181F; border: 1px solid #1D2530; border-radius: 8px; padding: 10px 14px; }
.pulse-result-row strong { font-family: 'JetBrains Mono', monospace; color: #E8EDF2; }

.sleep-step { display: flex; flex-direction: column; align-items: center; gap: 20px; }
.sleep-value { font-family: 'JetBrains Mono', monospace; font-size: 40px; font-weight: 600; color: #2DD4BF; }
.sleep-slider { width: 100%; accent-color: #2DD4BF; }

.wellbeing-step { display: flex; flex-direction: column; gap: 20px; }
.wellbeing-sub { color: #9AA5B1; font-size: 13px; margin: -8px 0 4px; }
.step-sub { color: #9AA5B1; font-size: 13.5px; line-height: 1.5; margin: -10px 0 16px; max-width: 400px; }
.wellbeing-sliders { display: flex; flex-direction: column; gap: 16px; }
.wellbeing-slider-row { display: flex; flex-direction: column; gap: 6px; }
.wellbeing-slider-head { display: flex; justify-content: space-between; font-size: 13.5px; color: #C4CCD6; }
.wellbeing-slider-value { font-family: 'JetBrains Mono', monospace; color: #2DD4BF; }
.wellbeing-slider { width: 100%; accent-color: #2DD4BF; }
.wellbeing-note-field { display: flex; flex-direction: column; gap: 6px; }
.wellbeing-note-field label { font-size: 13px; color: #9AA5B1; }
.wellbeing-note-optional { color: #4B5563; font-size: 11.5px; }
.wellbeing-note-input { width: 100%; background: #12181F; border: 1px solid #1D2530; border-radius: 8px; color: #E8EDF2; font-family: 'Inter', sans-serif; font-size: 13.5px; padding: 10px 12px; resize: vertical; }
.wellbeing-note-input:focus { outline: none; border-color: #2DD4BF; }
.wellbeing-note-input::placeholder { color: #4B5563; }

.symptom-step { display: flex; flex-direction: column; gap: 22px; }
.symptom-head { display: flex; justify-content: space-between; align-items: flex-start; gap: 16px; }
.symptom-sub { color: #9AA5B1; font-size: 13px; margin: 4px 0 0; max-width: 320px; }
.symptom-total-badge { display: flex; align-items: baseline; gap: 1px; border: 1.5px solid; border-radius: 12px; padding: 8px 12px; flex-shrink: 0; font-family: 'JetBrains Mono', monospace; transition: border-color 0.3s ease; }
.symptom-total-value { font-size: 22px; font-weight: 700; transition: color 0.3s ease; }
.symptom-total-max { font-size: 12px; color: #6B7785; }
.symptom-list { display: flex; flex-direction: column; gap: 18px; }
.severity-row { display: flex; flex-direction: column; gap: 8px; }
.severity-row-head { display: flex; justify-content: space-between; align-items: baseline; }
.severity-label { font-size: 13.5px; color: #C4CCD6; }
.severity-value { font-family: 'JetBrains Mono', monospace; font-size: 12px; min-width: 34px; text-align: right; }
.severity-bars { display: flex; align-items: flex-end; gap: 5px; }
.severity-bar { flex: 1; background: #1D2530; border: none; border-radius: 3px 3px 2px 2px; cursor: pointer; padding: 0; transition: background 0.2s ease, box-shadow 0.2s ease, transform 0.1s ease; }
.severity-bar:focus-visible { outline: 2px solid #2DD4BF; outline-offset: 2px; }
.severity-bar:hover { background: #2A3440; }
.severity-bar.active:hover { filter: brightness(1.1); }
.severity-bar:active { transform: scaleY(0.92); }

.symptom-card { display: block; width: 100%; text-align: left; font: inherit; color: inherit; background: #12181F; border: 1px solid #1D2530; border-radius: 12px; padding: 18px; margin-bottom: 20px; cursor: pointer; transition: border-color 0.15s ease; }
.symptom-card:hover { border-color: #2DD4BF; }
.symptom-card:focus-visible { outline: 2px solid #2DD4BF; outline-offset: 2px; }
.symptom-card-head { display: flex; justify-content: space-between; align-items: center; margin-bottom: 14px; flex-wrap: wrap; gap: 6px; }
.symptom-card-title { font-family: 'JetBrains Mono', monospace; font-size: 11px; letter-spacing: 0.1em; color: #6B7785; }
.symptom-card-badge { font-family: 'JetBrains Mono', monospace; font-size: 11px; padding: 3px 10px; border-radius: 20px; border: 1px solid; }
.symptom-card-bars { display: flex; flex-direction: column; gap: 8px; margin-bottom: 12px; }
.symptom-card-bar-row { display: flex; align-items: center; gap: 8px; }
.symptom-card-bar-label { font-size: 11.5px; color: #9AA5B1; width: 108px; flex-shrink: 0; }
.symptom-card-bar-track { flex: 1; height: 6px; background: #1D2530; border-radius: 4px; overflow: hidden; }
.symptom-card-bar-fill { height: 100%; border-radius: 4px; transition: width 0.5s ease; }
.symptom-card-bar-value { font-family: 'JetBrains Mono', monospace; font-size: 11.5px; width: 16px; text-align: right; }
.symptom-card-note { font-size: 11px; color: #4B5563; line-height: 1.5; margin: 0; border-top: 1px solid #1D2530; padding-top: 10px; }

.inspector-symptom-list { display: flex; flex-direction: column; gap: 9px; margin: 10px 0 16px; }
.inspector-symptom-row { display: flex; align-items: center; gap: 10px; }
.inspector-symptom-label { font-size: 12.5px; color: #9AA5B1; width: 120px; flex-shrink: 0; }
.inspector-symptom-track { flex: 1; height: 7px; background: #1D2530; border-radius: 4px; overflow: hidden; }
.inspector-symptom-fill { height: 100%; border-radius: 4px; transition: width 0.5s ease; }
.inspector-symptom-value { font-family: 'JetBrains Mono', monospace; font-size: 12.5px; width: 18px; text-align: right; }
.inspector-symptom-link { margin-bottom: 10px; }

.baseline-note { font-family: 'JetBrains Mono', monospace; font-size: 12px; color: #F5A623; background: rgba(245,166,35,0.08); border: 1px solid rgba(245,166,35,0.25); border-radius: 8px; padding: 10px 14px; margin-bottom: 16px; }
.tap-hint { font-family: 'JetBrains Mono', monospace; font-size: 11px; color: #6B7785; margin: 0 0 16px; letter-spacing: 0.02em; }

.care-banner { display: flex; gap: 10px; align-items: flex-start; background: rgba(242,84,91,0.08); border: 1px solid rgba(242,84,91,0.3); border-radius: 10px; padding: 12px 14px; margin-bottom: 20px; color: #F2545B; }
.care-banner-title { font-family: 'Space Grotesk', sans-serif; font-weight: 600; font-size: 13px; margin-bottom: 3px; }
.care-banner-body { font-size: 12.5px; color: #E8B0B3; line-height: 1.5; }

.consent-note { font-size: 11px; color: #4B5563; line-height: 1.5; max-width: 380px; margin: 4px 0 0; }

.reflection-card { background: #12181F; border: 1px solid #1D2530; border-radius: 12px; padding: 18px; margin-bottom: 20px; }
.reflection-head { display: flex; justify-content: space-between; align-items: center; margin-bottom: 10px; }
.reflection-title { font-family: 'JetBrains Mono', monospace; font-size: 11px; letter-spacing: 0.1em; color: #6B7785; }
.reflection-count { font-family: 'JetBrains Mono', monospace; font-size: 11px; color: #4B5563; }
.reflection-note-hint { font-size: 12.5px; color: #6B7785; line-height: 1.5; margin: 0; }
.reflection-generate-btn { font-size: 13px; }
.reflection-loading { font-family: 'JetBrains Mono', monospace; font-size: 12.5px; color: #6B7785; margin: 4px 0; }
.reflection-list { margin: 4px 0 12px; padding-left: 18px; display: flex; flex-direction: column; gap: 8px; }
.reflection-list li { font-size: 13px; color: #C4CCD6; line-height: 1.5; }
.reflection-footnote { font-size: 10.5px; color: #4B5563; line-height: 1.5; margin: 10px 0 0; border-top: 1px solid #1D2530; padding-top: 10px; }

.dash-top { display: flex; align-items: center; gap: 28px; flex-wrap: wrap; margin-bottom: 24px; }
.ring-wrap { position: relative; width: 180px; height: 180px; flex-shrink: 0; border-radius: 50%; }
.ring-wrap.tappable { cursor: pointer; transition: transform 0.15s ease; }
.ring-wrap.tappable:hover { transform: scale(1.02); }
.ring-wrap.tappable:active { transform: scale(0.98); }
.ring-wrap.tappable:focus-visible { outline: 2px solid #2DD4BF; outline-offset: 4px; }
.ring-track { fill: none; stroke: #1D2530; stroke-width: 10; }
.ring-progress { fill: none; stroke-width: 10; stroke-linecap: round; transform-origin: 90px 90px; transform: rotate(-90deg); transition: stroke-dashoffset 0.6s ease, stroke 0.4s ease; }
.ring-scan { fill: none; stroke-width: 1; opacity: 0.25; stroke-dasharray: 2 6; animation: spin 6s linear infinite; transform-origin: 90px 90px; }
@keyframes spin { to { transform: rotate(360deg); } }
.ring-center { position: absolute; inset: 0; display: flex; flex-direction: column; align-items: center; justify-content: center; text-align: center; gap: 4px; }
.ring-status { font-family: 'Space Grotesk', sans-serif; font-weight: 700; font-size: 13px; letter-spacing: 0.03em; max-width: 110px; }
.ring-sub { font-family: 'JetBrains Mono', monospace; font-size: 11px; color: #6B7785; }

.dash-metrics { display: flex; flex-direction: column; gap: 10px; flex: 1; min-width: 220px; }
.metric-row { display: flex; align-items: center; gap: 10px; font-size: 13px; padding: 8px 12px; background: #12181F; border: 1px solid #1D2530; border-radius: 8px; }
.metric-row.tappable { cursor: pointer; transition: border-color 0.15s ease, transform 0.1s ease; }
.metric-row.tappable:hover { border-color: #2DD4BF; }
.metric-row.tappable:active { transform: scale(0.99); }
.metric-row.tappable:focus-visible { outline: 2px solid #2DD4BF; outline-offset: 2px; }
.metric-icon { color: #6B7785; display: flex; }
.metric-label { color: #9AA5B1; flex: 1; }
.metric-value { font-family: 'JetBrains Mono', monospace; color: #E8EDF2; }
.metric-z { font-family: 'JetBrains Mono', monospace; font-size: 12px; min-width: 44px; text-align: right; }
.metric-chevron { color: #3A4552; flex-shrink: 0; }

.scrubber { background: #0D1218; border: 1px solid #1D2530; border-radius: 12px; padding: 14px 16px; margin-bottom: 24px; }
.scrubber-label { font-family: 'JetBrains Mono', monospace; font-size: 10px; letter-spacing: 0.07em; color: #6B7785; margin-bottom: 10px; }
.scrubber-track { display: flex; gap: 6px; flex-wrap: wrap; }
.scrubber-dot { width: 38px; height: 38px; border-radius: 8px; border: 1.5px solid #1D2530; background: transparent; cursor: pointer; display: flex; align-items: center; justify-content: center; transition: all 0.15s ease; }
.scrubber-dot.active { box-shadow: 0 0 10px rgba(45,212,191,0.3); }
.scrubber-dot:focus-visible { outline: 2px solid #2DD4BF; outline-offset: 2px; }
.scrubber-day { font-family: 'JetBrains Mono', monospace; font-size: 10px; color: #E8EDF2; }
.scrubber-dot.active .scrubber-day { color: #0A0E12; font-weight: 700; }

.timeline-card { background: #12181F; border: 1px solid #1D2530; border-radius: 12px; padding: 18px; margin-bottom: 24px; }
.timeline-card h3 { font-family: 'Space Grotesk', sans-serif; font-size: 14px; margin: 0 0 8px; color: #9AA5B1; }

.dash-actions { display: flex; gap: 10px; flex-wrap: wrap; margin-bottom: 20px; }
.disclaimer { font-size: 11px; color: #4B5563; line-height: 1.5; border-top: 1px solid #1D2530; padding-top: 14px; }

.twin-card { background: #0D1218; border: 1px solid; border-radius: 14px; padding: 18px 20px; margin-bottom: 22px; }
.twin-card-top { display: flex; align-items: center; gap: 10px; margin-bottom: 6px; }
.twin-pulse { width: 10px; height: 10px; border-radius: 50%; flex-shrink: 0; animation: pulse 2.2s ease-in-out infinite; }
@keyframes pulse { 0%, 100% { opacity: 1; transform: scale(1); } 50% { opacity: 0.6; transform: scale(0.85); } }
.twin-state-label { font-family: 'JetBrains Mono', monospace; font-size: 10px; color: #6B7785; letter-spacing: 0.08em; flex: 1; }
.twin-plain-summary { font-family: 'Space Grotesk', sans-serif; font-weight: 600; font-size: 19px; line-height: 1.3; margin: 0 0 10px; color: #E8EDF2; }
.twin-state-badge-row { display: flex; align-items: baseline; gap: 10px; flex-wrap: wrap; margin-bottom: 16px; }
.twin-state-value { font-family: 'JetBrains Mono', monospace; font-weight: 600; font-size: 12px; letter-spacing: 0.04em; }
.twin-state-sigma { font-family: 'JetBrains Mono', monospace; font-size: 11.5px; color: #6B7785; }
.twin-day { font-family: 'JetBrains Mono', monospace; font-size: 12px; color: #6B7785; }
.twin-proximity { display: block; width: 100%; background: none; border: none; padding: 0; margin: 0; text-align: left; font: inherit; color: inherit; cursor: default; }
.twin-proximity.tappable { cursor: pointer; }
.twin-proximity.tappable:hover .twin-proximity-header span:first-child { color: #E8EDF2; }
.twin-proximity.tappable:focus-visible { outline: 2px solid #2DD4BF; outline-offset: 3px; border-radius: 6px; }
.twin-proximity-header { display: flex; justify-content: space-between; font-family: 'JetBrains Mono', monospace; font-size: 11px; color: #9AA5B1; margin-bottom: 6px; }
.twin-segments { display: flex; gap: 3px; margin-bottom: 16px; }
.twin-segment { flex: 1; height: 6px; border-radius: 2px; background: #1D2530; transition: background 0.4s ease; }
.twin-detail-rows { display: flex; flex-direction: column; gap: 8px; border-top: 1px solid #1D2530; padding-top: 12px; }
.twin-detail-row { display: flex; justify-content: space-between; gap: 12px; font-size: 12.5px; width: 100%; background: none; border: none; padding: 4px 0; margin: 0; font-family: 'Inter', sans-serif; text-align: left; cursor: default; }
.twin-detail-row.tappable { cursor: pointer; }
.twin-detail-row.tappable:hover span:first-child { color: #E8EDF2; }
.twin-detail-row.tappable:focus-visible { outline: 2px solid #2DD4BF; outline-offset: 2px; border-radius: 4px; }
.twin-detail-row span:first-child { color: #6B7785; transition: color 0.15s ease; }
.twin-detail-row span:last-child { font-family: 'JetBrains Mono', monospace; color: #E8EDF2; text-align: right; }

.why-card { background: #12181F; border: 1px solid #1D2530; border-radius: 12px; padding: 18px; margin-bottom: 20px; }
.why-header { display: flex; justify-content: space-between; align-items: center; margin-bottom: 10px; }
.why-header-right { display: flex; align-items: center; gap: 8px; }
.why-title { font-family: 'JetBrains Mono', monospace; font-size: 11px; letter-spacing: 0.1em; color: #6B7785; }
.why-convergence-badge { font-family: 'JetBrains Mono', monospace; font-size: 11px; padding: 3px 9px; border-radius: 20px; letter-spacing: 0.02em; }
.why-convergence-low { color: #6B7785; background: rgba(107,119,133,0.12); }
.why-convergence-moderate { color: #F5A623; background: rgba(245,166,35,0.1); }
.why-convergence-high { color: #F2545B; background: rgba(242,84,91,0.1); }
.why-summary { font-size: 13px; color: #C4CCD6; line-height: 1.5; margin: 0 0 14px; }
.why-plain-summary { font-family: 'Space Grotesk', sans-serif; font-weight: 600; font-size: 15.5px; color: #E8EDF2; margin: 0 0 6px; }
.why-signals { display: flex; flex-direction: column; gap: 9px; margin-bottom: 12px; }
.why-signal-row { display: flex; align-items: center; gap: 8px; width: 100%; background: none; border: none; padding: 4px 2px; margin: 0; font: inherit; text-align: left; cursor: pointer; border-radius: 6px; transition: background 0.15s ease; }
.why-signal-row:hover { background: rgba(45,212,191,0.06); }
.why-signal-row:focus-visible { outline: 2px solid #2DD4BF; outline-offset: 1px; }
.why-signal-icon { color: #6B7785; display: flex; }
.why-signal-label { font-size: 12px; color: #9AA5B1; width: 100px; flex-shrink: 0; }
.why-bar-track { flex: 1; height: 6px; background: #1D2530; border-radius: 4px; overflow: hidden; }
.why-bar-fill { height: 100%; border-radius: 4px; transition: width 0.5s ease; }
.why-signal-z { font-family: 'JetBrains Mono', monospace; font-size: 12px; width: 44px; text-align: right; }
.why-signal-chevron { color: #3A4552; flex-shrink: 0; }
.why-footnote { font-size: 11px; color: #4B5563; line-height: 1.5; margin: 0; border-top: 1px solid #1D2530; padding-top: 10px; }

.why-explain-btn { width: 24px; height: 24px; border-radius: 50%; border: 1px solid rgba(45,212,191,0.4); background: rgba(45,212,191,0.06); color: #2DD4BF; display: flex; align-items: center; justify-content: center; cursor: pointer; position: relative; }
.why-explain-btn:hover { background: rgba(45,212,191,0.15); }
.why-explain-btn::after { content: ""; position: absolute; inset: -4px; border-radius: 50%; border: 1px solid rgba(45,212,191,0.35); animation: whyPing 2.4s ease-out infinite; pointer-events: none; }
@keyframes whyPing { 0% { transform: scale(0.8); opacity: 0.7; } 100% { transform: scale(1.7); opacity: 0; } }

.domain-card { background: #12181F; border: 1px solid #1D2530; border-radius: 12px; padding: 18px; margin-bottom: 20px; }
.domain-card-head { display: flex; justify-content: space-between; align-items: baseline; flex-wrap: wrap; gap: 4px; margin-bottom: 14px; }
.domain-card-head h3 { font-family: 'Space Grotesk', sans-serif; font-size: 14px; margin: 0; color: #E8EDF2; }
.domain-card-sub { font-family: 'JetBrains Mono', monospace; font-size: 10.5px; color: #6B7785; }

.discordance-banner { display: flex; gap: 10px; align-items: flex-start; background: rgba(245,166,35,0.08); border: 1px solid rgba(245,166,35,0.3); border-radius: 10px; padding: 12px 14px; margin-bottom: 16px; color: #F5A623; }
.discordance-title { font-family: 'Space Grotesk', sans-serif; font-weight: 600; font-size: 13px; margin-bottom: 3px; }
.discordance-body { font-size: 12.5px; color: #E0C98A; line-height: 1.5; }

.domain-rows { display: flex; flex-direction: column; gap: 16px; }
.domain-row { display: block; width: 100%; background: none; border: none; padding: 8px; margin: -8px; border-radius: 10px; font: inherit; color: inherit; text-align: left; cursor: pointer; transition: background 0.15s ease; }
.domain-row:hover { background: rgba(45,212,191,0.05); }
.domain-row:focus-visible { outline: 2px solid #2DD4BF; outline-offset: 2px; }
.domain-row-head { display: flex; justify-content: space-between; align-items: baseline; margin-bottom: 8px; }
.domain-row-label { font-family: 'Space Grotesk', sans-serif; font-weight: 600; font-size: 13px; color: #E8EDF2; }
.domain-row-sub { font-size: 11px; color: #6B7785; }
.domain-sparkline { display: flex; align-items: flex-end; gap: 4px; height: 40px; margin-bottom: 8px; }
.domain-bar { flex: 1; min-width: 6px; border-radius: 2px; transition: height 0.4s ease; }
.domain-row-foot { display: flex; justify-content: space-between; font-family: 'JetBrains Mono', monospace; font-size: 11.5px; color: #9AA5B1; }

.burst-overlay { position: fixed; inset: 0; display: flex; align-items: center; justify-content: center; pointer-events: none; z-index: 60; }
.burst-origin { position: relative; width: 4px; height: 4px; }
.burst-dot { position: absolute; top: 0; left: 0; width: 6px; height: 6px; border-radius: 50%; animation: burstOut 0.6s cubic-bezier(0.16,1,0.3,1) forwards; }
@keyframes burstOut { 0% { transform: translate(0,0) scale(1); opacity: 1; } 100% { transform: translate(var(--tx), var(--ty)) scale(0.2); opacity: 0; } }
.burst-ring { position: absolute; top: 50%; left: 50%; width: 10px; height: 10px; margin: -5px 0 0 -5px; border-radius: 50%; border: 1px solid #2DD4BF; animation: ringExpand 0.6s ease-out forwards; }
@keyframes ringExpand { 0% { width: 10px; height: 10px; margin: -5px 0 0 -5px; opacity: 0.9; } 100% { width: 260px; height: 260px; margin: -130px 0 0 -130px; opacity: 0; } }

.explainer-backdrop { position: fixed; inset: 0; background: rgba(6,9,12,0.72); backdrop-filter: blur(6px); display: flex; align-items: center; justify-content: center; z-index: 70; padding: 20px; animation: fadeIn 0.25s ease; }
@keyframes fadeIn { from { opacity: 0; } to { opacity: 1; } }
.explainer-card { width: 100%; max-width: 420px; max-height: 86vh; overflow-y: auto; background: #10151B; border: 1px solid #1D2530; border-radius: 16px; padding: 22px; animation: modalIn 0.35s cubic-bezier(0.16,1,0.3,1); box-shadow: 0 20px 60px rgba(0,0,0,0.5), 0 0 0 1px rgba(45,212,191,0.06); }
@keyframes modalIn { from { opacity: 0; transform: scale(0.92) translateY(8px); } to { opacity: 1; transform: scale(1) translateY(0); } }
.explainer-head { display: flex; justify-content: space-between; align-items: center; margin-bottom: 18px; }
.explainer-eyebrow { font-family: 'JetBrains Mono', monospace; font-size: 11px; letter-spacing: 0.08em; color: #2DD4BF; }
.explainer-close { background: transparent; border: 1px solid #1D2530; color: #9AA5B1; width: 28px; height: 28px; border-radius: 50%; display: flex; align-items: center; justify-content: center; cursor: pointer; flex-shrink: 0; }
.explainer-close:hover { border-color: #2DD4BF; color: #E8EDF2; }
.explainer-steps { display: flex; flex-direction: column; gap: 14px; margin-bottom: 20px; }
.explainer-step { display: flex; gap: 10px; opacity: 0; animation: stepIn 0.4s ease forwards; }
@keyframes stepIn { from { opacity: 0; transform: translateY(6px); } to { opacity: 1; transform: translateY(0); } }
.explainer-step-icon { color: #2DD4BF; flex-shrink: 0; margin-top: 2px; }
.explainer-step-title { font-family: 'Space Grotesk', sans-serif; font-weight: 600; font-size: 13px; margin-bottom: 2px; }
.explainer-step-body { font-size: 12.5px; color: #9AA5B1; line-height: 1.5; }
.explainer-footnote { font-size: 11px; color: #4B5563; line-height: 1.5; margin: 14px 0 0; border-top: 1px solid #1D2530; padding-top: 12px; }

.sandbox { background: #0A0E12; border: 1px solid #1D2530; border-radius: 10px; padding: 14px; }
.sandbox-label { font-family: 'JetBrains Mono', monospace; font-size: 10px; letter-spacing: 0.06em; color: #6B7785; margin-bottom: 8px; }
.sandbox-svg { width: 100%; height: auto; display: block; }
.zone { opacity: 0.5; }
.zone-teal { fill: rgba(45,212,191,0.08); }
.zone-amber { fill: rgba(245,166,35,0.07); }
.zone-red { fill: rgba(242,84,91,0.07); }
.bell-fill { fill: rgba(232,237,242,0.05); }
.bell-line { fill: none; stroke: #3A4552; stroke-width: 1.5; }
.sandbox-slider { width: 100%; margin-top: 4px; }
.sandbox-readout { display: flex; justify-content: space-between; align-items: baseline; margin-top: 8px; font-family: 'JetBrains Mono', monospace; font-size: 12px; flex-wrap: wrap; gap: 4px; }
.sandbox-note { color: #6B7785; font-family: 'Inter', sans-serif; font-size: 11.5px; }

.counterfactual-card { background: #12181F; border: 1px solid #1D2530; border-radius: 12px; padding: 18px; margin-bottom: 24px; }
.counterfactual-card h3 { font-family: 'Space Grotesk', sans-serif; font-size: 14px; margin: 0 0 6px; color: #E8EDF2; }
.cf-note { font-size: 12px; color: #9AA5B1; line-height: 1.5; margin: 0 0 10px; }
.cf-legend { display: flex; gap: 14px; flex-wrap: wrap; font-size: 11px; color: #9AA5B1; margin-top: 8px; }
.cf-legend span { display: flex; align-items: center; gap: 5px; }
.cf-legend i { width: 10px; height: 2px; display: inline-block; border-radius: 2px; }

.inspector-backdrop { position: fixed; inset: 0; background: rgba(6,9,12,0.68); backdrop-filter: blur(4px); display: flex; align-items: flex-end; justify-content: center; z-index: 80; animation: fadeIn 0.2s ease; }
.inspector-sheet { width: 100%; max-width: 480px; max-height: 88vh; overflow-y: auto; background: #10151B; border: 1px solid #1D2530; border-top-left-radius: 20px; border-top-right-radius: 20px; padding: 10px 22px calc(26px + env(safe-area-inset-bottom)); animation: sheetUp 0.32s cubic-bezier(0.16,1,0.3,1); box-shadow: 0 -12px 40px rgba(0,0,0,0.5); }
@keyframes sheetUp { from { transform: translateY(24px); opacity: 0; } to { transform: translateY(0); opacity: 1; } }
.inspector-handle { width: 36px; height: 4px; border-radius: 2px; background: #2A3440; margin: 8px auto 14px; }
.inspector-topbar { display: flex; justify-content: space-between; align-items: center; margin-bottom: 10px; min-height: 28px; }
.inspector-back { background: none; border: none; color: #6B7785; font-size: 12px; display: flex; align-items: center; gap: 2px; cursor: pointer; padding: 4px 0; }
.inspector-back:hover { color: #2DD4BF; }
.inspector-close { background: transparent; border: 1px solid #1D2530; color: #9AA5B1; width: 28px; height: 28px; border-radius: 50%; display: flex; align-items: center; justify-content: center; cursor: pointer; }
.inspector-close:hover { border-color: #2DD4BF; color: #E8EDF2; }
.inspector-title-row { display: flex; align-items: center; gap: 12px; margin-bottom: 14px; }
.inspector-icon { width: 36px; height: 36px; border-radius: 10px; border: 1px solid; display: flex; align-items: center; justify-content: center; flex-shrink: 0; }
.inspector-label { font-family: 'Space Grotesk', sans-serif; font-weight: 700; font-size: 17px; }
.inspector-subtitle { font-size: 11.5px; color: #6B7785; }
.inspector-value-row { display: flex; align-items: center; gap: 10px; margin-bottom: 12px; }
.inspector-value { font-family: 'JetBrains Mono', monospace; font-size: 26px; font-weight: 600; }
.inspector-band-badge { font-family: 'JetBrains Mono', monospace; font-size: 10.5px; padding: 3px 9px; border-radius: 20px; border: 1px solid; }
.inspector-what { font-size: 13.5px; color: #C4CCD6; line-height: 1.55; margin: 0 0 8px; }
.inspector-bandnote { font-size: 12.5px; color: #9AA5B1; line-height: 1.5; margin: 0 0 14px; }
.inspector-sparkline-wrap { margin: 12px 0 16px; }
.inspector-sparkline-label { font-family: 'JetBrains Mono', monospace; font-size: 10px; letter-spacing: 0.06em; color: #6B7785; margin-bottom: 4px; }
.inspector-day-list { display: flex; flex-direction: column; gap: 8px; margin: 8px 0 16px; }
.inspector-day-row { display: flex; align-items: center; gap: 10px; width: 100%; background: #12181F; border: 1px solid #1D2530; border-radius: 8px; padding: 10px 12px; cursor: pointer; font: inherit; color: inherit; text-align: left; transition: border-color 0.15s ease; }
.inspector-day-row:hover { border-color: #2DD4BF; }
.inspector-day-row-icon { display: flex; }
.inspector-day-row-label { flex: 1; font-size: 13px; color: #C4CCD6; }
.inspector-day-row-value { font-family: 'JetBrains Mono', monospace; font-size: 12.5px; color: #9AA5B1; }
.inspector-day-row-z { font-family: 'JetBrains Mono', monospace; font-size: 12.5px; width: 46px; text-align: right; }
.inspector-day-row-chevron { color: #3A4552; }
.inspector-footnote { font-size: 10.5px; color: #4B5563; border-top: 1px solid #1D2530; padding-top: 10px; margin: 4px 0 0; }

.next-step-card { display: flex; gap: 12px; align-items: flex-start; border: 1px solid; border-radius: 12px; padding: 16px 18px; margin-bottom: 20px; }
.next-step-steady { background: rgba(45,212,191,0.06); border-color: rgba(45,212,191,0.28); color: #2DD4BF; }
.next-step-caution { background: rgba(245,166,35,0.07); border-color: rgba(245,166,35,0.32); color: #F5A623; }
.next-step-alert { background: rgba(242,84,91,0.08); border-color: rgba(242,84,91,0.34); color: #F2545B; }
.next-step-icon { display: flex; flex-shrink: 0; margin-top: 2px; }
.next-step-content { min-width: 0; }
.next-step-eyebrow { font-family: 'JetBrains Mono', monospace; font-size: 10px; letter-spacing: 0.1em; margin-bottom: 5px; }
.next-step-content h3 { font-family: 'Space Grotesk', sans-serif; font-size: 16px; margin: 0 0 5px; color: #E8EDF2; }
.next-step-content p { font-size: 12.5px; line-height: 1.5; color: #C4CCD6; margin: 0; }
.next-step-action { margin-top: 8px !important; color: #9AA5B1 !important; }

.share-summary-card { background: #12181F; border: 1px solid #1D2530; border-radius: 12px; padding: 18px; margin-bottom: 20px; }
.share-summary-head { display: flex; align-items: flex-start; justify-content: space-between; gap: 12px; }
.share-summary-title { font-family: 'JetBrains Mono', monospace; font-size: 11px; letter-spacing: 0.1em; color: #2DD4BF; }
.share-summary-sub { font-size: 12.5px; color: #C4CCD6; line-height: 1.5; margin: 5px 0 0; }
.share-summary-icon { color: #2DD4BF; flex-shrink: 0; }
.share-summary-privacy { font-size: 11px; color: #6B7785; line-height: 1.5; border-top: 1px solid #1D2530; border-bottom: 1px solid #1D2530; padding: 10px 0; margin: 14px 0; }
.share-summary-actions { display: flex; gap: 8px; flex-wrap: wrap; }
.share-summary-actions .btn { font-size: 12.5px; }
.share-summary-status { display: flex; align-items: center; gap: 5px; font-size: 11.5px; line-height: 1.5; margin: 10px 0 0; }
.share-summary-status.success { color: #2DD4BF; }
.share-summary-status.error { color: #F5A623; }

.privacy-backdrop { position: fixed; inset: 0; z-index: 100; background: rgba(6,9,12,0.8); backdrop-filter: blur(6px); display: flex; align-items: center; justify-content: center; padding: 20px; animation: fadeIn 0.2s ease; }
.privacy-card { width: 100%; max-width: 440px; max-height: 88vh; overflow-y: auto; background: #10151B; border: 1px solid #2DD4BF; border-radius: 16px; padding: 22px; box-shadow: 0 20px 60px rgba(0,0,0,0.55), 0 0 0 1px rgba(45,212,191,0.08); animation: modalIn 0.3s cubic-bezier(0.16,1,0.3,1); }
.privacy-head { display: flex; align-items: center; justify-content: space-between; gap: 12px; }
.privacy-title-row { display: flex; align-items: center; gap: 8px; color: #2DD4BF; }
.privacy-title-row h2 { font-family: 'Space Grotesk', sans-serif; color: #E8EDF2; font-size: 18px; margin: 0; }
.privacy-close { background: transparent; border: 1px solid #1D2530; color: #9AA5B1; width: 28px; height: 28px; border-radius: 50%; display: flex; align-items: center; justify-content: center; cursor: pointer; }
.privacy-close:hover { border-color: #2DD4BF; color: #E8EDF2; }
.privacy-close:focus-visible, .btn-danger:focus-visible { outline: 2px solid #2DD4BF; outline-offset: 2px; }
.privacy-lede { font-size: 13.5px; line-height: 1.5; color: #C4CCD6; margin: 16px 0; }
.privacy-list { display: flex; flex-direction: column; gap: 12px; border-top: 1px solid #1D2530; border-bottom: 1px solid #1D2530; padding: 15px 0; }
.privacy-list div { display: flex; gap: 8px; align-items: flex-start; font-size: 12.5px; line-height: 1.45; color: #C4CCD6; }
.privacy-list svg { color: #2DD4BF; flex-shrink: 0; margin-top: 1px; }
.privacy-delete { padding-top: 16px; }
.btn-danger { background: transparent; border: 1px solid rgba(242,84,91,0.5); color: #F2545B; }
.btn-danger:hover { background: rgba(242,84,91,0.1); border-color: #F2545B; }
.privacy-confirm { background: rgba(242,84,91,0.06); border: 1px solid rgba(242,84,91,0.28); border-radius: 10px; padding: 12px; }
.privacy-confirm p { color: #E8B0B3; font-size: 12px; line-height: 1.5; margin: 0 0 10px; }
.privacy-confirm > div { display: flex; gap: 8px; flex-wrap: wrap; }
.privacy-confirm .btn { font-size: 12px; }
.privacy-footnote { font-size: 10.5px; color: #6B7785; line-height: 1.5; border-top: 1px solid #1D2530; padding-top: 12px; margin: 16px 0 0; }

.header-actions { display: flex; gap: 8px; margin-left: auto; flex-wrap: wrap; }
.header-toggle { display: flex; align-items: center; gap: 5px; background: transparent; border: 1px solid #1D2530; color: #6B7785; font-family: 'JetBrains Mono', monospace; font-size: 10.5px; padding: 6px 10px; border-radius: 20px; cursor: pointer; transition: all 0.15s ease; }
.header-toggle:hover { border-color: #2DD4BF; color: #E8EDF2; }
.header-toggle.active { border-color: #2DD4BF; color: #2DD4BF; background: rgba(45,212,191,0.06); }
.header-toggle:focus-visible { outline: 2px solid #2DD4BF; outline-offset: 2px; }

.photo-mode { filter: brightness(0.82) saturate(0.85); }
.photo-mode .ring-scan { display: none; }
.photo-mode .twin-pulse { animation: none; }
.photo-mode .why-explain-btn::after { animation: none; opacity: 0; }

.redflag-link { background: transparent; border: none; color: #6B7785; font-family: 'JetBrains Mono', monospace; font-size: 10.5px; text-decoration: underline; text-underline-offset: 2px; cursor: pointer; padding: 4px 2px; }
.redflag-link:hover { color: #F2545B; }

.redflag-backdrop { position: fixed; inset: 0; background: rgba(6,9,12,0.8); backdrop-filter: blur(6px); display: flex; align-items: center; justify-content: center; z-index: 95; padding: 20px; animation: fadeIn 0.2s ease; }
.redflag-card { position: relative; width: 100%; max-width: 440px; max-height: 88vh; overflow-y: auto; background: #10151B; border: 1px solid #F2545B; border-radius: 16px; padding: 24px; box-shadow: 0 20px 60px rgba(0,0,0,0.55), 0 0 0 1px rgba(242,84,91,0.08); animation: modalIn 0.3s cubic-bezier(0.16,1,0.3,1); }
.redflag-cancel { position: absolute; top: 14px; right: 14px; background: transparent; border: 1px solid #1D2530; color: #9AA5B1; width: 28px; height: 28px; border-radius: 50%; display: flex; align-items: center; justify-content: center; cursor: pointer; }
.redflag-cancel:focus-visible { outline: 2px solid #F2545B; outline-offset: 2px; }
.redflag-cancel:hover { border-color: #F2545B; color: #E8EDF2; }
.redflag-title { font-family: 'Space Grotesk', sans-serif; font-size: 19px; margin: 0 0 4px; padding-right: 30px; }
.redflag-sub { color: #9AA5B1; font-size: 13px; margin: 0 0 18px; }
.redflag-list { display: flex; flex-direction: column; gap: 8px; margin-bottom: 20px; }
.redflag-item { display: flex; align-items: center; gap: 10px; width: 100%; background: #12181F; border: 1px solid #1D2530; border-radius: 8px; padding: 11px 14px; font-size: 13.5px; color: #C4CCD6; text-align: left; cursor: pointer; transition: border-color 0.15s ease, background 0.15s ease; }
.redflag-item:hover { border-color: #F2545B; }
.redflag-item:focus-visible { outline: 2px solid #F2545B; outline-offset: 2px; }
.redflag-item.checked { border-color: #F2545B; background: rgba(242,84,91,0.08); color: #E8EDF2; }
.redflag-checkbox { width: 18px; height: 18px; flex-shrink: 0; border: 1.5px solid #4B5563; border-radius: 4px; display: flex; align-items: center; justify-content: center; font-size: 12px; color: #F2545B; }
.redflag-item.checked .redflag-checkbox { border-color: #F2545B; }

.redflag-alert { display: flex; flex-direction: column; align-items: center; text-align: center; gap: 10px; }
.redflag-alert h2 { font-family: 'Space Grotesk', sans-serif; font-size: 21px; margin: 6px 0 0; color: #F2545B; }
.redflag-alert p { font-size: 13.5px; color: #C4CCD6; line-height: 1.5; margin: 0; }
.redflag-alert-list { list-style: none; padding: 0; margin: 4px 0; display: flex; flex-direction: column; gap: 6px; width: 100%; }
.redflag-alert-list li { background: rgba(242,84,91,0.08); border: 1px solid rgba(242,84,91,0.3); border-radius: 8px; padding: 8px 12px; font-size: 13px; color: #E8B0B3; }
.redflag-alert-note { font-weight: 600; color: #E8EDF2 !important; }
.redflag-alert-footnote { font-size: 11.5px; color: #6B7785 !important; border-top: 1px solid #1D2530; padding-top: 12px; margin-top: 6px !important; }

.safety-log-card { background: rgba(242,84,91,0.05); border: 1px solid rgba(242,84,91,0.3); border-radius: 12px; padding: 16px 18px; margin-bottom: 20px; }
.safety-log-title { font-family: 'JetBrains Mono', monospace; font-size: 11px; letter-spacing: 0.1em; color: #F2545B; display: block; margin-bottom: 8px; }
.safety-log-row { display: flex; justify-content: space-between; font-size: 12.5px; color: #E8B0B3; padding: 3px 0; }
.safety-log-note { font-size: 11px; color: #6B7785; line-height: 1.5; margin: 8px 0 0; }

/* ---------- Header drawer (collapses on narrow screens) ---------- */
.header-top-row { display: flex; align-items: center; gap: 10px; width: 100%; }
.header-menu-btn { display: none; margin-left: auto; background: transparent; border: 1px solid #1D2530; color: #9AA5B1; width: 34px; height: 34px; border-radius: 8px; align-items: center; justify-content: center; cursor: pointer; }
.header-menu-btn:hover { border-color: #2DD4BF; color: #E8EDF2; }
.header-controls { display: flex; align-items: center; gap: 12px; flex-wrap: wrap; }

/* ---------- Mode picker (Express vs Full) ---------- */
.mode-picker { display: flex; flex-direction: column; gap: 10px; width: 100%; max-width: 320px; }
.mode-picker .btn { width: 100%; justify-content: center; }
.mode-duration { font-family: 'JetBrains Mono', monospace; font-size: 12px; opacity: 0.75; margin: 0 2px; }
.mode-picker-inline { max-width: none; margin-bottom: 8px; }

/* ---------- Resume banner ---------- */
.resume-banner-wrap { padding-top: 24px; padding-bottom: 0; }
.resume-banner { display: flex; align-items: center; justify-content: space-between; gap: 12px; flex-wrap: wrap; background: rgba(45,212,191,0.06); border: 1px solid rgba(45,212,191,0.3); border-radius: 10px; padding: 12px 16px; font-size: 13px; color: #C4CCD6; }

/* ---------- Session topbar (steps + pause) ---------- */
.session-topbar { display: flex; align-items: flex-start; justify-content: space-between; gap: 12px; flex-wrap: wrap; margin-bottom: 12px; }
.session-topbar .step-indicator { margin-bottom: 0; }
.session-meta { display: flex; align-items: center; gap: 10px; flex-wrap: wrap; }
.session-estimate { display: flex; align-items: center; gap: 4px; font-family: 'JetBrains Mono', monospace; font-size: 11px; color: #6B7785; }
.session-pause-btn { display: flex; align-items: center; gap: 4px; background: transparent; border: 1px solid #1D2530; color: #9AA5B1; font-family: 'Inter', sans-serif; font-size: 11.5px; padding: 5px 10px; border-radius: 20px; cursor: pointer; }
.session-pause-btn:hover { border-color: #2DD4BF; color: #E8EDF2; }

/* ---------- Condensed timeline scrubber (30+ days) ---------- */
.scrubber-range-track { position: relative; height: 28px; display: flex; align-items: center; cursor: pointer; touch-action: none; margin-bottom: 8px; }
.scrubber-range-track::before { content: ""; position: absolute; left: 0; right: 0; height: 4px; border-radius: 2px; background: #1D2530; }
.scrubber-range-fill { position: absolute; left: 0; height: 4px; border-radius: 2px; background: #2DD4BF; }
.scrubber-range-track:focus-visible { outline: 2px solid #2DD4BF; outline-offset: 4px; }
.scrubber-range-handle { position: absolute; width: 18px; height: 18px; border-radius: 50%; background: #10151B; border: 2px solid #2DD4BF; transform: translateX(-50%); box-shadow: 0 0 10px rgba(45,212,191,0.4); }
.scrubber-milestones { display: flex; justify-content: space-between; }
.scrubber-milestone { background: transparent; border: none; color: #6B7785; font-family: 'JetBrains Mono', monospace; font-size: 10.5px; cursor: pointer; padding: 4px 2px; }
.scrubber-milestone.active { font-weight: 700; }
.scrubber-milestone:hover { color: #E8EDF2; }
.scrubber-current { font-family: 'JetBrains Mono', monospace; font-size: 11px; color: #9AA5B1; margin: 8px 0 0; }

/* ---------- Mobile layout (<640px header, <480px dashboard stacking) ---------- */
@media (max-width: 640px) {
  .header-menu-btn { display: flex; }
  .brand-tag { display: none; }
  .header-controls { display: none; flex-direction: column; align-items: flex-start; width: 100%; margin-top: 14px; }
  .header-controls.open { display: flex; }
  .header-actions { margin-left: 0; width: 100%; }
  .header-toggle { width: 100%; justify-content: flex-start; }
  .privacy-card { padding: 18px; }
}

@media (max-width: 480px) {
  .dash-top { flex-direction: column; align-items: center; gap: 20px; }
  .ring-wrap { width: 152px; height: 152px; }
  .dash-metrics { width: 100%; min-width: 0; }
  .panel { padding: 28px 16px; }
  .session-topbar { flex-direction: column; align-items: stretch; }
  .session-meta { justify-content: space-between; }
  .mode-picker-inline { flex-direction: column; }
}

@media (prefers-reduced-motion: reduce) {
  .mirror-root *, .mirror-root *::before, .mirror-root *::after {
    animation-duration: 0.001ms !important;
    animation-iteration-count: 1 !important;
    transition-duration: 0.001ms !important;
    scroll-behavior: auto !important;
  }
  .ring-scan { display: none; }
}
`;
