# -*- coding: utf-8 -*-
# Optimized unified orchestrator generated from query_management + main_tiebreak + supplement_diversity

from __future__ import annotations

import copy
import hashlib
import json
import re
from collections import Counter
from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np


CJK_RE = re.compile(r"[\u4e00-\u9fff]")
LATIN_RE = re.compile(r"[A-Za-z0-9_]+")
CONTRAST_CUES = ["但", "不过", "然而", "另一方面", "相比", "反而", "而是", "but", "however", "instead"]

ROLE_MAIN = "main"
ROLE_SUPPLEMENT = "supplement"
ROLE_CHECK = "check"
ROLE_SUMMARY = "summary"

ACTION_SKIP = "skip"
ACTION_MUTE = "mute"

SUMMARY_REASON_ENOUGH = "enough_points_collected"
SUMMARY_REASON_REDUNDANCY = "high_redundancy"
SUMMARY_REASON_RESOLVED = "user_query_resolved"
SUMMARY_REASON_TOPIC_RETURN = "topic_return"
SUMMARY_REASON_TOPIC_END = "end_conversation"

CHECK_REASON_RELATION_VERIFY = "relation_verify"
CHECK_REASON_REDUNDANCY = "redundancy_verify"
CHECK_REASON_PRE_SUMMARY = "pre_summary_verify"

SKIP_REASON_LOW_RELEVANCE = "topic_low_relevance"
SKIP_REASON_REDUNDANCY = "high_redundancy"
SKIP_REASON_QUOTA_LIMIT = "quota_limit"

NEGATION_CUES = [
    "不建议", "不适合", "不是", "不能", "不会", "没", "没有", "无", "别", "避免", "反对",
    "no", "not", "never", "cannot", "can't", "won't", "avoid", "against",
]

CHECK_NAME_HINTS = ("主持", "检查", "审核", "裁判", "moderator", "checker", "review")
SUMMARY_NAME_HINTS = ("主持", "总结", "收束", "summar", "moderator")


def tokenize_mixed_text(text: str) -> List[str]:
    if not text:
        return []
    text = text.strip()
    lowered = text.lower()
    tokens: List[str] = []
    tokens.extend(LATIN_RE.findall(lowered))
    cjk_chars = [ch for ch in text if CJK_RE.match(ch)]
    tokens.extend(cjk_chars)
    tokens.extend(["".join(cjk_chars[i:i + 2]) for i in range(len(cjk_chars) - 1)])
    tokens.extend(["".join(cjk_chars[i:i + 3]) for i in range(len(cjk_chars) - 2)])
    return [tok for tok in tokens if not re.fullmatch(r"[a-z]", tok)]


class LightweightHashEmbedder:
    """零外部依赖的最小 embedding。"""

    def __init__(self, dim: int = 384) -> None:
        self.dim = dim

    def _stable_index(self, token: str) -> int:
        h = hashlib.md5(token.encode("utf-8")).hexdigest()
        return int(h, 16) % self.dim

    def _char_ngrams(self, text: str) -> List[str]:
        compact = re.sub(r"\s+", "", text.lower())
        grams: List[str] = []
        for n in (2, 3):
            for i in range(max(len(compact) - n + 1, 0)):
                grams.append(compact[i:i + n])
        return grams

    def encode(self, text: str) -> np.ndarray:
        vec = np.zeros(self.dim, dtype=np.float32)
        if not text:
            return vec
        features = tokenize_mixed_text(text) + self._char_ngrams(text)
        if not features:
            return vec
        for feat in features:
            vec[self._stable_index(feat)] += 1.0
        norm = float(np.linalg.norm(vec))
        if norm > 0:
            vec /= norm
        return vec


def cosine_similarity(vec_a: np.ndarray, vec_b: np.ndarray) -> float:
    if vec_a.size == 0 or vec_b.size == 0:
        return 0.0
    denom = float(np.linalg.norm(vec_a) * np.linalg.norm(vec_b))
    if denom <= 1e-12:
        return 0.0
    return float(np.dot(vec_a, vec_b) / denom)


@dataclass
class Agent:
    agent_id: str
    name: str
    status: str = "online"
    keywords: Optional[List[str]] = None
    description: str = ""
    persona: str = ""
    style: str = ""
    can_summarize: bool = False
    can_check: bool = False


@dataclass
class ScoreDetail:
    agent_id: str
    name: str
    relevance: float
    repeat_penalty: float
    final_score: float
    query_focus: float = 0.0
    topic_focus: float = 0.0


@dataclass
class TopicBundle:
    user_query: str
    context_query: str
    effective_query: str
    query_source: str
    interaction_mode: str
    response_style: str
    main_topic: str
    active_topics: List[str]
    topic_summary: str
    topic_action: str
    topic_transition: str
    allow_pre_summary: bool
    scene_mode: str
    done_points: List[str]
    resolved: bool
    previous_main_topic: str
    previous_active_topics: List[str]
    previous_topic_summary: str


class _BaseMinimalOrchestrator:
    """
    最小 MVP 版：
    1) relevance 只看当前轮上下文与主线
    2) 删除 novelty
    3) history_summary 只保留 done_points / resolved
    4) 冲突检测集中放到 check 层，借鉴 DDPE 的 relation 判断 + WHoW 的 moderator act
    5) topic_action 支持 maintain | return | end；return 时主持人先收束再切回上一个话题，end 时直接向用户告别
    """

    def _scene_mode(self, bundle: TopicBundle, payload: Dict[str, Any]) -> str:
        topic_state = payload.get("topic_state", {}) or {}
        return (topic_state.get("scene_mode", "") or "general_chat").strip()

    def _scene_bonus(self, agent: Agent, scene_mode: str) -> float:
        def _agent_key(self, agent: Agent) -> str:
            return (agent.agent_id or agent.name or "").strip().lower()

        def _contains_any(self, text: str, keywords: Sequence[str]) -> bool:
            lowered = (text or "").lower()
            return any(keyword.lower() in lowered for keyword in keywords)

        def _character_role_bonus(self, agent: Agent, bundle: "TopicBundle") -> float:
            key = self._agent_key(agent)
            text = " ".join([
                bundle.user_query or "",
                bundle.context_query or "",
                bundle.main_topic or "",
                " ".join(bundle.active_topics or []),
                bundle.topic_summary or "",
                bundle.scene_mode or "",
            ]).lower()

            emotion_like = self._contains_any(text, ["累", "疲惫", "不想做", "闹矛盾", "朋友", "联系", "关系", "难过",
                                                     "犹豫"])
            habit_like = self._contains_any(text, ["拖延", "刷手机", "注意力", "行动启动"])
            opinion_like = self._contains_any(text, ["努力", "天赋", "哪个更重要"])
            ai_work_like = self._contains_any(text, ["ai", "取代", "工作", "职业变化"])
            focus_like = self._contains_any(text, ["短视频", "专注", "静下心", "注意力切换"])

            bonus = 0.0
            if key == "sheldon":
                if emotion_like or bundle.scene_mode == "emotion_support":
                    bonus -= 0.065
                if habit_like:
                    bonus += 0.085
                if opinion_like:
                    bonus += 0.06
                if ai_work_like:
                    bonus += 0.11
                if focus_like:
                    bonus += 0.05
            elif key == "leonard":
                if emotion_like or bundle.scene_mode == "emotion_support":
                    bonus += 0.05
                if habit_like:
                    bonus += 0.055
                if opinion_like:
                    bonus += 0.04
                if ai_work_like:
                    bonus += 0.0
                if focus_like:
                    bonus += 0.06
            elif key == "penny":
                if emotion_like or bundle.scene_mode == "emotion_support":
                    bonus += 0.075
                if habit_like:
                    bonus -= 0.04
                if opinion_like:
                    bonus -= 0.01
                if ai_work_like:
                    bonus -= 0.03
                if focus_like:
                    bonus += 0.015

            return round(bonus, 4)
        text = " ".join([
            agent.name,
            agent.description,
            agent.persona,
            agent.style,
            " ".join(agent.keywords or []),
        ]).lower()

        if scene_mode == "emotion_support":
            if any(k in text for k in ["情绪", "共鸣", "真诚", "成熟", "总结", "控场", "稳重"]):
                return 0.045
            if any(k in text for k in ["舞台", "炸场", "灯光", "综艺效果"]):
                return -0.01

        if scene_mode == "celeb_work_topic":
            if any(k in text for k in ["舞台", "节奏", "作品", "开场", "编排", "审美"]):
                return 0.04

        if scene_mode == "promo_discussion":
            if any(k in text for k in ["采访", "互动", "控场", "综艺", "表达"]):
                return 0.04

        if scene_mode == "topic_return":
            if agent.can_summarize or agent.can_check:
                return 0.05

        return 0.0

    def _agent_key(self, agent: Agent) -> str:
        return (agent.agent_id or agent.name or "").strip().lower()

    def _contains_any(self, text: str, keywords: Sequence[str]) -> bool:
        lowered = (text or "").lower()
        return any(keyword.lower() in lowered for keyword in keywords)

    def _character_role_bonus(self, agent: Agent, bundle: "TopicBundle") -> float:
        key = self._agent_key(agent)
        text = " ".join([
            bundle.user_query or "",
            bundle.context_query or "",
            bundle.main_topic or "",
            " ".join(bundle.active_topics or []),
            bundle.topic_summary or "",
            bundle.scene_mode or "",
        ]).lower()

        emotion_like = self._contains_any(text,
                                          ["累", "疲惫", "不想做", "闹矛盾", "朋友", "联系", "关系", "难过", "犹豫"])
        habit_like = self._contains_any(text, ["拖延", "刷手机", "注意力", "行动启动"])
        opinion_like = self._contains_any(text, ["努力", "天赋", "哪个更重要"])
        ai_work_like = self._contains_any(text, ["ai", "取代", "工作", "职业变化"])
        focus_like = self._contains_any(text, ["短视频", "专注", "静下心", "注意力切换"])

        bonus = 0.0
        if key == "sheldon":
            if emotion_like or bundle.scene_mode == "emotion_support":
                bonus -= 0.065
            if habit_like:
                bonus += 0.085
            if opinion_like:
                bonus += 0.06
            if ai_work_like:
                bonus += 0.11
            if focus_like:
                bonus += 0.05
        elif key == "leonard":
            if emotion_like or bundle.scene_mode == "emotion_support":
                bonus += 0.05
            if habit_like:
                bonus += 0.055
            if opinion_like:
                bonus += 0.04
            if ai_work_like:
                bonus += 0.0
            if focus_like:
                bonus += 0.06
        elif key == "penny":
            if emotion_like or bundle.scene_mode == "emotion_support":
                bonus += 0.075
            if habit_like:
                bonus -= 0.04
            if opinion_like:
                bonus -= 0.01
            if ai_work_like:
                bonus -= 0.03
            if focus_like:
                bonus += 0.015

        return round(bonus, 4)

    def _main_scene_tiebreak_prior(self, agent: Agent, bundle: "TopicBundle") -> float:
        key = self._agent_key(agent)
        text = " ".join([
            bundle.effective_query or bundle.user_query or "",
            bundle.context_query or "",
            bundle.main_topic or "",
            " ".join(bundle.active_topics or []),
            bundle.topic_summary or "",
            bundle.scene_mode or "",
        ]).lower()

        emotion_like = self._contains_any(text, ["累", "疲惫", "不想做", "闹矛盾", "朋友", "联系", "关系", "难过", "犹豫"])
        habit_like = self._contains_any(text, ["拖延", "刷手机", "短视频停不下来", "行动启动", "注意力管理"])
        opinion_like = self._contains_any(text, ["努力", "天赋", "哪个更重要", "意义"])
        ai_like = self._contains_any(text, ["ai", "取代", "工作", "职业变化", "岗位"])
        focus_like = self._contains_any(text, ["短视频", "专注", "静下心", "注意力切换", "ai 工具"])

        if emotion_like or bundle.scene_mode == "emotion_support":
            priors = {"penny": 1.0, "leonard": 0.9, "sheldon": 0.25}
        elif habit_like:
            priors = {"sheldon": 1.0, "leonard": 0.9, "penny": 0.35}
        elif opinion_like:
            priors = {"sheldon": 1.0, "leonard": 0.95, "penny": 0.45}
        elif ai_like or focus_like:
            priors = {"sheldon": 1.0, "leonard": 0.85, "penny": 0.4}
        else:
            priors = {"leonard": 0.9, "sheldon": 0.85, "penny": 0.6}
        return float(priors.get(key, 0.5))

    def _supplement_functional_fit(self, candidate: Agent, main_agent: Optional[Agent], bundle: "TopicBundle") -> float:
        if main_agent is None:
            return 0.0

        main_key = self._agent_key(main_agent)
        cand_key = self._agent_key(candidate)
        text = " ".join([
            bundle.effective_query or bundle.user_query or "",
            bundle.context_query or "",
            bundle.main_topic or "",
            " ".join(bundle.active_topics or []),
            bundle.topic_summary or "",
            bundle.scene_mode or "",
        ]).lower()

        emotion_like = self._contains_any(text, ["累", "疲惫", "闹矛盾", "朋友", "联系", "关系", "难过", "犹豫"])
        habit_like = self._contains_any(text, ["拖延", "刷手机", "行动启动", "注意力管理"])
        opinion_like = self._contains_any(text, ["努力", "天赋", "意义"])
        ai_like = self._contains_any(text, ["ai", "取代", "工作", "职业变化"])
        focus_like = self._contains_any(text, ["短视频", "专注", "ai 工具"])

        fit = 0.0
        if main_key == "sheldon":
            if emotion_like:
                fit = {"leonard": 0.75, "penny": 1.0}.get(cand_key, 0.0)
            elif habit_like or ai_like or focus_like:
                fit = {"leonard": 1.0, "penny": 0.45}.get(cand_key, 0.0)
            elif opinion_like:
                fit = {"leonard": 0.85, "penny": 0.8}.get(cand_key, 0.0)
            else:
                fit = {"leonard": 0.9, "penny": 0.7}.get(cand_key, 0.0)
        elif main_key == "leonard":
            if emotion_like:
                fit = {"penny": 1.0, "sheldon": 0.45}.get(cand_key, 0.0)
            elif habit_like or ai_like or opinion_like or focus_like:
                fit = {"sheldon": 1.0, "penny": 0.7}.get(cand_key, 0.0)
            else:
                fit = {"penny": 0.85, "sheldon": 0.75}.get(cand_key, 0.0)
        elif main_key == "penny":
            if emotion_like:
                fit = {"leonard": 1.0, "sheldon": 0.35}.get(cand_key, 0.0)
            elif habit_like or ai_like or opinion_like or focus_like:
                fit = {"leonard": 0.8, "sheldon": 1.0}.get(cand_key, 0.0)
            else:
                fit = {"leonard": 1.0, "sheldon": 0.65}.get(cand_key, 0.0)
        return round(fit, 4)

    def __init__(self, embedder: Optional[LightweightHashEmbedder] = None) -> None:
        self.embedder = embedder or LightweightHashEmbedder(dim=384)

        self.min_main_relevance = 0.18
        self.min_main_score = 0.18
        self.min_supplement_relevance = 0.14
        self.min_supplement_score = 0.14

        self.medium_redundancy_threshold = 0.45
        self.high_redundancy_threshold = 0.52
        self.conflict_similarity_threshold = 0.22
        self.pre_summary_points_threshold = 3
        self.summary_points_threshold = 4

        self.repeat_penalty_value = 0.08
        self.tie_margin_main = 0.02
        self.tie_margin_supplement = 0.02

        # 近似同分冲突裁决阈值
        self.close_score_delta_main = 0.02
        self.close_score_delta_supplement = 0.02
        self.close_query_focus_delta = 0.015
        self.close_topic_focus_delta = 0.015
        self.close_diversity_delta = 0.05

        # 功能型 agent（check / summarize）默认不抢 main，
        # 只有普通内容型候选明显过弱，才允许它们回到 main 兜底。
        self.functional_main_fallback_floor = 0.14
        self.functional_main_fallback_delta = 0.05

    # =========================
    # 输入解析
    # =========================

    def _build_context_query(self, payload: Dict[str, Any]) -> str:
        explicit_context = (payload.get("context_query", "") or "").strip()
        if explicit_context:
            return explicit_context

        last_round_outputs = payload.get("last_round_outputs", []) or []
        context_lines: List[str] = []
        for item in last_round_outputs:
            speaker = item.get("agent_name") or item.get("name") or item.get("agent_id") or "某人"
            role = item.get("role", "") or ""
            text = (item.get("text", "") or "").strip()
            if not text:
                continue
            role_suffix = f"（{role}）" if role else ""
            context_lines.append(f"{speaker}{role_suffix}：{text}")
        if context_lines:
            return "\n".join(context_lines)

        return (payload.get("query", "") or "").strip()

    def _is_current_user_turn(self, payload: Dict[str, Any]) -> bool:
        explicit_flag = payload.get("user_current_turn")
        if isinstance(explicit_flag, bool):
            return explicit_flag

        explicit_flag = payload.get("has_user_query")
        if isinstance(explicit_flag, bool):
            return explicit_flag

        topic_state = payload.get("topic_state", {}) or {}
        if bool(topic_state.get("user_silent", False)) or bool(topic_state.get("inherit_context_query", False)):
            return False

        user_text = (payload.get("user_text", "") or "").strip()
        query = (payload.get("query", "") or "").strip()
        if user_text and query and user_text == query:
            return True

        if not query:
            return False

        continuation_cues = ["继续", "推进", "展开", "这一轮", "再说", "补充", "继续推进", "接着", "延续"]
        if len(query) <= 10 and any(cue in query for cue in continuation_cues):
            return False
        return True

    def _resolve_effective_query(self, payload: Dict[str, Any], context_query: str) -> Tuple[str, str]:
        user_query = (payload.get("query", "") or "").strip()
        if self._is_current_user_turn(payload) and user_query:
            return user_query, "user_query"

        inherited_context = (context_query or "").strip()
        if inherited_context:
            return inherited_context, "inherited_context_query"

        return user_query, "fallback_query"

    def _normalize_topic_action(self, action: str) -> str:
        action = (action or "").strip().lower()
        if action in {"return", "maintain", "end"}:
            return action
        if action in {"stay", "keep", ""}:
            return "maintain"
        if action in {"stop", "finish", "close", "bye"}:
            return "end"
        return "maintain"

    def _normalize_topic_transition(self, transition: str) -> str:
        transition = (transition or "").strip().lower()
        if transition in {"maintain", "shift", "return", "end"}:
            return transition
        if transition in {"new_topic", "switch", "topic_shift"}:
            return "shift"
        return "maintain"

    def _sanitize_history_summary(self, history_summary: Dict[str, Any]) -> Dict[str, Any]:
        if not isinstance(history_summary, dict):
            return {"done_points": [], "resolved": False}
        return {
            "done_points": list(history_summary.get("done_points", []) or []),
            "resolved": bool(history_summary.get("resolved", False)),
        }

    def _parse_topic_bundle(self, payload: Dict[str, Any]) -> TopicBundle:
        topic_state = payload.get("topic_state", {}) or {}
        history_summary = self._sanitize_history_summary(payload.get("history_summary", {}) or {})

        active_topics = topic_state.get("active_topic", []) or []
        if isinstance(active_topics, str):
            active_topics = [active_topics] if active_topics.strip() else []

        previous_active = topic_state.get("previous_active_topic", []) or []
        if isinstance(previous_active, str):
            previous_active = [previous_active] if previous_active.strip() else []

        user_query = (payload.get("query", "") or "").strip()
        context_query = self._build_context_query(payload)
        effective_query, query_source = self._resolve_effective_query(payload, context_query)
        interaction_mode = (payload.get("interaction_mode", "") or topic_state.get("interaction_mode", "") or "panel_chat").strip()
        response_style = (payload.get("response_style", "") or topic_state.get("response_style", "") or "groupchat_preferred").strip()

        return TopicBundle(
            user_query=user_query,
            context_query=context_query,
            effective_query=effective_query,
            query_source=query_source,
            interaction_mode=interaction_mode,
            response_style=response_style,
            main_topic=topic_state.get("main_topic", "") or "",
            active_topics=active_topics,
            topic_summary=topic_state.get("topic_summary", "") or "",
            topic_action=self._normalize_topic_action(topic_state.get("topic_action", "")),
            topic_transition=self._normalize_topic_transition(topic_state.get("topic_transition", "")),
            allow_pre_summary=bool(topic_state.get("allow_pre_summary", False)),
            scene_mode=(topic_state.get("scene_mode", "") or "general_chat").strip(),
            done_points=history_summary.get("done_points", []) or [],
            resolved=bool(topic_state.get("resolved", False) or history_summary.get("resolved", False)),
            previous_main_topic=(
                topic_state.get("previous_main_topic")
                or topic_state.get("return_to_topic")
                or topic_state.get("last_stable_topic")
                or topic_state.get("main_topic", "")
                or ""
            ),
            previous_active_topics=previous_active,
            previous_topic_summary=topic_state.get("previous_topic_summary", "") or "",
        )

    def _topic_text(self, bundle: TopicBundle) -> str:
        parts = [
            bundle.user_query,
            bundle.effective_query,
            bundle.context_query,
            bundle.interaction_mode,
            bundle.response_style,
            bundle.main_topic,
            " ".join(bundle.active_topics),
            bundle.topic_summary,
            bundle.topic_action,
            " ".join(bundle.done_points),
        ]
        return "\n".join(p for p in parts if p)

    def _parse_agents(self, agent_list: List[Dict[str, Any]]) -> List[Agent]:
        agents: List[Agent] = []
        for raw in agent_list:
            name = raw.get("name", "")
            agents.append(
                Agent(
                    agent_id=raw.get("agent_id", name),
                    name=name,
                    status=raw.get("status", "online"),
                    keywords=raw.get("keywords", []) or [],
                    description=raw.get("description", "") or "",
                    persona=raw.get("persona", "") or "",
                    style=raw.get("style", "") or "",
                    can_summarize=raw.get("can_summarize", False),
                    can_check=raw.get("can_check", False),
                )
            )
        return agents

    def _get_recent_speakers(self, last_round_outputs: List[Dict[str, Any]]) -> set[str]:
        return {item.get("agent_id") for item in last_round_outputs if item.get("agent_id")}

    def _collect_last_round_key_points(self, last_round_outputs: List[Dict[str, Any]]) -> List[str]:
        points: List[str] = []
        for item in last_round_outputs:
            for p in item.get("key_points", []) or []:
                if p:
                    points.append(p)
            if item.get("text") and not item.get("key_points"):
                points.append(item["text"])
        return points

    # =========================
    # 相似度工具
    # =========================

    def _encode(self, text: str) -> np.ndarray:
        return self.embedder.encode(text or "")

    def _sim(self, text_a: str, text_b: str) -> float:
        if not text_a or not text_b:
            return 0.0
        return round(cosine_similarity(self._encode(text_a), self._encode(text_b)), 4)

    def _avg_topk_sim(self, text: str, candidates: Sequence[str], k: int = 2) -> float:
        vals = [self._sim(text, c) for c in candidates if c]
        if not vals:
            return 0.0
        vals.sort(reverse=True)
        top = vals[: max(k, 1)]
        return round(sum(top) / len(top), 4)

    def _max_sim_to_list(self, text: str, candidates: Sequence[str]) -> float:
        vals = [self._sim(text, c) for c in candidates if c]
        return max(vals) if vals else 0.0

    def _topic_anchor(self, bundle: TopicBundle) -> str:
        return "\n".join([
            bundle.user_query,
            bundle.main_topic,
            " ".join(bundle.active_topics),
            bundle.topic_summary,
        ])

    def _topic_reference_text(self, bundle: TopicBundle) -> str:
        return "\n".join([
            bundle.previous_main_topic,
            " ".join(bundle.previous_active_topics),
            bundle.previous_topic_summary,
        ])

    def _lexical_overlap_ratio(self, text: str, reference: str) -> float:
        text_tokens = set(tokenize_mixed_text(text or ""))
        ref_tokens = set(tokenize_mixed_text(reference or ""))
        if not text_tokens or not ref_tokens:
            return 0.0
        return round(len(text_tokens & ref_tokens) / max(len(text_tokens), 1), 4)

    def _point_topic_relevance(self, point: str, bundle: TopicBundle) -> float:
        current_anchor = self._topic_anchor(bundle)
        current_sim = self._sim(point, current_anchor)
        current_lex = self._lexical_overlap_ratio(point, current_anchor)
        current_rel = max(current_sim, current_lex)

        if bundle.topic_transition != "shift":
            return round(current_rel, 4)

        previous_anchor = self._topic_reference_text(bundle)
        previous_sim = self._sim(point, previous_anchor)
        previous_lex = self._lexical_overlap_ratio(point, previous_anchor)
        previous_rel = max(previous_sim, previous_lex)

        if previous_rel > current_rel + 0.03:
            return 0.0
        return round(current_rel, 4)

    def _filter_points_for_current_topic(
        self,
        points: Sequence[str],
        bundle: TopicBundle,
        min_relevance: float = 0.18,
    ) -> List[str]:
        filtered: List[str] = []
        for point in points:
            point = (point or "").strip()
            if not point:
                continue
            if self._point_topic_relevance(point, bundle) >= min_relevance:
                filtered.append(point)
        return filtered

    # =========================
    # 相关度与得分
    # =========================

    def _agent_profile_text(self, agent: Agent) -> str:
        return " ".join(
            p for p in [
                agent.name,
                agent.description,
                agent.persona,
                agent.style,
                " ".join(agent.keywords or []),
            ] if p
        ).strip()

    def _agent_relevance(self, agent: Agent, bundle: TopicBundle) -> float:
        profile_text = self._agent_profile_text(agent)
        if not profile_text:
            return 0.0

        weak_query_cues = ["继续", "推进", "展开", "这一轮", "再说", "补充", "继续推进"]
        weak_user_query = bundle.query_source == "user_query" and bool(bundle.user_query) and (
            len(bundle.user_query.strip()) <= 10
            or any(cue in bundle.user_query for cue in weak_query_cues)
        )

        if bundle.query_source == "user_query" and not weak_user_query:
            weighted_parts: List[Tuple[str, float]] = [
                (bundle.effective_query, 0.60),
                (bundle.main_topic, 0.20),
                (" ".join(bundle.active_topics), 0.10),
                (bundle.topic_summary, 0.05),
                (bundle.context_query, 0.05),
            ]
        elif bundle.query_source == "inherited_context_query":
            weighted_parts = [
                (bundle.effective_query, 0.60),
                (bundle.main_topic, 0.20),
                (" ".join(bundle.active_topics), 0.10),
                (bundle.topic_summary, 0.05),
                (bundle.user_query, 0.05),
            ]
        else:
            weighted_parts = [
                (bundle.effective_query, 0.25),
                (bundle.main_topic, 0.25),
                (" ".join(bundle.active_topics), 0.15),
                (bundle.topic_summary, 0.15),
                (bundle.context_query, 0.20),
            ]

        profile_score = 0.0
        for text_part, weight in weighted_parts:
            if text_part:
                profile_score += weight * self._sim(profile_text, text_part)

        keyword_score = 0.0
        keywords = agent.keywords or []
        if keywords:
            keyword_text = " ".join(keywords)
            keyword_targets = [
                bundle.effective_query,
                bundle.main_topic,
                " ".join(bundle.active_topics),
                bundle.topic_summary,
            ]
            keyword_score = self._avg_topk_sim(keyword_text, keyword_targets, k=2)

        relevance = 0.80 * profile_score + 0.20 * keyword_score
        return round(min(max(relevance, 0.0), 1.0), 4)

    def _agent_query_focus(self, agent: Agent, bundle: TopicBundle) -> float:
        profile_text = self._agent_profile_text(agent)
        target = bundle.effective_query or bundle.user_query or bundle.main_topic or bundle.topic_summary
        if not profile_text or not target:
            return 0.0
        return round(self._sim(profile_text, target), 4)

    def _agent_topic_focus(self, agent: Agent, bundle: TopicBundle) -> float:
        profile_text = self._agent_profile_text(agent)
        targets = [bundle.main_topic, " ".join(bundle.active_topics), bundle.topic_summary]
        if not profile_text:
            return 0.0
        return round(self._avg_topk_sim(profile_text, [t for t in targets if t], k=2), 4)

    def _score_agents(
        self,
        agents: List[Agent],
        bundle: TopicBundle,
        last_round_outputs: List[Dict[str, Any]],
        payload: Optional[Dict[str, Any]] = None,
    ) -> List[ScoreDetail]:
        recent_speakers = self._get_recent_speakers(last_round_outputs)
        details: List[ScoreDetail] = []
        topic_state = (payload or {}).get("topic_state", {}) or {}
        scene_mode = (topic_state.get("scene_mode", "") or "general_chat").strip()

        for agent in agents:
            if agent.status != "online":
                details.append(
                    ScoreDetail(
                        agent_id=agent.agent_id,
                        name=agent.name,
                        relevance=0.0,
                        repeat_penalty=0.0,
                        final_score=0.0,
                        query_focus=0.0,
                        topic_focus=0.0,
                    )
                )
                continue

            relevance = self._agent_relevance(agent, bundle)
            query_focus = self._agent_query_focus(agent, bundle)
            topic_focus = self._agent_topic_focus(agent, bundle)
            repeat_penalty = self.repeat_penalty_value if agent.agent_id in recent_speakers else 0.0
            final_score = relevance + self._scene_bonus(agent, scene_mode)+ self._character_role_bonus(agent, bundle) - repeat_penalty

            details.append(
                ScoreDetail(
                    agent_id=agent.agent_id,
                    name=agent.name,
                    relevance=round(relevance, 4),
                    repeat_penalty=round(repeat_penalty, 4),
                    final_score=round(max(0.0, min(final_score, 1.0)), 4),
                    query_focus=round(query_focus, 4),
                    topic_focus=round(topic_focus, 4),
                )
            )

        details.sort(key=lambda x: (x.final_score, x.query_focus, x.topic_focus), reverse=True)
        return details

    def _score_bucket(self, score: float, margin: float) -> int:
        if margin <= 1e-9:
            return int(score * 1000)
        return int(round(score / margin))

    def _is_functional_agent(self, agent: Agent) -> bool:
        return bool(agent.can_check or agent.can_summarize)

    def _agent_profile_similarity(self, agent_a: Agent, agent_b: Agent) -> float:
        return round(self._sim(self._agent_profile_text(agent_a), self._agent_profile_text(agent_b)), 4)

    def _main_rank_key(self, score: ScoreDetail, order_idx: int) -> Tuple[float, ...]:
        return (
            self._score_bucket(score.final_score, self.tie_margin_main),
            score.final_score,
            score.query_focus,
            score.topic_focus,
            -score.repeat_penalty,
            -order_idx,
        )

    def _supplement_rank_key(
        self,
        score: ScoreDetail,
        order_idx: int,
        main_agent: Optional[Agent],
        current_agent: Agent,
        bundle: TopicBundle,
    ) -> Tuple[float, ...]:
        diversity_from_main = 0.0
        if main_agent is not None:
            diversity_from_main = round(1.0 - self._agent_profile_similarity(current_agent, main_agent), 4)
        functional_fit = self._supplement_functional_fit(current_agent, main_agent, bundle)
        return (
            self._score_bucket(score.final_score, self.tie_margin_supplement),
            score.final_score,
            functional_fit,
            diversity_from_main,
            score.topic_focus,
            -score.repeat_penalty,
            -order_idx,
        )

    def _diversity_from_main(self, agent: Agent, main_agent: Optional[Agent]) -> float:
        if main_agent is None:
            return 0.0
        return round(1.0 - self._agent_profile_similarity(agent, main_agent), 4)

    def _is_close_score(self, score_a: float, score_b: float, margin: float) -> bool:
        return abs(score_a - score_b) < margin

    def _resolve_main_close_conflict(
        self,
        ranked_candidates: Sequence[Agent],
        score_map: Dict[str, ScoreDetail],
        bundle: TopicBundle,
    ) -> Tuple[Optional[Agent], Dict[str, Any]]:
        if not ranked_candidates:
            return None, {"decision_reason": "no_candidate", "close_score_conflict": False}

        if len(ranked_candidates) == 1:
            only_agent = ranked_candidates[0]
            only_score = score_map[only_agent.agent_id]
            return only_agent, {
                "decision_reason": "single_candidate",
                "close_score_conflict": False,
                "winner": only_agent.agent_id,
                "winner_score": only_score.final_score,
            }

        cand_a, cand_b = ranked_candidates[0], ranked_candidates[1]
        score_a = score_map[cand_a.agent_id]
        score_b = score_map[cand_b.agent_id]
        scene_prior_a = self._main_scene_tiebreak_prior(cand_a, bundle)
        scene_prior_b = self._main_scene_tiebreak_prior(cand_b, bundle)

        info: Dict[str, Any] = {
            "close_score_conflict": False,
            "thresholds": {
                "close_score_delta_main": self.close_score_delta_main,
                "close_query_focus_delta": self.close_query_focus_delta,
                "close_topic_focus_delta": self.close_topic_focus_delta,
            },
            "top2_candidates": [
                {
                    "agent_id": cand_a.agent_id,
                    "name": cand_a.name,
                    "final_score": score_a.final_score,
                    "query_focus": score_a.query_focus,
                    "topic_focus": score_a.topic_focus,
                    "repeat_penalty": score_a.repeat_penalty,
                    "scene_prior": scene_prior_a,
                },
                {
                    "agent_id": cand_b.agent_id,
                    "name": cand_b.name,
                    "final_score": score_b.final_score,
                    "query_focus": score_b.query_focus,
                    "topic_focus": score_b.topic_focus,
                    "repeat_penalty": score_b.repeat_penalty,
                    "scene_prior": scene_prior_b,
                },
            ],
        }

        if not self._is_close_score(score_a.final_score, score_b.final_score, self.close_score_delta_main):
            winner = cand_a if score_a.final_score >= score_b.final_score else cand_b
            info["decision_reason"] = "higher_final_score"
            info["winner"] = winner.agent_id
            return winner, info

        info["close_score_conflict"] = True

        if abs(scene_prior_a - scene_prior_b) >= 0.08:
            winner = cand_a if scene_prior_a >= scene_prior_b else cand_b
            info["decision_reason"] = "close_score_then_scene_role_prior"
            info["winner"] = winner.agent_id
            return winner, info

        if abs(score_a.query_focus - score_b.query_focus) >= self.close_query_focus_delta:
            winner = cand_a if score_a.query_focus >= score_b.query_focus else cand_b
            info["decision_reason"] = "close_score_then_query_focus"
            info["winner"] = winner.agent_id
            return winner, info

        if abs(score_a.topic_focus - score_b.topic_focus) >= self.close_topic_focus_delta:
            winner = cand_a if score_a.topic_focus >= score_b.topic_focus else cand_b
            info["decision_reason"] = "close_score_then_topic_focus"
            info["winner"] = winner.agent_id
            return winner, info

        if abs(score_a.repeat_penalty - score_b.repeat_penalty) > 1e-9:
            winner = cand_a if score_a.repeat_penalty <= score_b.repeat_penalty else cand_b
            info["decision_reason"] = "close_score_then_less_recent"
            info["winner"] = winner.agent_id
            return winner, info

        winner = ranked_candidates[0]
        info["decision_reason"] = "close_score_then_agent_list_order"
        info["winner"] = winner.agent_id
        return winner, info

    def _resolve_supplement_close_conflict(
        self,
        ranked_candidates: Sequence[Agent],
        score_map: Dict[str, ScoreDetail],
        main_agent: Optional[Agent],
        bundle: TopicBundle,
    ) -> Tuple[Optional[Agent], Dict[str, Any]]:
        if not ranked_candidates:
            return None, {"decision_reason": "no_candidate", "close_score_conflict": False}

        if len(ranked_candidates) == 1:
            only_agent = ranked_candidates[0]
            only_score = score_map[only_agent.agent_id]
            return only_agent, {
                "decision_reason": "single_candidate",
                "close_score_conflict": False,
                "winner": only_agent.agent_id,
                "winner_score": only_score.final_score,
            }

        cand_a, cand_b = ranked_candidates[0], ranked_candidates[1]
        score_a = score_map[cand_a.agent_id]
        score_b = score_map[cand_b.agent_id]
        diversity_a = self._diversity_from_main(cand_a, main_agent)
        diversity_b = self._diversity_from_main(cand_b, main_agent)
        functional_fit_a = self._supplement_functional_fit(cand_a, main_agent, bundle)
        functional_fit_b = self._supplement_functional_fit(cand_b, main_agent, bundle)

        info: Dict[str, Any] = {
            "close_score_conflict": False,
            "thresholds": {
                "close_score_delta_supplement": self.close_score_delta_supplement,
                "close_diversity_delta": self.close_diversity_delta,
                "close_topic_focus_delta": self.close_topic_focus_delta,
            },
            "top2_candidates": [
                {
                    "agent_id": cand_a.agent_id,
                    "name": cand_a.name,
                    "final_score": score_a.final_score,
                    "topic_focus": score_a.topic_focus,
                    "diversity_from_main": diversity_a,
                    "functional_fit": functional_fit_a,
                    "repeat_penalty": score_a.repeat_penalty,
                },
                {
                    "agent_id": cand_b.agent_id,
                    "name": cand_b.name,
                    "final_score": score_b.final_score,
                    "topic_focus": score_b.topic_focus,
                    "diversity_from_main": diversity_b,
                    "functional_fit": functional_fit_b,
                    "repeat_penalty": score_b.repeat_penalty,
                },
            ],
        }

        if not self._is_close_score(score_a.final_score, score_b.final_score, self.close_score_delta_supplement):
            winner = cand_a if score_a.final_score >= score_b.final_score else cand_b
            info["decision_reason"] = "higher_final_score"
            info["winner"] = winner.agent_id
            return winner, info

        info["close_score_conflict"] = True

        if abs(functional_fit_a - functional_fit_b) >= 0.10:
            winner = cand_a if functional_fit_a >= functional_fit_b else cand_b
            info["decision_reason"] = "close_score_then_functional_fit"
            info["winner"] = winner.agent_id
            return winner, info

        if abs(diversity_a - diversity_b) >= self.close_diversity_delta:
            winner = cand_a if diversity_a >= diversity_b else cand_b
            info["decision_reason"] = "close_score_then_diversity_from_main"
            info["winner"] = winner.agent_id
            return winner, info

        if abs(score_a.topic_focus - score_b.topic_focus) >= self.close_topic_focus_delta:
            winner = cand_a if score_a.topic_focus >= score_b.topic_focus else cand_b
            info["decision_reason"] = "close_score_then_topic_focus"
            info["winner"] = winner.agent_id
            return winner, info

        if abs(score_a.repeat_penalty - score_b.repeat_penalty) > 1e-9:
            winner = cand_a if score_a.repeat_penalty <= score_b.repeat_penalty else cand_b
            info["decision_reason"] = "close_score_then_less_recent"
            info["winner"] = winner.agent_id
            return winner, info

        winner = ranked_candidates[0]
        info["decision_reason"] = "close_score_then_agent_list_order"
        info["winner"] = winner.agent_id
        return winner, info

    def _sorted_main_candidates(
        self,
        agents: List[Agent],
        score_map: Dict[str, ScoreDetail],
        strict_only: bool = True,
    ) -> List[Agent]:
        order_idx = {agent.agent_id: idx for idx, agent in enumerate(agents)}
        candidates: List[Agent] = []
        for agent in agents:
            score = score_map.get(agent.agent_id)
            if agent.status != "online" or score is None:
                continue
            if strict_only and (agent.can_check or agent.can_summarize):
                continue
            if score.relevance < self.min_main_relevance or score.final_score < self.min_main_score:
                continue
            candidates.append(agent)
        return sorted(
            candidates,
            key=lambda a: self._main_rank_key(score_map[a.agent_id], order_idx[a.agent_id]),
            reverse=True,
        )

    def _sorted_any_main_candidates(
        self,
        agents: List[Agent],
        score_map: Dict[str, ScoreDetail],
        strict_only: bool = True,
    ) -> List[Agent]:
        order_idx = {agent.agent_id: idx for idx, agent in enumerate(agents)}
        candidates: List[Agent] = []
        for agent in agents:
            score = score_map.get(agent.agent_id)
            if agent.status != "online" or score is None:
                continue
            if strict_only and (agent.can_check or agent.can_summarize):
                continue
            candidates.append(agent)
        return sorted(
            candidates,
            key=lambda a: self._main_rank_key(score_map[a.agent_id], order_idx[a.agent_id]),
            reverse=True,
        )

    def _sorted_supplement_candidates(
        self,
        agents: List[Agent],
        score_map: Dict[str, ScoreDetail],
        selected_agent_ids: Sequence[str],
        main_agent: Optional[Agent],
        bundle: TopicBundle,
    ) -> List[Agent]:
        order_idx = {agent.agent_id: idx for idx, agent in enumerate(agents)}
        blocked = set(selected_agent_ids)
        candidates: List[Agent] = []
        for agent in agents:
            score = score_map.get(agent.agent_id)
            if agent.status != "online" or score is None:
                continue
            if agent.agent_id in blocked:
                continue
            if agent.can_check or agent.can_summarize:
                continue
            if score.relevance < self.min_supplement_relevance or score.final_score < self.min_supplement_score:
                continue
            candidates.append(agent)
        return sorted(
            candidates,
            key=lambda a: self._supplement_rank_key(score_map[a.agent_id], order_idx[a.agent_id], main_agent, a, bundle),
            reverse=True,
        )

    def _pick_dynamic_supplement_fallback(
        self,
        agents: List[Agent],
        score_map: Dict[str, ScoreDetail],
        selected_agent_ids: Sequence[str],
        main_agent: Optional[Agent],
        bundle: TopicBundle,
    ) -> Optional[Agent]:
        """动态三人轮次的兜底补充位。

        正常 supplement 会排除 can_check/can_summarize 的功能型角色。
        但在 check/summary 触发时，如果只剩功能型角色或分数略低角色，
        为了形成 main + supplement + check/summary 的三人结构，这里允许选择一个未被选中的在线角色做补充。
        """
        order_idx = {agent.agent_id: idx for idx, agent in enumerate(agents)}
        selected = set(selected_agent_ids)

        def rank_key(agent: Agent) -> Tuple[float, float, float, float]:
            score = score_map.get(agent.agent_id)
            if score is None:
                return (0.0, 0.0, 0.0, 0.0)
            non_functional_bonus = 1.0 if not (agent.can_check or agent.can_summarize) else 0.0
            return (
                non_functional_bonus,
                self._supplement_rank_key(score, order_idx.get(agent.agent_id, 999), main_agent, agent, bundle)[0],
                score.final_score,
                score.topic_focus,
            )

        candidates = [
            agent for agent in agents
            if agent.status == "online" and agent.agent_id not in selected and score_map.get(agent.agent_id) is not None
        ]
        if not candidates:
            return None
        return sorted(candidates, key=rank_key, reverse=True)[0]

    def _ranking_trace(
        self,
        ranked_agents: Sequence[Agent],
        score_map: Dict[str, ScoreDetail],
        role: str,
        main_agent: Optional[Agent] = None,
    ) -> List[Dict[str, Any]]:
        order_idx = {agent.agent_id: idx for idx, agent in enumerate(ranked_agents)}
        trace: List[Dict[str, Any]] = []
        for agent in ranked_agents:
            score = score_map.get(agent.agent_id)
            if score is None:
                continue
            item = {
                "agent_id": agent.agent_id,
                "name": agent.name,
                "role_candidate": role,
                "final_score": score.final_score,
                "relevance": score.relevance,
                "query_focus": score.query_focus,
                "topic_focus": score.topic_focus,
                "repeat_penalty": score.repeat_penalty,
                "can_check": agent.can_check,
                "can_summarize": agent.can_summarize,
                "rank_position": order_idx.get(agent.agent_id, 0) + 1,
            }
            if role == ROLE_SUPPLEMENT and main_agent is not None:
                item["diversity_from_main"] = round(1.0 - self._agent_profile_similarity(agent, main_agent), 4)
            trace.append(item)
        return trace

    # =========================
    # check 层：DDPE 风格 relation + WHoW 风格 moderator act
    # =========================

    def _negation_flag(self, text: str) -> bool:
        lowered = (text or "").lower()
        return any(cue in lowered for cue in NEGATION_CUES)

    def _has_contrast_cue(self, text: str) -> bool:
        lowered = (text or "").lower()
        return any(cue in lowered for cue in CONTRAST_CUES)

    def _best_topic_match(self, text: str, active_topics: Sequence[str]) -> Tuple[Optional[str], float]:
        if not text or not active_topics:
            return None, 0.0
        scores = [(topic, self._sim(text, topic)) for topic in active_topics if topic]
        if not scores:
            return None, 0.0
        topic, score = max(scores, key=lambda x: x[1])
        return topic, round(score, 4)

    def _relation_explanation(
        self,
        relation: str,
        topic_a: Optional[str],
        topic_b: Optional[str],
        text_a: str,
        text_b: str,
    ) -> str:
        if relation == "topic_shift":
            return f"两条发言分别落在『{topic_a or '话题A'}』和『{topic_b or '话题B'}』，属于子话题分裂。"
        if relation == "correction":
            return "两条发言围绕同一子话题展开，但极性相反，更像直接纠正或反对。"
        if relation == "contrast":
            return "两条发言讨论同一方向，但切入点不同，像对比而不是直接互斥。"
        if relation == "supplement":
            return "两条发言在同一子话题上相近，更像补充或顺承。"
        short_a = text_a[:24]
        short_b = text_b[:24]
        return f"『{short_a}』与『{short_b}』之间的关系需要进一步核实。"

    def _moderator_act(self, relation: str) -> str:
        if relation == "topic_shift":
            return "instruction"
        if relation == "correction":
            return "confronting"
        if relation == "contrast":
            return "probing"
        return "interpretation"

    def _relation_context_flag(self, bundle: TopicBundle) -> bool:
        text = " ".join([
            bundle.user_query or "",
            bundle.context_query or "",
            bundle.topic_summary or "",
            " ".join(bundle.active_topics or []),
        ])
        relation_cues = ["分歧", "核实", "contrast", "correction", "topic_shift", "关系核实", "反对", "纠正", "不同路线"]
        return any(cue in text for cue in relation_cues)

    def _relation_label(
        self,
        pair_sim: float,
        same_topic: bool,
        negation_flip: bool,
        contrast_cue: bool,
        topic_split: bool,
        relation_context: bool = False,
    ) -> Optional[str]:
        if topic_split and relation_context and (contrast_cue or negation_flip or pair_sim >= 0.08):
            return "contrast"
        if topic_split:
            return "topic_shift"
        if (same_topic or relation_context) and pair_sim >= self.conflict_similarity_threshold and negation_flip:
            return "correction"
        if (same_topic or relation_context) and pair_sim >= 0.10 and (contrast_cue or negation_flip or relation_context):
            return "contrast"
        if same_topic and pair_sim >= 0.14 and not negation_flip:
            return "supplement"
        return None

    def _detect_check_relations(
        self,
        bundle: TopicBundle,
        last_round_outputs: List[Dict[str, Any]],
    ) -> Dict[str, Any]:
        if len(last_round_outputs) < 2:
            return {
                "need_check": False,
                "pair_relations": [],
                "relation_counter": {},
                "highest_risk": "low",
            }

        topic_counter: Counter[str] = Counter()
        relation_context = self._relation_context_flag(bundle)
        enriched: List[Dict[str, Any]] = []
        for item in last_round_outputs:
            combined_text = " ".join([
                item.get("text", "") or "",
                " ".join(item.get("key_points", []) or []),
            ]).strip()
            top_topic, top_score = self._best_topic_match(combined_text, bundle.active_topics)
            lexical_hit = self._lexical_overlap_ratio(combined_text, " ".join(bundle.active_topics))
            if top_topic and max(top_score, lexical_hit) >= 0.12:
                topic_counter[top_topic] += 1
            enriched.append(
                {
                    "agent_id": item.get("agent_id"),
                    "text": combined_text,
                    "top_topic": top_topic,
                    "top_topic_score": max(top_score, lexical_hit),
                    "negation": self._negation_flag(combined_text),
                    "contrast_cue": self._has_contrast_cue(combined_text),
                }
            )

        pair_relations: List[Dict[str, Any]] = []
        relation_counter: Counter[str] = Counter()
        highest_risk = "low"

        for i in range(len(enriched)):
            for j in range(i + 1, len(enriched)):
                a = enriched[i]
                b = enriched[j]
                pair_sim = self._sim(a["text"], b["text"])
                same_topic = bool(a["top_topic"] and a["top_topic"] == b["top_topic"])
                topic_split = bool(
                    a["top_topic"]
                    and b["top_topic"]
                    and a["top_topic"] != b["top_topic"]
                    and a["top_topic_score"] >= 0.14
                    and b["top_topic_score"] >= 0.14
                )
                relation = self._relation_label(
                    pair_sim=pair_sim,
                    same_topic=same_topic,
                    negation_flip=a["negation"] != b["negation"],
                    contrast_cue=a["contrast_cue"] or b["contrast_cue"],
                    topic_split=topic_split,
                    relation_context=relation_context,
                )
                if relation is None:
                    continue

                if relation == "correction":
                    risk = "high"
                elif relation in {"contrast", "topic_shift"}:
                    risk = "medium"
                else:
                    risk = "low"

                if risk == "high":
                    highest_risk = "high"
                elif risk == "medium" and highest_risk == "low":
                    highest_risk = "medium"

                relation_counter[relation] += 1
                pair_relations.append(
                    {
                        "agent_a": a["agent_id"],
                        "agent_b": b["agent_id"],
                        "pair_similarity": pair_sim,
                        "relation": relation,
                        "risk": risk,
                        "topic_a": a["top_topic"],
                        "topic_b": b["top_topic"],
                        "explanation": self._relation_explanation(
                            relation=relation,
                            topic_a=a["top_topic"],
                            topic_b=b["top_topic"],
                            text_a=a["text"],
                            text_b=b["text"],
                        ),
                        "moderator_act": self._moderator_act(relation),
                    }
                )

        need_check = any(rel["risk"] in {"medium", "high"} for rel in pair_relations)
        return {
            "need_check": need_check,
            "pair_relations": pair_relations,
            "relation_counter": dict(relation_counter),
            "topic_counter": dict(topic_counter),
            "highest_risk": highest_risk,
        }

    # =========================
    # 冗余与收束
    # =========================

    def _redundancy_ratio(
        self,
        bundle: TopicBundle,
        history_summary: Dict[str, Any],
        last_round_outputs: List[Dict[str, Any]],
    ) -> float:
        done_points = self._filter_points_for_current_topic(history_summary.get("done_points", []) or [], bundle, min_relevance=0.18)
        last_points = self._filter_points_for_current_topic(self._collect_last_round_key_points(last_round_outputs), bundle, min_relevance=0.18)

        if not last_points or not done_points:
            return 0.0

        overlaps = [self._max_sim_to_list(point, done_points) for point in last_points if point]
        if not overlaps:
            return 0.0
        return round(sum(overlaps) / len(overlaps), 4)

    def _coverage_state(
        self,
        bundle: TopicBundle,
        history_summary: Dict[str, Any],
        last_round_outputs: List[Dict[str, Any]],
    ) -> Dict[str, Any]:
        done_points = self._filter_points_for_current_topic(history_summary.get("done_points", []) or [], bundle, min_relevance=0.10)
        last_points = self._filter_points_for_current_topic(self._collect_last_round_key_points(last_round_outputs), bundle, min_relevance=0.10)

        total_points = len(done_points) + len(last_points)
        return {
            "total_points": total_points,
            "current_topic_done_points": done_points,
            "current_topic_last_points": last_points,
            "enough_points_collected": total_points >= self.summary_points_threshold,
            "pre_summary_ready": bundle.allow_pre_summary and total_points >= self.pre_summary_points_threshold,
            "allow_pre_summary": bundle.allow_pre_summary,
            "user_query_resolved": bundle.resolved,
        }

    def _check_trigger_reason(
        self,
        relation_info: Dict[str, Any],
        coverage_state: Dict[str, Any],
        redundancy_ratio: float,
    ) -> Tuple[bool, Optional[str]]:
        if relation_info["need_check"]:
            return True, CHECK_REASON_RELATION_VERIFY
        if self.medium_redundancy_threshold <= redundancy_ratio < self.high_redundancy_threshold:
            return True, CHECK_REASON_REDUNDANCY
        if coverage_state["pre_summary_ready"] and not coverage_state["user_query_resolved"]:
            return True, CHECK_REASON_PRE_SUMMARY
        return False, None

    def _summary_trigger_reason(
        self,
        coverage_state: Dict[str, Any],
        redundancy_ratio: float,
    ) -> Tuple[bool, Optional[str]]:
        reason: Optional[str] = None
        if redundancy_ratio >= self.high_redundancy_threshold:
            reason = SUMMARY_REASON_REDUNDANCY
        elif coverage_state["user_query_resolved"]:
            reason = SUMMARY_REASON_RESOLVED
        return reason is not None, reason

    # =========================
    # 角色挑选
    # =========================

    def _pick_summary_agent(self, agents: List[Agent], selected_agent_ids: List[str]) -> Optional[Agent]:
        # 优先使用显式 summary 角色；如果没有功能标签，也允许未被选中的在线角色临时承担 summary。
        # 这样在动态配额=3 的轮次里，不会因为 persona 卡缺少 can_summarize 而丢掉第三个 summary 位。
        for agent in agents:
            if agent.status == "online" and agent.can_summarize and agent.agent_id not in selected_agent_ids:
                return agent
        for agent in agents:
            if agent.status == "online" and agent.agent_id not in selected_agent_ids and any(k in agent.name.lower() for k in SUMMARY_NAME_HINTS):
                return agent
        for agent in agents:
            if agent.status == "online" and agent.agent_id not in selected_agent_ids:
                return agent
        return None

    def _pick_check_agent(self, agents: List[Agent], selected_agent_ids: List[str]) -> Optional[Agent]:
        # 优先使用显式 check 角色；如果没有功能标签，也允许未被选中的在线角色临时承担 check。
        # 这保证触发 check 时可以形成 main + supplement + check 的三人动态轮次。
        for agent in agents:
            if agent.status == "online" and agent.can_check and agent.agent_id not in selected_agent_ids:
                return agent
        for agent in agents:
            if agent.status == "online" and agent.agent_id not in selected_agent_ids and any(k in agent.name.lower() for k in CHECK_NAME_HINTS):
                return agent
        for agent in agents:
            if agent.status == "online" and agent.can_summarize and agent.agent_id not in selected_agent_ids:
                return agent
        for agent in agents:
            if agent.status == "online" and agent.agent_id not in selected_agent_ids:
                return agent
        return None

    def _return_target_text(self, bundle: TopicBundle) -> str:
        return bundle.previous_main_topic or bundle.main_topic or "上一个稳定话题"

    def _next_topic_state_after_return(self, bundle: TopicBundle) -> Dict[str, Any]:
        return {
            "main_topic": self._return_target_text(bundle),
            "active_topic": bundle.previous_active_topics or bundle.active_topics,
            "topic_summary": bundle.previous_topic_summary or bundle.topic_summary,
            "topic_action": "maintain",
        }

    def _next_topic_state_after_end(self, bundle: TopicBundle) -> Dict[str, Any]:
        return {
            "main_topic": bundle.main_topic,
            "active_topic": bundle.active_topics,
            "topic_summary": bundle.topic_summary,
            "topic_action": "end",
            "resolved": True,
            "session_status": "closed",
        }

    def _next_topic_state_after_maintain(self, bundle: TopicBundle) -> Dict[str, Any]:
        return {
            "main_topic": bundle.main_topic,
            "active_topic": bundle.active_topics,
            "topic_summary": bundle.topic_summary,
            "topic_action": "maintain",
            "topic_transition": "maintain",
            "scene_mode": bundle.scene_mode,
            "previous_main_topic": bundle.previous_main_topic,
            "previous_active_topic": bundle.previous_active_topics,
            "previous_topic_summary": bundle.previous_topic_summary,
        }

    def _instruction_for_role(
        self,
        role: str,
        agent: Agent,
        payload: Dict[str, Any],
        check_reason: Optional[str],
        summary_reason: Optional[str],
        relation_info: Optional[Dict[str, Any]] = None,
        bundle: Optional[TopicBundle] = None,
    ) -> str:
        query = payload.get("query", "") or ""
        topic_state = payload.get("topic_state", {}) or {}

        if role == ROLE_MAIN:
            return (
                f"{agent.name} 围绕『{query}』给出主答，优先回应主话题『{topic_state.get('main_topic', '')}』，"
                "只输出 1~2 个最关键观点，不展开无关支线。"
            )

        if role == ROLE_SUPPLEMENT:
            if bundle is not None and bundle.response_style == "user_direct_preferred":
                return (
                    f"{agent.name} 作为第二视角直接回应用户，补 1 个和主答不同的新判断、共情或建议，"
                    "不要先夸前一位，也不要重复主答原话。"
                )
            if bundle is not None and bundle.interaction_mode == "parallel_user_reply":
                return (
                    f"{agent.name} 独立直接回应用户，不需要承接其他人，"
                    "给出你自己的判断或建议，和别人的句式保持明显不同。"
                )
            return f"{agent.name} 只补充 1 个主答未覆盖的新点，避免重复上一轮说过的内容。"

        if role == ROLE_CHECK:
            if check_reason == CHECK_REASON_RELATION_VERIFY:
                relation_hint = ""
                pair_relations = (relation_info or {}).get("pair_relations", [])[:2]
                if pair_relations:
                    parts = [
                        f"{item['agent_a']} vs {item['agent_b']} = {item['relation']}（{item['moderator_act']}）"
                        for item in pair_relations
                    ]
                    relation_hint = "；".join(parts)
                return (
                    f"{agent.name} 负责冲突核实：先按 DDPE 风格判断前文关系属于 supplement / contrast / correction / topic_shift 中哪一类，"
                    f"再给出一句 explanation；随后按 WHoW 风格选择更合适的主持动作（probing / confronting / interpretation / instruction）。"
                    f"{(' 当前候选关系：' + relation_hint) if relation_hint else ''}"
                )
            if check_reason == CHECK_REASON_REDUNDANCY:
                return f"{agent.name} 负责检查重复内容，标出 keep / drop / merge 的观点。"
            return f"{agent.name} 负责检查当前覆盖度：已回答什么、还缺什么、是否已可进入总结。"

        if role == ROLE_SUMMARY:
            if summary_reason == SUMMARY_REASON_TOPIC_END:
                return (
                    f"{agent.name} 用 1~2 句自然、礼貌地向用户告别，明确这轮对话到这里结束。"
                    "不要继续分析，不要开启新话题，不要再展开建议。"
                )
            if summary_reason == SUMMARY_REASON_TOPIC_RETURN:
                target_text = self._return_target_text(bundle or TopicBundle("", "", "", "fallback_query", "panel_chat", "groupchat_preferred", "", [], "", "maintain", "maintain", False, "general_chat", [], False, "", [], ""))
                return (
                    f"{agent.name} 先指出当前发言已经偏题，再用 2~3 句把大家拉回『{target_text}』，"
                    "并给出一个继续往下聊的切入点，不要结束整个对话。"
                )
            if summary_reason == SUMMARY_REASON_REDUNDANCY:
                return f"{agent.name} 负责压缩重复内容，只保留最有价值的结论。"
            if summary_reason == SUMMARY_REASON_RESOLVED:
                return f"{agent.name} 负责总结最终答案，并明确当前话题可以暂时收束。"
            return f"{agent.name} 负责阶段总结：提炼已经达成的关键结论，并指出下一步继续聊什么。"

        return f"{agent.name} 发言。"

    def _address_display_names(self, agent_ids: Sequence[str], agent_map: Dict[str, Agent]) -> List[str]:
        names: List[str] = []
        for agent_id in agent_ids:
            if agent_id == "user":
                names.append("用户")
            elif agent_id == "all":
                names.append("全体")
            else:
                agent = agent_map.get(agent_id)
                names.append(agent.name if agent else agent_id)
        return names


    def _split_text_sentences(self, text: str) -> List[str]:
        raw = re.split(r"[。！？!?；;\n]+", text or "")
        parts = [item.strip() for item in raw if item and item.strip()]
        return parts

    def _target_sentence_excerpt(self, text: str, max_len: int = 42) -> str:
        parts = self._split_text_sentences(text)
        snippet = parts[0] if parts else (text or "").strip()
        if len(snippet) > max_len:
            snippet = snippet[: max_len - 1] + "…"
        return snippet

    def _latest_output_by_agent(
        self,
        last_round_outputs: Sequence[Dict[str, Any]],
        agent_id: str,
    ) -> Optional[Dict[str, Any]]:
        for item in reversed(list(last_round_outputs or [])):
            if item.get("agent_id") == agent_id:
                return item
        return None

    def _target_from_user(self, payload: Dict[str, Any], bundle: TopicBundle, note: str) -> Dict[str, Any]:
        text = (
            (payload.get("user_text", "") or "").strip()
            or (payload.get("query", "") or "").strip()
            or bundle.effective_query
            or bundle.user_query
        )
        return {
            "type": "user_query",
            "agent_id": "user",
            "agent_name": "用户",
            "role": "user",
            "step_id": None,
            "text": text,
            "sentence": self._target_sentence_excerpt(text),
            "note": note,
        }

    def _target_from_last_output(
        self,
        agent_id: str,
        payload: Dict[str, Any],
        agent_map: Dict[str, Agent],
        note: str,
    ) -> Optional[Dict[str, Any]]:
        item = self._latest_output_by_agent(payload.get("last_round_outputs", []) or [], agent_id)
        if not item:
            return None
        agent = agent_map.get(agent_id)
        text = (item.get("text", "") or "").strip()
        return {
            "type": "last_round_output",
            "agent_id": agent_id,
            "agent_name": (agent.name if agent else item.get("agent_name") or item.get("name") or agent_id),
            "role": item.get("role", "") or "unknown",
            "step_id": None,
            "text": text,
            "sentence": self._target_sentence_excerpt(text),
            "note": note,
        }

    def _target_from_planned_step(
        self,
        target_agent_id: str,
        target_role: str,
        speaker_order: Sequence[str],
        agent_map: Dict[str, Agent],
        note: str,
    ) -> Dict[str, Any]:
        target_step_id: Optional[int] = None
        if target_agent_id in speaker_order:
            target_step_id = list(speaker_order).index(target_agent_id) + 1
        target_agent = agent_map.get(target_agent_id)
        target_name = target_agent.name if target_agent else target_agent_id
        role_label = target_role or "unknown"
        return {
            "type": "current_round_step",
            "agent_id": target_agent_id,
            "agent_name": target_name,
            "role": role_label,
            "step_id": target_step_id,
            "text": None,
            "sentence": f"接 {target_name}（{role_label}）这一步的核心句子继续说",
            "note": note,
        }

    def _target_from_thread(
        self,
        payload: Dict[str, Any],
        note: str,
    ) -> Dict[str, Any]:
        last_round_outputs = payload.get("last_round_outputs", []) or []
        pieces: List[str] = []
        for item in last_round_outputs[-2:]:
            text = (item.get("text", "") or "").strip()
            if text:
                pieces.append(text)
        merged = "\n".join(pieces)
        return {
            "type": "thread_state",
            "agent_id": "all",
            "agent_name": "全体",
            "role": "thread",
            "step_id": None,
            "text": merged,
            "sentence": self._target_sentence_excerpt(merged) if merged else "",
            "note": note,
        }

    def _build_step_target_spec(
        self,
        role: str,
        agent_id: str,
        speaker_order: Sequence[str],
        agent_map: Dict[str, Agent],
        payload: Dict[str, Any],
        address_to: Sequence[str],
        relation_info: Optional[Dict[str, Any]] = None,
        summary_reason: Optional[str] = None,
        bundle: Optional[TopicBundle] = None,
    ) -> Dict[str, Any]:
        bundle = bundle or TopicBundle("", "", "", "fallback_query", "panel_chat", "groupchat_preferred", "", [], "", "maintain", "maintain", False, "general_chat", [], False, "", [], "")
        address_to = list(address_to or [])
        primary_target = address_to[0] if address_to else "all"
        main_agent_id = speaker_order[0] if speaker_order else None

        if role == ROLE_MAIN:
            return self._target_from_user(payload, bundle, "主答直接回应用户当前输入。")

        if role == ROLE_SUPPLEMENT:
            if primary_target == "user":
                return self._target_from_user(payload, bundle, "这一步直接补充用户当前问题。")
            if primary_target and primary_target not in {"all", agent_id}:
                return self._target_from_planned_step(
                    target_agent_id=primary_target,
                    target_role=ROLE_MAIN if primary_target == main_agent_id else "previous_step",
                    speaker_order=speaker_order,
                    agent_map=agent_map,
                    note="补充位默认承接上一位核心观点，再补 1 个新点。",
                )
            return self._target_from_user(payload, bundle, "补充位回到用户问题本身。")

        if role == ROLE_CHECK:
            pair_relations = (relation_info or {}).get("pair_relations", []) or []
            if pair_relations:
                first_pair = pair_relations[0]
                preferred_agent_id = first_pair.get("agent_a") or first_pair.get("agent_b")
                target = self._target_from_last_output(
                    agent_id=preferred_agent_id,
                    payload=payload,
                    agent_map=agent_map,
                    note=first_pair.get("explanation", "") or "检查位优先核实上一轮存在关系风险的发言。",
                )
                if target is not None:
                    return target
            if primary_target not in {"all", "user"}:
                target = self._target_from_last_output(
                    agent_id=primary_target,
                    payload=payload,
                    agent_map=agent_map,
                    note="检查位优先核实目标发言人的上一轮内容。",
                )
                if target is not None:
                    return target
            return self._target_from_thread(payload, "检查位面向当前线程做关系核实。")

        if role == ROLE_SUMMARY:
            if summary_reason == SUMMARY_REASON_TOPIC_END:
                return self._target_from_user(payload, bundle, "结束场景下，总结位直接对用户做礼貌收尾。")
            if summary_reason == SUMMARY_REASON_TOPIC_RETURN:
                return self._target_from_user(payload, bundle, "回拉场景下，总结位先回应用户当前拉回需求，再把话题收回主线。")
            if primary_target == "user":
                return self._target_from_user(payload, bundle, "总结位直接面向用户收束。")
            return self._target_from_thread(payload, "总结位默认对当前线程进行阶段收束。")

        return self._target_from_thread(payload, "默认针对当前线程发言。")

    def _build_step_address_spec(
        self,
        role: str,
        agent_id: str,
        speaker_order: Sequence[str],
        agent_map: Dict[str, Agent],
        relation_info: Optional[Dict[str, Any]] = None,
        summary_reason: Optional[str] = None,
        bundle: Optional[TopicBundle] = None,
    ) -> Dict[str, Any]:
        previous_speakers = [x for x in speaker_order if x != agent_id]
        main_agent_id = speaker_order[0] if speaker_order else None

        if role == ROLE_MAIN:
            address_to = ["user"]
            note = "主答优先直接回应用户。"
        elif role == ROLE_SUPPLEMENT:
            emotional_like = False
            if bundle is not None:
                text_for_scene = " ".join([
                    bundle.user_query or "",
                    bundle.context_query or "",
                    bundle.main_topic or "",
                    bundle.topic_summary or "",
                    " ".join(bundle.active_topics or []),
                ])
                if any(cue in text_for_scene for cue in ["喜欢", "心动", "难过", "纠结", "不知道怎么办", "情感"]):
                    emotional_like = True

            if bundle is not None and bundle.interaction_mode == "parallel_user_reply":
                address_to = ["user"]
                note = "并列直答模式下，每个人都直接对用户说话，不需要承接主答。"
            elif bundle is not None and bundle.response_style == "user_direct_preferred":
                address_to = ["user"]
                note = "用户直答模式下，补充者也直接回应用户，给出不同于主答的第二视角。"
            elif emotional_like:
                address_to = ["user"]
                note = "情感场景下，补充者继续对用户说话，不只接主答。"
            else:
                address_to = [main_agent_id] if main_agent_id and main_agent_id != agent_id else ["user"]
                note = "补充者优先接主答继续说。"
        elif role == ROLE_CHECK:
            pair_relations = (relation_info or {}).get("pair_relations", [])
            conflict_targets: List[str] = []
            for item in pair_relations[:2]:
                for one_id in (item.get("agent_a"), item.get("agent_b")):
                    if one_id and one_id != agent_id and one_id not in conflict_targets:
                        conflict_targets.append(one_id)
            address_to = conflict_targets or previous_speakers or ["all"]
            note = "检查者优先对存在关系风险的发言人说。"
        elif role == ROLE_SUMMARY:
            if summary_reason == SUMMARY_REASON_TOPIC_END:
                address_to = ["user"]
                note = "结束场景下，总结者直接对用户礼貌告别。"
            elif summary_reason in {SUMMARY_REASON_TOPIC_RETURN, SUMMARY_REASON_RESOLVED}:
                address_to = ["all", "user"]
                if summary_reason == SUMMARY_REASON_TOPIC_RETURN:
                    target_text = self._return_target_text(bundle or TopicBundle("", "", "", "fallback_query", "panel_chat", "groupchat_preferred", "", [], "", "maintain", "maintain", False, "general_chat", [], False, "", [], ""))
                    note = f"总结者需要面向全体收束，并把话题拉回『{target_text}』。"
                else:
                    note = "总结者面向全体和用户做收束。"
            else:
                address_to = ["all"]
                note = "总结者面向全体做阶段收束。"
        else:
            address_to = ["all"]
            note = "默认面向全体发言。"

        return {
            "address_to": address_to,
            "address_to_names": self._address_display_names(address_to, agent_map),
            "address_note": note,
        }

    def _build_skip_mute(
        self,
        agents: List[Agent],
        selected_agent_ids: List[str],
        score_map: Dict[str, ScoreDetail],
        recent_speakers: set[str],
    ) -> List[Dict[str, str]]:
        skip_mute: List[Dict[str, str]] = []
        for agent in agents:
            if agent.agent_id in selected_agent_ids:
                continue

            score = score_map.get(agent.agent_id)
            if agent.status == "muted":
                skip_mute.append({"agent_id": agent.agent_id, "action": ACTION_MUTE, "reason": SKIP_REASON_QUOTA_LIMIT})
                continue

            if agent.status != "online":
                skip_mute.append({"agent_id": agent.agent_id, "action": ACTION_SKIP, "reason": SKIP_REASON_QUOTA_LIMIT})
                continue

            low_relevance_floor = max(self.min_supplement_relevance + 0.04, 0.18)
            if score is None or score.relevance < low_relevance_floor:
                reason = SKIP_REASON_LOW_RELEVANCE
            elif agent.agent_id in recent_speakers:
                reason = SKIP_REASON_REDUNDANCY
            else:
                reason = SKIP_REASON_QUOTA_LIMIT

            skip_mute.append({"agent_id": agent.agent_id, "action": ACTION_SKIP, "reason": reason})
        return skip_mute

    def _direct_summary_return_plan(
        self,
        agents: List[Agent],
        payload: Dict[str, Any],
        bundle: TopicBundle,
    ) -> Dict[str, Any]:
        summary_agent = self._pick_summary_agent(agents, selected_agent_ids=[]) or self._pick_check_agent(agents, selected_agent_ids=[])
        if summary_agent is None:
            online_agents = [agent for agent in agents if agent.status == "online"]
            if not online_agents:
                return self._empty_plan()
            summary_agent = online_agents[0]

        speaker_order = [summary_agent.agent_id]
        role_assignment = [{"agent_id": summary_agent.agent_id, "role": ROLE_SUMMARY}]
        agent_map = {agent.agent_id: agent for agent in agents}
        step_address = self._build_step_address_spec(
            role=ROLE_SUMMARY,
            agent_id=summary_agent.agent_id,
            speaker_order=speaker_order,
            agent_map=agent_map,
            relation_info=None,
            summary_reason=SUMMARY_REASON_TOPIC_RETURN,
            bundle=bundle,
        )
        step_target = self._build_step_target_spec(
            role=ROLE_SUMMARY,
            agent_id=summary_agent.agent_id,
            speaker_order=speaker_order,
            agent_map=agent_map,
            payload=payload,
            address_to=step_address.get("address_to", []),
            relation_info=None,
            summary_reason=SUMMARY_REASON_TOPIC_RETURN,
            bundle=bundle,
        )
        execution_steps = [
            {
                "step_id": 1,
                "agent_id": summary_agent.agent_id,
                "role": ROLE_SUMMARY,
                "instruction": self._instruction_for_role(
                    role=ROLE_SUMMARY,
                    agent=summary_agent,
                    payload=payload,
                    check_reason=None,
                    summary_reason=SUMMARY_REASON_TOPIC_RETURN,
                    relation_info=None,
                    bundle=bundle,
                ),
                **step_address,
                "target": step_target,
            }
        ]

        skip_mute = self._build_skip_mute(agents, speaker_order, {}, set())
        next_topic_state = self._next_topic_state_after_return(bundle)

        return {
            "quota": {"max_speakers": 1, "per_agent_max_turn": 1},
            "role_assignment": role_assignment,
            "speaker_order": speaker_order,
            "skip_mute": skip_mute,
            "check_trigger": {"triggered": False, "reason": None},
            "summary_trigger": {"triggered": True, "reason": SUMMARY_REASON_TOPIC_RETURN},
            "final_plan": {
                "selected_agents": speaker_order,
                "execution_steps": execution_steps,
                "next_topic_state": next_topic_state,
                "planner_meta": {
                    "topic_action": bundle.topic_action,
                    "forced_summary": True,
                    "summary_reason": SUMMARY_REASON_TOPIC_RETURN,
                    "check_triggered": False,
                },
            },
            "ranking": {
                "main": [],
                "supplement": [],
                "decision": {"mode": "force_return_summary", "selected_summary_agent": summary_agent.agent_id},
            },
            "diagnostics": {
                "topic_text": self._topic_text(bundle),
                "topic_action": bundle.topic_action,
                "direct_return_to_topic": True,
                "return_target_topic": next_topic_state["main_topic"],
                "step_targets": [step.get("target", {}) for step in execution_steps],
                "score_details": [],
            },
        }

    def _direct_end_plan(
        self,
        agents: List[Agent],
        payload: Dict[str, Any],
        bundle: TopicBundle,
    ) -> Dict[str, Any]:
        summary_agent = self._pick_summary_agent(agents, selected_agent_ids=[]) or self._pick_check_agent(agents, selected_agent_ids=[])
        if summary_agent is None:
            online_agents = [agent for agent in agents if agent.status == "online"]
            if not online_agents:
                return self._empty_plan()
            summary_agent = online_agents[0]

        speaker_order = [summary_agent.agent_id]
        role_assignment = [{"agent_id": summary_agent.agent_id, "role": ROLE_SUMMARY}]
        agent_map = {agent.agent_id: agent for agent in agents}
        step_address = self._build_step_address_spec(
            role=ROLE_SUMMARY,
            agent_id=summary_agent.agent_id,
            speaker_order=speaker_order,
            agent_map=agent_map,
            relation_info=None,
            summary_reason=SUMMARY_REASON_TOPIC_END,
            bundle=bundle,
        )
        step_target = self._build_step_target_spec(
            role=ROLE_SUMMARY,
            agent_id=summary_agent.agent_id,
            speaker_order=speaker_order,
            agent_map=agent_map,
            payload=payload,
            address_to=step_address.get("address_to", []),
            relation_info=None,
            summary_reason=SUMMARY_REASON_TOPIC_END,
            bundle=bundle,
        )
        execution_steps = [
            {
                "step_id": 1,
                "agent_id": summary_agent.agent_id,
                "role": ROLE_SUMMARY,
                "instruction": self._instruction_for_role(
                    role=ROLE_SUMMARY,
                    agent=summary_agent,
                    payload=payload,
                    check_reason=None,
                    summary_reason=SUMMARY_REASON_TOPIC_END,
                    relation_info=None,
                    bundle=bundle,
                ),
                **step_address,
                "target": step_target,
            }
        ]

        skip_mute = self._build_skip_mute(agents, speaker_order, {}, set())
        next_topic_state = self._next_topic_state_after_end(bundle)

        return {
            "quota": {"max_speakers": 1, "per_agent_max_turn": 1},
            "role_assignment": role_assignment,
            "speaker_order": speaker_order,
            "skip_mute": skip_mute,
            "check_trigger": {"triggered": False, "reason": None},
            "summary_trigger": {"triggered": True, "reason": SUMMARY_REASON_TOPIC_END},
            "final_plan": {
                "selected_agents": speaker_order,
                "execution_steps": execution_steps,
                "next_topic_state": next_topic_state,
                "planner_meta": {
                    "topic_action": bundle.topic_action,
                    "forced_summary": True,
                    "summary_reason": SUMMARY_REASON_TOPIC_END,
                    "check_triggered": False,
                },
            },
            "ranking": {
                "main": [],
                "supplement": [],
                "decision": {"mode": "force_end_summary", "selected_summary_agent": summary_agent.agent_id},
            },
            "diagnostics": {
                "topic_text": self._topic_text(bundle),
                "topic_action": bundle.topic_action,
                "direct_end_conversation": True,
                "step_targets": [step.get("target", {}) for step in execution_steps],
                "score_details": [],
            },
        }

    def _empty_plan(self) -> Dict[str, Any]:
        return {
            "quota": {"max_speakers": 0, "per_agent_max_turn": 0},
            "role_assignment": [],
            "speaker_order": [],
            "skip_mute": [],
            "check_trigger": {"triggered": False, "reason": None},
            "summary_trigger": {"triggered": False, "reason": None},
            "final_plan": {"selected_agents": [], "execution_steps": []},
            "diagnostics": {},
        }

    # =========================
    # 主入口
    # =========================

    def plan(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        agents = self._parse_agents(payload.get("agent_list", []))
        if not agents:
            return self._empty_plan()

        history_summary = payload.get("history_summary", {}) or {}
        last_round_outputs = payload.get("last_round_outputs", []) or []
        bundle = self._parse_topic_bundle(payload)

        online_agents = [a for a in agents if a.status == "online"]
        if not online_agents:
            result = self._empty_plan()
            result["skip_mute"] = [
                {
                    "agent_id": agent.agent_id,
                    "action": ACTION_MUTE if agent.status == "muted" else ACTION_SKIP,
                    "reason": SKIP_REASON_QUOTA_LIMIT,
                }
                for agent in agents
            ]
            return result

        if bundle.topic_action == "return":
            return self._direct_summary_return_plan(agents=agents, payload=payload, bundle=bundle)

        if bundle.topic_action == "end":
            return self._direct_end_plan(agents=agents, payload=payload, bundle=bundle)

        redundancy_ratio = self._redundancy_ratio(bundle, history_summary, last_round_outputs)
        relation_info = self._detect_check_relations(bundle, last_round_outputs)
        coverage_state = self._coverage_state(bundle, history_summary, last_round_outputs)

        summary_triggered, summary_reason = self._summary_trigger_reason(
            coverage_state=coverage_state,
            redundancy_ratio=redundancy_ratio,
        )
        check_triggered, check_reason = (False, None)
        if not summary_triggered:
            check_triggered, check_reason = self._check_trigger_reason(
                relation_info=relation_info,
                coverage_state=coverage_state,
                redundancy_ratio=redundancy_ratio,
            )

        max_speakers = min(3 if (summary_triggered or check_triggered) else 2, len(online_agents))
        scores = self._score_agents(online_agents, bundle, last_round_outputs, payload=payload)
        score_map = {s.agent_id: s for s in scores}
        recent_speakers = self._get_recent_speakers(last_round_outputs)
        agent_map = {a.agent_id: a for a in agents}

        main_agent: Optional[Agent] = None
        supplements: List[Agent] = []
        check_agent: Optional[Agent] = None
        summary_agent: Optional[Agent] = None

        # 主答优先从普通内容型 agent 中选
        main_candidates = self._sorted_main_candidates(agents, score_map, strict_only=True)
        if not main_candidates:
            main_candidates = self._sorted_any_main_candidates(agents, score_map, strict_only=True)

        # 功能型 agent 默认不参与 main。
        # 只有普通内容型候选明显过弱，才允许 check / summary 型 agent 回到 main 兜底。
        fallback_main_floor = self.functional_main_fallback_floor
        fallback_main_delta = self.functional_main_fallback_delta

        best_regular_main_score = 0.0
        if main_candidates:
            best_regular_main_score = score_map[main_candidates[0].agent_id].final_score

        relaxed_main_candidates = self._sorted_any_main_candidates(agents, score_map, strict_only=False)
        best_relaxed_main_score = 0.0
        best_relaxed_is_functional = False
        if relaxed_main_candidates:
            best_relaxed_main_score = score_map[relaxed_main_candidates[0].agent_id].final_score
            best_relaxed_is_functional = self._is_functional_agent(relaxed_main_candidates[0])

        should_relax_main = False
        if not main_candidates and relaxed_main_candidates and best_relaxed_is_functional:
            should_relax_main = True
        elif relaxed_main_candidates and best_relaxed_is_functional:
            should_relax_main = (
                best_regular_main_score < fallback_main_floor
                and (best_relaxed_main_score - best_regular_main_score) >= fallback_main_delta
            )

        if should_relax_main and relaxed_main_candidates:
            main_candidates = relaxed_main_candidates

        main_conflict_resolution: Dict[str, Any] = {"decision_reason": "no_candidate", "close_score_conflict": False}
        if main_candidates:
            main_agent, main_conflict_resolution = self._resolve_main_close_conflict(main_candidates, score_map, bundle)

        selected_agent_ids: List[str] = []
        if main_agent:
            selected_agent_ids.append(main_agent.agent_id)

        reserved_for_check = 1 if check_triggered else 0
        reserved_for_summary = 1 if summary_triggered else 0
        remaining_slots = max(max_speakers - len(selected_agent_ids) - reserved_for_check - reserved_for_summary, 0)

        supplement_candidates = self._sorted_supplement_candidates(
            agents=agents,
            score_map=score_map,
            selected_agent_ids=selected_agent_ids,
            main_agent=main_agent,
            bundle=bundle,
        )
        supplement_resolution_steps: List[Dict[str, Any]] = []
        remaining_supplement_candidates = list(supplement_candidates)
        while remaining_slots > 0 and remaining_supplement_candidates:
            chosen_supplement, supplement_resolution = self._resolve_supplement_close_conflict(
                remaining_supplement_candidates,
                score_map=score_map,
                main_agent=main_agent,
                bundle=bundle,
            )
            if chosen_supplement is None:
                break
            supplements.append(chosen_supplement)
            supplement_resolution_steps.append(supplement_resolution)
            selected_agent_ids.append(chosen_supplement.agent_id)
            remaining_slots -= 1
            remaining_supplement_candidates = [
                agent for agent in remaining_supplement_candidates if agent.agent_id != chosen_supplement.agent_id
            ]

        if check_triggered:
            check_agent = self._pick_check_agent(agents, selected_agent_ids)
            if check_agent is not None:
                selected_agent_ids.append(check_agent.agent_id)

        if summary_triggered:
            summary_agent = self._pick_summary_agent(agents, selected_agent_ids)
            if summary_agent is not None:
                selected_agent_ids.append(summary_agent.agent_id)

        # 动态配额：普通轮次仍然是 2 人；但只要触发 check 或 summary，
        # 尽量补齐 main + supplement + check/summary 的三人结构。
        # 如果常规 supplement 因功能标签或阈值被过滤掉，这里用兜底补充位补上第三人。
        if (check_triggered or summary_triggered) and max_speakers >= 3 and len(selected_agent_ids) < max_speakers:
            fallback_supplement = self._pick_dynamic_supplement_fallback(
                agents=agents,
                score_map=score_map,
                selected_agent_ids=selected_agent_ids,
                main_agent=main_agent,
                bundle=bundle,
            )
            if fallback_supplement is not None:
                supplements.append(fallback_supplement)
                selected_agent_ids.append(fallback_supplement.agent_id)

        role_assignment: List[Dict[str, str]] = []
        speaker_order: List[str] = []

        if main_agent is not None:
            role_assignment.append({"agent_id": main_agent.agent_id, "role": ROLE_MAIN})
            speaker_order.append(main_agent.agent_id)

        for agent in supplements:
            role_assignment.append({"agent_id": agent.agent_id, "role": ROLE_SUPPLEMENT})
            speaker_order.append(agent.agent_id)

        if check_agent is not None:
            role_assignment.append({"agent_id": check_agent.agent_id, "role": ROLE_CHECK})
            speaker_order.append(check_agent.agent_id)

        if summary_agent is not None:
            role_assignment.append({"agent_id": summary_agent.agent_id, "role": ROLE_SUMMARY})
            speaker_order.append(summary_agent.agent_id)

        skip_mute = self._build_skip_mute(
            agents=agents,
            selected_agent_ids=speaker_order,
            score_map=score_map,
            recent_speakers=recent_speakers,
        )

        role_map = {item["agent_id"]: item["role"] for item in role_assignment}
        execution_steps: List[Dict[str, Any]] = []
        for idx, agent_id in enumerate(speaker_order, start=1):
            agent = agent_map[agent_id]
            role = role_map[agent_id]
            step_address = self._build_step_address_spec(
                role=role,
                agent_id=agent_id,
                speaker_order=speaker_order,
                agent_map=agent_map,
                relation_info=relation_info,
                summary_reason=summary_reason,
                bundle=bundle,
            )
            step_target = self._build_step_target_spec(
                role=role,
                agent_id=agent_id,
                speaker_order=speaker_order,
                agent_map=agent_map,
                payload=payload,
                address_to=step_address.get("address_to", []),
                relation_info=relation_info,
                summary_reason=summary_reason,
                bundle=bundle,
            )
            execution_steps.append(
                {
                    "step_id": idx,
                    "agent_id": agent_id,
                    "role": role,
                    "instruction": self._instruction_for_role(
                        role=role,
                        agent=agent,
                        payload=payload,
                        check_reason=check_reason,
                        summary_reason=summary_reason,
                        relation_info=relation_info,
                        bundle=bundle,
                    ),
                    **step_address,
                    "target": step_target,
                }
            )

        main_ranking = self._ranking_trace(main_candidates, score_map=score_map, role=ROLE_MAIN, main_agent=None)
        supplement_ranking = self._ranking_trace(
            supplement_candidates,
            score_map=score_map,
            role=ROLE_SUPPLEMENT,
            main_agent=main_agent,
        )

        next_topic_state = self._next_topic_state_after_maintain(bundle)

        return {
            "quota": {"max_speakers": max_speakers, "per_agent_max_turn": 1},
            "role_assignment": role_assignment,
            "speaker_order": speaker_order,
            "skip_mute": skip_mute,
            "check_trigger": {"triggered": check_triggered, "reason": check_reason},
            "summary_trigger": {"triggered": summary_triggered, "reason": summary_reason},
            "final_plan": {
                "selected_agents": speaker_order,
                "execution_steps": execution_steps,
                "next_topic_state": next_topic_state,
                "planner_meta": {
                    "topic_action": bundle.topic_action,
                    "forced_summary": False,
                    "summary_reason": summary_reason,
                    "check_triggered": check_triggered,
                    "interaction_mode": bundle.interaction_mode,
                    "response_style": bundle.response_style,
                    "dynamic_quota_enabled": True,
                    "dynamic_quota_reason": ("check" if check_triggered else ("summary" if summary_triggered else "normal")),
                    "dynamic_max_speakers": max_speakers,
                },
            },
            "ranking": {
                "main": main_ranking,
                "supplement": supplement_ranking,
                "decision": {
                    "main_selected": main_agent.agent_id if main_agent else None,
                    "supplements_selected": [agent.agent_id for agent in supplements],
                    "interaction_mode": bundle.interaction_mode,
                    "response_style": bundle.response_style,
                    "tie_margin_main": self.tie_margin_main,
                    "tie_margin_supplement": self.tie_margin_supplement,
                    "explicit_close_score_thresholds": {
                        "close_score_delta_main": self.close_score_delta_main,
                        "close_score_delta_supplement": self.close_score_delta_supplement,
                        "close_query_focus_delta": self.close_query_focus_delta,
                        "close_topic_focus_delta": self.close_topic_focus_delta,
                        "close_diversity_delta": self.close_diversity_delta,
                    },
                    "main_tiebreak_rule": [
                        "if abs(final_score) >= close_score_delta_main -> higher_final_score",
                        "else -> query_focus",
                        "else -> topic_focus",
                        "else -> less_recent",
                        "else -> agent_list_order",
                    ],
                    "supplement_tiebreak_rule": [
                        "if abs(final_score) >= close_score_delta_supplement -> higher_final_score",
                        "else -> diversity_from_main",
                        "else -> topic_focus",
                        "else -> less_recent",
                        "else -> agent_list_order",
                    ],
                    "main_conflict_resolution": main_conflict_resolution,
                    "supplement_conflict_resolutions": supplement_resolution_steps,
                },
            },
            "diagnostics": {
                "topic_text": self._topic_text(bundle),
                "topic_action": bundle.topic_action,
                "interaction_mode": bundle.interaction_mode,
                "response_style": bundle.response_style,
                "redundancy_ratio": redundancy_ratio,
                "relation_info": relation_info,
                "coverage_state": coverage_state,
                "step_targets": [step.get("target", {}) for step in execution_steps],
                "score_details": [asdict(item) for item in scores],
                "close_score_conflicts": {
                    "main": main_conflict_resolution,
                    "supplements": supplement_resolution_steps,
                },
            },
        }


class _QueryManagedOrchestrator(_BaseMinimalOrchestrator):
    """
    只改 query_management 的调试版。

    目标：
    1. 保留 main_tiebreak / supplement / trigger 的主体实现不动。
    2. 只把“effective_query 如何参与 relevance”单独拿出来调试。
    3. 在 diagnostics 里显式输出 intent_profile / dominant_intent / weights_used。

    这样你在回归时更容易看清：
    - 当前轮到底用了 user_query 还是 inherited_context_query
    - 当前 query 更像 emotion / action / explain 哪一类
    - relevance 的权重到底怎么分配的
    """

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)

        # -------------------------
        # 轻量 intent anchors
        # -------------------------
        self.intent_anchor_texts: Dict[str, str] = {
            "emotion_support": (
                "累 疲惫 难过 委屈 崩溃 焦虑 烦 低落 不想动 不想做 情绪 安慰 共情 "
                "压力大 难受 想哭 心累 撑不住"
            ),
            "relationship_reading": (
                "朋友 关系 闹别扭 冷淡 联系 和好 开口 先联系 误会 在意 喜欢 试探 "
                "他什么意思 她什么意思 关系修复"
            ),
            "practical_help": (
                "怎么办 怎么做 第一步 具体建议 可执行 方案 安排 落地 处理 方法 "
                "怎么开始 怎么推进"
            ),
            "decision_support": (
                "要不要 该不该 选哪个 选择 决定 取舍 比较 利弊 风险 收益 犹豫 "
                "继续还是放弃"
            ),
            "clarification": (
                "什么意思 为什么 区别 定义 解释 澄清 怎么理解 逻辑 原因 本质 "
                "到底是什么"
            ),
            "open_discussion": (
                "怎么看 你觉得 讨论 聊聊 想法 观点 价值 意义 趋势 会不会 为什么会这样"
            ),
            "light_trouble": (
                "有点麻烦 小问题 小尴尬 忘带 迟到 手忙脚乱 有点烦 轻松吐槽 日常困扰"
            ),
        }

        # -------------------------
        # 调试版：更温和的 query 权重
        # 相比 v2_fixed，降低 effective_query 独占，给 context/topic 更多权重
        # -------------------------
        self.qw_base_strong = (0.52, 0.20, 0.10, 0.08, 0.10)
        self.qw_emotion_strong = (0.46, 0.14, 0.08, 0.10, 0.22)
        self.qw_action_strong = (0.50, 0.18, 0.12, 0.08, 0.12)
        self.qw_explain_strong = (0.46, 0.22, 0.14, 0.10, 0.08)
        self.qw_inherited_context = (0.52, 0.18, 0.10, 0.08, 0.12)
        self.qw_fallback_weak = (0.28, 0.24, 0.16, 0.14, 0.18)

        # relevance 内部 profile / keyword 混合比例
        self.profile_weight = 0.82
        self.keyword_weight = 0.18

        # 仅用于 diagnostics
        self._last_query_management_debug: Dict[str, Any] = {}

    # =========================
    # query / intent helpers
    # =========================

    def _intent_query_text(self, bundle: TopicBundle) -> str:
        return "\n".join([
            bundle.effective_query or "",
            bundle.user_query or "",
            bundle.context_query or "",
            bundle.main_topic or "",
            " ".join(bundle.active_topics or []),
            bundle.topic_summary or "",
            bundle.scene_mode or "",
        ]).strip()

    def _intent_profile(self, bundle: TopicBundle) -> Dict[str, float]:
        text = self._intent_query_text(bundle)
        if not text:
            return {key: 0.0 for key in self.intent_anchor_texts}

        focus_text = bundle.effective_query or bundle.user_query or text
        profile: Dict[str, float] = {}
        for name, anchor_text in self.intent_anchor_texts.items():
            query_sim = self._sim(focus_text, anchor_text)
            full_sim = self._sim(text, anchor_text)
            profile[name] = round(0.65 * query_sim + 0.35 * full_sim, 4)
        return profile

    def _dominant_intent_group(self, profile: Dict[str, float]) -> str:
        emotion_like = max(
            profile.get("emotion_support", 0.0),
            profile.get("relationship_reading", 0.0),
            profile.get("light_trouble", 0.0),
        )
        action_like = max(
            profile.get("practical_help", 0.0),
            profile.get("decision_support", 0.0),
        )
        explain_like = max(
            profile.get("clarification", 0.0),
            profile.get("open_discussion", 0.0),
        )

        top = max(emotion_like, action_like, explain_like)
        if top <= 0.0:
            return "balanced"
        if emotion_like >= action_like + 0.03 and emotion_like >= explain_like + 0.03:
            return "emotion"
        if action_like >= emotion_like + 0.03 and action_like >= explain_like + 0.03:
            return "action"
        if explain_like >= emotion_like + 0.03 and explain_like >= action_like + 0.03:
            return "explain"
        return "balanced"

    def _pick_query_weights(
        self,
        bundle: TopicBundle,
        profile: Dict[str, float],
    ) -> Tuple[float, float, float, float, float]:
        group = self._dominant_intent_group(profile)

        if bundle.query_source == "user_query":
            if group == "emotion":
                return self.qw_emotion_strong
            if group == "action":
                return self.qw_action_strong
            if group == "explain":
                return self.qw_explain_strong
            return self.qw_base_strong

        if bundle.query_source == "inherited_context_query":
            return self.qw_inherited_context

        return self.qw_fallback_weak

    def _is_weak_user_query(self, bundle: TopicBundle) -> bool:
        weak_query_cues = [
            "继续", "推进", "展开", "这一轮", "再说", "补充", "继续推进", "接着", "延续",
            "你继续", "接着说", "然后呢", "还有吗", "再聊聊",
        ]
        if bundle.query_source != "user_query" or not bundle.user_query:
            return False
        return (
            len(bundle.user_query.strip()) <= 10
            or any(cue in bundle.user_query for cue in weak_query_cues)
        )

    # =========================
    # only override relevance
    # =========================

    def _agent_relevance(self, agent: Agent, bundle: TopicBundle) -> float:
        profile_text = self._agent_profile_text(agent)
        if not profile_text:
            return 0.0

        intent_profile = self._intent_profile(bundle)
        dominant_group = self._dominant_intent_group(intent_profile)
        weak_user_query = self._is_weak_user_query(bundle)

        if bundle.query_source == "user_query" and not weak_user_query:
            w_eff, w_main, w_sub, w_sum, w_ctx = self._pick_query_weights(bundle, intent_profile)
            weighted_parts: List[Tuple[str, float]] = [
                (bundle.effective_query, w_eff),
                (bundle.main_topic, w_main),
                (" ".join(bundle.active_topics), w_sub),
                (bundle.topic_summary, w_sum),
                (bundle.context_query, w_ctx),
            ]
            weight_scheme_name = f"user_query::{dominant_group}"
        elif bundle.query_source == "inherited_context_query":
            w_eff, w_main, w_sub, w_sum, w_ctx = self.qw_inherited_context
            weighted_parts = [
                (bundle.effective_query, w_eff),
                (bundle.main_topic, w_main),
                (" ".join(bundle.active_topics), w_sub),
                (bundle.topic_summary, w_sum),
                (bundle.user_query, w_ctx),
            ]
            weight_scheme_name = "inherited_context"
        else:
            w_eff, w_main, w_sub, w_sum, w_ctx = self.qw_fallback_weak
            weighted_parts = [
                (bundle.effective_query, w_eff),
                (bundle.main_topic, w_main),
                (" ".join(bundle.active_topics), w_sub),
                (bundle.topic_summary, w_sum),
                (bundle.context_query, w_ctx),
            ]
            weight_scheme_name = "fallback_weak"

        profile_score = 0.0
        profile_contribs: List[Dict[str, Any]] = []
        for label, (text_part, weight) in zip(
            ["effective_query", "main_topic", "active_topics", "topic_summary", "context"],
            weighted_parts,
        ):
            if text_part:
                sim = self._sim(profile_text, text_part)
                contrib = weight * sim
                profile_score += contrib
                profile_contribs.append({
                    "label": label,
                    "weight": round(weight, 4),
                    "sim": round(sim, 4),
                    "contrib": round(contrib, 4),
                })

        keyword_score = 0.0
        keywords = agent.keywords or []
        if keywords:
            keyword_text = " ".join(keywords)
            keyword_targets = [
                bundle.effective_query,
                bundle.main_topic,
                " ".join(bundle.active_topics),
                bundle.topic_summary,
            ]
            keyword_score = self._avg_topk_sim(keyword_text, keyword_targets, k=2)

        relevance = self.profile_weight * profile_score + self.keyword_weight * keyword_score
        relevance = round(min(max(relevance, 0.0), 1.0), 4)

        self._last_query_management_debug[agent.agent_id] = {
            "query_source": bundle.query_source,
            "weak_user_query": weak_user_query,
            "dominant_intent_group": dominant_group,
            "intent_profile": intent_profile,
            "weight_scheme": weight_scheme_name,
            "weights": {
                "effective_query": round(w_eff, 4),
                "main_topic": round(w_main, 4),
                "active_topics": round(w_sub, 4),
                "topic_summary": round(w_sum, 4),
                "context": round(w_ctx, 4),
            },
            "profile_score": round(profile_score, 4),
            "keyword_score": round(keyword_score, 4),
            "relevance": relevance,
            "profile_contribs": profile_contribs,
        }
        return relevance

    def plan(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        self._last_query_management_debug = {}
        result = super().plan(payload)

        diagnostics = result.get("diagnostics", {}) or {}
        try:
            bundle = self._parse_topic_bundle(payload)
            intent_profile = self._intent_profile(bundle)
            diagnostics["query_management_debug"] = {
                "user_query": bundle.user_query,
                "context_query": bundle.context_query,
                "effective_query": bundle.effective_query,
                "query_source": bundle.query_source,
                "dominant_intent_group": self._dominant_intent_group(intent_profile),
                "intent_profile": intent_profile,
                "agent_relevance_debug": self._last_query_management_debug,
            }
        except Exception as exc:  # pragma: no cover
            diagnostics["query_management_debug"] = {
                "error": f"{type(exc).__name__}: {exc}"
            }

        result["diagnostics"] = diagnostics
        return result

class MinimalOrchestrator(_QueryManagedOrchestrator):
    """
    单文件整合版调度器 v5.4-unified。

    合并内容：
    1) 基础调度器：main 选择、supplement 多样性、check/summary/skip/return/end 路径；
    2) query_management_debug：effective_query 权重、intent_profile、query diagnostics；
    3) tasktype/boundary v5.4：上游字段对齐、边界任务类型修正、execution_steps 元数据补齐；
    4) round_plan_rerank：只在近分边界区触发，带最小收益保护带，避免频繁翻盘。

    测试代码和样本代码不需要修改，只需要在命令行中把 --orchestrator-module 指向本文件。
    """

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)

        # round-level rerank 保护带
        self.enable_round_plan_rerank = True
        self.round_plan_close_score_delta = 0.02
        self.round_plan_switch_min_gain = 0.01
        self.round_plan_adjusted_close_delta = 0.015
        self.round_plan_enable_close_score_only = True

        # 上游字段缓存
        self._last_normalized_payload: Dict[str, Any] = {}

        # task type / boundary cues
        self.self_feeling_relation_cues = [
            "是不是喜欢", "算不算喜欢", "是不是心动", "算不算心动",
            "我是不是对他有感觉", "我是不是喜欢上", "这种感觉算什么", "我为什么会这样",
            "喜欢上了一个人", "好像喜欢上了一个人",
        ]
        self.relationship_reading_strong_cues = [
            "他是不是喜欢我", "她是不是喜欢我", "他什么意思", "她什么意思",
            "是不是在疏远我", "要不要先联系", "该不该联系",
            "这段关系怎么办", "我们还有可能吗", "他对我是什么感觉",
            "先联系", "冷淡", "疏远", "针对我",
        ]
        self.open_discussion_strong_cues = [
            "怎么看", "你怎么看", "有什么看法", "你觉得",
            "会不会", "到底该怎么看", "意味着什么", "到底哪个更重要",
        ]
        self.attention_behavior_cues = ["拖延", "刷手机", "短视频", "专注", "注意力", "分心", "停不下来", "行动启动", "效率"]
        self.help_request_cues = ["怎么办", "怎么做", "如何", "建议", "方法", "第一步", "可执行", "解决", "处理"]
        self.open_view_cues = ["怎么看", "你觉得", "讨论", "聊聊", "看法", "观点", "会不会", "为什么会这样"]
        self.value_discussion_cues = ["努力", "天赋", "价值", "意义", "成长", "哪个更重要", "更重要", "人生", "选择"]
        self.emotion_distress_cues = ["累", "疲惫", "难过", "委屈", "焦虑", "崩溃", "烦", "压力", "心累", "不想做", "撑不住"]
        self.relationship_cues = ["朋友", "关系", "闹矛盾", "冷淡", "联系", "喜欢", "疏远", "误会", "和好", "他什么意思", "她什么意思"]
        self.ai_work_cues = ["ai", "人工智能", "取代", "工作", "职业", "岗位", "工具", "就业", "技术"]
        self.clarification_cues = [
            "没懂", "不懂", "什么意思", "依据", "判断依据", "为什么", "为何",
            "你刚才说", "刚才说", "你是说", "是不是说", "解释过", "说清楚", "讲清楚", "澄清",
        ]
        self.decision_support_cues = [
            "选哪个", "该选", "怎么选", "要不要", "该不该", "还是", "二选一",
            "两个 offer", "两个offer", "offer", "等等看", "再等等", "选择哪个",
        ]
        self.light_trouble_cues = [
            "忘带", "工卡", "卡在楼下", "进不去", "小麻烦", "麻烦", "临时处理", "应急处理",
        ]

        self.intent_display_labels = {
            "emotional_support": "情绪支持",
            "relationship_reading": "关系判断",
            "practical_help": "实际建议",
            "decision_support": "决策支持",
            "clarification": "概念澄清",
            "open_discussion": "开放讨论",
            "light_trouble": "轻量困扰",
            "ai_work_analysis": "AI/工作分析",
        }
        self.refined_intent_display_labels = {
            "emotional_support": "情绪支持",
            "relationship_reading": "关系判断",
            "practical_help": "实际建议",
            "decision_support": "决策支持",
            "clarification": "概念澄清",
            "open_discussion": "开放讨论",
            "light_trouble": "轻量困扰",
            "behavior_attention_discussion": "行为与专注讨论",
            "value_growth_discussion": "价值权衡/成长讨论",
            "tech_work_discussion": "技术影响/职业讨论",
            "generic_open_discussion": "开放观点讨论",
        }

    # -------------------------
    # common helpers
    # -------------------------
    def _clip01(self, value: Any) -> float:
        try:
            return max(0.0, min(float(value), 1.0))
        except (TypeError, ValueError):
            return 0.0

    def _safe_num(self, data: Dict[str, Any], keys: Sequence[str], default: float = 0.0) -> float:
        for key in keys:
            if isinstance(data, dict) and key in data and data.get(key) is not None:
                try:
                    return float(data.get(key))
                except (TypeError, ValueError):
                    continue
        return float(default)

    def _contains_any_local(self, text: str, keywords: Sequence[str]) -> bool:
        lowered = (text or "").lower()
        return any(str(keyword).lower() in lowered for keyword in keywords if keyword)

    def _cue_hits(self, text: str, cues: Sequence[str]) -> List[str]:
        lowered = (text or "").lower()
        return [cue for cue in cues if cue and str(cue).lower() in lowered]

    def _bundle_text(self, bundle: TopicBundle) -> str:
        return "\n".join([
            bundle.user_query or "",
            bundle.effective_query or "",
            bundle.context_query or "",
            bundle.main_topic or "",
            " ".join(bundle.active_topics or []),
            bundle.topic_summary or "",
            bundle.scene_mode or "",
        ]).strip()

    # -------------------------
    # upstream alignment
    # -------------------------
    def _history_to_text(self, history: Any) -> str:
        if history is None:
            return ""
        if isinstance(history, str):
            return history.strip()
        if isinstance(history, list):
            lines: List[str] = []
            for item in history:
                if isinstance(item, str):
                    text = item.strip()
                    if text:
                        lines.append(text)
                    continue
                if isinstance(item, dict):
                    speaker = item.get("speaker") or item.get("agent_name") or item.get("name") or item.get("agent_id") or "某人"
                    text = str(item.get("utterance") or item.get("text") or "").strip()
                    if text:
                        lines.append(f"{speaker}: {text}")
            return "\n".join(lines)
        return str(history).strip()

    def _scene_mode_from_upstream_task(self, task_type: Optional[str]) -> str:
        if task_type in {"emotional_support", "relationship_reading"}:
            return "emotion_support"
        if task_type in {"practical_help", "decision_support"}:
            return "practical_help"
        if task_type == "open_discussion":
            return "open_discussion"
        return "general_chat"

    def _normalize_payload_from_upstream(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        norm = copy.deepcopy(payload)

        if not norm.get("query") and norm.get("utterance"):
            norm["query"] = norm.get("utterance")
        if not norm.get("user_query") and norm.get("query"):
            norm["user_query"] = norm.get("query")

        if not norm.get("context_query") and norm.get("history") is not None:
            norm["context_query"] = self._history_to_text(norm.get("history"))

        topic_state = copy.deepcopy(norm.get("topic_state", {}) or {})

        main_topic = (
            norm.get("main_topic")
            or topic_state.get("main_topic")
            or norm.get("last_main_topic")
            or ""
        )
        active_topic = (
            norm.get("active_topic")
            or topic_state.get("active_topic")
            or topic_state.get("active_topics")
            or norm.get("last_active_topic")
            or ""
        )
        active_topics = topic_state.get("active_topics") or norm.get("historical_sub_topics")
        if not active_topics:
            if isinstance(active_topic, list):
                active_topics = active_topic
            else:
                active_topics = [active_topic] if active_topic else []
        if isinstance(active_topics, str):
            active_topics = [active_topics]
        active_topics = [str(x) for x in active_topics if str(x).strip()]

        topic_summary = norm.get("topic_summary") or topic_state.get("topic_summary") or ""
        topic_action = norm.get("topic_action") or topic_state.get("topic_action") or "maintain"
        scene_mode = norm.get("scene_mode") or topic_state.get("scene_mode") or self._scene_mode_from_upstream_task(norm.get("task_type"))

        topic_state.update({
            "main_topic": main_topic,
            "active_topic": active_topics,
            "active_topics": active_topics,
            "topic_summary": topic_summary,
            "topic_action": topic_action,
            "scene_mode": scene_mode,
            "historical_main_topics": norm.get("historical_main_topics", []),
            "historical_sub_topics": norm.get("historical_sub_topics", []),
            "state_probability": norm.get("state_probability"),
        })
        norm["topic_state"] = topic_state
        norm["scene_mode"] = scene_mode

        norm["_upstream_alignment"] = {
            "utterance_id": norm.get("Utterance_ID"),
            "speaker": norm.get("speaker"),
            "upstream_task_type": norm.get("task_type"),
            "last_main_topic": norm.get("last_main_topic"),
            "last_active_topic": norm.get("last_active_topic"),
        }
        return norm

    # -------------------------
    # round-level rerank
    # -------------------------
    def _entry_final_score(self, entry: Dict[str, Any]) -> float:
        return self._clip01(self._safe_num(entry, ["final_score", "score"], 0.0))

    def _entry_query_focus(self, entry: Dict[str, Any]) -> float:
        return self._clip01(self._safe_num(entry, ["query_focus"], 0.0))

    def _entry_topic_focus(self, entry: Dict[str, Any]) -> float:
        return self._clip01(self._safe_num(entry, ["topic_focus"], 0.0))

    def _entry_adjusted_main_score(self, entry: Dict[str, Any]) -> float:
        return self._clip01(self._safe_num(entry, ["adjusted_main_score", "main_adjusted_score", "final_score"], 0.0))

    def collect_main_candidates(self, result: Dict[str, Any]) -> List[Dict[str, Any]]:
        ranking = result.get("ranking", {}) or {}
        return [dict(item) for item in (ranking.get("main", []) or [])]

    def _collect_supplement_candidates(self, result: Dict[str, Any]) -> List[Dict[str, Any]]:
        ranking = result.get("ranking", {}) or {}
        return [dict(item) for item in (ranking.get("supplement", []) or [])]

    def _is_close_score_boundary(self, main_candidates: List[Dict[str, Any]]) -> bool:
        if len(main_candidates) < 2:
            return False
        s1 = self._entry_final_score(main_candidates[0])
        s2 = self._entry_final_score(main_candidates[1])
        a1 = self._entry_adjusted_main_score(main_candidates[0])
        a2 = self._entry_adjusted_main_score(main_candidates[1])
        return (
            abs(s1 - s2) < float(self.round_plan_close_score_delta)
            or abs(a1 - a2) < float(self.round_plan_adjusted_close_delta)
        )

    def build_candidate_plans(
        self,
        result: Dict[str, Any],
        main_candidates: List[Dict[str, Any]],
        supplement_candidates: List[Dict[str, Any]],
    ) -> List[Dict[str, Any]]:
        plans: List[Dict[str, Any]] = []
        supp_options: List[Optional[Dict[str, Any]]] = [None] + supplement_candidates[:4]
        for main in main_candidates[:4]:
            main_id = main.get("agent_id")
            if not main_id:
                continue
            for supp in supp_options:
                supp_id = supp.get("agent_id") if supp else None
                if supp_id and supp_id == main_id:
                    continue
                plans.append({"main": main, "supplement": supp})
        return plans

    def _plan_ids(self, plan: Dict[str, Any]) -> Tuple[Optional[str], Optional[str]]:
        main = plan.get("main") or {}
        supp = plan.get("supplement") or {}
        return main.get("agent_id"), supp.get("agent_id") if supp else None

    def _current_main_id(self, result: Dict[str, Any]) -> Optional[str]:
        for item in result.get("role_assignment", []) or []:
            if item.get("role") == ROLE_MAIN:
                return item.get("agent_id")
        return None

    def _current_supplement_id(self, result: Dict[str, Any]) -> Optional[str]:
        for item in result.get("role_assignment", []) or []:
            if item.get("role") == ROLE_SUPPLEMENT:
                return item.get("agent_id")
        return None

    def _find_current_plan_score(
        self,
        candidate_plans: List[Dict[str, Any]],
        current_main: Optional[str],
        current_supp: Optional[str],
    ) -> Optional[Dict[str, Any]]:
        for plan in candidate_plans:
            main_id, supp_id = self._plan_ids(plan)
            if main_id == current_main and supp_id == current_supp:
                return plan.get("score", {})
        return None

    def score_round_plan(self, plan: Dict[str, Any], result: Dict[str, Any], bundle: TopicBundle) -> Dict[str, Any]:
        main = plan.get("main") or {}
        supp = plan.get("supplement") or {}
        main_score = self._entry_final_score(main)
        supp_score = self._entry_final_score(supp) if supp else 0.0
        main_query = self._entry_query_focus(main)
        main_topic = self._entry_topic_focus(main)
        supp_topic = self._entry_topic_focus(supp) if supp else 0.0
        diversity = self._safe_num(supp, ["diversity_from_main"], 0.0) if supp else 0.0
        functional_fit = self._safe_num(supp, ["functional_fit"], 0.0) if supp else 0.0
        utility = (
            0.58 * main_score
            + 0.18 * supp_score
            + 0.10 * main_query
            + 0.06 * main_topic
            + 0.04 * supp_topic
            + 0.025 * diversity
            + 0.015 * functional_fit
        )
        return {
            "main": main.get("agent_id"),
            "supplement": supp.get("agent_id") if supp else None,
            "main_score": round(main_score, 4),
            "supplement_score": round(supp_score, 4),
            "main_query_focus": round(main_query, 4),
            "main_topic_focus": round(main_topic, 4),
            "supplement_topic_focus": round(supp_topic, 4),
            "diversity_from_main": round(diversity, 4),
            "functional_fit": round(functional_fit, 4),
            "utility": round(utility, 6),
        }

    def _apply_selected_plan(
        self,
        result: Dict[str, Any],
        bundle: TopicBundle,
        selected_plan: Dict[str, Any],
        debug_rows: List[Dict[str, Any]],
    ) -> None:
        selected_main, selected_supp = self._plan_ids(selected_plan)
        if not selected_main:
            return

        payload = self._last_normalized_payload or {}
        agents = self._parse_agents(payload.get("agent_list", []) or [])
        agent_map = {agent.agent_id: agent for agent in agents}
        if selected_main not in agent_map:
            return

        check_reason = (result.get("check_trigger", {}) or {}).get("reason")
        summary_reason = (result.get("summary_trigger", {}) or {}).get("reason")
        relation_info = (result.get("diagnostics", {}) or {}).get("relation_info")

        old_roles = result.get("role_assignment", []) or []
        role_assignment: List[Dict[str, str]] = [{"agent_id": selected_main, "role": ROLE_MAIN}]
        if selected_supp and selected_supp in agent_map and selected_supp != selected_main:
            role_assignment.append({"agent_id": selected_supp, "role": ROLE_SUPPLEMENT})

        used = {item["agent_id"] for item in role_assignment}
        for role_name in (ROLE_CHECK, ROLE_SUMMARY):
            for item in old_roles:
                agent_id = item.get("agent_id")
                if item.get("role") == role_name and agent_id and agent_id not in used:
                    role_assignment.append({"agent_id": agent_id, "role": role_name})
                    used.add(agent_id)

        speaker_order = [x["agent_id"] for x in role_assignment]
        execution_steps: List[Dict[str, Any]] = []
        for idx, item in enumerate(role_assignment, start=1):
            agent_id = item["agent_id"]
            role = item["role"]
            agent = agent_map.get(agent_id)
            if agent is None:
                continue
            step_address = self._build_step_address_spec(
                role=role,
                agent_id=agent_id,
                speaker_order=speaker_order,
                agent_map=agent_map,
                relation_info=relation_info,
                summary_reason=summary_reason,
                bundle=bundle,
            )
            step_target = self._build_step_target_spec(
                role=role,
                agent_id=agent_id,
                speaker_order=speaker_order,
                agent_map=agent_map,
                payload=payload,
                address_to=step_address.get("address_to", []),
                relation_info=relation_info,
                summary_reason=summary_reason,
                bundle=bundle,
            )
            execution_steps.append({
                "step_id": idx,
                "agent_id": agent_id,
                "role": role,
                "instruction": self._instruction_for_role(
                    role=role,
                    agent=agent,
                    payload=payload,
                    check_reason=check_reason,
                    summary_reason=summary_reason,
                    relation_info=relation_info,
                    bundle=bundle,
                ),
                **step_address,
                "target": step_target,
            })

        result["role_assignment"] = role_assignment
        result["speaker_order"] = speaker_order
        result["quota"] = {"max_speakers": len(speaker_order), "per_agent_max_turn": 1}

        final_plan = result.get("final_plan", {}) or {}
        planner_meta = final_plan.get("planner_meta", {}) or {}
        planner_meta.update({
            "round_plan_rerank_enabled": True,
            "round_plan_rerank_applied": True,
            "round_plan_selected_main": selected_main,
            "round_plan_selected_supplement": selected_supp,
            "round_plan_selected_utility": selected_plan.get("score", {}).get("utility"),
            "round_plan_switch_min_gain": self.round_plan_switch_min_gain,
        })
        final_plan.update({
            "selected_agents": speaker_order,
            "execution_steps": execution_steps,
            "planner_meta": planner_meta,
        })
        result["final_plan"] = final_plan

        diagnostics = result.get("diagnostics", {}) or {}
        diagnostics["step_targets"] = [step.get("target", {}) for step in execution_steps]
        diagnostics["round_plan_debug"] = {
            "enabled": True,
            "applied": True,
            "selected_main": selected_main,
            "selected_supplement": selected_supp,
            "selected_score": selected_plan.get("score", {}),
            "candidate_count": len(debug_rows),
            "plans": debug_rows,
        }
        result["diagnostics"] = diagnostics

    def _maybe_apply_round_level_team_utility(self, result: Dict[str, Any], bundle: TopicBundle) -> None:
        if not self.enable_round_plan_rerank:
            return

        final_plan = result.get("final_plan", {}) or {}
        planner_meta = final_plan.get("planner_meta", {}) or {}
        diagnostics = result.get("diagnostics", {}) or {}

        main_candidates = self.collect_main_candidates(result)
        if len(main_candidates) < 2:
            planner_meta.update({
                "round_plan_rerank_enabled": True,
                "round_plan_rerank_applied": False,
                "round_plan_skip_reason": "not_enough_main_candidates",
            })
            final_plan["planner_meta"] = planner_meta
            result["final_plan"] = final_plan
            diagnostics["round_plan_debug"] = {"enabled": True, "applied": False, "skip_reason": "not_enough_main_candidates"}
            result["diagnostics"] = diagnostics
            return

        if self.round_plan_enable_close_score_only and not self._is_close_score_boundary(main_candidates):
            planner_meta.update({
                "round_plan_rerank_enabled": True,
                "round_plan_rerank_applied": False,
                "round_plan_skip_reason": "not_in_close_score_zone",
            })
            final_plan["planner_meta"] = planner_meta
            result["final_plan"] = final_plan
            diagnostics["round_plan_debug"] = {"enabled": True, "applied": False, "skip_reason": "not_in_close_score_zone"}
            result["diagnostics"] = diagnostics
            return

        supplement_candidates = self._collect_supplement_candidates(result)
        candidate_plans = self.build_candidate_plans(result, main_candidates, supplement_candidates)
        if not candidate_plans:
            planner_meta.update({
                "round_plan_rerank_enabled": True,
                "round_plan_rerank_applied": False,
                "round_plan_skip_reason": "no_candidate_plans",
            })
            final_plan["planner_meta"] = planner_meta
            result["final_plan"] = final_plan
            return

        debug_rows: List[Dict[str, Any]] = []
        for plan in candidate_plans:
            score = self.score_round_plan(plan, result, bundle)
            plan["score"] = score
            debug_rows.append(score)

        candidate_plans = sorted(candidate_plans, key=lambda x: x.get("score", {}).get("utility", 0.0), reverse=True)
        selected_plan = candidate_plans[0]
        selected_main, selected_supp = self._plan_ids(selected_plan)
        current_main = self._current_main_id(result)
        current_supp = self._current_supplement_id(result)
        current_score = self._find_current_plan_score(candidate_plans, current_main, current_supp) or {"utility": -1e9}

        if selected_main == current_main and selected_supp == current_supp:
            planner_meta.update({
                "round_plan_rerank_enabled": True,
                "round_plan_rerank_applied": False,
                "round_plan_skip_reason": "current_plan_already_best",
                "round_plan_selected_utility": selected_plan.get("score", {}).get("utility"),
            })
            final_plan["planner_meta"] = planner_meta
            result["final_plan"] = final_plan
            diagnostics["round_plan_debug"] = {
                "enabled": True,
                "applied": False,
                "skip_reason": "current_plan_already_best",
                "candidate_count": len(debug_rows),
                "plans": debug_rows,
            }
            result["diagnostics"] = diagnostics
            return

        utility_gain = float(selected_plan.get("score", {}).get("utility", 0.0)) - float(current_score.get("utility", 0.0))
        if utility_gain < float(self.round_plan_switch_min_gain):
            planner_meta.update({
                "round_plan_rerank_enabled": True,
                "round_plan_rerank_applied": False,
                "round_plan_skip_reason": f"gain_too_small:{utility_gain:.6f}",
                "round_plan_selected_utility": selected_plan.get("score", {}).get("utility"),
            })
            final_plan["planner_meta"] = planner_meta
            result["final_plan"] = final_plan
            diagnostics["round_plan_debug"] = {
                "enabled": True,
                "applied": False,
                "skip_reason": f"gain_too_small:{utility_gain:.6f}",
                "candidate_count": len(debug_rows),
                "plans": debug_rows,
            }
            result["diagnostics"] = diagnostics
            return

        self._apply_selected_plan(result, bundle, selected_plan, debug_rows)

    # -------------------------
    # refined task-type metadata
    # -------------------------
    def _task_primary_text(self, bundle: TopicBundle) -> str:
        """只用本轮用户话语 + topic 字段做 task_type 判定，避免 context_query 里的“不要/不需要建议”等元说明误触发。"""
        return "\n".join([
            bundle.user_query or "",
            bundle.main_topic or "",
            " ".join(bundle.active_topics or []),
            bundle.topic_summary or "",
            bundle.scene_mode or "",
        ]).strip()

    def _upstream_classifier_task_type(self) -> Tuple[Optional[str], str]:
        payload = self._last_normalized_payload or {}
        classifier_meta = payload.get("classifier_meta") or {}
        user_state_profile = payload.get("user_state_profile") or {}
        allowed = {
            "emotional_support", "relationship_reading", "practical_help", "decision_support",
            "clarification", "open_discussion", "light_trouble",
        }

        predicted = classifier_meta.get("predicted_task_type") or classifier_meta.get("task_type")
        confidence = self._safe_num(classifier_meta, ["confidence", "score", "probability"], 0.0)
        if predicted in allowed and confidence >= 0.70:
            return predicted, "classifier_meta"

        upstream = payload.get("task_type")
        if upstream in allowed and classifier_meta:
            return upstream, "payload_task_type_with_classifier_meta"
        if upstream in allowed and user_state_profile:
            return upstream, "payload_task_type_with_user_state_profile"

        return None, "none"

    def _user_state_task_bias(self) -> Optional[str]:
        profile = (self._last_normalized_payload or {}).get("user_state_profile") or {}
        if not isinstance(profile, dict) or not profile:
            return None
        values = " ".join(str(v).lower() for v in profile.values() if v is not None)
        if any(x in values for x in ["empathy_first", "low_energy", "self_blame", "fatigue"]):
            return "emotional_support"
        if any(x in values for x in ["tiny_action_step", "repeated_procrastination"]):
            return "practical_help"
        if any(x in values for x in ["analysis_only", "viewpoint_and_structure"]):
            return "open_discussion"
        return None

    def _refine_public_like_task_type(self, bundle: TopicBundle, task_type: Optional[str]) -> Optional[str]:
        text = self._task_primary_text(bundle)
        full_text = self._bundle_text(bundle)
        hinted_task_type = task_type

        # 1) 上游分类器 / 用户画像是强先验：只要带 classifier_meta 或 user_state_profile，就优先采用。
        upstream_task, upstream_source = self._upstream_classifier_task_type()
        if upstream_task:
            return upstream_task

        state_bias = self._user_state_task_bias()
        if state_bias:
            return state_bias

        # 2) 规则兜底要先判“功能型强意图”，再判开放讨论和情绪词。
        #    否则“为什么/依据/选哪个/小麻烦”很容易被 open_discussion 或 emotional_support 抢走。
        if self._contains_any_local(text, self.self_feeling_relation_cues):
            return "emotional_support"
        if self._contains_any_local(text, self.relationship_reading_strong_cues):
            return "relationship_reading"
        if self._contains_any_local(text, self.clarification_cues):
            return "clarification"
        if self._contains_any_local(text, self.decision_support_cues):
            # 关系里的“该不该联系”已经在 relationship_reading_strong_cues 提前截住。
            return "decision_support"
        if self._contains_any_local(text, self.light_trouble_cues):
            # 小麻烦中可能出现“烦/崩溃”，但事件本身低风险，避免过度升成 high。
            return "light_trouble"

        emotion_hits = self._cue_hits(text, self.emotion_distress_cues)
        relation_hits = self._cue_hits(text, self.relationship_cues)
        behavior_hits = self._cue_hits(text, self.attention_behavior_cues)
        help_hits = self._cue_hits(text, self.help_request_cues)
        value_hits = self._cue_hits(text, self.value_discussion_cues)
        ai_work_hits = self._cue_hits(text, self.ai_work_cues)
        open_hits = self._cue_hits(text, self.open_discussion_strong_cues)

        # v5.7 修正：task_type 判定时把“用户原句”与 topic/context 派生词分开。
        # 旧版把 topic_state 里的“如何调整/建议/效率”等词也计入 help/behavior cue，
        # 导致“我很累、只想躺着”这类情绪支持场景被误压成 practical_help。
        # 因此：只要用户原句本身有明显疲惫/自责/撑不住等 distress cue，
        # 且用户原句没有明确求“怎么办/方法/第一步”，就优先保持 emotional_support。
        query_text = bundle.user_query or ""
        query_emotion_hits = self._cue_hits(query_text, self.emotion_distress_cues)
        query_help_hits = self._cue_hits(query_text, self.help_request_cues)
        query_open_hits = self._cue_hits(query_text, self.open_discussion_strong_cues)
        query_behavior_hits = self._cue_hits(query_text, self.attention_behavior_cues)

        if relation_hits and self._contains_any_local(text, ["什么意思", "疏远", "针对我", "该不该联系", "先联系", "关系怎么办", "不想理我"]):
            return "relationship_reading"

        # v5.8：行为控制 override。
        # sx06 这类句子里会出现“不是完全不想做”，旧规则只看到“不想做”就升成 emotional_support。
        # 但它真正表达的是“一打开短视频就停不下来 / 原本只想刷五分钟”的行为控制问题，
        # 因此在强疲惫/崩溃 cue 不存在时，应优先 practical_help。
        query_behavior_control = self._contains_any_local(
            query_text,
            [
                "一打开", "停不下来", "刷五分钟", "只想刷", "原本只想",
                "拖着不动", "一直刷", "忍不住刷",
            ],
        )
        query_negated_distress = self._contains_any_local(
            query_text,
            [
                "不是完全不想做", "并不是不想做", "不是不想做", "不是完全不想",
                "不是真的不想", "不是完全没动力", "并不是没动力", "不是没动力",
                "不是没有动力", "不是完全没有动力",
            ],
        )
        query_strong_fatigue = self._contains_any_local(
            query_text,
            [
                "真的特别累", "特别累", "太累", "很累", "撑不住", "崩溃",
                "只想躺", "只想躺着", "什么都不想做", "完全不想动", "心累",
            ],
        )
        if query_behavior_control and (query_negated_distress or query_behavior_hits) and not query_strong_fatigue:
            return "practical_help"

        # v5.7：强情绪原句优先情绪支持；但保留“情绪 + 明确求行动方案”的 practical_help 通道。
        if query_emotion_hits and not query_help_hits and not query_open_hits:
            # “我很累/撑不住/负罪感/只想躺着”不是开放讨论，也不是执行步骤请求。
            return "emotional_support"
        if query_emotion_hits and query_behavior_hits and not self._contains_any_local(query_text, ["怎么办", "怎么做", "第一步", "方法", "建议", "如何"]):
            return "emotional_support"

        # 问“怎么看/会不会/你觉得”的行为、技术、价值问题，优先是开放讨论，不是执行建议。
        if open_hits:
            return "open_discussion"

        # 技术/短视频/AI + 专注 的社会化判断句，虽然包含“我感觉”，但主语其实是“大家/人群”。
        # 这类 case 应归为 open_discussion，而不是 practical_help。
        social_attention_discussion = behavior_hits and self._contains_any_local(
            text,
            [
                "大家", "让人", "让大家", "越来越", "是不是", "会不会",
                "影响", "改变", "现象", "趋势", "感觉大家", "人越来越",
            ],
        )
        if social_attention_discussion:
            return "open_discussion"

        # 明确求第一步 / 方法 / 怎么办时，才把行为类问题压成 practical_help。
        if behavior_hits:
            if help_hits or hinted_task_type == "practical_help":
                return "practical_help"
            if self._contains_any_local(text, ["我", "自己", "一打开", "停不下来", "拖着", "拖延", "起不来", "不动", "只想刷"]):
                return "practical_help"
            return "open_discussion"

        if emotion_hits:
            return "emotional_support"
        if value_hits:
            return "open_discussion"
        if ai_work_hits:
            if help_hits and self._contains_any_local(text, ["选哪个", "要不要", "该不该", "怎么选"]):
                return "decision_support"
            # “分析/看法/会不会/影响”类 AI 工作话题默认保持开放讨论。
            return "open_discussion"
        return hinted_task_type or "open_discussion"

    def _refined_subtype(self, bundle: TopicBundle, task_type: Optional[str]) -> str:
        text = self._bundle_text(bundle)
        if task_type == "emotional_support" and self._contains_any_local(text, self.self_feeling_relation_cues):
            return "self_feeling_clarification"
        if task_type == "relationship_reading":
            return "relationship_reading"
        if task_type == "open_discussion" and self._contains_any_local(text, self.open_discussion_strong_cues):
            return "discussion"
        if task_type == "practical_help" and self._contains_any_local(text, self.attention_behavior_cues):
            return "behavior_help"
        return "generic"

    def _refined_seriousness(self, bundle: TopicBundle, task_type: Optional[str]) -> str:
        text = self._bundle_text(bundle)
        behavior_hits = self._cue_hits(text, self.attention_behavior_cues)
        emotion_hits = self._cue_hits(text, self.emotion_distress_cues)
        value_hits = self._cue_hits(text, self.value_discussion_cues)

        if task_type in {"relationship_reading", "emotional_support", "clarification"}:
            return "high"
        if task_type in {"decision_support", "practical_help"}:
            return "medium"
        if task_type == "light_trouble":
            return "low"
        if task_type == "open_discussion":
            if value_hits:
                return "low"
            if behavior_hits and not emotion_hits:
                return "low"
            return "low"
        return "medium"

    def _refined_intent_label(self, bundle: TopicBundle, task_type: Optional[str], raw_label: Optional[str] = None) -> str:
        text = self._task_primary_text(bundle) if hasattr(self, "_task_primary_text") else self._bundle_text(bundle)
        behavior_hits = self._cue_hits(text, self.attention_behavior_cues)
        value_hits = self._cue_hits(text, self.value_discussion_cues)
        ai_work_hits = self._cue_hits(text, self.ai_work_cues)

        if task_type == "practical_help" and behavior_hits:
            return "执行建议/行为调整"
        if task_type == "open_discussion" and ai_work_hits and self._contains_any_local(text, ["工作", "职业", "岗位", "就业", "工作方式", "取代"]):
            return self.refined_intent_display_labels["tech_work_discussion"]
        if task_type == "open_discussion" and behavior_hits:
            return self.refined_intent_display_labels["behavior_attention_discussion"]
        if task_type == "open_discussion" and value_hits:
            return self.refined_intent_display_labels["value_growth_discussion"]
        if task_type == "open_discussion" and ai_work_hits:
            return self.refined_intent_display_labels["tech_work_discussion"]
        if task_type == "open_discussion":
            return self.refined_intent_display_labels["generic_open_discussion"]
        if task_type in self.refined_intent_display_labels:
            return self.refined_intent_display_labels[task_type]

        if raw_label == "ai_work_analysis" and ai_work_hits:
            return self.refined_intent_display_labels["tech_work_discussion"]
        if raw_label == "ai_work_analysis" and value_hits:
            return self.refined_intent_display_labels["value_growth_discussion"]
        if raw_label == "ai_work_analysis" and behavior_hits:
            return self.refined_intent_display_labels["behavior_attention_discussion"]
        return self.intent_display_labels.get(raw_label, str(raw_label or "未命中"))

    def _main_address_style(self, task_type: Optional[str]) -> str:
        if task_type in {"emotional_support", "relationship_reading"}:
            return "direct_user_empathy"
        if task_type in {"practical_help", "decision_support", "clarification"}:
            return "direct_user_solution"
        return "default"

    def _supplement_address_style(self, task_type: Optional[str]) -> str:
        if task_type in {"emotional_support", "relationship_reading", "clarification"}:
            return "support_user_after_main"
        return "continue_from_main"

    def _main_opening_hint(self, bundle: TopicBundle, task_type: Optional[str], subtype: str = "generic") -> str:
        text = self._bundle_text(bundle)
        if task_type == "emotional_support" and subtype == "self_feeling_clarification":
            return "先接住用户的情绪和不确定，再帮助用户辨认这种感受。"
        if task_type == "practical_help":
            return "先正面回应用户的卡点，再给一个可执行方向。"
        if task_type == "relationship_reading":
            return "先围绕用户的感受做判断和安抚，再帮助判断关系走向并给一个温和建议。"
        if task_type == "emotional_support":
            return "先接住用户的情绪，再帮助用户确认和命名这种感受。"
        if task_type == "decision_support":
            return "先把选择拆成两个判断，再给倾向。"
        if task_type == "clarification":
            return "先回答用户追问的问题核心，再补理由。"
        if task_type == "light_trouble":
            return "先轻接这个小麻烦，再给一个现实的小处理办法。"
        if task_type == "open_discussion" and self._contains_any_local(text, self.value_discussion_cues):
            return "先正面回应用户当前的问题，再从价值权衡或成长视角给看法。"
        if task_type == "open_discussion" and self._contains_any_local(text, self.attention_behavior_cues):
            return "先正面回应用户当前的问题，再给一个清楚的看法，不要把它说成情绪求助。"
        return "先正面回应用户当前的问题，再给一个清楚的看法。"

    def _supplement_opening_hint(self, task_type: Optional[str], subtype: str = "generic") -> str:
        if task_type == "emotional_support" and subtype == "self_feeling_clarification":
            return "先承接 main 对用户的回应，再补一个更细的自我理解角度。"
        if task_type in {"emotional_support", "relationship_reading", "clarification"}:
            return "先承接 main 对用户的回应，再补一个不同的新角度。"
        return "先接前一位的话，再补一个不同的新角度。"


    def _ranked_ids_from_section(self, result: Dict[str, Any], section: str) -> List[str]:
        ranking = result.get("ranking", {}) or {}
        ids: List[str] = []
        for item in ranking.get(section, []) or []:
            agent_id = item.get("agent_id")
            if agent_id and agent_id not in ids:
                ids.append(agent_id)
        return ids

    def _preferred_main_order_for_task(self, task_type: Optional[str]) -> List[str]:
        if task_type == "clarification":
            return ["sheldon"]
        if task_type in {"decision_support", "practical_help"}:
            return ["leonard", "sheldon"]
        if task_type == "light_trouble":
            return ["penny", "leonard"]
        if task_type in {"emotional_support", "relationship_reading"}:
            return ["penny", "leonard", "sheldon"]
        return []

    def _pick_preferred_main_for_task(self, result: Dict[str, Any], task_type: Optional[str], agent_map: Dict[str, Agent]) -> Optional[str]:
        preferred = self._preferred_main_order_for_task(task_type)
        if not preferred:
            return None
        ranked_main = self._ranked_ids_from_section(result, "main")
        current_main = self._current_main_id(result)
        if current_main in preferred:
            return current_main
        for agent_id in preferred:
            if agent_id in ranked_main and agent_id in agent_map:
                return agent_id
        for agent_id in preferred:
            if agent_id in agent_map:
                return agent_id
        return None

    def _rewrite_roles_for_tasktype(self, result: Dict[str, Any], bundle: TopicBundle, selected_main: str, reason: str) -> None:
        payload = self._last_normalized_payload or {}
        agents = self._parse_agents(payload.get("agent_list", []) or [])
        agent_map = {agent.agent_id: agent for agent in agents}
        if selected_main not in agent_map:
            return

        old_roles = result.get("role_assignment", []) or []
        current_supp = self._current_supplement_id(result)
        ranked_supp = self._ranked_ids_from_section(result, "supplement")

        selected_supp = None
        if current_supp and current_supp != selected_main and current_supp in agent_map:
            selected_supp = current_supp
        if not selected_supp:
            for agent_id in ranked_supp:
                if agent_id != selected_main and agent_id in agent_map:
                    selected_supp = agent_id
                    break
        if not selected_supp:
            for agent_id in agent_map:
                if agent_id != selected_main:
                    selected_supp = agent_id
                    break

        role_assignment: List[Dict[str, str]] = [{"agent_id": selected_main, "role": ROLE_MAIN}]
        if selected_supp:
            role_assignment.append({"agent_id": selected_supp, "role": ROLE_SUPPLEMENT})

        used = {item["agent_id"] for item in role_assignment}
        for role_name in (ROLE_CHECK, ROLE_SUMMARY):
            for item in old_roles:
                agent_id = item.get("agent_id")
                if item.get("role") == role_name and agent_id and agent_id not in used and agent_id in agent_map:
                    role_assignment.append({"agent_id": agent_id, "role": role_name})
                    used.add(agent_id)

        speaker_order = [x["agent_id"] for x in role_assignment]
        check_reason = (result.get("check_trigger", {}) or {}).get("reason")
        summary_reason = (result.get("summary_trigger", {}) or {}).get("reason")
        relation_info = (result.get("diagnostics", {}) or {}).get("relation_info")

        execution_steps: List[Dict[str, Any]] = []
        for idx, item in enumerate(role_assignment, start=1):
            agent_id = item["agent_id"]
            role = item["role"]
            agent = agent_map.get(agent_id)
            if agent is None:
                continue
            step_address = self._build_step_address_spec(
                role=role,
                agent_id=agent_id,
                speaker_order=speaker_order,
                agent_map=agent_map,
                relation_info=relation_info,
                summary_reason=summary_reason,
                bundle=bundle,
            )
            step_target = self._build_step_target_spec(
                role=role,
                agent_id=agent_id,
                speaker_order=speaker_order,
                agent_map=agent_map,
                payload=payload,
                address_to=step_address.get("address_to", []),
                relation_info=relation_info,
                summary_reason=summary_reason,
                bundle=bundle,
            )
            execution_steps.append({
                "step_id": idx,
                "agent_id": agent_id,
                "role": role,
                "instruction": self._instruction_for_role(
                    role=role,
                    agent=agent,
                    payload=payload,
                    check_reason=check_reason,
                    summary_reason=summary_reason,
                    relation_info=relation_info,
                    bundle=bundle,
                ),
                **step_address,
                "target": step_target,
            })

        result["role_assignment"] = role_assignment
        result["speaker_order"] = speaker_order
        result["quota"] = {"max_speakers": len(speaker_order), "per_agent_max_turn": 1}
        result["skip_mute"] = self._build_skip_mute(agents, speaker_order, {}, set())

        final_plan = result.get("final_plan", {}) or {}
        planner_meta = final_plan.get("planner_meta", {}) or {}
        planner_meta.update({
            "tasktype_role_repair_applied": True,
            "tasktype_role_repair_reason": reason,
            "tasktype_role_repair_selected_main": selected_main,
            "tasktype_role_repair_selected_supplement": selected_supp,
        })
        final_plan.update({
            "selected_agents": speaker_order,
            "execution_steps": execution_steps,
            "planner_meta": planner_meta,
        })
        result["final_plan"] = final_plan

        ranking = result.get("ranking", {}) or {}
        decision = ranking.get("decision", {}) or {}
        decision.update({
            "main_selected": selected_main,
            "supplements_selected": [selected_supp] if selected_supp else [],
            "tasktype_role_repair_applied": True,
            "tasktype_role_repair_reason": reason,
        })
        ranking["decision"] = decision
        result["ranking"] = ranking

        diagnostics = result.get("diagnostics", {}) or {}
        diagnostics["step_targets"] = [step.get("target", {}) for step in execution_steps]
        diagnostics["tasktype_role_repair"] = {
            "applied": True,
            "reason": reason,
            "selected_main": selected_main,
            "selected_supplement": selected_supp,
        }
        result["diagnostics"] = diagnostics

    def _maybe_repair_role_by_tasktype(self, result: Dict[str, Any], bundle: TopicBundle, task_type: Optional[str]) -> None:
        if (result.get("summary_trigger", {}) or {}).get("triggered"):
            return
        if (result.get("check_trigger", {}) or {}).get("triggered"):
            return
        payload = self._last_normalized_payload or {}
        agents = self._parse_agents(payload.get("agent_list", []) or [])
        agent_map = {agent.agent_id: agent for agent in agents}
        selected_main = self._pick_preferred_main_for_task(result, task_type, agent_map)
        current_main = self._current_main_id(result)
        if selected_main and current_main and selected_main != current_main:
            self._rewrite_roles_for_tasktype(
                result=result,
                bundle=bundle,
                selected_main=selected_main,
                reason=f"task_type={task_type} prefers {selected_main} over {current_main}",
            )

    def _apply_refined_step_metadata(self, result: Dict[str, Any], bundle: TopicBundle) -> None:
        upstream_task_type = (self._last_normalized_payload or {}).get("task_type")
        task_type = self._refine_public_like_task_type(bundle, upstream_task_type)
        self._maybe_repair_role_by_tasktype(result, bundle, task_type)
        seriousness = self._refined_seriousness(bundle, task_type)
        subtype = self._refined_subtype(bundle, task_type)
        refined_intent_label = self._refined_intent_label(bundle, task_type)

        final_plan = result.get("final_plan", {}) or {}
        execution_steps = final_plan.get("execution_steps", []) or []
        for step in execution_steps:
            role = step.get("role")
            if role == ROLE_MAIN:
                step["task_type"] = task_type
                step["seriousness"] = seriousness
                step["address_style"] = self._main_address_style(task_type)
                step["opening_hint"] = self._main_opening_hint(bundle, task_type, subtype=subtype)
            elif role == ROLE_SUPPLEMENT:
                step["task_type"] = task_type
                step["seriousness"] = seriousness
                step["address_style"] = self._supplement_address_style(task_type)
                step["opening_hint"] = self._supplement_opening_hint(task_type, subtype=subtype)
        final_plan["execution_steps"] = execution_steps

        planner_meta = final_plan.get("planner_meta", {}) or {}
        planner_meta.update({
            "boundary_prior_mode": "frozen_from_v5",
            "refined_task_type": task_type,
            "refined_seriousness": seriousness,
            "refined_intent_label": refined_intent_label,
            "refined_subtype": subtype,
            "upstream_task_type": upstream_task_type,
        })
        final_plan["planner_meta"] = planner_meta
        result["final_plan"] = final_plan

        ranking = result.get("ranking", {}) or {}
        for section in ["main", "supplement"]:
            entries = ranking.get(section, []) or []
            for entry in entries:
                raw_label = entry.get("best_main_intent")
                entry["best_main_intent_label"] = self._refined_intent_label(bundle, task_type, raw_label=raw_label)
                entry["refined_task_type"] = task_type
                entry["refined_seriousness"] = seriousness
                entry["refined_subtype"] = subtype
        decision = ranking.get("decision", {}) or {}
        decision.update({
            "boundary_prior_mode": "frozen_from_v5",
            "refined_task_type": task_type,
            "refined_seriousness": seriousness,
            "refined_intent_label": refined_intent_label,
            "refined_subtype": subtype,
            "upstream_task_type": upstream_task_type,
        })
        ranking["decision"] = decision
        result["ranking"] = ranking

        text = self._bundle_text(bundle)
        diagnostics = result.get("diagnostics", {}) or {}
        task_debug = diagnostics.get("tasktype_debug", {}) or {}
        task_debug.update({
            "task_type": task_type,
            "topic_seriousness": seriousness,
            "step_metadata": [
                {
                    "step_id": step.get("step_id"),
                    "agent_id": step.get("agent_id"),
                    "role": step.get("role"),
                    "task_type": step.get("task_type"),
                    "topic_seriousness": step.get("seriousness"),
                    "address_style": step.get("address_style"),
                    "opening_hint": step.get("opening_hint"),
                }
                for step in execution_steps
                if step.get("role") in {ROLE_MAIN, ROLE_SUPPLEMENT}
            ],
            "boundary_prior_mode": "frozen_from_v5",
            "boundary_prior_frozen": True,
            "refined_task_type": task_type,
            "refined_seriousness": seriousness,
            "refined_intent_label": refined_intent_label,
            "refined_subtype": subtype,
            "upstream_task_type": upstream_task_type,
            "cue_hits": {
                "attention_behavior": self._cue_hits(text, self.attention_behavior_cues),
                "help_request": self._cue_hits(text, self.help_request_cues),
                "open_view": self._cue_hits(text, self.open_view_cues),
                "open_discussion_strong": self._cue_hits(text, self.open_discussion_strong_cues),
                "value_discussion": self._cue_hits(text, self.value_discussion_cues),
                "emotion_distress": self._cue_hits(text, self.emotion_distress_cues),
                "relationship": self._cue_hits(text, self.relationship_cues),
                "self_feeling_relation": self._cue_hits(text, self.self_feeling_relation_cues),
                "relationship_reading_strong": self._cue_hits(text, self.relationship_reading_strong_cues),
                "ai_work": self._cue_hits(text, self.ai_work_cues),
            },
            "intent_label_map": {**self.intent_display_labels, **self.refined_intent_display_labels},
            "upstream_alignment": (self._last_normalized_payload or {}).get("_upstream_alignment", {}),
        })
        diagnostics["tasktype_debug"] = task_debug
        result["diagnostics"] = diagnostics

    def plan(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        normalized = self._normalize_payload_from_upstream(payload)
        self._last_normalized_payload = copy.deepcopy(normalized)
        result = super().plan(normalized)
        bundle = self._parse_topic_bundle(normalized)

        self._maybe_apply_round_level_team_utility(result, bundle)
        self._apply_refined_step_metadata(result, bundle)
        return result


__all__ = [
    "Agent",
    "TopicBundle",
    "MinimalOrchestrator",
    "ROLE_MAIN",
    "ROLE_SUPPLEMENT",
    "ROLE_CHECK",
    "ROLE_SUMMARY",
    "LightweightHashEmbedder",
    "cosine_similarity",
    "tokenize_mixed_text",
]
