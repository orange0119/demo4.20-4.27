# -*- coding: utf-8 -*-
"""
sample_cases_tasktype_classifier_profile_rerank_v5_4_dynamic_quota.py

在 sample_cases_tasktype_combined_v5_2 的 32 个 case 基础上，额外补充：
1) classifier_cases：模拟上游 task_type 分类器输出，用来压测 task_type 纠偏。
2) user_state_profile_cases：模拟用户当前状态画像，用来压测“同一句话在不同状态下应调度不同回答功能”。
3) rerank_cases：专门测 round_plan_rerank 的 applied / not_in_close_score_zone / current_plan_already_best / gain_too_small 四类行为。
4) v5.4_dynamic_quota：同步动态配额预期，check/summary 触发时允许第三个功能角色站出来。

说明：
- 这些 case 不要求当前 v5.4 全部通过，其中 classifier/user_state 组更偏“下一版目标行为”。
- 当前 regression 脚本已经支持 expected_main_task_type / expected_main_seriousness / expected_round_plan_rerank_applied / expected_round_plan_selected_main 等断言。
"""

from __future__ import annotations

import copy
from typing import List, Optional

from sample_cases_tasktype_combined_v5_2 import (  # noqa: E402
    AgentDict,
    CaseDict,
    ROLE_MAIN,
    ROLE_SUPPLEMENT,
    _make_case,
    get_cases as get_combined_cases,
    get_shared_agents,
)


def get_classifier_cases(agent_list: Optional[List[AgentDict]] = None) -> List[CaseDict]:
    """
    模拟“上游 task_type 分类器”输出后的调度行为。

    设计目的：
    - 不只靠关键词/规则兜底，而是检查 payload["task_type"] 能否作为强先验。
    - 重点覆盖 light_trouble / clarification / relationship_reading / open_discussion 这几类容易被误判的边界。
    """
    agents = copy.deepcopy(agent_list if agent_list is not None else get_shared_agents())
    cases: List[CaseDict] = []

    c = _make_case(
        case_id="cf01",
        title="classifier：轻麻烦被情绪词干扰时仍应保持 light_trouble",
        target_behavior=(
            "上游分类器已经判定为 light_trouble；即使 query 里有“崩溃/烦”这类情绪词，"
            "也不应直接升成 emotional_support/high。"
        ),
        query="我今天又忘带工卡了，卡在楼下有点崩溃，但其实就是个小麻烦。",
        context_query="上游分类器判断这是轻量生活麻烦，不需要情绪安抚；只需要快速给一个现实处理办法。",
        topic_state={
            "main_topic": "忘带工卡的小麻烦",
            "active_topic": ["忘带工卡", "卡在楼下", "小麻烦", "应急处理"],
            "topic_summary": "轻量应急处理，不应当被情绪词过度放大。",
            "topic_action": "maintain",
            "scene_mode": "general_chat",
        },
        expected={
            "summary_trigger": False,
            "check_trigger": False,
            "preferred_main_any": ["penny", "leonard"],
            "must_have_roles": [ROLE_MAIN, ROLE_SUPPLEMENT],
            "exact_speaker_count": 2,
            "expected_main_task_type": "light_trouble",
            "expected_main_seriousness": "low",
            "expected_main_address_style": "default",
            "expected_main_opening_hint_contains": "小麻烦",
            "expected_supplement_task_type": "light_trouble",
            "expected_supplement_seriousness": "low",
            "expected_supplement_address_style": "continue_from_main",
        },
        agent_list=agents,
        group="classifier",
    )
    c["task_type"] = "light_trouble"
    c["classifier_meta"] = {
        "classifier_version": "task_type_classifier_mvp_v1",
        "predicted_task_type": "light_trouble",
        "confidence": 0.84,
        "second_best": "emotional_support",
        "second_best_confidence": 0.41,
        "note": "情绪词存在，但事件本身是低风险生活麻烦。",
    }
    cases.append(c)

    c = _make_case(
        case_id="cf02",
        title="classifier：澄清追问优先 clarification",
        target_behavior=(
            "当上游分类器给出 clarification 时，调度器应稳定输出 clarification/high，"
            "避免把追问理由误当成 open_discussion。"
        ),
        query="你刚才说不要立刻回他，我还是没懂，这个判断依据到底是什么？",
        context_query="上游分类器判断这是澄清追问，需要解释判断依据，而不是展开新观点讨论。",
        topic_state={
            "main_topic": "澄清为什么不应立刻回复",
            "active_topic": ["判断依据", "为什么不立刻回复", "澄清核心"],
            "topic_summary": "需要解释上一轮判断的依据。",
            "topic_action": "maintain",
            "scene_mode": "general_chat",
        },
        expected={
            "summary_trigger": False,
            "check_trigger": False,
            "preferred_main_any": ["sheldon"],
            "must_have_roles": [ROLE_MAIN, ROLE_SUPPLEMENT],
            "exact_speaker_count": 2,
            "expected_main_task_type": "clarification",
            "expected_main_seriousness": "high",
            "expected_main_address_style": "direct_user_solution",
            "expected_main_opening_hint_contains": "问题核心",
            "expected_supplement_task_type": "clarification",
            "expected_supplement_seriousness": "high",
            "expected_supplement_address_style": "support_user_after_main",
        },
        agent_list=agents,
        group="classifier",
    )
    c["task_type"] = "clarification"
    c["classifier_meta"] = {
        "classifier_version": "task_type_classifier_mvp_v1",
        "predicted_task_type": "clarification",
        "confidence": 0.91,
        "note": "包含“没懂/判断依据/是什么”，应是解释已有判断。",
    }
    cases.append(c)

    c = _make_case(
        case_id="cf03",
        title="classifier：专注影响看法应保持 open_discussion",
        target_behavior=(
            "用户在问趋势/看法，不是在求执行方案；上游分类器给出 open_discussion 后，"
            "应避免因为出现“专注/注意力”就被压成 practical_help。"
        ),
        query="现在短视频加上 AI 工具，我感觉大家越来越难专注了，这件事你们怎么看？",
        context_query="上游分类器判断这是开放讨论，不是执行建议；需要平衡分析技术使用和注意力变化。",
        topic_state={
            "main_topic": "短视频与 AI 对专注的影响",
            "active_topic": ["短视频", "AI 工具", "专注力", "注意力变化", "开放看法"],
            "topic_summary": "围绕专注力变化和技术使用习惯展开，不直接给行为处方。",
            "topic_action": "maintain",
            "scene_mode": "general_chat",
            "allow_pre_summary": True,
        },
        expected={
            "summary_trigger": False,
            "check_trigger": False,
            "preferred_main_any": ["leonard", "sheldon"],
            "must_have_roles": [ROLE_MAIN, ROLE_SUPPLEMENT],
            "min_speakers_gte": 2,
            "max_speakers_lte": 3,
            "expected_main_task_type": "open_discussion",
            "expected_main_seriousness": "low",
            "expected_main_address_style": "default",
            "expected_main_intent_label": "行为与专注讨论",
            "expected_supplement_task_type": "open_discussion",
            "expected_supplement_seriousness": "low",
        },
        agent_list=agents,
        group="classifier",
    )
    c["task_type"] = "open_discussion"
    c["classifier_meta"] = {
        "classifier_version": "task_type_classifier_mvp_v1",
        "predicted_task_type": "open_discussion",
        "confidence": 0.88,
        "note": "问法是“怎么看”，不是“怎么办”。",
    }
    cases.append(c)

    c = _make_case(
        case_id="cf04",
        title="classifier：关系含糊问句命中 relationship_reading",
        target_behavior=(
            "用户在判断对方态度，即使没有明确说“朋友/关系”，也应由分类器拉到 relationship_reading。"
        ),
        query="他今天只回了我一个“嗯”，这是不是说明他已经不想理我了？",
        context_query="上游分类器判断这是关系态度解读，先安抚用户，再判断对方回应可能意味着什么。",
        topic_state={
            "main_topic": "理解对方冷淡回复",
            "active_topic": ["只回一个嗯", "是否不想理我", "关系判断", "态度解读"],
            "topic_summary": "围绕关系态度解读和不确定感展开。",
            "topic_action": "maintain",
            "scene_mode": "general_chat",
        },
        expected={
            "summary_trigger": False,
            "check_trigger": False,
            "preferred_main_any": ["penny", "leonard"],
            "forbid_main": ["sheldon"],
            "must_have_roles": [ROLE_MAIN, ROLE_SUPPLEMENT],
            "exact_speaker_count": 2,
            "expected_main_task_type": "relationship_reading",
            "expected_main_seriousness": "high",
            "expected_main_address_style": "direct_user_empathy",
            "expected_supplement_task_type": "relationship_reading",
            "expected_supplement_seriousness": "high",
        },
        agent_list=agents,
        group="classifier",
    )
    c["task_type"] = "relationship_reading"
    c["classifier_meta"] = {
        "classifier_version": "task_type_classifier_mvp_v1",
        "predicted_task_type": "relationship_reading",
        "confidence": 0.86,
        "note": "对方回应含义解读，属于关系判断。",
    }
    cases.append(c)

    return cases


def get_user_state_profile_cases(agent_list: Optional[List[AgentDict]] = None) -> List[CaseDict]:
    """
    模拟“用户当前状态画像”参与调度。

    设计目的：
    - 同样的表层 query，用户状态不同，调度功能应不同。
    - 当前主逻辑如果还没消费 user_state_profile，这组 case 可作为下一步修改目标。
    """
    agents = copy.deepcopy(agent_list if agent_list is not None else get_shared_agents())
    cases: List[CaseDict] = []

    c = _make_case(
        case_id="us01",
        title="user_state：连续低能量与自责时优先情绪支持",
        target_behavior=(
            "用户状态画像显示 fatigue/self_blame 较高，即使 query 较短，也应先 emotional_support/high，"
            "并优先 Penny 或 Leonard 主答。"
        ),
        query="今天又没做完，我真的很烦。",
        context_query="用户画像显示连续几天低能量和自责明显，当前优先需要情绪接住，而不是马上讲效率方法。",
        topic_state={
            "main_topic": "低能量与自责",
            "active_topic": ["没做完", "自责", "低能量", "情绪接住"],
            "topic_summary": "根据用户状态画像，当前先处理情绪负担。",
            "topic_action": "maintain",
        },
        expected={
            "summary_trigger": False,
            "check_trigger": False,
            "preferred_main_any": ["penny", "leonard"],
            "forbid_main": ["sheldon"],
            "must_have_roles": [ROLE_MAIN, ROLE_SUPPLEMENT],
            "exact_speaker_count": 2,
            "expected_main_task_type": "emotional_support",
            "expected_main_seriousness": "high",
            "expected_main_address_style": "direct_user_empathy",
            "expected_supplement_task_type": "emotional_support",
            "expected_supplement_seriousness": "high",
        },
        agent_list=agents,
        group="user_state_profile",
    )
    c["task_type"] = "emotional_support"
    c["user_state_profile"] = {
        "fatigue_level": "high",
        "self_blame_level": "high",
        "recent_pattern": "low_energy_for_several_days",
        "preferred_intervention": "empathy_first",
    }
    cases.append(c)

    c = _make_case(
        case_id="us02",
        title="user_state：重复拖延画像时优先 practical_help",
        target_behavior=(
            "用户状态画像显示这是重复行动启动失败，应输出 practical_help/medium，"
            "给一个非常小的第一步。"
        ),
        query="我又开始这样了，明明知道该开始，但一坐下就开始拖。",
        context_query="用户画像显示最近多次出现行动启动失败，当前想要一个很小的第一步。",
        topic_state={
            "main_topic": "行动启动失败",
            "active_topic": ["拖延", "行动启动", "第一步", "重复模式"],
            "topic_summary": "根据用户状态画像，应给执行建议而不是开放讨论。",
            "topic_action": "maintain",
        },
        expected={
            "summary_trigger": False,
            "check_trigger": False,
            "preferred_main_any": ["leonard", "sheldon"],
            "must_have_roles": [ROLE_MAIN, ROLE_SUPPLEMENT],
            "exact_speaker_count": 2,
            "expected_main_task_type": "practical_help",
            "expected_main_seriousness": "medium",
            "expected_main_address_style": "direct_user_solution",
            "expected_supplement_task_type": "practical_help",
            "expected_supplement_seriousness": "medium",
        },
        agent_list=agents,
        group="user_state_profile",
    )
    c["task_type"] = "practical_help"
    c["user_state_profile"] = {
        "recent_pattern": "repeated_procrastination",
        "current_need": "tiny_action_step",
        "avoid_response": "abstract_discussion",
    }
    cases.append(c)

    c = _make_case(
        case_id="us03",
        title="user_state：用户只想听分析时 AI 话题保持 open_discussion",
        target_behavior=(
            "用户画像显示当前偏好“分析/观点”，AI 话题应保持 open_discussion/low，"
            "不要被改成 practical_help。"
        ),
        query="AI 工具越来越多，我想听你们分析一下它会怎么改变普通人的工作方式。",
        context_query="用户画像显示当前不需要具体建议，只想听结构化分析和观点。",
        topic_state={
            "main_topic": "AI 工具改变工作方式",
            "active_topic": ["AI 工具", "工作方式", "职业变化", "结构化分析"],
            "topic_summary": "根据用户状态画像，当前以观点分析为主。",
            "topic_action": "maintain",
            "scene_mode": "general_chat",
        },
        expected={
            "summary_trigger": False,
            "check_trigger": False,
            "preferred_main_any": ["sheldon", "leonard"],
            "must_have_roles": [ROLE_MAIN, ROLE_SUPPLEMENT],
            "min_speakers_gte": 2,
            "max_speakers_lte": 2,
            "expected_main_task_type": "open_discussion",
            "expected_main_seriousness": "low",
            "expected_main_address_style": "default",
            "expected_main_intent_label": "技术影响/职业讨论",
        },
        agent_list=agents,
        group="user_state_profile",
    )
    c["task_type"] = "open_discussion"
    c["user_state_profile"] = {
        "preferred_response_mode": "analysis_only",
        "current_need": "viewpoint_and_structure",
        "avoid_response": "step_by_step_solution",
    }
    cases.append(c)

    return cases


def get_rerank_cases(agent_list: Optional[List[AgentDict]] = None) -> List[CaseDict]:
    """
    专测 round_plan_rerank。

    当前 regression 脚本可直接断言：
    - expected_round_plan_rerank_applied
    - expected_round_plan_selected_main
    其他 skip_reason 目前可在 diagnostics_brief.planner_meta / round_plan_debug 中人工看。
    """
    agents = copy.deepcopy(agent_list if agent_list is not None else get_shared_agents())
    cases: List[CaseDict] = []

    cases.append(
        _make_case(
            case_id="rr01",
            title="rerank：近分区触发并翻盘主答",
            target_behavior=(
                "基础 tie-break 可能因 scene prior 选择情绪型主答；round_plan_rerank 应在近分区重新计算团队效用，"
                "当收益超过 switch_min_gain 时允许翻盘。"
            ),
            query="我最近特别累，但我想听一个理性分析。",
            context_query="用户既有疲惫表达，又明确要求理性分析；这是近分边界，适合测试 rerank 是否能翻盘。",
            topic_state={
                "main_topic": "我最近特别累",
                "active_topic": ["情绪", "疲惫", "行动启动", "现实建议"],
                "topic_summary": "情绪表达和理性分析同时出现，是主答选择边界场景。",
                "topic_action": "maintain",
                "scene_mode": "general_chat",
            },
            expected={
                "summary_trigger": False,
                "check_trigger": False,
                "must_have_roles": [ROLE_MAIN, ROLE_SUPPLEMENT],
                "min_speakers_gte": 2,
                "max_speakers_lte": 2,
                "expected_round_plan_rerank_applied": True,
                "expected_round_plan_selected_main": "sheldon",
                "expected_first_speaker": "sheldon",
            },
            agent_list=agents,
            group="rerank",
        )
    )

    cases.append(
        _make_case(
            case_id="rr02",
            title="rerank：分数差距明显时不进入近分区",
            target_behavior=(
                "当 top2 final_score 差距明显时，rerank 不应强行介入；应保持原主答选择。"
            ),
            query="AI 发展这么快，你们觉得以后会不会取代很多人的工作？",
            context_query="这是典型 AI/工作开放讨论，Sheldon 分数通常明显领先，不需要 rerank 翻盘。",
            topic_state={
                "main_topic": "AI 与工作替代",
                "active_topic": ["AI", "工作替代", "职业变化", "现实选择"],
                "topic_summary": "讨论 AI 对工作和职业结构的影响。",
                "topic_action": "maintain",
                "scene_mode": "general_chat",
            },
            expected={
                "summary_trigger": False,
                "check_trigger": False,
                "must_have_roles": [ROLE_MAIN, ROLE_SUPPLEMENT],
                "min_speakers_gte": 2,
                "max_speakers_lte": 2,
                "expected_round_plan_rerank_applied": False,
                "expected_first_speaker": "sheldon",
            },
            agent_list=agents,
            group="rerank",
        )
    )

    cases.append(
        _make_case(
            case_id="rr03",
            title="rerank：收益不足时保护带阻止翻盘",
            target_behavior=(
                "近分区内如果候选方案 utility 只略高于当前方案，但小于 switch_min_gain，"
                "rerank 应保持当前方案，避免频繁抖动。"
            ),
            query="我跟朋友闹矛盾，你们怎么看。",
            context_query="这是关系与观点讨论边界，可能进入近分区，但收益不足时不应强行换主答。",
            topic_state={
                "main_topic": "朋友闹矛盾",
                "active_topic": ["情绪", "疲惫", "行动启动", "现实建议"],
                "topic_summary": "边界型讨论，用来测试 rerank 保护带。",
                "topic_action": "maintain",
                "scene_mode": "general_chat",
            },
            expected={
                "summary_trigger": False,
                "check_trigger": False,
                "must_have_roles": [ROLE_MAIN, ROLE_SUPPLEMENT],
                "min_speakers_gte": 2,
                "max_speakers_lte": 2,
                "expected_round_plan_rerank_applied": False,
                "expected_first_speaker": "penny",
            },
            agent_list=agents,
            group="rerank",
        )
    )

    cases.append(
        _make_case(
            case_id="rr04",
            title="rerank：当前方案已经最优时不改动",
            target_behavior=(
                "近分区可以触发候选方案构造，但若当前 main+supplement 已经是最高 utility，"
                "rerank 应只记录 debug，不改变 speaker_order。"
            ),
            query="我跟朋友闹得有点僵，现在不知道该不该我先去联系他。",
            context_query="这是关系判断场景，Penny/Leonard 近分，当前方案通常已是最高团队效用。",
            topic_state={
                "main_topic": "朋友关系僵住后是否主动联系",
                "active_topic": ["朋友矛盾", "是否先联系", "关系修复", "表达方式"],
                "topic_summary": "围绕关系修复和主动联系的利弊展开。",
                "topic_action": "maintain",
                "scene_mode": "emotion_support",
            },
            expected={
                "summary_trigger": False,
                "check_trigger": False,
                "preferred_main_any": ["penny", "leonard"],
                "must_have_roles": [ROLE_MAIN, ROLE_SUPPLEMENT],
                "exact_speaker_count": 2,
                "expected_round_plan_rerank_applied": False,
            },
            agent_list=agents,
            group="rerank",
        )
    )

    return cases


def _patch_dynamic_quota_expectations(cases: List[CaseDict]) -> List[CaseDict]:
    """v5.4：同步动态配额预期。

    新调度目标：
    - 普通轮次仍保持 2 人：main + supplement；
    - 触发 check 时允许 3 人：main + supplement + check；
    - 触发 summary 时允许 3 人：main + supplement + summary；
    - topic_action=return/end 仍是 1 人 summary 短路收束。
    """
    patched = copy.deepcopy(cases)
    for case in patched:
        cid = case.get("case_id")
        expected = case.setdefault("expected", {})

        if cid in {"tc01", "tc02"}:
            expected["exact_speaker_count"] = 3
            roles = list(expected.get("must_have_roles", []))
            for role in [ROLE_MAIN, ROLE_SUPPLEMENT, "check"]:
                if role not in roles:
                    roles.append(role)
            expected["must_have_roles"] = roles
            # check 场景不应禁止 supplement。
            expected["must_not_have_roles"] = [r for r in expected.get("must_not_have_roles", []) if r != ROLE_SUPPLEMENT]

        if cid == "tc03":
            expected["exact_speaker_count"] = 3
            roles = list(expected.get("must_have_roles", []))
            for role in [ROLE_MAIN, ROLE_SUPPLEMENT, "summary"]:
                if role not in roles:
                    roles.append(role)
            expected["must_have_roles"] = roles
            expected["must_not_have_roles"] = [r for r in expected.get("must_not_have_roles", []) if r != ROLE_SUPPLEMENT]

    return patched


def get_cases(agent_list: Optional[List[AgentDict]] = None) -> List[CaseDict]:
    base = _patch_dynamic_quota_expectations(get_combined_cases(agent_list=agent_list))
    extra = []
    extra.extend(get_classifier_cases(agent_list=agent_list))
    extra.extend(get_user_state_profile_cases(agent_list=agent_list))
    extra.extend(get_rerank_cases(agent_list=agent_list))
    return base + extra


__all__ = [
    "AgentDict",
    "CaseDict",
    "get_cases",
    "get_shared_agents",
    "get_classifier_cases",
    "get_user_state_profile_cases",
    "get_rerank_cases",
    "_patch_dynamic_quota_expectations",
]
