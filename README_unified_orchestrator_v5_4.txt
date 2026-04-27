# demo_orchestrator_unified_v5_4.py 使用说明

本文件是单文件整合版调度器，测试代码和样本代码无需修改。

整合内容：
1. 基础调度器：main / supplement / check / summary / skip / return / end 路径。
2. query management：effective_query 权重、intent_profile、query_management_debug。
3. task type / boundary：上游字段对齐、relationship_reading / emotional_support / open_discussion / practical_help 边界修正。
4. round-level rerank：仅在近分边界触发，并加入 switch_min_gain 保护带。

运行示例：
python planner_regression_suite_role_intent_v3_3.py ^
  --orchestrator-module demo_orchestrator_unified_v5_4.py ^
  --sample-cases-module sample_cases_tasktype_v5_2.py ^
  --txt-output outputs\\unified_v5_4_report.txt ^
  --json-output outputs\\unified_v5_4_report.json

注意：
- sample_cases_tasktype_v5_2.py 仍依赖 sample_cases_tasktype_v5_1.py；如果本地没有 v5_1 文件，需要放在同一目录或改为你本地已有的 sample cases 文件。
- 新文件不再依赖 demo_orchestrator_main_tiebreak.py、demo_orchestrator_query_management_debug.py、demo_orchestrator_full_tasktype_boundary_v5_2.py 等调度器模块。
