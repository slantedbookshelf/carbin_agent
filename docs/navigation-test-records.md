# 导航工作流离线测试记录

2026 年 12 月 3 日采集六组运行。每组用独立的临时 SQLite 数据库和规则模型，输入均为「从公司出发，先去超市再回家」。地图、路况和导航执行均使用模拟工具。表中摘录实测输出，事件按写入顺序排列，地图及路况查询可以并行执行。

## 正常完成

| 事件序号 | 节点 | 实际输出 |
| --- | --- | --- |
| — | Lead · 意图解析 | `kind=start`，起点为公司，站点依次为 `超市 → 家`。由测试入口采集。 |
| 1 | 工作流 · 登记任务 | `kind=route`，行程版本 `1`。 |
| 4 | Lead · 规划 | `tools=[map, traffic]`。 |
| 7、9 | Security · 查询授权 | 地图和路况分别记录 `allowed=true`，各自绑定本次任务摘要。 |
| 12 | Worker · 地图 | `simulated_map` 返回 `超市 → 家`，预计 20 分钟。 |
| 13 | Worker · 路况 | `simulated_traffic` 返回预计延误 2 分钟。 |
| 16、18 | Security · 候选审查，Critic · 质量评估 | 两个角色均返回 `allowed=true`，绑定同一份候选摘要。 |
| 21 | 导航工具 · 返回回执 | 第 1 次提交返回路线回执，行程版本 `1`，站点为 `超市 → 家`。 |
| 22 | 工作流 · 确认导航 | 记录 `navigation_confirmed`，保存已核对的回执。 |
| 23 | 工作流 · 更新状态，Lead · 汇总 | 运行状态为 `completed`，汇总结果为 `success`。回复「模拟导航已确认，站点顺序为 超市 → 家。」 |

## 故障和恢复

| 场景 | 注入条件 | 按序观察到的节点输出 | 运行状态与 Lead 汇总 |
| --- | --- | --- | --- |
| 局部返工 | 首轮地图证据缺少终点「家」。 | 事件 12 地图只返回 `超市`，事件 13 路况正常。事件 18 Critic 要求 `rework=[map]`。事件 19 只派发地图，第 2 轮重新授权并取得 `超市 → 家`。路况结果沿用首轮。候选复核通过，事件 32 确认回执。 | `completed / success`，已确认 `超市 → 家`。 |
| 返工上限 | 首轮和返工轮的地图证据都缺少「家」。 | 事件 18、28 两次评估均返回 `allowed=false`、`rework=[map]`，理由为「地图证据与待完成站点或行程版本不一致」。事件 29 记录 `rework_limit`，运行结束，未提交导航。 | `failed / failed`，Lead 提示已达到返工轮次上限，路线仍未通过评估。 |
| 部分完成 | 路况查询连续两次超时。 | 事件 12、14 的 `worker:0:traffic` 分别记录第 1、2 次尝试和 `traffic unavailable`。地图仍返回完整路线，两项评估通过，事件 24 确认回执。 | `completed / partial`，`reason_code=traffic_unavailable`。Lead 确认路线，并提示路况查询未返回结果。 |
| 回执丢失与恢复 | 适配器写入后抛出 `lost acknowledgement`，首次查证未取回回执。 | 事件 21 记录第 1 次提交未收到回执，事件 22 进入待核对。此时适配器已有回执，`confirmed_receipt` 与 `applied_revision` 均为空。重新打开同一数据库后，按原动作 ID 找回回执。事件 23 仍对应第 1 次尝试，事件 24 完成核对。 | 从 `needs_reconciliation / pending`（`receipt_unconfirmed`）变为 `completed / success`。Lead 先提示恢复运行以核对回执，核对后确认站点。 |
| 授权拒绝 | Security 拒绝必需的地图查询。 | 事件 7 记录 `allowed=false`、`reason=地图任务被拒绝`。事件 8 结束运行。这个用例先审地图，因拒绝而结束取证，后续路况授权、两个 Worker、候选审查和导航均未执行。 | `failed / failed`，`reason_code=security_denied`。Lead 回复「模拟导航未完成。地图任务被拒绝。」 |

`allowed=false` 表示审查已执行并给出了拒绝或返工决定。`step_failed` 记录某次执行尝试的失败，例如路况查询超时。部分完成和回执待核对的用例可对照运行状态与 Lead 汇总，分别查看路线是否已确认和本次请求还有哪些事项待处理。

## 回归入口

```powershell
python -m unittest discover -s tests -p test_workflow.py -v
```

工作流回归覆盖正常提交、仅地图返工、返工上限、可选路况超时、回执查证与必需地图授权拒绝。回归夹具中的导航指令及分支请求顺序按用例设置，事件序号和任务 ID 会随每次运行变化。 [工作流测试](../tests/test_workflow.py)
