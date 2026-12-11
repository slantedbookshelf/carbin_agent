# Carbin Agent 代码导读

Carbin 是一个智能座舱原型。它把用户的话转换成结构化指令，再交给导航、车控、天气、聊天或音乐处理。导航需要经过规划、取证、审查和回执确认。开启 `--memory` 后，还会维护会话、分段行程和司机记忆。

下面按目录说明 62 个 Python 文件（含 14 个测试）、4 个网页文件，以及配置样例与两个 MCP Skill 文件。整体设计和启动示例见 [README.md](README.md)。

## 从一次导航请求读起

1. **浏览器提交。** `app.js` 把输入发到 `POST /api/commands`。`server.py` 校验请求并调用 `_CabinApplication.submit()`。普通模式进入 `CabinCommands.submit()`，记忆模式进入 `MemoryManager.submit()`。命令行从 `__main__.py` 进入同一组业务类。
2. **识别意图并保存行程。** `CabinCommands` 调用 `LeadAgent`，把用户输入转换成 `domain.py` 中的 `Command`。新建或修改行程后，`SqliteStore.save_trip()` 保存 `Trip`，并在需要规划或取消时创建对应的 `Run`。Web 在后台推进这次运行。
3. **规划、取证和审查。** `TripWorkflow._plan_route()` 先让 Lead 选择查询，再让 Security 为各 Worker 任务签发授权。Worker 通过 `ToolGateway` 查询证据。模拟模式可以查地图和路况，配置高德时地图走 `AmapProvider`。证据组合成 `Candidate`，Security 和 Critic 各自审查。Critic 需要补查时，流程最多返工一轮，只重查指定的分支。
4. **提交并核对回执。** `ToolGateway.commit()` 核对当前行程版本和两份审批，再把动作交给 `SimulatedNavigation`。`SqliteStore.confirm_navigation()` 根据回执更新行程和运行状态。如果提交超时，工作流先按原 `operation_id` 查回执。仍无法核对时，运行进入 `needs_reconciliation`，可从原任务继续恢复。
5. **显示结果。** `navigation_summary.py` 从持久化记录生成导航结果，`task_trace.py` 生成网页任务节点。浏览器轮询 `GET /api/state`，显示已生效路线、当前进度和回执。模拟到站是后续单独收到的事件。

| 代码里的对象 | 它代表什么 |
| --- | --- |
| `Command` | 一次用户意图，例如导航、改途经点、查天气、调空调。 |
| `Trip` | 行程状态，包括站点、已到达站点、当前修订号、已生效的修订号。 |
| `Run` / `StepRecord` | `Run` 是一次路线规划或取消运行。`StepRecord` 记录其中一次模型调用或工具操作的尝试与结果。 |
| `Candidate` / `Approval` | `Candidate` 是待审的站点顺序和证据。`Approval` 绑定审查角色、行程、修订号与候选摘要。 |
| `Session` / 记忆任务 | `--memory` 下用会话限定任务访问。一个分段导航任务可以先后关联多次底层 `Run`，在到站后等待用户继续下一段。 |

## 根目录与启动入口

| 文件 | 负责什么 |
| --- | --- |
| [carbin_agent/\_\_init\_\_.py](carbin_agent/__init__.py) | 顶层包的说明文件，只有模块文档字符串。 |
| [carbin_agent/\_\_main\_\_.py](carbin_agent/__main__.py) | `python -m carbin_agent` 的入口。`main()` 解析参数，`run_cli()` 选择模式和配置，`_run_cabin()` 启动普通 CLI 或 Web，`run_memory()` 处理记忆模式。单条命令、恢复运行和演示也从此进入。 |
| [carbin_agent/bootstrap.py](carbin_agent/bootstrap.py) | 组装服务。`build()` 将存储、模型、地图查询、模拟导航和车控接到 `CabinCommands`、`TripWorkflow`。`build_memory()` 再组装 `MemoryManager`。 |
| [carbin_agent/config.py](carbin_agent/config.py) | `load_local_config()` 读取并校验 `carbin.local.toml`。`load_api_model()` 和 `load_amap_provider()` 根据配置及环境变量构造适配器。还提供导航默认起点与杭州演示别名。 |
| [carbin_agent/navigation_mcp.py](carbin_agent/navigation_mcp.py) | 保留 `python -m carbin_agent.navigation_mcp` 启动方式，转交 `mcp/navigation.py` 的 `main()`。 |
| [carbin_agent/vehicle_mcp.py](carbin_agent/vehicle_mcp.py) | 保留 `python -m carbin_agent.vehicle_mcp` 启动方式，转交 `mcp/vehicle.py` 的 `main()`。 |
| [carbin_agent/skill_cli.py](carbin_agent/skill_cli.py) | 保留 `python -m carbin_agent.skill_cli` 启动方式，转交 `skills/cli.py` 的 `main()`。 |
| [carbin_agent/memory_maintenance.py](carbin_agent/memory_maintenance.py) | 记忆库的维护入口。负责备份、恢复到新库、完整性检查、批量清理和投递演化事件。恢复会校验并重放独立删除日志，处理快照里的旧执行状态。 |
| [carbin.example.toml](carbin.example.toml) | 可复制成 `carbin.local.toml` 的配置样例。包含 `fake` / `api` 后端、数据库路径示例、模型连接选项、高德城市和地点别名。 |

## Agent 角色、数据边界与调用运行时

| 文件 | 负责什么 |
| --- | --- |
| [agents/\_\_init\_\_.py](carbin_agent/agents/__init__.py) | 说明此包包含 Agent 角色、输入视图与执行组件。 |
| [agents/roles.py](carbin_agent/agents/roles.py) | 定义 `ModelPort` 和四个角色。`LeadAgent` 识别意图、聊天、规划和汇总，`WorkerAgent` 执行被授权的读任务，`SecurityAgent` 签发读授权并审查候选动作，`CriticAgent` 审查证据。还包含离线用的 `FakeModel` 与车控指令解析。 |
| [agents/views.py](carbin_agent/agents/views.py) | 生成各角色收到的数据。`LeadView` 提供行程上下文，`SecurityReviewView` 提供待审动作范围，`CriticReviewView` 将地图和路况结果整理为有限的结构化证据。想查某个角色实际能看到哪些字段，先看这里。 |
| [agents/task_access.py](carbin_agent/agents/task_access.py) | 定义 `WorkerTask`、`WorkerAuthorizationRequest` 和 `TaskAuthorization`。执行侧任务带工具、行程版本和查询参数，授权请求以任务摘要等范围信息绑定任务，地点参数留在执行侧。 |
| [agents/tools.py](carbin_agent/agents/tools.py) | `ToolGateway` 集中检查工具权限和调用范围。`worker_access()` 将查询限制到已授权的任务，并核对当前行程及期限。`commit()` 校验当前候选及审批再提交导航。文件还接入车控、模拟工具和高德地图查询。 |
| [agents/runtime.py](carbin_agent/agents/runtime.py) | `OperationRunner.run()` 执行单个可持久化步骤。已完成就读取保存的结果，执行时检查运行截止时间和单次超时，并按配置重试超时或连接失败。每次尝试的结果写回存储。 |
| [agents/task_summary.py](carbin_agent/agents/task_summary.py) | 定义统一的结果数据结构。业务代码用 `TaskOutcomeView` 提交已完成项、待确认项和原因，Lead 生成 `TaskSummary`，供各入口显示或序列化。 |

## 座舱业务与运行轨迹

| 文件 | 负责什么 |
| --- | --- |
| [cabin/\_\_init\_\_.py](carbin_agent/cabin/__init__.py) | 说明此包包含座舱指令、状态、工作流和回放场景。 |
| [cabin/domain.py](carbin_agent/cabin/domain.py) | 定义 `Command`、`VehicleAction`、`SongRequest`、`Trip`、`Candidate` 和 `Approval`。`Trip` 管理改站、取消、导航确认和到站的状态规则，候选摘要用于绑定审批，序列化方法负责与存储字典互转。 |
| [cabin/workflow.py](carbin_agent/cabin/workflow.py) | 业务主入口。`CabinCommands` 处理聊天、天气、音乐、车控、行程操作及澄清，返回 `Submission`。`TripWorkflow` 接手导航运行，推进规划、Worker 查询、双重审查、局部返工、提交和回执恢复。 |
| [cabin/conversation.py](carbin_agent/cabin/conversation.py) | `ConversationTurn` 管理一轮持久化对话。开始时接续上轮澄清和音乐候选，结束时保存回复及待续状态。`step()` 记录本轮 Lead 处理节点的状态与耗时。 |
| [cabin/vehicle.py](carbin_agent/cabin/vehicle.py) | 定义默认车辆状态和空调、车窗参数约束。`VehicleControls` 先验证动作，再调用存储读写模拟车辆。组合指令逐项执行与汇总的逻辑在 `CabinCommands`。 |
| [cabin/media.py](carbin_agent/cabin/media.py) | `MediaCommands` 封装点歌和跨轮选版本。调用媒体工具后可保存并返回候选，再把“第二首”或专辑名解析为具体歌曲 ID。提交播放后查询播放器状态，按实际结果生成回复。 |
| [cabin/navigation_summary.py](carbin_agent/cabin/navigation_summary.py) | 从运行状态、`navigation_confirmed` 事件和步骤结果汇总导航事实。核对回执与操作、行程版本是否匹配，再区分成功、部分完成、待核对或失败。CLI、Web 和导航 MCP 共用。 |
| [cabin/task_trace.py](carbin_agent/cabin/task_trace.py) | `build_task_nodes()` 把运行事件和步骤尝试转换成网页任务节点。整理各步骤的角色、状态、耗时、输出与 Skill 信息。 |
| [cabin/tool_trace.py](carbin_agent/cabin/tool_trace.py) | `trace_tool_call()` 统一记录工具来源、服务名、耗时、结果或错误。较长的结果保存预览，给网页的工具调用面板读取。 |
| [cabin/demo_replay.py](carbin_agent/cabin/demo_replay.py) | `run_demo()` 用 `DemoStore` 模拟导航动作已保存、回执返回前中断，并验证重新打开数据库能恢复。`replay_home_trip()` 回放包含天气、车控、改线和到站的组合场景。 |
| [cabin/memory.py](carbin_agent/cabin/memory.py) | `MemoryManager` 是记忆模式的业务入口。它在会话内识别短句补槽、相对调温、当前任务和继续行程，复用普通座舱命令与导航工作流。`SimulatedMusic` 为此离线模式提供播放器。 |
| [cabin/personal_memory.py](carbin_agent/cabin/personal_memory.py) | `PersonalMemoryCommands` 把“我家在……”“去上次那个超市”“放我喜欢的歌”等话语映射到个人记忆查询或写入。遇到多个匹配时发起选择，收到答复后可返回具体导航、点歌或车控指令。也处理 `/memory` 管理指令。 |

## 存储与外部适配器

| 文件 | 负责什么 |
| --- | --- |
| [adapters/\_\_init\_\_.py](carbin_agent/adapters/__init__.py) | 说明此包包含外部服务和 SQLite 持久化。 |
| [adapters/sqlite_store.py](carbin_agent/adapters/sqlite_store.py) | `SqliteStore` 自建 SQLite 表，持久化 `Trip`、`Run`、步骤尝试、会话、工具记录、车控与导航回执。导航动作按 `operation_id` 查询和复用回执，`confirm_navigation()` 再核对回执并更新行程。 |
| [adapters/memory_store.py](carbin_agent/adapters/memory_store.py) | `MemoryStore` 扩展 `SqliteStore`，增加会话和司机范围、请求去重、临时补槽状态、分段任务、执行租约、记忆审计和演化待发送事件。这里定义任务状态转换，以及到站后如何等待下一段。 |
| [adapters/personal_memory.py](carbin_agent/adapters/personal_memory.py) | `PersonalMemory` 管理司机名下的经历、地点和歌曲实体、显式偏好与观察记录。负责查找最近到访地点、从重复确认的行为提取偏好候选、搜索、导出、遗忘和过期清理。 |
| [adapters/deletion_journal.py](carbin_agent/adapters/deletion_journal.py) | `DeletionJournal` 管理独立的删除日志库。记录删除标记并维护序号和校验锚点，使恢复旧快照时能够重放快照之后的删除。 |
| [adapters/evolution_delivery.py](carbin_agent/adapters/evolution_delivery.py) | `deliver_pending()` 把记忆任务的脱敏结果写入独立的 Evolution 收件库。收件事务成功后才确认发送，重试时用 `event_id` 去重。 |
| [adapters/model_api.py](carbin_agent/adapters/model_api.py) | `OpenAICompatibleModel` 实现 `ModelPort`。为意图、聊天、规划和审查构造各自的提示词及输入，发送 HTTP 请求并校验结构化返回，转换为 `Command`、`Approval` 等对象。 |
| [adapters/amap.py](carbin_agent/adapters/amap.py) | `AmapProvider` 对接地点搜索、地理编码和驾车路线接口。处理别名、同名地点确认、途经点顺序与坐标，整理路线折线、里程和预估耗时。 |
| [adapters/netease_music.py](carbin_agent/adapters/netease_music.py) | `NetEaseMusic` 通过 Windows UI 自动化读网易云音乐客户端状态，执行暂停、继续和音量调整并观察结果。按歌曲 ID 或链接提交播放的逻辑在 `mcp/media.py`。 |

### 记忆模式的一次分段行程

用户说“先去超市，再回家”时，`MemoryManager` 调用 `MemoryStore.start_navigation()` 建立导航任务，只启动当前路段对应的 `Run`。`MemoryManager.drive()` 领取这次运行的执行权，交给 `TripWorkflow` 规划并确认，随后任务等待到站。收到模拟到站后，`MemoryStore.arrive()` 登记结果。还有下一站时，任务等待“继续行程”，再由 `continue_navigation()` 启动下一段。司机档案下已确认的到站结果可进入 `PersonalMemory`，以后用“去上次那个超市”取回。

## MCP 服务

这些文件负责把能力暴露给通过标准输入输出连接的 MCP 客户端。普通座舱内部的导航、车控由 `ToolGateway` 直接调用本地组件。普通 Web 模式的真实音乐链路则会通过 `media_client.py` 调用媒体 MCP。

| 文件 | 负责什么 |
| --- | --- |
| [mcp/\_\_init\_\_.py](carbin_agent/mcp/__init__.py) | 说明此包包含座舱的标准输入输出 MCP 服务。 |
| [mcp/navigation.py](carbin_agent/mcp/navigation.py) | 注册地点搜索、路线预览、模拟导航提交、原回执查询。搜索和预览使用高德适配器，提交复用座舱工作流。`_action_result()` 整理运行状态、确认回执及路线摘要。 |
| [mcp/vehicle.py](carbin_agent/mcp/vehicle.py) | 注册查询车况、设置空调和设置车窗三个工具。将工具参数交给 `VehicleControls`，把状态或动作回执返回给调用方。 |
| [mcp/media.py](carbin_agent/mcp/media.py) | 注册播放器查询、点歌、歌单、暂停、继续及音量工具。支持按歌名、歌手和专辑找歌曲，候选有歧义时返回选择项。用 Windows `orpheus://` 协议提交明确的歌曲或歌单，用 `NetEaseMusic` 读状态及控制播放器。 |
| [mcp/media_client.py](carbin_agent/mcp/media_client.py) | `connect_media()` 启动并连接本地媒体 MCP 子进程，暴露异步工具调用给 `MediaCommands`，并将 MCP 返回转换成座舱可用的字典。 |
| [mcp/trace.py](carbin_agent/mcp/trace.py) | `record_calls()` 为同步和异步 MCP 工具包装统一的调用追踪。服务与 Web 连接同一座舱数据库时，网页可展示这些工具的实际返回。 |

## Skill 评测、版本与使用说明

| 文件 | 负责什么 |
| --- | --- |
| [skills/\_\_init\_\_.py](carbin_agent/skills/__init__.py) | 说明此包包含 Skill 资产、评测和发布流程。 |
| [skills/evolution.py](carbin_agent/skills/evolution.py) | `SkillStore` 维护独立的 Skill 版本库，保存完整文件及内容摘要、反馈、候选、评测结果和发布记录。支持从规则模板修改候选、用当前版做对照评测、按匹配的评测器激活与回滚。 |
| [skills/critic.py](carbin_agent/skills/critic.py) | 定义导航与车书回答两类 Critic 绑定、基线、规则模板、内置评测样本和导航输入转换。导航已接入日常工作流，可按运行固定 Skill 快照。车书回答用于展示同一套评测流程如何复用。 |
| [skills/cli.py](carbin_agent/skills/cli.py) | 实现 `demo`、`feedback`、`auto`、`propose`、`evaluate`、`activate`、`status` 和 `rollback` 等命令。读取已记录的导航审查输入，并用指定的规则模型或 API 模型运行评测。 |
| [skills/carbin-media/SKILL.md](carbin_agent/skills/carbin-media/SKILL.md) | 外部 Agent 使用媒体 MCP 的说明。规定何时按歌名搜索、何时让用户选版本、如何核对播放器是否真的在播放。 |
| [skills/carbin-navigation/SKILL.md](carbin_agent/skills/carbin-navigation/SKILL.md) | 外部 Agent 使用导航 MCP 的说明。区分查地点、预览路线、开始导航和查询原回执，并说明如何处理同名地点及未确认的提交。 |

记忆任务经 `evolution_delivery.py` 送到本地收件库，供后续评测使用。当前 `skills/cli.py` 的评测入口使用 `skills/critic.py` 中的样本和登记的反馈。

## Web 服务与页面

| 文件 | 负责什么 |
| --- | --- |
| [web/\_\_init\_\_.py](carbin_agent/web/__init__.py) | 说明此包包含座舱 HTTP 服务及网页资源。 |
| [web/server.py](carbin_agent/web/server.py) | `run_web()` 组装数据库和业务服务。`_CabinHandler` 接收 HTTP 请求、提供静态资源并校验输入。`_CabinApplication` 调度后台运行、恢复任务并组装状态快照，按启动模式提供记忆会话或演示重置。 |
| [web/frontend/index.html](carbin_agent/web/frontend/index.html) | 页面骨架。声明车控按钮和滑块、行程地图画布、对话表单、运行轨迹、工具回执与记忆审计等区域，并加载 CSS 与脚本。 |
| [web/frontend/app.js](carbin_agent/web/frontend/app.js) | 页面交互入口。`perform()` 提交指令或恢复任务，`refreshState()` 和 `poll()` 刷新快照，`renderState()` 把快照分发给车辆、行程、任务节点、工具调用、记忆面板等渲染函数。还管理浏览器会话信息和司机切换。 |
| [web/frontend/map.js](carbin_agent/web/frontend/map.js) | 在 Canvas 上绘制路线。带有效坐标时投影导航折线和站点，模拟路线用示意图呈现，并在画布尺寸改变时重绘。 |
| [web/frontend/styles.css](carbin_agent/web/frontend/styles.css) | 座舱页面的布局和视觉样式，覆盖车控、路线、聊天、各类状态与回执、记忆面板和响应式布局。 |

## 测试文件

| 文件 | 验证什么 |
| --- | --- |
| [tests/test_amap.py](tests/test_amap.py) | 高德地点解析、同名地确认、校区名称匹配、途经点顺序、折线校验，以及错误返回中的密钥处理。 |
| [tests/test_config.py](tests/test_config.py) | 缺省配置、从文件加载模型与数据库、环境变量和 CLI 覆盖规则，以及离线演示的配置隔离。 |
| [tests/test_memory.py](tests/test_memory.py) | 分段导航重启接续、任务暂停与恢复、短时补槽、相对调温、会话隔离、记忆审计和 Web 会话请求。 |
| [tests/test_memory_maintenance.py](tests/test_memory_maintenance.py) | 带独立删除日志的备份恢复、恢复日志校验、清理积压、并发租约、过期执行者与演化收件去重。 |
| [tests/test_model_api.py](tests/test_model_api.py) | 模型 HTTP 请求、角色输入范围、意图与审批结果校验、聊天上下文、错误分类，以及重定向时的令牌处理。 |
| [tests/test_netease_music.py](tests/test_netease_music.py) | 歌曲或歌单链接解析、播放协议提交、歌曲版本匹配、搜索失败、暂停继续和音量动作。 |
| [tests/test_personal_memory.py](tests/test_personal_memory.py) | 已到访位置跨会话召回、个人地址、歌曲和温度偏好、候选确认、别名、遗忘与访客隔离。 |
| [tests/test_skill_evolution.py](tests/test_skill_evolution.py) | 候选激活的评测条件、按规则回退误判、引用文件的摘要校验、API 审查输入和运行重启后的版本固定。 |
| [tests/test_summary_channels.py](tests/test_summary_channels.py) | CLI 与导航 MCP 对同一历史路线的摘要一致，以及提交摘要需要运行时回执确认。 |
| [tests/test_task_access.py](tests/test_task_access.py) | Worker 权限与任务、工具、资源绑定，拒绝过期或不匹配的授权，以及行程变化时拒绝旧查询结果。 |
| [tests/test_task_trace.py](tests/test_task_trace.py) | 步骤重试或结束后，旧尝试的展示状态，以及地图输出和旧格式任务登记如何转换为网页节点。 |
| [tests/test_vehicle.py](tests/test_vehicle.py) | 车控参数校验、重复调用复用回执，以及组合动作部分完成或首次回执丢失时的汇总。 |
| [tests/test_web.py](tests/test_web.py) | 静态资源、端口、演示重置、导航提交与恢复、音乐选择、跨轮对话、工具轨迹、车控，以及当前修订路线展示。 |
| [tests/test_workflow.py](tests/test_workflow.py) | 导航主流程、到站改线取消、已完成步骤复用、回执恢复、旧路线提交冲突、局部返工、授权，以及缺少路况时的结果。 |
