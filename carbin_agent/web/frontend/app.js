(() => {
    "use strict";

    const byId = (id) => document.getElementById(id);
    const connection = byId("connection-status");
    const backend = byId("backend-status");
    const tripStatus = byId("trip-status");
    const routeStops = byId("route-stops");
    const routeApplied = byId("route-applied");
    const routeProvider = byId("route-provider");
    const routeTools = byId("route-tools");
    const routeMetrics = byId("route-metrics");
    const routeFeedback = byId("route-feedback");
    const arriveButton = byId("arrive-button");
    const exampleTrip = byId("example-trip");
    const navigateShortcut = byId("navigate-shortcut");
    const mapEmpty = byId("map-empty");
    const mapActive = byId("map-active");
    const historyNode = byId("chat-history");
    const form = byId("command-form");
    const input = byId("command-input");
    const sendButton = byId("send-button");
    const feedback = byId("command-feedback");
    const runStatus = byId("run-status");
    const runSummary = byId("run-summary");
    const stageNodes = Array.from(byId("run-stages").querySelectorAll("[data-phase]"));
    const taskNodeList = byId("task-node-list");
    const taskNodesEmpty = byId("task-nodes-empty");
    const toolCallList = byId("tool-call-list");
    const toolCallsEmpty = byId("tool-calls-empty");
    const conversationTrace = byId("conversation-trace");
    const conversationNodeList = byId("conversation-node-list");
    const eventList = byId("event-list");
    const eventEmpty = byId("event-empty");
    const resumeButton = byId("resume-button");
    const quickCommands = Array.from(document.querySelectorAll("[data-command]"));
    const temperatureValue = byId("vehicle-temperature");
    const climateToggle = byId("climate-toggle");
    const climateSteps = Array.from(document.querySelectorAll("[data-climate-step]"));
    const windowControls = Array.from(document.querySelectorAll("[data-window]"));
    const vehicleFeedback = byId("vehicle-feedback");
    const vehicleActions = byId("vehicle-actions");
    const vehicleActionSummary = byId("vehicle-action-summary");
    const vehicleActionList = byId("vehicle-action-list");
    const demoSettings = byId("demo-settings");
    const demoFeedback = byId("demo-feedback");
    const demoReset = byId("demo-reset");
    const memoryTasks = byId("memory-tasks");
    const memoryTaskStatus = byId("memory-task-status");
    const memoryContinue = byId("memory-continue");
    const memoryProfile = byId("memory-profile");
    const memoryProfileStatus = byId("memory-profile-status");
    const memoryLogin = byId("memory-login");
    const memoryKey = byId("memory-key");
    const memoryGuest = byId("memory-guest");
    const memoryAudit = byId("memory-audit");
    const memoryAuditTask = byId("memory-audit-task");
    const memoryAuditTurn = byId("memory-audit-turn");
    const memoryAuditList = byId("memory-audit-list");
    const memoryAuditRows = new Map();
    const memoryAuditComponents = {
        dialogue: "待回复事项", task: "活跃任务", conversation: "对话上下文", focus: "会话焦点",
        receipt: "导航回执", request: "话轮结果", navigation: "模拟导航", vehicle: "模拟车控",
        episode: "到访与经历", entity: "实体与别名", preference: "个人偏好",
    };
    const memoryTypes = { working: "工作记忆", episodic: "情景记忆", semantic: "语义记忆", preference: "偏好记忆" };

    const phaseLabels = {
        planning: "路线规划",
        executing: "工具执行",
        reviewing: "安全审查",
        submitting: "导航提交",
    };
    const statusLabels = {
        pending: "等待执行",
        running: "运行中",
        completed: "已完成",
        failed: "运行失败",
        superseded: "已被更新替代",
        cancelled: "已取消",
        needs_reconciliation: "等待核对",
    };
    const outcomeLabels = {
        success: "已完成",
        partial: "部分完成",
        pending: "待确认",
        failed: "运行失败",
        superseded: "已被更新替代",
        cancelled: "已取消",
    };
    const taskNodeStatusLabels = {
        running: "执行中",
        completed: "已完成",
        failed: "失败",
        denied: "已拒绝",
        rework: "需返工",
        pending: "待确认",
        waiting_user: "等待用户确认",
        unconfirmed: "回执待确认",
        queued: "已排队",
        blocked: "前置操作未完成",
        partial: "部分完成",
        interrupted: "未记录结果",
        skipped: "已跳过",
        superseded: "已被替代",
        cancelled: "已取消",
    };
    const toolLabels = { map: "地图", traffic: "路况" };
    const chatLabels = { assistant: "座舱助手", user: "你", error: "提示" };
    const vehicleFieldLabels = {
        "climate.on": "空调",
        "climate.temperature_c": "空调目标温度",
        "windows.front_left": "主驾车窗",
        "windows.front_right": "副驾车窗",
        "windows.rear_left": "左后车窗",
        "windows.rear_right": "右后车窗",
    };
    const vehicleFields = new Map(Array.from(document.querySelectorAll("[data-vehicle-field]"))
        .map((element) => [element.dataset.vehicleField, element]));
    const chatKey = "carbin-cockpit-conversation";
    const timeFormat = new Intl.DateTimeFormat("zh-CN", {
        hour: "2-digit", minute: "2-digit", second: "2-digit", hourCycle: "h23",
    });
    const distanceFormat = new Intl.NumberFormat("zh-CN", { maximumFractionDigits: 1 });

    let state = { trip: null, run: null, can_resume: false };
    let connectionState = "";
    let submitting = false;
    let resetting = false;
    let refreshInFlight = null;
    let tripSignature;
    let activitySignature;
    let taskNodeRunId;
    const taskNodeRows = new Map();
    const toolCallRows = new Map();
    const conversationNodeRows = new Map();
    const vehicleActionRows = new Map();
    let toolCallSignature;
    let vehicleActionSignature;
    let vehicleState = null;
    let vehicleHighlightTimer;

    function readChat() {
        try {
            const saved = JSON.parse(sessionStorage.getItem(chatKey)) || {};
            const messages = Array.isArray(saved.messages) ? saved.messages : [];
            return {
                messages: messages.filter((message) => message &&
                    Object.hasOwn(chatLabels, message.role) && typeof message.text === "string").slice(-60),
                task: typeof saved.task === "string" ? saved.task : null,
                taskAfter: Number.isInteger(saved.taskAfter) ? saved.taskAfter : 0,
                taskResult: typeof saved.taskResult === "string" ? saved.taskResult : null,
                demoGeneration: typeof saved.demoGeneration === "string" ? saved.demoGeneration : null,
                mediaChoice: typeof saved.mediaChoice === "string" ? saved.mediaChoice : null,
                conversationId: typeof saved.conversationId === "string" ? saved.conversationId : null,
                memoryToken: typeof saved.memoryToken === "string" ? saved.memoryToken : null,
            };
        } catch {
            return { messages: [], task: null, taskAfter: 0, taskResult: null, demoGeneration: null,
                mediaChoice: null, conversationId: null };
        }
    }

    const chat = readChat();

    function saveChat() {
        try {
            sessionStorage.setItem(chatKey, JSON.stringify(chat));
        } catch {
            return;
        }
    }

    function setText(element, text) {
        if (element.textContent !== text) {
            element.textContent = text;
        }
    }

    function createText(tag, className, text) {
        const element = document.createElement(tag);
        element.className = className;
        element.textContent = text;
        return element;
    }

    function renderMessage(message) {
        const bubble = document.createElement("article");
        bubble.className = "message";
        bubble.dataset.role = message.role;
        bubble.append(
            createText("div", "message-author", chatLabels[message.role]),
            createText("p", "message-text", message.text),
        );
        if (message.area === "vehicle" || message.area === "route") {
            const isVehicle = message.area === "vehicle";
            const link = createText("a", "message-link", isVehicle ? "查看车辆状态" : "查看行程");
            link.href = isVehicle ? "#vehicle" : "#route";
            bubble.append(link);
        }
        if (Array.isArray(message.sources) && message.sources.length) {
            const entries = document.createElement("ul");
            for (const source of message.sources) {
                if (!source || typeof source.title !== "string" || typeof source.url !== "string") continue;
                let url;
                try {
                    url = new URL(source.url);
                } catch {
                    continue;
                }
                if (!["http:", "https:"].includes(url.protocol) || url.username || url.password) continue;
                const item = document.createElement("li");
                const link = createText("a", "message-link", source.title);
                link.href = url.href;
                link.target = "_blank";
                link.rel = "noopener noreferrer";
                item.append(link);
                if (typeof source.excerpt === "string" && source.excerpt) {
                    item.append(createText("p", "", source.excerpt));
                }
                entries.append(item);
            }
            if (entries.childElementCount) {
                const details = document.createElement("details");
                details.className = "message-sources";
                details.append(createText("summary", "", `查看来源（${entries.childElementCount}）`), entries);
                bubble.append(details);
            }
        }
        historyNode.append(bubble);
        return bubble;
    }

    function scrollChat() {
        historyNode.scrollTop = historyNode.scrollHeight;
    }

    function addMessage(role, text, area, persist = true, sources) {
        const message = { role, text, area, sources };
        if (!persist) {
            renderMessage(message).dataset.ephemeralMessage = "";
            const ephemeral = historyNode.querySelectorAll("[data-ephemeral-message]");
            if (ephemeral.length > 12) ephemeral[0].remove();
            scrollChat();
            return;
        }
        chat.messages.push(message);
        if (chat.messages.length > 60) {
            chat.messages.shift();
            const oldest = historyNode.querySelector("[data-stored-message]");
            oldest?.remove();
        }
        renderMessage(message).dataset.storedMessage = "";
        saveChat();
        scrollChat();
    }

    function updateControls() {
        const unavailable = submitting || resetting || connectionState !== "online";
        demoReset.disabled = resetting || connectionState !== "online";
        sendButton.disabled = unavailable || !input.value.trim();
        sendButton.dataset.state = submitting ? "busy" : "ready";
        for (const button of quickCommands) {
            button.disabled = unavailable;
        }
        navigateShortcut.disabled = unavailable;
        const trip = state.trip;
        arriveButton.disabled = unavailable || trip?.status !== "active" ||
            trip.applied_revision !== trip.revision || trip.completed.length >= trip.stops.length;
        if (state.memory_enabled) {
            arriveButton.disabled ||= !state.memory_tasks.some((task) => task.domain === "navigation" &&
                task.status === "WAITING_EVENT" && task.reason === "arrival");
        }
        memoryContinue.disabled = unavailable;
        memoryGuest.disabled = unavailable;
        memoryLogin.querySelector("button").disabled = unavailable;
        climateToggle.disabled = unavailable || !vehicleState;
        for (const button of climateSteps) {
            const next = (vehicleState?.climate.temperature_c ?? 0) + Number(button.dataset.climateStep);
            button.disabled = unavailable || !vehicleState || next < 16 || next > 30;
        }
        for (const control of windowControls) {
            control.disabled = unavailable || !vehicleState;
        }
        if (resumeButton) {
            resumeButton.hidden = !state.can_resume;
            resumeButton.disabled = unavailable || !state.can_resume;
        }
    }

    function showConnection(value) {
        connectionState = value;
        connection.dataset.state = value;
        setText(connection, { loading: "连接中", online: "已连接", offline: "连接中断" }[value]);
        if (value === "offline") {
            setVehicleFeedback(vehicleState ? "连接中断，显示上次车辆状态" : "暂时无法读取车辆状态", "offline");
        } else if (value === "online" && !vehicleState) {
            setVehicleFeedback("暂无车辆状态", "idle");
        } else if (value === "online" && vehicleFeedback.dataset.state === "offline") {
            setVehicleFeedback("车辆状态已同步", "idle");
        }
        updateControls();
    }

    function setVehicleFeedback(message, status) {
        vehicleFeedback.dataset.state = status;
        setText(vehicleFeedback, message);
    }

    function setRouteFeedback(message, status) {
        routeFeedback.dataset.state = status;
        routeFeedback.hidden = !message;
        setText(routeFeedback, message);
    }

    function vehicleValue(field, value) {
        if (field === "climate.on") {
            return value ? "开启" : "关闭";
        }
        return field === "climate.temperature_c" ? `${value}°C` : `${value}%`;
    }

    function describeVehicleChanges(changes) {
        return (changes || []).filter(({ field }) => Object.hasOwn(vehicleFieldLabels, field))
            .map(({ field, before, after }) =>
                `${vehicleFieldLabels[field]} ${vehicleValue(field, before)} → ${vehicleValue(field, after)}`)
            .join(" · ");
    }

    function setWindowControl(control, value) {
        control.value = String(value);
        control.setAttribute("aria-valuetext", `${value}%`);
    }

    function clearVehicleHighlights() {
        for (const element of vehicleFields.values()) {
            delete element.dataset.changed;
        }
    }

    function renderVehicle(snapshot) {
        if (!snapshot || (vehicleState && snapshot.revision <= vehicleState.revision)) {
            return;
        }
        const previous = vehicleState;
        vehicleState = snapshot;
        const changes = [];
        const renderField = (field, before, value, render) => {
            if (before !== value) {
                render(value);
                if (previous) {
                    changes.push({ field, before, after: value });
                }
            }
        };
        renderField("climate.on", previous?.climate.on, snapshot.climate.on, (on) => {
            setText(climateToggle, vehicleValue("climate.on", on));
            climateToggle.setAttribute("aria-pressed", String(on));
            climateToggle.title = on ? "关闭空调" : "开启空调";
        });
        renderField("climate.temperature_c", previous?.climate.temperature_c, snapshot.climate.temperature_c,
            (value) => setText(temperatureValue, vehicleValue("climate.temperature_c", value)));
        for (const control of windowControls) {
            const name = control.dataset.window;
            const field = `windows.${name}`;
            renderField(field, previous?.windows[name], snapshot.windows[name], (value) => {
                const readout = vehicleFields.get(field).querySelector("[data-window-value]");
                setText(readout, vehicleValue(field, value));
                setWindowControl(control, value);
            });
        }
        if (changes.length) {
            window.clearTimeout(vehicleHighlightTimer);
            clearVehicleHighlights();
            for (const { field } of changes) {
                vehicleFields.get(field).dataset.changed = "";
            }
            vehicleHighlightTimer = window.setTimeout(clearVehicleHighlights, 4500);
            setVehicleFeedback(describeVehicleChanges(changes), "success");
        } else if (!previous) {
            setVehicleFeedback("车辆状态已同步", "idle");
        }
        updateControls();
    }

    function routeStop(name, description, status, label) {
        const item = document.createElement("li");
        item.className = "route-stop";
        item.dataset.state = status;
        item.append(
            createText("span", "route-stop-name", name),
            createText("span", "sr-only", `${description}，${label}`),
        );
        return item;
    }

    function navigationStatus(trip, run, summary) {
        if (!trip) return ["idle", "待规划", "发送目的地开始规划"];
        const currentVersion = trip.applied_revision == null ? "" : `当前路线 v${trip.applied_revision}`;
        const currentRun = run?.revision === trip.revision ? run : null;
        if (currentRun && summary?.outcome === "pending") {
            const placeConfirmation = summary.reason_code === "place_confirmation_required";
            return ["needs_reconciliation", placeConfirmation ? "待确认地点" : "等待核对",
                [summary.message, currentVersion].filter(Boolean).join(" · ")];
        }
        if (trip.status === "cancelled") return ["cancelled", "已取消", "已收到导航取消回执"];
        if (trip.applied_revision === trip.revision) {
            const label = trip.status === "completed" ? "已到达" : "行程进行中";
            return [trip.status, label, `导航已生效 v${trip.applied_revision}`];
        }

        if (["failed", "superseded", "cancelled"].includes(currentRun?.status)) {
            const label = trip.status === "cancelling" ? "取消失败" : currentVersion ? "改线失败" : "规划失败";
            return ["failed", label, [summary?.message || currentRun.error || label, currentVersion]
                .filter(Boolean).join(" · ")];
        }
        if (currentRun?.status === "needs_reconciliation") {
            return ["needs_reconciliation", "等待核对", [currentRun.error || "正在核对导航结果", currentVersion].filter(Boolean).join(" · ")];
        }
        let label = currentVersion ? "正在改线" : "规划中";
        if (trip.status === "cancelling") {
            label = "正在取消";
        } else if (currentRun?.phase === "submitting") {
            label = "等待导航确认";
        }
        return ["running", label, [currentVersion, `${label} v${trip.revision}`].filter(Boolean).join(" · ")];
    }

    function renderTrip(trip, run, summary, navigation, provider, origin) {
        const usesAmap = provider === "amap";
        routeProvider.hidden = false;
        setText(routeProvider, usesAmap ? "高德地图规划" : "模拟地图规划");
        exampleTrip.hidden = usesAmap;
        navigateShortcut.hidden = !usesAmap;

        const [status, label, detail] = navigationStatus(trip, run, summary);
        tripStatus.dataset.state = status;
        routeApplied.dataset.state = status;
        setText(tripStatus, label);
        setText(routeApplied, !trip && usesAmap && origin ? `默认起点 · ${origin}` : detail);

        const hasApplied = trip?.applied_revision != null && trip.status !== "cancelled";
        const route = hasApplied && navigation?.revision === trip.applied_revision ? navigation : null;
        const shownStops = hasApplied && trip.applied_revision !== trip.revision && trip.applied_stops.length
            ? [...trip.stops.slice(0, trip.stops.length - trip.applied_stops.length), ...trip.applied_stops]
            : trip?.stops || [];
        const tripIsClosed = trip && ["cancelled", "completed"].includes(trip.status);
        const remaining = trip ? shownStops.slice(trip.completed.length) : [];
        const next = trip?.status === "active" ? remaining[0] : null;
        const destination = shownStops.at(-1);
        const showMapRoute = hasApplied || Boolean(trip && !usesAmap && status === "running");

        setText(byId("destination-value"), destination || "暂无");
        setText(byId("next-stop-value"), next || "暂无");
        setText(byId("remaining-value"), String(tripIsClosed ? 0 : remaining.length));
        mapEmpty.hidden = showMapRoute;
        mapActive.hidden = !showMapRoute;
        setText(byId("map-empty-title"), trip ? label : "等待路线");
        setText(byId("map-empty-description"), trip ? detail : usesAmap ? "试试输入“导航到 地点”" : "发送出行计划开始");
        if (showMapRoute) {
            setText(byId("map-origin"), route?.locations?.[0]?.name || trip.origin);
            setText(byId("map-destination"), route?.locations?.at(-1)?.name || destination);
            setText(byId("trip-revision"), hasApplied ? `已生效 v${trip.applied_revision}` : `计划 v${trip.revision}`);
        }
        window.renderRouteMap?.(showMapRoute ? { ...trip, stops: shownStops } : null, route);

        const distance = route?.distance_m;
        const seconds = route?.duration_s;
        const minutes = Number.isFinite(seconds) && seconds >= 0 ? Math.ceil(seconds / 60) : route?.eta_minutes;
        const hasDistance = Number.isFinite(distance) && distance >= 0;
        const hasDuration = Number.isFinite(minutes) && minutes >= 0;
        routeMetrics.hidden = !hasDistance && !hasDuration;
        setText(byId("route-distance"), hasDistance
            ? distance < 1000 ? `${distance} 米` : `${distanceFormat.format(distance / 1000)} 公里`
            : "—");
        setText(byId("route-duration"), hasDuration ? `${Math.ceil(minutes)} 分钟` : "—");
        arriveButton.hidden = !next;
        arriveButton.setAttribute("aria-label", next ? `模拟到达下一站 ${next}` : "模拟到达下一站");
        routeTools.hidden = routeMetrics.hidden && arriveButton.hidden;

        if (!trip) {
            routeStops.replaceChildren();
            return;
        }
        const start = routeStop(trip.origin, "起点", "done", "已出发");
        const stops = shownStops.map((name, index) => {
            const completed = index < trip.completed.length;
            const isNext = trip.status === "active" && index === trip.completed.length;
            const status = completed ? "done" : isNext ? "next" : "pending";
            const description = index === shownStops.length - 1 ? "终点" : "途经点";
            const label = completed ? "已到达" : isNext ? "下一站" : tripIsClosed ? "已结束" : "待到达";
            return routeStop(name, description, status, label);
        });
        routeStops.replaceChildren(start, ...stops);
    }

    function describeStep(id) {
        const [kind, phase, tool, authorizedTool] = (id || "").split(":");
        if (["security", "runtime"].includes(kind) && phase === "authorize") {
            return `${kind === "security" ? "Security" : "工作流"}授权 · ${toolLabels[authorizedTool] || "工具"}`;
        }
        const roles = {
            lead: "Lead 规划",
            worker: `Worker · ${toolLabels[tool] || "工具"}`,
            runtime: `工作流 · ${toolLabels[tool] || "工具"}`,
            security: "Security 审核",
            critic: "Critic 审查",
            navigation: "模拟导航",
        };
        return roles[kind] || "步骤";
    }

    function explainEvent(event) {
        const detail = event.detail || {};
        switch (event.kind) {
            case "run_created":
                return [detail.kind === "cancel" ? "已接收取消请求" : "已创建路线请求",
                    [`行程 v${detail.revision}`, detail.experiment?.name].filter(Boolean).join(" · ")];
            case "stage_checkpoint":
                if (detail.skipped_roles?.length) {
                    return [phaseLabels[event.node], `已跳过 ${detail.skipped_roles.join("、")}`];
                }
                return [phaseLabels[event.node] || "进入执行阶段",
                    (detail.workers || []).map((tool) => toolLabels[tool] || tool).join("、")];
            case "step_started":
                return [`${describeStep(detail.step_id)}开始`,
                    detail.attempt > 1 ? `第 ${detail.attempt} 次尝试` : ""];
            case "step_completed":
                if (typeof detail.allowed === "boolean") {
                    return [`${describeStep(detail.step_id)}${detail.allowed ? "通过" : "拒绝"}`, detail.reason || ""];
                }
                return [`${describeStep(detail.step_id)}完成`, ""];
            case "step_failed":
                return [`${describeStep(detail.step_id)}失败`, detail.error || ""];
            case "navigation_confirmed":
                return [detail.kind === "cancel" ? "已收到取消回执" : "已收到导航回执",
                    (detail.stops || []).join(" → ")];
            case "run_status":
                return [statusLabels[detail.status] || "运行状态已更新", detail.error || ""];
            default:
                return [phaseLabels[event.node] || "运行记录", ""];
        }
    }

    function renderActivity(run, summary, events) {
        runStatus.dataset.state = summary?.outcome === "pending" ? "needs_reconciliation"
            : summary?.outcome === "partial" ? "partial" : run?.status || "idle";
        const summaryLabel = summary?.reason_code?.startsWith("receipt_") ? "等待核对"
            : outcomeLabels[summary?.outcome];
        setText(runStatus, run ? summaryLabel || statusLabels[run.status] || "状态已更新" : "等待任务");
        setText(runSummary, run
            ? summary?.message || run.error || phaseLabels[run.phase] || "已接收请求"
            : "发送路线指令后，执行记录将在这里显示。");

        const seenPhases = new Set(events.filter((event) => event.kind === "stage_checkpoint")
            .map((event) => event.node));
        const phaseIndex = stageNodes.findIndex((stage) => stage.dataset.phase === run?.phase);
        stageNodes.forEach((stage, index) => {
            const phase = stage.dataset.phase;
            const skipped = run?.kind === "cancel" && index < 2;
            const complete = !skipped && (["success", "partial"].includes(summary?.outcome) ||
                (index < phaseIndex && seenPhases.has(phase)));
            stage.dataset.state = complete ? "done" : index === phaseIndex ? "current" : "pending";
        });

        const entries = events.slice(-30).reverse().map((event) => {
            const item = document.createElement("li");
            item.className = "event-entry";
            const [label, detail] = explainEvent(event);
            const timestamp = Number.isFinite(event.created_at)
                ? timeFormat.format(new Date(event.created_at * 1000))
                : "";
            item.append(
                createText("span", "event-time", timestamp),
                createText("span", "event-label", label),
            );
            if (detail) {
                item.append(createText("span", "event-detail", detail));
            }
            return item;
        });
        eventList.replaceChildren(...entries);
        if (eventEmpty) {
            eventEmpty.hidden = entries.length > 0;
        }
    }

    function updateTaskNode(row, node) {
        const title = createText("span", "task-node-title", node.label);
        if (node.role) {
            title.prepend(createText("span", "task-node-role", node.role));
        }

        const status = createText("span", "status-chip task-node-status", taskNodeStatusLabels[node.status] || node.status);
        if (node.statusLabel) status.textContent = node.statusLabel;
        status.dataset.state = node.status;
        const timing = [];
        if (Number.isFinite(node.at)) timing.push(timeFormat.format(new Date(node.at * 1000)));
        if (node.round != null) timing.push(`第 ${node.round} 轮`);
        if (node.attempt != null) timing.push(`第 ${node.attempt} 次尝试`);
        if (node.duration_ms != null) {
            timing.push(node.duration_ms < 1000 ? `${node.duration_ms} ms` : `${(node.duration_ms / 1000).toFixed(1)} s`);
        }

        const message = createText("span", "task-node-message", node.message || node.error || "");
        if (node.tool) {
            const source = node.tool.source === "http" ? "联网工具" : "本地工具";
            message.append(createText("span", "trace-tag", [source, node.tool.service, node.tool.name].filter(Boolean).join(" · ")));
        }
        if (node.skill) {
            message.append(createText("span", "trace-tag", `Skill · ${node.skill.name || node.skill.binding}`));
        }
        message.hidden = !message.textContent;
        row.summary.replaceChildren(title, status, message, createText("span", "task-node-timing", timing.join(" · ")));

        const detail = [];
        if (node.skill) {
            const skill = document.createElement("section");
            skill.className = "trace-detail-block";
            skill.append(createText("h4", "", "Skill 版本"), createText("p", "",
                [node.skill.version_id, node.skill.binding, node.skill.evaluator].filter(Boolean).join(" · ")));
            if (node.skill.content_sha256) {
                skill.append(createText("code", "", `SHA-256 ${node.skill.content_sha256}`));
            }
            detail.push(skill);
        }
        if (node.error) {
            detail.push(createText("p", "task-node-error", node.error));
        }
        if (node.fields) {
            const list = document.createElement("dl");
            list.className = "memory-audit-overview";
            for (const [name, value] of Object.entries(node.fields)) {
                const field = document.createElement("div");
                field.append(createText("dt", "", name), createText("dd", "", String(value)));
                list.append(field);
            }
            detail.push(list);
        } else if (node.intent_result != null || node.output != null || node.preview != null) {
            const block = document.createElement("section");
            block.className = "trace-detail-block";
            const output = document.createElement("pre");
            output.tabIndex = 0;
            output.append(createText("code", "", node.preview ?? JSON.stringify(node.intent_result ?? node.output, null, 2)));
            const title = node.outputLabel || (node.intent_result ? "语义识别结果" : node.tool ? "工具返回" : "节点输出");
            block.append(createText("h4", "", title), output);
            detail.push(block);
        }
        row.detail.replaceChildren(...(detail.length ? detail : [createText("p", "", "暂无节点输出")]));
    }

    function renderTaskNodes(run, nodes) {
        const runId = run?.task_id || null;
        if (taskNodeRunId !== runId) {
            taskNodeRunId = runId;
            taskNodeRows.clear();
            taskNodeList.replaceChildren();
        }
        renderTraceRows(taskNodeList, taskNodeRows, nodes);
        taskNodesEmpty.hidden = nodes.length > 0;
    }

    function renderTraceRows(list, rows, nodes) {
        const ids = new Set(nodes.map((node) => node.id));
        for (const [id, row] of rows) {
            if (!ids.has(id)) {
                row.item.remove();
                rows.delete(id);
            }
        }

        let position = list.firstElementChild;
        for (const node of nodes) {
            let row = rows.get(node.id);
            if (!row) {
                const item = document.createElement("li");
                const details = document.createElement("details");
                const summary = document.createElement("summary");
                const detail = document.createElement("div");
                detail.className = "task-node-detail";
                details.append(summary, detail);
                item.append(details);
                row = { item, summary, detail };
                rows.set(node.id, row);
            }
            const signature = JSON.stringify(node);
            if (row.signature !== signature) {
                row.signature = signature;
                updateTaskNode(row, node);
            }
            if (position !== row.item) list.insertBefore(row.item, position);
            position = row.item.nextElementSibling;
        }
        list.hidden = nodes.length === 0;
    }

    function renderToolCalls(calls) {
        const signature = JSON.stringify(calls);
        if (signature === toolCallSignature) return;
        toolCallSignature = signature;
        const sources = { mcp: "MCP", http: "联网工具", local: "本地工具" };
        renderTraceRows(toolCallList, toolCallRows, calls.map((call) => ({
            id: call.id,
            label: call.tool,
            role: [call.actor, sources[call.source] || "工具", call.service].filter(Boolean).join(" · "),
            status: call.status,
            statusLabel: call.status === "completed" ? "已返回" : undefined,
            message: typeof call.result?.status === "string" ? call.result.status
                : Number.isInteger(call.result?.result_count) ? `返回 ${call.result.result_count} 条结果` : call.error,
            error: call.error,
            at: call.at,
            duration_ms: call.duration_ms,
            output: call.result,
            preview: call.result_preview,
            outputLabel: call.result_preview == null ? "工具返回" : "工具返回预览（已截断）",
        })));
        toolCallsEmpty.hidden = calls.length > 0;
    }

    function renderVehicleActions(actions) {
        const signature = JSON.stringify(actions);
        if (signature === vehicleActionSignature) {
            return;
        }
        vehicleActionSignature = signature;
        vehicleActions.hidden = actions.length === 0;
        const toolNames = { vehicle_set_climate: "空调控制", vehicle_set_window: "车窗控制" };
        const latest = actions[0];
        if (latest) {
            setText(vehicleActionSummary, `车控回执 · ${describeVehicleChanges(latest.changes) || toolNames[latest.tool] || "车辆控制"}`);
        }
        renderTraceRows(vehicleActionList, vehicleActionRows, actions.map((action) => ({
            id: action.operation_id,
            label: toolNames[action.tool] || "车辆控制",
            role: action.tool,
            status: "completed",
            message: describeVehicleChanges(action.changes) || "状态已确认",
            at: typeof action.applied_at === "number" ? action.applied_at : Date.parse(action.applied_at) / 1000,
            output: action,
            outputLabel: "车控回执",
        })));
    }

    function acknowledgeRun(run, summary) {
        const latestEvent = state.events?.at(-1)?.seq ?? 0;
        if (!summary || !chat.task || run?.task_id !== chat.task ||
            (chat.taskAfter && latestEvent <= chat.taskAfter)) {
            return;
        }
        const result = JSON.stringify([summary.outcome, summary.reason_code, summary.message]);
        if (chat.taskResult === result) {
            return;
        }
        chat.taskResult = result;
        if (run.status !== "needs_reconciliation") {
            chat.task = null;
            chat.taskAfter = 0;
        }
        addMessage(summary.outcome === "failed" ? "error" : "assistant", summary.message, "route");
    }

    function renderState(snapshot) {
        state = snapshot;
        if (snapshot.memory_token) {
            resetMemoryChat(snapshot.memory_token, snapshot.conversation_id);
        }
        renderMemory(snapshot);
        renderMemoryAudit(snapshot.memory_audit);
        const generation = state.demo_generation ?? null;
        demoSettings.hidden = generation === null;
        if (chat.demoGeneration !== generation) {
            Object.assign(chat, { messages: [], task: null, taskAfter: 0, taskResult: null,
                demoGeneration: generation, mediaChoice: null, conversationId: null });
            historyNode.querySelectorAll("[data-stored-message], [data-ephemeral-message]").forEach((message) => message.remove());
            saveChat();
            input.value = "";
            vehicleState = null;
            window.clearTimeout(vehicleHighlightTimer);
            clearVehicleHighlights();
            setRouteFeedback("", "idle");
            feedback.dataset.state = "idle";
            setText(feedback, "");
        }
        if (!chat.conversationId && !chat.mediaChoice && state.conversation_id) {
            chat.conversationId = state.conversation_id;
            saveChat();
        }
        setText(backend, state.backend === "api" ? "真实模型" : "规则模型");
        renderVehicle(state.vehicle);
        renderVehicleActions(state.vehicle_actions || []);
        const tripKey = JSON.stringify([state.trip, state.run_summary, state.navigation_route, state.navigation_provider, state.navigation_origin,
            state.run?.revision, state.run?.status, state.run?.phase, state.run?.error]);
        if (tripKey !== tripSignature) {
            tripSignature = tripKey;
            renderTrip(state.trip, state.run, state.run_summary, state.navigation_route, state.navigation_provider,
                state.navigation_origin);
        }
        const events = state.events || [];
        const activityKey = JSON.stringify([state.run, state.run_summary, events]);
        if (activityKey !== activitySignature) {
            activitySignature = activityKey;
            renderActivity(state.run, state.run_summary, events);
        }
        renderTaskNodes(state.run, state.task_nodes || []);
        renderToolCalls(state.tool_calls || []);
        const conversationNodes = state.conversation_nodes || [];
        renderTraceRows(conversationNodeList, conversationNodeRows, conversationNodes);
        conversationTrace.hidden = !conversationNodes.length;
        acknowledgeRun(state.run, state.run_summary);
        showConnection("online");
    }

    function resetMemoryChat(token, conversationId) {
        Object.assign(chat, { messages: [], task: null, taskAfter: 0, taskResult: null, mediaChoice: null,
            memoryToken: token, conversationId });
        historyNode.querySelectorAll("[data-stored-message], [data-ephemeral-message]").forEach((message) => message.remove());
        memoryAuditTask.value = "auto";
        memoryAuditTurn.value = "all";
        renderMemoryAudit(null);
        saveChat();
    }

    function renderMemory(snapshot) {
        memoryTasks.hidden = memoryProfile.hidden = !snapshot.memory_enabled;
        if (!snapshot.memory_enabled) return;
        const recent = snapshot.memory_tasks || [];
        const labels = { WAITING_USER: "等待确认", WAITING_EVENT: "等待事件", RUNNING: "执行中", PAUSED: "已暂停" };
        setText(memoryTaskStatus, recent.map((task) => `${task.goal} · ${labels[task.status] || task.status}`).join("；") || "暂无待办任务");
        memoryContinue.hidden = !recent.some((task) => task.domain === "navigation" && task.status === "WAITING_USER");
        setText(memoryProfileStatus, snapshot.memory_driver ? `司机 ${snapshot.memory_driver}` : "游客会话");
        memoryLogin.hidden = !snapshot.memory_driver_available || Boolean(snapshot.memory_driver);
        memoryGuest.hidden = !snapshot.memory_driver;
    }

    function updateAuditOptions(select, options, fallback) {
        const previous = select.value;
        if (select.options.length !== options.size || Array.from(options).some(([value, label], index) =>
            select.options[index].value !== value || select.options[index].textContent !== label)) {
            select.replaceChildren(...Array.from(options, ([value, label]) => {
                const option = createText("option", "", label);
                option.value = value;
                return option;
            }));
        }
        select.value = options.has(previous) ? previous : fallback;
    }

    function auditEntrySummary(entry) {
        if (!entry) return "—";
        const fields = Object.entries(entry.fields).filter(([name]) => name !== "匹配依据").slice(0, 3);
        return [entry.title, ...fields.map(([name, value]) => `${name} ${value}`)].join(" · ");
    }

    function renderMemoryAudit(audit) {
        memoryAudit.hidden = !audit;
        if (!audit) {
            renderTraceRows(memoryAuditList, memoryAuditRows, []);
            return;
        }
        const entries = audit.entries;
        const taskOptions = new Map([["auto", "跟随最近活动"]]);
        for (const entry of entries) {
            const key = entry.task_id || "dialogue";
            if (taskOptions.has(key)) continue;
            const domain = entry.domain === "navigation" ? "导航" : "音乐";
            taskOptions.set(key, entry.task_id ? `${domain} · ${entry.task_label}` : "当前会话 · 对话事项");
        }
        updateAuditOptions(memoryAuditTask, taskOptions, "auto");
        const task = memoryAuditTask.value === "auto" ? (entries[0]?.task_id || "dialogue") : memoryAuditTask.value;
        const taskEntries = entries.filter((entry) => (entry.task_id || "dialogue") === task);
        const turnOptions = new Map([["all", "最近话轮"]]);
        for (const entry of taskEntries) {
            const key = entry.turn_id || "background";
            if (turnOptions.has(key)) continue;
            turnOptions.set(key, entry.turn_id ? `${timeFormat.format(new Date(entry.at * 1000))} · ${entry.title}` : "后台更新");
        }
        updateAuditOptions(memoryAuditTurn, turnOptions, "all");
        memoryAuditTask.disabled = taskOptions.size === 1;
        memoryAuditTurn.disabled = turnOptions.size === 1;
        const visible = memoryAuditTurn.value === "all" ? taskEntries : taskEntries.filter((entry) =>
            (entry.turn_id || "background") === memoryAuditTurn.value);
        const memoryDescriptions = new Set(visible.filter((entry) => memoryTypes[entry.memory_type])
            .map((entry) => `${memoryTypes[entry.memory_type]} · ${memoryAuditComponents[entry.component]}`));
        setText(byId("memory-audit-current"), taskOptions.get(task) || "—");
        setText(byId("memory-audit-type"), Array.from(memoryDescriptions).join("；") || "—");
        setText(byId("memory-audit-database"), `${audit.database.engine} · ${audit.database.name}`);
        setText(byId("memory-audit-read"), auditEntrySummary(visible.find((entry) => entry.direction === "read")));
        setText(byId("memory-audit-write"), auditEntrySummary(visible.find((entry) => entry.direction === "write")));
        byId("memory-audit-empty").hidden = visible.length > 0;
        const labels = { read: "已采用", write: "已写入", live: "状态查询", reuse: "已复用" };
        renderTraceRows(memoryAuditList, memoryAuditRows, visible.map((entry) => ({
            id: entry.id,
            label: entry.title,
            role: `${memoryTypes[entry.memory_type] || "状态来源"} · ${memoryAuditComponents[entry.component]}`,
            status: "completed",
            statusLabel: labels[entry.direction],
            message: Object.entries(entry.fields).slice(0, 2).map(([name, value]) => `${name} ${value}`).join(" · "),
            at: entry.at,
            fields: entry.fields,
        })));
    }

    async function request(path, options = {}) {
        if (chat.memoryToken) {
            options.headers = { ...options.headers, "X-Carbin-Session": chat.memoryToken };
        }
        const response = await fetch(path, options);
        const payload = await response.json().catch(() => null);
        if (!response.ok || !payload) {
            const error = new Error(payload?.error || "座舱服务暂时无法响应");
            error.status = response.status;
            throw error;
        }
        return payload;
    }

    function downloadMemory(data) {
        const url = URL.createObjectURL(new Blob([JSON.stringify(data, null, 2)], { type: "application/json" }));
        const link = document.createElement("a");
        link.href = url;
        link.download = "carbin-personal-memory.json";
        document.body.append(link);
        link.click();
        link.remove();
        setTimeout(() => URL.revokeObjectURL(url), 1000);
    }

    function refreshState() {
        if (!refreshInFlight) {
            const query = chat.conversationId ? `?conversation_id=${encodeURIComponent(chat.conversationId)}` : "";
            refreshInFlight = request(`/api/state${query}`, {
                cache: "no-store", signal: AbortSignal.timeout(8000),
            }).then(renderState).catch((error) => {
                if (error.status === 403 && chat.memoryToken) resetMemoryChat(null, null);
                showConnection("offline");
            }).finally(() => {
                refreshInFlight = null;
            });
        }
        return refreshInFlight;
    }

    async function poll() {
        if (!resetting) await refreshState();
        const active = ["running", "pending"].includes(state.run?.status);
        window.setTimeout(poll, active || submitting ? 750 : 2000);
    }

    async function perform(path, body, pendingMessage, area) {
        const vehicleAction = area === "vehicle";
        const routeAction = area === "route";
        const resumeAfter = path === "/api/resume" ? state.events?.at(-1)?.seq ?? 0 : 0;
        const generation = state.demo_generation;
        submitting = true;
        feedback.dataset.state = "pending";
        setText(feedback, pendingMessage);
        if (vehicleAction) {
            setVehicleFeedback(pendingMessage, "pending");
        } else if (routeAction) {
            setRouteFeedback(pendingMessage, "pending");
        }
        updateControls();
        try {
            const result = await request(path, {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify({ ...body, demo_generation: generation,
                    ...(path === "/api/commands" ? { conversation_id: chat.conversationId,
                        media_choice: chat.conversationId ? null : chat.mediaChoice,
                        ...(state.memory_enabled ? { request_id: crypto.randomUUID().replaceAll("-", ""),
                            expected_run_id: state.run?.task_id || null } : {}) } : {}) }),
            });
            if (resetting || generation !== state.demo_generation) return false;
            if (path === "/api/commands") {
                chat.conversationId = result.conversation_id || chat.conversationId;
                chat.mediaChoice = result.media_choice || null;
            }
            if (result.task_id) {
                if (result.task_id !== chat.task) {
                    chat.taskResult = null;
                }
                chat.task = result.task_id;
                chat.taskAfter = resumeAfter;
            }
            if (path === "/api/resume") {
                state.can_resume = false;
            }
            const summary = result.summary;
            const message = summary?.message || result.message;
            const replyArea = result.vehicle_result || summary?.reason_code?.startsWith("vehicle_")
                ? "vehicle" : result.task_id ? "route" : area;
            if (replyArea === "vehicle") {
                const { state: vehicle, changes } = result.vehicle_result || {};
                renderVehicle(vehicle);
                if (summary?.outcome === "partial" || summary?.outcome === "pending") {
                    setVehicleFeedback(message, "unconfirmed");
                } else if (vehicle && (vehicleAction || changes?.length) && vehicle.revision === vehicleState?.revision) {
                    setVehicleFeedback(describeVehicleChanges(changes) || message, "success");
                } else if (vehicleAction) {
                    setVehicleFeedback("车控指令已处理，面板显示最新状态", "success");
                }
            }
            addMessage(summary?.outcome === "failed" || result.dialogue_failed ? "error" : "assistant",
                message, replyArea, !result.personal_memory, result.knowledge_sources);
            if (result.memory_export) downloadMemory(result.memory_export);
            if (routeAction || result.task_id) {
                setRouteFeedback("", "idle");
            }
            feedback.dataset.state = "idle";
            setText(feedback, "");
            return true;
        } catch (error) {
            if (resetting || generation !== state.demo_generation) return false;
            const message = error instanceof TypeError ? "连接中断，请稍后重试。" : error.message;
            addMessage("error", message, area);
            if (vehicleAction) {
                setVehicleFeedback(message, "error");
            } else if (routeAction) {
                setRouteFeedback(message, "error");
            }
            feedback.dataset.state = "error";
            setText(feedback, message);
            return false;
        } finally {
            submitting = false;
            updateControls();
            if (!resetting) void refreshState();
        }
    }

    function submitVehicle(text, label) {
        if (submitting || resetting || connectionState !== "online" || !vehicleState) {
            return false;
        }
        addMessage("user", label);
        return perform("/api/commands", { text }, "正在应用车控指令…", "vehicle");
    }

    climateToggle.addEventListener("click", () => {
        if (!vehicleState) {
            return;
        }
        const nextOn = !vehicleState.climate.on;
        void submitVehicle(nextOn ? "/climate on" : "/climate off", nextOn ? "开启空调" : "关闭空调");
    });
    for (const button of climateSteps) {
        button.addEventListener("click", () => {
            if (!vehicleState) {
                return;
            }
            const degrees = vehicleState.climate.temperature_c + Number(button.dataset.climateStep);
            void submitVehicle(`/climate ${degrees}`, `空调调到 ${degrees} 度`);
        });
    }
    for (const control of windowControls) {
        const name = control.dataset.window;
        control.addEventListener("input", () => {
            control.setAttribute("aria-valuetext", `${control.value}%`);
        });
        control.addEventListener("change", async () => {
            if (!vehicleState) {
                return;
            }
            const opening = Number(control.value);
            const previous = vehicleState.windows[name];
            if (opening !== previous) {
                await submitVehicle(`/window ${name} ${opening}`, `${vehicleFieldLabels[`windows.${name}`]}调到 ${opening}%`);
                setWindowControl(control, vehicleState.windows[name]);
            }
        });
    }

    form.addEventListener("submit", async (event) => {
        event.preventDefault();
        const text = input.value.trim();
        if (!text || submitting || resetting || connectionState !== "online") {
            return;
        }
        input.value = "";
        const personal = state.memory_enabled && /^(?:\/memory(?:\s|$)|记住|我(?:的家|家|最喜欢|喜欢|习惯)|家(?:在|改到|搬到))/.test(text);
        addMessage("user", text, undefined, !personal);
        const generation = state.demo_generation;
        const sent = await perform("/api/commands", { text }, "正在处理指令…");
        if (!sent && !resetting && generation === state.demo_generation && !input.value) {
            input.value = text;
            updateControls();
        }
    });

    input.addEventListener("input", updateControls);
    input.addEventListener("keydown", (event) => {
        if (event.key !== "Enter" || event.shiftKey || event.isComposing || event.keyCode === 229) {
            return;
        }
        event.preventDefault();
        if (!sendButton.disabled) {
            form.requestSubmit();
        }
    });

    for (const button of quickCommands) {
        button.addEventListener("click", () => {
            const text = button.dataset.command.trim();
            if (text && !submitting && connectionState === "online") {
                input.value = text;
                input.focus({ preventScroll: true });
                form.requestSubmit();
            }
        });
    }
    navigateShortcut.addEventListener("click", () => {
        if (!input.value.trim()) {
            input.value = "导航到 ";
        }
        input.focus();
        updateControls();
    });
    arriveButton.addEventListener("click", () => {
        const trip = state.trip;
        const stop = trip?.stops[trip.completed.length];
        if (arriveButton.disabled || !stop) {
            return;
        }
        const quotedStop = `'${stop.replaceAll("'", "'\"'\"'")}'`;
        addMessage("user", `模拟到达 ${stop}`);
        void perform("/api/commands", { text: `/arrive ${quotedStop}` }, "正在应用模拟到站…", "route");
    });
    resumeButton?.addEventListener("click", () => {
        if (!submitting && !resetting && state.can_resume && state.run) {
            void perform("/api/resume", { task_id: state.run.task_id }, "正在恢复任务…");
        }
    });
    memoryContinue.addEventListener("click", () => {
        if (!submitting && !resetting) void perform("/api/commands", { text: "/continue" }, "正在继续导航…", "route");
    });
    async function changeMemoryProfile(key) {
        if (submitting || resetting) return;
        resetting = true;
        updateControls();
        try {
            await refreshInFlight;
            const result = await request("/api/memory/session", {
                method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ key }),
            });
            resetMemoryChat(result.memory_token, result.conversation_id);
            await refreshState();
        } catch (error) {
            setText(memoryProfileStatus, error.message);
        } finally {
            resetting = false;
            updateControls();
        }
    }
    memoryLogin.addEventListener("submit", (event) => {
        event.preventDefault();
        const key = memoryKey.value;
        memoryKey.value = "";
        void changeMemoryProfile(key);
    });
    memoryGuest.addEventListener("click", () => void changeMemoryProfile(null));
    memoryAuditTask.addEventListener("change", () => {
        memoryAuditTurn.value = "all";
        renderMemoryAudit(state.memory_audit);
    });
    memoryAuditTurn.addEventListener("change", () => renderMemoryAudit(state.memory_audit));
    demoReset.addEventListener("click", async () => {
        if (demoReset.disabled || !state.demo_generation) return;
        const generation = state.demo_generation;
        resetting = true;
        updateControls();
        setText(demoFeedback, "正在重置场景…");
        try {
            const snapshot = await request("/api/demo/reset", {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify({ demo_generation: generation }),
            });
            await refreshInFlight;
            renderState(snapshot);
            setText(demoFeedback, "已重置 · 下班回家");
        } catch (error) {
            setText(demoFeedback, error.message);
            await refreshState();
        } finally {
            resetting = false;
            updateControls();
        }
    });

    for (const message of chat.messages) {
        renderMessage(message).dataset.storedMessage = "";
    }
    scrollChat();
    showConnection("loading");
    void poll();
})();
