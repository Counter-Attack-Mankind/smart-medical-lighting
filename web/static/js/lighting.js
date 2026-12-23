(function () {
    "use strict";

    const byId = (id) => document.getElementById(id);
    let bound = false;
    let connected = false;
    let editing = false;
    let requestInFlight = false;
    let backendState = null;

    async function postJSON(url, body) {
        const response = await fetch(url, {method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify(body)});
        const data = await response.json().catch(() => ({}));
        if (!response.ok) throw new Error(data.detail || `HTTP ${response.status}`);
        return data;
    }

    function feedback(message, isError) {
        const node = byId("lighting-feedback");
        node.textContent = message || "";
        node.className = `small mt-2 ${isError ? "text-danger" : "text-success"}`;
    }

    function reasonText(reason) {
        if (!reason) return "--";
        const exact = {
            "manual default": "手动默认照度",
            "manual control": "手动控制",
            "manual target": "用户手动设定",
            "automatic fusion control": "自动融合控制",
            "explicit rest intent": "识别到明确休息意图",
            "insufficient information; holding illuminance": "信息不足，保持当前照度",
        };
        if (exact[reason]) return exact[reason];
        if (reason.startsWith("confirmed state: ")) {
            const state = reason.slice(17);
            const states = {tense_active: "紧张烦躁", pleasant_active: "愉悦活跃", low_negative: "低落消沉", calm_relaxed: "平静放松", neutral: "中性过渡"};
            return `已确认状态：${states[state] || state}`;
        }
        if (reason.startsWith("explicit request: ")) {
            const request = reason.slice(18);
            return `明确照明需求：${{off: "关灯", on: "开灯", brighter: "调亮", dimmer: "调暗"}[request] || request}`;
        }
        return reason;
    }

    function setControlAvailability() {
        const disabled = !connected || requestInFlight;
        byId("light-profile").disabled = disabled;
        byId("mode-physical").disabled = disabled;
        byId("manual-device").disabled = disabled || backendState?.mode !== "manual" || !backendState?.device?.connected;
        byId("mode-manual").disabled = disabled;
        byId("mode-automatic").disabled = disabled;
        byId("lux-slider").disabled = disabled || backendState?.mode !== "manual";
    }

    function renderBulb(currentLux, temperature) {
        const ratio = Math.max(0, Math.min(1, Number(currentLux || 0) / 600));
        const glass = byId("bulb-glass");
        const halo = byId("bulb-halo");
        if (ratio === 0) {
            glass.style.fill = "rgb(214, 220, 226)";
            glass.style.stroke = "rgb(126, 139, 151)";
            glass.style.filter = "none";
            halo.style.opacity = "0";
            halo.style.transform = "scale(.72)";
            return;
        }
        const eased = Math.pow(ratio, 0.72);
        const cool = Math.max(0, Math.min(1, temperature / 100));
        const warm = [255, 165, 64], cold = [168, 216, 255];
        const color = warm.map((v,i) => Math.round((v + (cold[i]-v)*cool)*(.55+.45*eased)));
        glass.style.fill = halo.style.fill = `rgb(${color.join(",")})`;
        glass.style.stroke = `rgb(${Math.round(142 + 65 * eased)}, ${Math.round(126 + 64 * eased)}, ${Math.round(86 + 45 * eased)})`;
        glass.style.filter = "url(#bulb-glow)";
        halo.style.opacity = String(0.08 + 0.55 * eased);
        halo.style.transform = `scale(${0.78 + 0.38 * eased})`;
        byId("bulb-blur").setAttribute("stdDeviation", String(3 + 12 * eased));
    }

    function update(lighting, forceEditor = false) {
        if (!lighting) return;
        backendState = {...lighting};
        const manual = lighting.mode === "manual";
        byId("mode-manual").classList.toggle("active", manual);
        byId("mode-automatic").classList.toggle("active", lighting.mode === "automatic");
        byId("mode-physical").classList.toggle("active", lighting.mode === "physical");
        const lamp = lighting.device || {}, d = lamp.dps || {};
        byId("lamp-link").textContent = lamp.connected ? "在线" : "离线";
        byId("target-k").textContent = lighting.target_k;
        byId("lamp-read").textContent = lamp.connected
            ? `实体回读 · ${d.power == null ? "未知" : d.power ? "开":"关"} · 亮度 ${d.brightness_percent ?? "--"}% · 色温 ${d.temperature_percent ?? "--"}%`
            : (lamp.error || "等待灯具响应");
        byId("power").textContent = d.power ? "关灯" : "开灯";
        for (const key of ["brightness","temperature"]) {
            const input = byId(key);
            if (!input.matches(":active") && d[key+"_percent"] != null) input.value = d[key+"_percent"];
        }
        if ((!editing && !requestInFlight) || forceEditor) {
            byId("lux-slider").value = lighting.target_lux ?? 0;
            byId("lighting-target").textContent = lighting.target_lux ?? "--";
        }
        byId("lighting-current").textContent = lighting.current_lux ?? "--";
        byId("lighting-reason").textContent = reasonText(lighting.reason);
        byId("light-profile").value = lighting.profile;
        const demo = lighting.profile === "DEMO" && !manual;
        const match = byId("lamp-combination");
        match.hidden = !demo;
        match.textContent = lighting.combination ? "已锁定 · "+lighting.combination : "等待表情与动作组合";
        byId("lighting-reason").hidden = demo;
        byId("lighting-status").textContent = lighting.progress || "--";
        const physical = lighting.mode === "physical";
        const pair = p => p ? `${p[0]}% / ${p[1]}%` : "--";
        byId("lamp-progress").textContent = `亮度 / 相对色温 · 目标 ${pair(lighting.target_percent)} · ${physical ? "指令" : "仿真"} ${pair(lighting.current_percent)}`;
        // Animate acknowledged steps. The separate readout always uses polled DPs.
        const values = physical && (!lamp.connected || !d.power) ? null : lighting.current_percent;
        renderBulb((values?.[0] ?? 0)*6, values?.[1] ?? 35);
        byId("bulb-svg").style.opacity = physical && !lamp.connected ? ".35" : "1";
        setControlAvailability();
    }

    async function changeMode(mode) {
        if (!connected || requestInFlight) return;
        requestInFlight = true;
        setControlAvailability();
        feedback("正在提交控制模式…", false);
        try {
            const response = await postJSON("/api/lighting/mode", {mode});
            update(response.lighting, true);
            feedback("控制模式已由后端确认", false);
        } catch (error) {
            update(backendState, true);
            feedback(`控制失败：${error.message}`, true);
        } finally {
            requestInFlight = false;
            setControlAvailability();
        }
    }

    async function changeLux(value) {
        if (!connected || requestInFlight || backendState?.mode !== "manual") return;
        editing = false;
        requestInFlight = true;
        setControlAvailability();
        feedback("正在提交仿真照度…", false);
        try {
            const response = await postJSON("/api/lighting/manual", {lux: Number(value)});
            update(response.lighting, true);
            feedback("仿真照度已由后端确认", false);
        } catch (error) {
            update(backendState, true);
            feedback(`调节失败：${error.message}`, true);
        } finally {
            requestInFlight = false;
            setControlAvailability();
        }
    }

    function setConnected(value) {
        connected = Boolean(value);
        if (!connected) {
            editing = false;
            feedback("实时连接不可用，控制已暂时禁用", true);
        }
        setControlAvailability();
    }

    function bind() {
        if (bound) return;
        bound = true;
        byId("light-profile").onchange = async event => {
            requestInFlight = true;
            setControlAvailability();
            try {
                update((await postJSON("/api/lighting/profile", {profile:event.target.value})).lighting);
                feedback("已切换灯光配置", false);
            } catch (error) {
                update(backendState);
                feedback(error.message, true);
            } finally {
                requestInFlight = false;
                setControlAvailability();
            }
        };
        byId("mode-manual").addEventListener("click", () => changeMode("manual"));
        byId("mode-automatic").addEventListener("click", () => changeMode("automatic"));
        byId("mode-physical").onclick = () => changeMode("physical");
        const command = (key,value) => postJSON("/api/lighting/device",{key,value})
            .then(()=>feedback("指令已提交，请查看实体回读",false)).catch(e=>feedback(e.message,true));
        byId("power").onclick = () => command("power",!backendState.device.dps.power);
        for (const key of ["brightness","temperature"]) byId(key).onchange = e=>command(key,Number(e.target.value));
        const slider = byId("lux-slider");
        slider.addEventListener("pointerdown", () => { editing = true; });
        slider.addEventListener("touchstart", () => { editing = true; }, {passive: true});
        slider.addEventListener("keydown", () => { editing = true; });
        slider.addEventListener("input", (event) => {
            editing = true;
            byId("lighting-target").textContent = event.target.value;
        });
        slider.addEventListener("change", (event) => changeLux(event.target.value));
        slider.addEventListener("blur", () => {
            if (editing && !requestInFlight) changeLux(slider.value);
        });
        setControlAvailability();
    }

    window.LightingControls = {bind, update, setConnected, reasonText};
})();
