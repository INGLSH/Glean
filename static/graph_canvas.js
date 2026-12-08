/**
 * 朝花夕拾 · 零 CDN 依赖离线 HTML5 Canvas 力导向交互知识图谱引擎
 * 支持：高分屏清晰渲染、滚轮缩放、画布平移、节点拖拽固定、按社区温润配色、
 * 悬停高亮 1 跳邻居、置信度边型区分（EXTRACTED 实线 / INFERRED 虚线 / AMBIGUOUS 点线）、点击反查笔记。
 */

(function () {
  const COMMUNITY_PALETTE = [
    "#18181B", // 纯墨黑
    "#2563EB", // 克制蓝
    "#0D9488", // 青黛
    "#6D28D9", // 深紫
    "#D97706", // 琥珀
    "#475569", // 岩灰
    "#DB2777", // 玫瑰
    "#059669", // 翡翠
    "#4F46E5", // 靛蓝
    "#71717A", // 中性灰
  ];

  class OfflineGraphCanvas {
    constructor(canvasEl, onSelectNode) {
      this.canvas = canvasEl;
      this.ctx = canvasEl.getContext("2d");
      this.onSelectNode = onSelectNode;

      this.nodes = [];
      this.edges = [];
      this.nodeMap = new Map();
      this.adjMap = new Map();

      // 视口变换
      this.tx = 0;
      this.ty = 0;
      this.scale = 1;

      // 交互状态
      this.hoverId = null;
      this.selectedId = null;
      this.dragNode = null;
      this.isPanning = false;
      this.panStartX = 0;
      this.panStartY = 0;
      this.dragMoved = false;

      // 物理仿真
      this.alpha = 0;
      this.rafId = null;
      this.width = 800;
      this.height = 600;

      this._bindEvents();
      this.resize();
    }

    _themeColors() {
      const style = getComputedStyle(document.documentElement);
      const isDark = document.documentElement.getAttribute("data-theme") === "dark";
      return {
        bg: style.getPropertyValue("--canvas-bg").trim() || (isDark ? "#212121" : "#ffffff"),
        grid: style.getPropertyValue("--canvas-grid").trim() || (isDark ? "rgba(255,255,255,0.045)" : "rgba(0,0,0,0.045)"),
        text: style.getPropertyValue("--text-primary").trim() || (isDark ? "#ececec" : "#0d0d0d"),
        muted: style.getPropertyValue("--text-muted").trim() || "#737373",
        edgeBase: isDark ? "rgba(180, 180, 180, 0.34)" : "rgba(82, 82, 82, 0.28)",
        edgeActive: isDark ? "#ffffff" : "#0d0d0d",
        edgeAmbiguous: isDark ? "#fbbf24" : "#b45309",
        matchRing: isDark ? "#ffffff" : "#0d0d0d",
        labelBg: isDark ? "rgba(33, 33, 33, 0.88)" : "rgba(255, 255, 255, 0.9)",
      };
    }

    resize() {
      const parent = this.canvas.parentElement;
      if (!parent) return;
      const rect = parent.getBoundingClientRect();
      this.width = Math.max(300, rect.width);
      this.height = Math.max(300, rect.height);
      const dpr = Math.min(window.devicePixelRatio || 1, 2);
      this.canvas.width = Math.round(this.width * dpr);
      this.canvas.height = Math.round(this.height * dpr);
      this.ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      if (this.tx === 0 && this.ty === 0) {
        this.tx = this.width / 2;
        this.ty = this.height / 2;
      }
      this.render();
    }

    setData(nodes, edges) {
      const prevPos = new Map();
      for (const n of this.nodes) {
        prevPos.set(n.id, { x: n.x, y: n.y });
      }

      const commSet = Array.from(new Set(nodes.map((n) => n.community_id))).sort((a, b) => a - b);
      const commCenters = new Map();
      const ringR = Math.min(this.width, this.height) * 0.24;
      commSet.forEach((cid, idx) => {
        const angle = (idx / Math.max(1, commSet.length)) * Math.PI * 2;
        commCenters.set(cid, {
          x: Math.cos(angle) * ringR,
          y: Math.sin(angle) * ringR,
        });
      });

      this.nodes = nodes.map((raw, idx) => {
        const old = prevPos.get(raw.id);
        const center = commCenters.get(raw.community_id) || { x: 0, y: 0 };
        const angle = idx * 2.3999632; // 黄金角均匀分布
        const dist = 28 + Math.sqrt(idx + 1) * 18;
        const radius = Math.min(26, Math.max(9, 9 + Math.sqrt(raw.degree || 0) * 3.4));
        return {
          ...raw,
          x: old ? old.x : center.x + Math.cos(angle) * dist,
          y: old ? old.y : center.y + Math.sin(angle) * dist,
          vx: 0,
          vy: 0,
          fx: null,
          fy: null,
          r: radius,
          color: COMMUNITY_PALETTE[Math.abs(raw.community_id ?? 0) % COMMUNITY_PALETTE.length],
        };
      });

      this.nodeMap = new Map(this.nodes.map((n) => [n.id, n]));
      this.edges = edges
        .map((e) => ({
          ...e,
          srcNode: this.nodeMap.get(e.source),
          tgtNode: this.nodeMap.get(e.target),
        }))
        .filter((e) => e.srcNode && e.tgtNode);

      this.adjMap = new Map();
      for (const n of this.nodes) this.adjMap.set(n.id, new Set([n.id]));
      for (const e of this.edges) {
        this.adjMap.get(e.source)?.add(e.target);
        this.adjMap.get(e.target)?.add(e.source);
      }

      if (this.selectedId && !this.nodeMap.has(this.selectedId)) {
        this.selectedId = null;
      }

      this.alpha = 1.0;
      this.startLoop();

      // 若有搜索命中的节点，自动温和聚焦
      const matched = this.nodes.find((n) => n.matched);
      if (matched) {
        setTimeout(() => this.focusNode(matched.id), 320);
      }
    }

    resetView() {
      this.tx = this.width / 2;
      this.ty = this.height / 2;
      this.scale = 1;
      for (const n of this.nodes) {
        n.fx = null;
        n.fy = null;
      }
      this.alpha = Math.max(this.alpha, 0.35);
      this.startLoop();
    }

    focusNode(nodeId) {
      const n = this.nodeMap.get(nodeId);
      if (!n) return;
      this.selectedId = nodeId;
      this.scale = Math.max(this.scale, 1.15);
      this.tx = this.width / 2 - n.x * this.scale;
      this.ty = this.height / 2 - n.y * this.scale;
      this.render();
    }

    startLoop() {
      if (this.rafId !== null) return;
      const tick = () => {
        if (this.alpha > 0.015) {
          this._stepPhysics();
          this.alpha *= 0.965;
          this.render();
          this.rafId = requestAnimationFrame(tick);
        } else {
          this.alpha = 0;
          this.render();
          this.rafId = null;
        }
      };
      this.rafId = requestAnimationFrame(tick);
    }

    _stepPhysics() {
      const nodes = this.nodes;
      const nCount = nodes.length;
      if (nCount === 0) return;

      const repulse = nCount > 120 ? 1900 : 3400;
      const springLen = nCount > 80 ? 115 : 155;

      // 1. 节点间斥力
      for (let i = 0; i < nCount; i++) {
        const a = nodes[i];
        for (let j = i + 1; j < nCount; j++) {
          const b = nodes[j];
          let dx = b.x - a.x;
          let dy = b.y - a.y;
          let d2 = dx * dx + dy * dy + 16;
          if (d2 > 180000) continue;
          const dist = Math.sqrt(d2);
          const minDist = a.r + b.r + 18;
          let force = (repulse / d2) * this.alpha;
          if (dist < minDist) {
            force += (minDist - dist) * 0.14;
          }
          const fx = (dx / dist) * force;
          const fy = (dy / dist) * force;
          a.vx -= fx;
          a.vy -= fy;
          b.vx += fx;
          b.vy += fy;
        }
      }

      // 2. 连边弹簧引力
      for (const e of this.edges) {
        const a = e.srcNode;
        const b = e.tgtNode;
        const dx = b.x - a.x;
        const dy = b.y - a.y;
        const dist = Math.sqrt(dx * dx + dy * dy) || 1;
        const targetLen = a.community_id === b.community_id ? springLen * 0.85 : springLen * 1.25;
        const pull = (dist - targetLen) * 0.025 * this.alpha;
        const fx = (dx / dist) * pull;
        const fy = (dy / dist) * pull;
        a.vx += fx;
        a.vy += fy;
        b.vx -= fx;
        b.vy -= fy;
      }

      // 3. 向心微重力 + 阻尼积分
      for (const n of nodes) {
        if (n.fx !== null && n.fy !== null) {
          n.x = n.fx;
          n.y = n.fy;
          n.vx = 0;
          n.vy = 0;
          continue;
        }
        n.vx -= n.x * 0.004 * this.alpha;
        n.vy -= n.y * 0.004 * this.alpha;
        n.vx *= 0.82;
        n.vy *= 0.82;
        n.x += Math.max(-18, Math.min(18, n.vx));
        n.y += Math.max(-18, Math.min(18, n.vy));
      }
    }

    _screenToWorld(sx, sy) {
      return {
        x: (sx - this.tx) / this.scale,
        y: (sy - this.ty) / this.scale,
      };
    }

    _hitTest(sx, sy) {
      const pt = this._screenToWorld(sx, sy);
      for (let i = this.nodes.length - 1; i >= 0; i--) {
        const n = this.nodes[i];
        const dx = pt.x - n.x;
        const dy = pt.y - n.y;
        const pad = Math.max(4, 6 / this.scale);
        if (dx * dx + dy * dy <= (n.r + pad) * (n.r + pad)) {
          return n;
        }
      }
      return null;
    }

    render() {
      const ctx = this.ctx;
      const c = this._themeColors();
      ctx.save();
      ctx.fillStyle = c.bg;
      ctx.fillRect(0, 0, this.width, this.height);

      // 细微宣纸方格底纹
      const step = 36 * this.scale;
      if (step >= 14) {
        ctx.strokeStyle = c.grid;
        ctx.lineWidth = 1;
        const ox = ((this.tx % step) + step) % step;
        const oy = ((this.ty % step) + step) % step;
        ctx.beginPath();
        for (let x = ox; x < this.width; x += step) {
          ctx.moveTo(x, 0);
          ctx.lineTo(x, this.height);
        }
        for (let y = oy; y < this.height; y += step) {
          ctx.moveTo(0, y);
          ctx.lineTo(this.width, y);
        }
        ctx.stroke();
      }

      ctx.translate(this.tx, this.ty);
      ctx.scale(this.scale, this.scale);

      const focusId = this.hoverId || this.selectedId;
      const focusNeighbors = focusId ? this.adjMap.get(focusId) : null;

      // 1. 绘制边
      for (const e of this.edges) {
        const a = e.srcNode;
        const b = e.tgtNode;
        const isLit = !focusId || e.source === focusId || e.target === focusId;
        ctx.save();
        ctx.globalAlpha = isLit ? (focusId ? 0.92 : 0.72) : 0.12;
        ctx.lineWidth = isLit && focusId ? 2 / Math.sqrt(this.scale) : 1.25 / Math.sqrt(this.scale);

        if (e.confidence === "INFERRED") {
          ctx.setLineDash([6, 4]);
          ctx.strokeStyle = isLit && focusId ? c.edgeActive : c.edgeBase;
        } else if (e.confidence === "AMBIGUOUS") {
          ctx.setLineDash([2, 4]);
          ctx.strokeStyle = c.edgeAmbiguous;
        } else {
          ctx.setLineDash([]);
          ctx.strokeStyle = isLit && focusId ? c.edgeActive : c.edgeBase;
        }

        ctx.beginPath();
        ctx.moveTo(a.x, a.y);
        ctx.lineTo(b.x, b.y);
        ctx.stroke();

        // 方向箭头
        const dx = b.x - a.x;
        const dy = b.y - a.y;
        const dist = Math.sqrt(dx * dx + dy * dy) || 1;
        const ux = dx / dist;
        const uy = dy / dist;
        const tipX = b.x - ux * (b.r + 3);
        const tipY = b.y - uy * (b.r + 3);
        const arrowLen = 7;
        ctx.setLineDash([]);
        ctx.fillStyle = ctx.strokeStyle;
        ctx.beginPath();
        ctx.moveTo(tipX, tipY);
        ctx.lineTo(tipX - ux * arrowLen - uy * 3.5, tipY - uy * arrowLen + ux * 3.5);
        ctx.lineTo(tipX - ux * arrowLen + uy * 3.5, tipY - uy * arrowLen - ux * 3.5);
        ctx.closePath();
        ctx.fill();

        // 高亮边或放大时绘制关系词
        if (e.relation && ((focusId && isLit) || this.scale >= 1.35)) {
          const mx = (a.x + b.x) / 2;
          const my = (a.y + b.y) / 2;
          ctx.font = "11px 'PingFang SC', 'Microsoft YaHei', sans-serif";
          const tw = ctx.measureText(e.relation).width;
          ctx.fillStyle = c.labelBg;
          ctx.fillRect(mx - tw / 2 - 4, my - 8, tw + 8, 16);
          ctx.fillStyle = c.muted;
          ctx.textAlign = "center";
          ctx.textBaseline = "middle";
          ctx.fillText(e.relation, mx, my);
        }
        ctx.restore();
      }

      // 2. 绘制节点
      for (const n of this.nodes) {
        const isLit = !focusId || (focusNeighbors && focusNeighbors.has(n.id));
        const isSelected = n.id === this.selectedId;
        const isHovered = n.id === this.hoverId;

        ctx.save();
        ctx.globalAlpha = isLit ? 1 : 0.2;

        // 枢纽光环 / 搜索命中光环
        if (n.matched || isSelected || n.degree >= 4) {
          ctx.beginPath();
          ctx.arc(n.x, n.y, n.r + (n.matched ? 6 : 4), 0, Math.PI * 2);
          ctx.strokeStyle = n.matched || isSelected ? c.matchRing : n.color;
          ctx.lineWidth = n.matched || isSelected ? 2.5 : 1.2;
          ctx.globalAlpha = isLit ? (n.matched || isSelected ? 0.9 : 0.35) : 0.1;
          ctx.stroke();
          ctx.globalAlpha = isLit ? 1 : 0.2;
        }

        ctx.beginPath();
        ctx.arc(n.x, n.y, n.r, 0, Math.PI * 2);
        ctx.fillStyle = n.color;
        ctx.fill();
        ctx.lineWidth = isHovered || isSelected ? 2.4 : 1.4;
        ctx.strokeStyle = "#fffdf8";
        ctx.stroke();

        // 节点文字标签
        const showLabel = isLit && (this.scale >= 0.7 || n.degree >= 2 || isHovered || isSelected || n.matched);
        if (showLabel) {
          const label = n.name.length > 16 ? n.name.slice(0, 15) + "…" : n.name;
          ctx.font = `${isSelected || isHovered ? "600 " : ""}12px 'PingFang SC', 'Microsoft YaHei', sans-serif`;
          ctx.textAlign = "center";
          ctx.textBaseline = "top";
          const ly = n.y + n.r + 5;
          const tw = ctx.measureText(label).width;
          ctx.fillStyle = c.labelBg;
          ctx.fillRect(n.x - tw / 2 - 4, ly - 1, tw + 8, 16);
          ctx.fillStyle = c.text;
          ctx.fillText(label, n.x, ly + 1);
        }
        ctx.restore();
      }

      ctx.restore();
    }

    _bindEvents() {
      const getPos = (ev) => {
        const rect = this.canvas.getBoundingClientRect();
        return { x: ev.clientX - rect.left, y: ev.clientY - rect.top };
      };

      this.canvas.addEventListener("mousedown", (ev) => {
        const pos = getPos(ev);
        const hit = this._hitTest(pos.x, pos.y);
        this.dragMoved = false;
        if (hit) {
          this.dragNode = hit;
          hit.fx = hit.x;
          hit.fy = hit.y;
          this.alpha = Math.max(this.alpha, 0.3);
          this.startLoop();
        } else {
          this.isPanning = true;
          this.panStartX = pos.x - this.tx;
          this.panStartY = pos.y - this.ty;
        }
      });

      window.addEventListener("mousemove", (ev) => {
        const rect = this.canvas.getBoundingClientRect();
        const sx = ev.clientX - rect.left;
        const sy = ev.clientY - rect.top;

        if (this.dragNode) {
          this.dragMoved = true;
          const pt = this._screenToWorld(sx, sy);
          this.dragNode.fx = pt.x;
          this.dragNode.fy = pt.y;
          this.dragNode.x = pt.x;
          this.dragNode.y = pt.y;
          this.alpha = Math.max(this.alpha, 0.25);
          this.startLoop();
          return;
        }

        if (this.isPanning) {
          this.dragMoved = true;
          this.tx = sx - this.panStartX;
          this.ty = sy - this.panStartY;
          this.render();
          return;
        }

        if (sx >= 0 && sy >= 0 && sx <= this.width && sy <= this.height) {
          const hit = this._hitTest(sx, sy);
          const nextHover = hit ? hit.id : null;
          if (nextHover !== this.hoverId) {
            this.hoverId = nextHover;
            this.canvas.style.cursor = hit ? "pointer" : "grab";
            this.render();
          }
        }
      });

      window.addEventListener("mouseup", () => {
        if (this.dragNode) {
          const clickedNode = this.dragNode;
          this.dragNode = null;
          if (!this.dragMoved) {
            this.selectedId = clickedNode.id;
            this.render();
            if (this.onSelectNode) this.onSelectNode(clickedNode.id);
          }
        }
        this.isPanning = false;
      });

      this.canvas.addEventListener(
        "wheel",
        (ev) => {
          ev.preventDefault();
          const pos = getPos(ev);
          const factor = ev.deltaY < 0 ? 1.12 : 0.89;
          const nextScale = Math.max(0.28, Math.min(3.5, this.scale * factor));
          this.tx = pos.x - ((pos.x - this.tx) / this.scale) * nextScale;
          this.ty = pos.y - ((pos.y - this.ty) / this.scale) * nextScale;
          this.scale = nextScale;
          this.render();
        },
        { passive: false }
      );

      this.canvas.addEventListener("dblclick", () => this.resetView());
      window.addEventListener("resize", () => this.resize());
    }
  }

  window.OfflineGraphCanvas = OfflineGraphCanvas;
})();
