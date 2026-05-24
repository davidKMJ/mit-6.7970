"""Interactive HTML visualizations for group theory exploration.

Each public function returns a self-contained HTML string that can be
displayed in Jupyter/Colab via ``IPython.display.HTML(result)``.
"""

import json
import uuid
import numpy as np

try:
    from symm4ml.group_conv import apply_group_element_2D, orbit_2D
except ImportError:
    pass

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _plasma_colors(n):
    """Sample the plasma colormap at *n* points.

    Returns (hex_colors, text_colors, pastel_colors) — three lists of length n.
    """
    try:
        import matplotlib.cm as cm
    except ImportError:
        # Fallback: linear interpolation between 6 plasma anchor points
        _ANCHORS = [
            (13, 8, 135), (114, 1, 168), (188, 53, 135),
            (232, 85, 44), (249, 168, 48), (240, 249, 33),
        ]
        hex_c, txt_c, pas_c = [], [], []
        for i in range(n):
            t = i / max(n - 1, 1) * (len(_ANCHORS) - 1)
            lo = int(t)
            hi = min(lo + 1, len(_ANCHORS) - 1)
            f = t - lo
            r = int(_ANCHORS[lo][0] * (1 - f) + _ANCHORS[hi][0] * f)
            g = int(_ANCHORS[lo][1] * (1 - f) + _ANCHORS[hi][1] * f)
            b = int(_ANCHORS[lo][2] * (1 - f) + _ANCHORS[hi][2] * f)
            hex_c.append(f"#{r:02x}{g:02x}{b:02x}")
            lum = 0.299 * r / 255 + 0.587 * g / 255 + 0.114 * b / 255
            txt_c.append("#333" if lum > 0.45 else "white")
            pas_c.append(f"rgba({r},{g},{b},0.25)")
        return hex_c, txt_c, pas_c

    hex_c, txt_c, pas_c = [], [], []
    for i in range(n):
        rgba = cm.plasma(i / max(n - 1, 1))
        r, g, b = [int(c * 255) for c in rgba[:3]]
        hex_c.append(f"#{r:02x}{g:02x}{b:02x}")
        lum = 0.299 * rgba[0] + 0.587 * rgba[1] + 0.114 * rgba[2]
        txt_c.append("#333" if lum > 0.45 else "white")
        pas_c.append(f"rgba({r},{g},{b},0.25)")
    return hex_c, txt_c, pas_c


def _uid():
    return "g" + uuid.uuid4().hex[:8]


def _cell_size(n):
    if n <= 8:
        return 40
    if n <= 12:
        return 32
    if n <= 20:
        return 26
    return 22


def _default_labels(n):
    return [str(i) for i in range(n)]


class _NumpyEncoder(json.JSONEncoder):
    def default(self, obj):
        if isinstance(obj, (np.integer,)):
            return int(obj)
        if isinstance(obj, (np.floating,)):
            return float(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        return super().default(obj)


def _json(obj):
    """Compact JSON serialization for embedding in HTML."""
    return json.dumps(obj, separators=(",", ":"), cls=_NumpyEncoder)


def _compute_inverses(table):
    """Return list where inv[i] = index of inverse of element i."""
    n = table.shape[0]
    # Find identity
    ident = None
    for i in range(n):
        if np.all(table[i] == np.arange(n)):
            ident = i
            break
    if ident is None:
        # Try column check
        for i in range(n):
            if np.all(table[:, i] == np.arange(n)):
                ident = i
                break
    if ident is None:
        return list(range(n))  # fallback
    inv = [0] * n
    for i in range(n):
        for j in range(n):
            if table[i, j] == ident:
                inv[i] = j
                break
    return inv


def _compute_subgroups(table):
    """Return list of subgroups as sorted lists of indices."""
    try:
        from symm4ml.groups_fast import generate_subgroups_dynamic_programming as _sg_fast
        result = _sg_fast(np.asarray(table, dtype=np.int32))
        return [sorted(int(x) for x in s) for s in sorted(result, key=lambda s: (len(s), min(s)))]
    except Exception:
        try:
            from symm4ml.groups import subgroups as _sg
            result = _sg(table)
            return [sorted(int(x) for x in s) for s in sorted(result, key=lambda s: (len(s), min(s)))]
        except Exception:
            return [[0]]


def _compute_conjugacy_classes(table):
    """Return list of conjugacy classes as sorted lists of indices."""
    try:
        from symm4ml.groups import conjugacy_classes as _cc
        result = _cc(table)
        return [sorted(int(x) for x in s) for s in sorted(result, key=lambda s: (len(s), min(s)))]
    except Exception:
        return [[i] for i in range(table.shape[0])]


def _compute_left_cosets(table, subgroup):
    """Return list of left cosets as sorted lists of indices."""
    try:
        from symm4ml.groups import left_coset as _lc
        result = _lc(table, set(subgroup))
        return [sorted(int(x) for x in s) for s in sorted(result, key=min)]
    except Exception:
        return [sorted(subgroup)]


def _compute_right_cosets(table, subgroup):
    """Return list of right cosets as sorted lists of indices."""
    try:
        from symm4ml.groups import right_coset as _rc
        result = _rc(table, set(subgroup))
        return [sorted(int(x) for x in s) for s in sorted(result, key=min)]
    except Exception:
        return [sorted(subgroup)]


def _cosets_equal(left, right):
    """Check if two coset decompositions are equal as sets of sets."""
    ls = {frozenset(c) for c in left}
    rs = {frozenset(c) for c in right}
    return ls == rs


# ---------------------------------------------------------------------------
# Coset color palette (distinct from plasma, used for coset membership)
# ---------------------------------------------------------------------------
_COSET_COLORS = [
    ("rgba(55,126,184,{a})", "#377eb8"),
    ("rgba(230,159,0,{a})", "#e69f00"),
    ("rgba(0,158,155,{a})", "#009e9b"),
    ("rgba(204,121,167,{a})", "#cc79a7"),
    ("rgba(86,180,86,{a})", "#56b456"),
    ("rgba(213,94,0,{a})", "#d55e00"),
    ("rgba(0,114,178,{a})", "#0072b2"),
    ("rgba(240,228,66,{a})", "#f0e442"),
]


# ===================================================================
# Function 1: multiplication_table
# ===================================================================

def multiplication_table(table, labels=None, cell_size=None):
    """Interactive multiplication table explorer with tabs.

    Tabs: Elements, Rearrangement, Inverses, Subgroups, Conjugacy.

    Args:
        table: np.array of shape [n, n] — group multiplication table.
        labels: optional list of n strings.
        cell_size: optional int, pixel size of each table cell.

    Returns:
        HTML string for display via ``IPython.display.HTML``.
    """
    table = np.asarray(table)
    n = table.shape[0]
    if labels is None:
        labels = _default_labels(n)

    uid = _uid()
    cs = cell_size if cell_size is not None else _cell_size(n)
    hex_c, txt_c, pas_c = _plasma_colors(n)
    inv = _compute_inverses(table)
    subs = _compute_subgroups(table)
    conj = _compute_conjugacy_classes(table)

    # Find identity
    ident = 0
    for i in range(n):
        if np.all(table[i] == np.arange(n)):
            ident = i
            break

    # Build elem->conjugacy class index
    elem_to_conj = [0] * n
    for ci, cls in enumerate(conj):
        for e in cls:
            elem_to_conj[e] = ci

    # Embed data as JS
    data = f"""
const T={_json(table.tolist())};
const L={_json(labels)};
const N={n};
const HEX={_json(hex_c)};
const TXT={_json(txt_c)};
const PAS={_json(pas_c)};
const INV={_json(inv)};
const IDENT={ident};
const SUBS={_json(subs)};
const CONJ={_json(conj)};
const E2C={_json(elem_to_conj)};
"""

    # Build the static table HTML in Python (more reliable than JS DOM generation)
    table_rows = ""
    # Header row
    table_rows += f'<tr><th class="corner" style="width:{cs}px;height:{cs}px">\u2218</th>'
    for c in range(n):
        table_rows += f'<th data-idx="{c}" style="width:{cs}px;height:{cs}px;background:{pas_c[c]}">{labels[c]}</th>'
    table_rows += '</tr>'
    # Data rows
    for r in range(n):
        table_rows += f'<tr data-row="{r}"><th data-idx="{r}" style="width:{cs}px;height:{cs}px;background:{pas_c[r]}">{labels[r]}</th>'
        for c in range(n):
            v = int(table[r, c])
            table_rows += f'<td data-r="{r}" data-c="{c}" data-v="{v}" style="width:{cs}px;height:{cs}px;background:{pas_c[v]}">{labels[v]}</td>'
        table_rows += '</tr>'

    font_size = max(10, 18 - max(0, n - 6))

    html = f"""
<div id="{uid}" style="font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',Roboto,sans-serif;background:#fafafa;padding:16px 24px;border-radius:8px">
<style scoped>
#{uid} * {{ box-sizing:border-box }}
#{uid} .tabs {{ display:flex;gap:4px;flex-wrap:wrap;margin-bottom:12px }}
#{uid} .tab {{ padding:8px 14px;border:2px solid #ccc;border-radius:8px;cursor:pointer;font-size:13px;font-weight:500;background:white;transition:all .15s;user-select:none }}
#{uid} .tab:hover {{ border-color:#888 }}
#{uid} .tab.active {{ background:#333;color:white;border-color:#333 }}
#{uid} .main-area {{ display:flex;gap:16px;align-items:flex-start }}
#{uid} .desc {{ background:white;border:1px solid #ddd;border-radius:8px;padding:12px 16px;font-size:13px;line-height:1.5;width:250px;flex-shrink:0;overflow-y:auto;max-height:{cs*(n+1)+20}px }}
#{uid} .tbl-wrap {{ display:flex;flex-direction:column;align-items:center }}
#{uid} table {{ border-collapse:collapse;font-size:{font_size}px;table-layout:fixed;width:{cs*(n+1)}px }}
#{uid} th,#{uid} td {{ width:{cs}px;height:{cs}px;padding:0;line-height:{cs}px;text-align:center;border:1px solid #ccc;transition:all .25s;position:relative;overflow:hidden }}
#{uid} th {{ font-weight:bold }}
#{uid} tr:first-child th {{ border-bottom:3px solid #666 }}
#{uid} tr th:first-child {{ border-right:3px solid #666 }}
#{uid} .corner {{ background:#ccc }}
#{uid} .dimmed {{ opacity:.15 }}
#{uid} .sub-options {{ display:flex;gap:6px;margin-top:8px;flex-wrap:wrap }}
#{uid} .sub-option {{ padding:2px 8px;border:1px solid #aaa;border-radius:6px;cursor:pointer;font-size:12px;background:#f0f0f0;transition:all .15s;text-align:center }}
#{uid} .sub-option:hover {{ opacity:.85 }}
#{uid} .legend {{ margin-top:10px;font-size:12px;color:#666;max-width:{cs*(n+1)}px }}
</style>

<div class="tabs" id="{uid}-tabs">
  <div class="tab active" data-mode="elements">Elements</div>
  <div class="tab" data-mode="rearrangement">Rearrangement</div>
  <div class="tab" data-mode="inverses">Inverses</div>
  <div class="tab" data-mode="subgroups">Subgroups</div>
  <div class="tab" data-mode="conjugacy">Conjugacy</div>
</div>
<div class="main-area">
  <div class="desc" id="{uid}-desc"></div>
  <div class="tbl-wrap">
    <table id="{uid}-tbl">{table_rows}</table>
    <div class="legend" id="{uid}-legend"></div>
  </div>
</div>

<script>
(function() {{
{data}
const root = document.getElementById("{uid}");
const desc = document.getElementById("{uid}-desc");
const legend = document.getElementById("{uid}-legend");
const tbl = document.getElementById("{uid}-tbl");
const cells = tbl.querySelectorAll("td");
const headers = tbl.querySelectorAll("th[data-idx]");
let mode = "elements";

function resetCells() {{
  cells.forEach(c => {{
    const v = +c.dataset.v;
    c.style.background = PAS[v];
    c.style.color = "#333";
    c.style.opacity = "1";
    c.style.outline = "";
    c.className = "";
  }});
  headers.forEach(h => {{
    const idx = +h.dataset.idx;
    h.style.background = PAS[idx];
    h.style.color = "#333";
  }});
  legend.textContent = "";
}}

function saturate(c, v) {{
  c.style.background = HEX[v];
  c.style.color = TXT[v];
  c.style.opacity = "1";
}}
function dim(c) {{
  c.style.opacity = "0.15";
}}

// ===== ELEMENTS =====
function showElements() {{
  resetCells();
  let opts = L.map((l,i) => `<span class="sub-option" data-el="${{i}}" style="background:${{PAS[i]}}">${{l}}</span>`).join("");
  desc.innerHTML = `<b>Element Colors</b><br>Each element has a unique plasma color. Click any cell or button to highlight all occurrences.<div class="sub-options" id="{uid}-eopts">${{opts}}</div>`;
  root.querySelectorAll("#{uid}-eopts .sub-option").forEach(b => {{
    b.addEventListener("click", function() {{ highlightElem(+this.dataset.el); }});
  }});
}}

function highlightElem(e) {{
  resetCells();
  cells.forEach(c => {{
    if (+c.dataset.v === e) saturate(c, e); else dim(c);
  }});
  legend.textContent = L[e] + " appears exactly once in every row and every column.";
}}

// ===== REARRANGEMENT =====
function showRearrangement() {{
  resetCells();
  let opts = "";
  for (let i = 0; i < N; i++) {{
    opts += `<span class="sub-option" data-idx="${{i}}" data-dir="row" style="background:${{PAS[i]}}">Row ${{L[i]}}</span>`;
  }}
  opts += '<div style="width:100%"></div>';
  for (let i = 0; i < N; i++) {{
    opts += `<span class="sub-option" data-idx="${{i}}" data-dir="col" style="background:${{PAS[i]}}">Col ${{L[i]}}</span>`;
  }}
  desc.innerHTML = `<b>Rearrangement Theorem</b><br>Each row and column contains every element exactly once. Select a row or column to verify.<div class="sub-options" id="{uid}-ropts">${{opts}}</div>`;
  root.querySelectorAll("#{uid}-ropts .sub-option").forEach(b => {{
    b.addEventListener("click", function() {{
      const idx = +this.dataset.idx;
      resetCells();
      if (this.dataset.dir === "row") {{
        cells.forEach(c => {{ if (+c.dataset.r === idx) saturate(c, +c.dataset.v); else dim(c); }});
        const vals = [];
        for (let j = 0; j < N; j++) vals.push(L[T[idx][j]]);
        legend.textContent = "Row " + L[idx] + ": [" + vals.join(", ") + "] — a permutation of all elements.";
      }} else {{
        cells.forEach(c => {{ if (+c.dataset.c === idx) saturate(c, +c.dataset.v); else dim(c); }});
        const vals = [];
        for (let j = 0; j < N; j++) vals.push(L[T[j][idx]]);
        legend.textContent = "Col " + L[idx] + ": [" + vals.join(", ") + "] — a permutation of all elements.";
      }}
    }});
  }});
}}

// ===== INVERSES =====
function showInverses() {{
  resetCells();
  // Highlight identity cells
  cells.forEach(c => {{
    if (+c.dataset.v === IDENT) saturate(c, IDENT); else dim(c);
  }});
  let opts = L.map((l,i) => `<span class="sub-option" data-el="${{i}}" style="background:${{PAS[i]}}">${{l}}<sup>-1</sup>=${{L[INV[i]]}}</span>`).join("");
  desc.innerHTML = `<b>Inverses</b><br>For each element <i>g</i>, there exists <i>g</i><sup>-1</sup> such that <i>g</i>\u00b7<i>g</i><sup>-1</sup> = ${{L[IDENT]}}. The identity appears exactly once in each row.<div class="sub-options" id="{uid}-iopts">${{opts}}</div>`;
  legend.textContent = L[IDENT] + " appears once per row and once per column — each element has a unique inverse.";
  root.querySelectorAll("#{uid}-iopts .sub-option").forEach(b => {{
    b.addEventListener("click", function() {{
      const e = +this.dataset.el;
      const inv_e = INV[e];
      resetCells();
      cells.forEach(c => {{
        const r = +c.dataset.r, col = +c.dataset.c;
        if (r === e && col === inv_e) {{
          saturate(c, IDENT);
          c.style.outline = "3px solid #333";
        }} else if (r === e || col === inv_e) {{
          saturate(c, +c.dataset.v);
        }} else {{
          dim(c);
        }}
      }});
      if (e === inv_e) {{
        legend.textContent = L[e] + " is its own inverse: " + L[e] + "\u00b7" + L[e] + " = " + L[IDENT];
      }} else {{
        legend.textContent = L[e] + "\u207b\u00b9 = " + L[inv_e] + ": " + L[e] + "\u00b7" + L[inv_e] + " = " + L[IDENT];
      }}
    }});
  }});
}}

// ===== SUBGROUPS =====
function showSubgroups() {{
  resetCells();
  let opts = SUBS.map((sg,i) => {{
    const lbl = "\\{{"  + sg.map(e => L[e]).join(",") + "\\}}";
    return `<span class="sub-option" data-si="${{i}}">${{lbl}}</span>`;
  }}).join("");
  desc.innerHTML = `<b>Subgroups</b><br>A subgroup is a subset closed under multiplication and inversion. Select one to highlight its block in the table.<div class="sub-options" id="{uid}-sopts">${{opts}}</div>`;
  root.querySelectorAll("#{uid}-sopts .sub-option").forEach(b => {{
    b.addEventListener("click", function() {{
      const sg = new Set(SUBS[+this.dataset.si]);
      resetCells();
      cells.forEach(c => {{
        if (sg.has(+c.dataset.r) && sg.has(+c.dataset.c)) {{
          saturate(c, +c.dataset.v);
        }} else {{
          dim(c);
        }}
      }});
      headers.forEach(h => {{
        if (sg.has(+h.dataset.idx)) {{
          const idx = +h.dataset.idx;
          h.style.background = HEX[idx];
          h.style.color = TXT[idx];
        }}
      }});
      // Check closure
      let closed = true;
      for (const r of sg) for (const c of sg) if (!sg.has(T[r][c])) closed = false;
      const order = sg.size;
      legend.textContent = "Order " + order + ". " + (closed ? "Closed \u2713" : "NOT closed \u2717") + " — |G|/|H| = " + (N/order) + ".";
    }});
  }});
}}

// ===== CONJUGACY =====
function showConjugacy() {{
  resetCells();
  // Color all cells by conjugacy class
  const nClasses = CONJ.length;
  cells.forEach(c => {{
    const ci = E2C[+c.dataset.v];
    const rep = CONJ[ci][0];
    saturate(c, rep);
  }});
  headers.forEach(h => {{
    const ci = E2C[+h.dataset.idx];
    const rep = CONJ[ci][0];
    h.style.background = HEX[rep];
    h.style.color = TXT[rep];
  }});
  let opts = '<span class="sub-option" data-ci="all" style="background:#555;color:white">All</span>';
  opts += CONJ.map((cls,i) => {{
    const lbl = "\\{{"  + cls.map(e => L[e]).join(",") + "\\}}";
    return `<span class="sub-option" data-ci="${{i}}">${{lbl}}</span>`;
  }}).join("");
  desc.innerHTML = `<b>Conjugacy Classes</b><br>Elements <i>a</i> and <i>b</i> are conjugate if <i>b = xax</i><sup>-1</sup> for some <i>x</i>. Same color = same class. ${{nClasses}} class${{nClasses>1?"es":""}}.<div class="sub-options" id="{uid}-copts">${{opts}}</div>`;
  legend.textContent = nClasses + " conjugacy class" + (nClasses>1?"es":"") + ". Same color = same class.";
  root.querySelectorAll("#{uid}-copts .sub-option").forEach(b => {{
    b.addEventListener("click", function() {{
      if (this.dataset.ci === "all") {{
        showConjugacy();
        return;
      }}
      const cls = new Set(CONJ[+this.dataset.ci]);
      resetCells();
      cells.forEach(c => {{
        if (cls.has(+c.dataset.v)) saturate(c, +c.dataset.v); else dim(c);
      }});
    }});
  }});
}}

// ===== TAB SWITCHING =====
const modes = {{ elements:showElements, rearrangement:showRearrangement, inverses:showInverses, subgroups:showSubgroups, conjugacy:showConjugacy }};
root.querySelectorAll(".tab").forEach(tab => {{
  tab.addEventListener("click", function() {{
    root.querySelectorAll(".tab").forEach(t => t.classList.remove("active"));
    this.classList.add("active");
    mode = this.dataset.mode;
    modes[mode]();
  }});
}});

// Cell clicks in element mode
cells.forEach(c => {{
  c.addEventListener("click", function() {{
    if (mode === "elements") highlightElem(+this.dataset.v);
  }});
}});

showElements();
}})();
</script>
</div>
"""
    return html


# ===================================================================
# Function 2: structure_explorer
# ===================================================================

def structure_explorer(table, labels=None, cell_size=None):
    """Interactive subgroup / coset / factor group explorer.

    Args:
        table: np.array of shape [n, n] — group multiplication table.
        labels: optional list of n strings.
        cell_size: optional int, pixel size of each table cell.

    Returns:
        HTML string.
    """
    table = np.asarray(table)
    n = table.shape[0]
    if labels is None:
        labels = _default_labels(n)

    uid = _uid()
    cs = cell_size if cell_size is not None else _cell_size(n)
    hex_c, txt_c, pas_c = _plasma_colors(n)
    subs = _compute_subgroups(table)

    # Filter to non-trivial subgroups (exclude trivial {e} and full group unless n<=4)
    interesting_subs = [s for s in subs if 1 < len(s) < n]
    if not interesting_subs:
        interesting_subs = subs

    # Pre-compute coset data for each subgroup
    sub_data = []
    for sg in interesting_subs:
        lc = _compute_left_cosets(table, sg)
        rc = _compute_right_cosets(table, sg)
        normal = _cosets_equal(lc, rc)
        # Compute factor group table if normal
        factor_table = None
        if normal and len(lc) > 1:
            # Build coset index
            coset_idx = {}
            for ci, coset in enumerate(lc):
                for e in coset:
                    coset_idx[e] = ci
            nc = len(lc)
            ft = [[0]*nc for _ in range(nc)]
            for i in range(nc):
                for j in range(nc):
                    prod = int(table[lc[i][0], lc[j][0]])
                    ft[i][j] = coset_idx[prod]
            factor_table = ft
        sub_data.append({
            "sg": sg,
            "lc": lc,
            "rc": rc,
            "normal": normal,
            "factor": factor_table,
        })

    # Coset colors
    n_coset_colors = max(len(sd["lc"]) for sd in sub_data) if sub_data else 2
    cc_hex = []
    cc_pas = []
    for i in range(n_coset_colors):
        idx = i % len(_COSET_COLORS)
        cc_hex.append(_COSET_COLORS[idx][1])
        cc_pas.append(_COSET_COLORS[idx][0].format(a="0.25"))

    cc_hex_h = []
    for i in range(n_coset_colors):
        idx = i % len(_COSET_COLORS)
        cc_hex_h.append(_COSET_COLORS[idx][0].format(a="0.5"))

    # Serialize
    sub_data_json = []
    for sd in sub_data:
        sub_data_json.append({
            "sg": sd["sg"],
            "lc": sd["lc"],
            "rc": sd["rc"],
            "normal": sd["normal"],
            "factor": sd["factor"],
        })

    font_size = max(10, 18 - max(0, n - 6))

    html = f"""
<div id="{uid}" style="font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',Roboto,sans-serif;background:#fafafa;padding:10px 24px;border-radius:8px">
<style scoped>
#{uid} * {{ box-sizing:border-box }}
#{uid} .tables-area {{ display:flex;justify-content:center;align-items:flex-start;gap:16px;min-height:200px }}
#{uid} .btn-row {{ display:flex;gap:6px;align-items:center;margin-bottom:12px;background:white;border:1px solid #ddd;border-radius:8px;padding:8px 12px;flex-wrap:wrap }}
#{uid} .btn-label {{ font-size:13px;color:#333;font-weight:bold;width:100%;margin-bottom:2px }}
#{uid} .sg-btn {{ padding:4px 6px;border:1px solid #aaa;border-radius:6px;cursor:pointer;font-size:13px;background:#f0f0f0;transition:all .15s;white-space:nowrap }}
#{uid} .sg-btn:hover {{ background:#ddd }}
#{uid} .sg-btn.active {{ background:#555;color:white;border-color:#555 }}
#{uid} table {{ border-collapse:collapse;table-layout:fixed;font-size:{font_size}px }}
#{uid} .tbl-std {{ width:{cs*(n+1)}px }}
#{uid} .tbl-std th,#{uid} .tbl-std td {{ width:{cs}px;height:{cs}px;padding:0;line-height:{cs}px }}
#{uid} th,#{uid} td {{ text-align:center;border:1px solid #ccc;overflow:hidden;position:relative;transition:all .25s }}
#{uid} th {{ background:#e0e0e0;font-weight:bold }}
#{uid} tr:first-child th {{ border-bottom:3px solid #666 }}
#{uid} tr th:first-child {{ border-right:3px solid #666 }}
#{uid} .corner {{ background:#ccc }}
#{uid} .block-r {{ border-right:3px solid #333 !important }}
#{uid} .block-b {{ border-bottom:3px solid #333 !important }}
#{uid} .arrow-label {{ font-size:28px;color:#999;align-self:center;flex-shrink:0 }}
#{uid} .factor-col {{ display:flex;flex-direction:column;align-items:center;justify-content:center;align-self:center;flex-shrink:0 }}
#{uid} .table-label {{ font-weight:bold;text-align:center;margin-bottom:4px;font-size:12px;color:#666 }}
#{uid} .factor-detail {{ margin-top:6px;font-size:12px;color:#555;text-align:left }}
#{uid} .no-factor {{ color:#c0392b;font-size:48px }}
#{uid} .no-factor-text {{ font-size:13px;color:#888;margin-top:4px;text-align:center }}
#{uid} .left-col {{ display:flex;flex-direction:column;gap:8px;width:340px;flex-shrink:0 }}
#{uid} .desc {{ background:white;border:1px solid #ddd;border-radius:8px;padding:8px 12px;font-size:14px;line-height:1.6 }}
#{uid} .badge {{ display:inline-block;padding:2px 8px;border-radius:12px;font-size:12px;font-weight:bold;margin-right:4px }}
#{uid} .badge-ok {{ background:#d4edda;color:#155724 }}
#{uid} .badge-fail {{ background:#f8d7da;color:#721c24 }}
#{uid} .coset-label {{ display:inline-block;padding:1px 6px;border-radius:4px;margin:1px;font-size:13px }}
#{uid} .info-table {{ width:100%;border-collapse:collapse;font-size:13px }}
#{uid} .info-table td {{ border:none;padding:4px 8px;vertical-align:top;text-align:left;height:auto;line-height:1.5;background:none !important }}
#{uid} .info-table td:first-child {{ font-weight:bold;white-space:nowrap;width:125px;border-right:none }}
#{uid} .info-table tr {{ border-bottom:1px solid #eee }}
#{uid} .tbl-col {{ display:flex;flex-direction:column;align-items:flex-start;flex-shrink:0 }}
#{uid} .legend {{ margin-top:8px;font-size:12px;color:#666;text-align:left;max-width:{cs*(n+1)}px }}
</style>

<div class="tables-area" id="{uid}-area"></div>

<script>
(function() {{
const T={_json(table.tolist())};
const L={_json(labels)};
const N={n};
const SD={_json(sub_data_json)};
const CC_HEX={_json(cc_hex)};
const CC_PAS={_json(cc_pas)};
const CC_HEX_H={_json(cc_hex_h)};
const area = document.getElementById("{uid}-area");

function buildTbl(order, lbl, colorFn, cls) {{
  let h = '<table class="'+cls+'"><tr><th class="corner" style="width:{cs}px;height:{cs}px">\u2218</th>';
  order.forEach(c => h += '<th style="width:{cs}px;height:{cs}px;'+colorFn(c,true)+'">'+lbl(c)+'</th>');
  h += '</tr>';
  order.forEach(r => {{
    h += '<tr><th style="width:{cs}px;height:{cs}px;'+colorFn(r,true)+'">'+lbl(r)+'</th>';
    order.forEach(c => {{
      const res = T[r][c];
      h += '<td data-r="'+r+'" data-c="'+c+'" data-v="'+res+'" style="width:{cs}px;height:{cs}px;'+colorFn(res,false)+'">'+lbl(res)+'</td>';
    }});
    h += '</tr>';
  }});
  return h + '</table>';
}}

function render(si) {{
  const sd = SD[si];
  const sg = sd.sg;
  const lc = sd.lc;
  const rc = sd.rc;
  const normal = sd.normal;
  const bs = sg.length;
  const nCosets = lc.length;

  // Coset index for each element
  const ci = {{}};
  lc.forEach((co, i) => co.forEach(e => ci[e] = i));

  // Flattened order
  const order = lc.flat();

  // Color functions
  function clr(e, isHeader) {{
    const a = isHeader ? "background:" + CC_HEX_H[ci[e]] : "background:" + CC_PAS[ci[e]];
    return a;
  }}

  const tbl = buildTbl(order, e => L[e], clr, "tbl-std");

  // Buttons
  let btnHtml = '<div class="btn-row"><span class="btn-label">Select a subgroup:</span>';
  SD.forEach((s,i) => {{
    const lbl = "\\{{" + s.sg.map(e => L[e]).join(",") + "\\}}";
    btnHtml += '<div class="sg-btn' + (i===si?" active":"") + '" data-si="'+i+'">' + lbl + '</div>';
  }});
  btnHtml += '</div>';

  // Description
  let d = '<table class="info-table">';
  d += '<tr><td>Subgroup H</td><td>\\{{'+sg.map(e=>L[e]).join(", ")+'\\}}, order '+bs+'</td></tr>';
  d += '<tr><td>Left cosets (gH)</td><td>'+lc.map((co,i)=>'<span class="coset-label" style="background:'+CC_PAS[i]+'">\\{{'+co.map(e=>L[e]).join(", ")+'\\}}</span>').join(" ")+'</td></tr>';
  d += '<tr><td>Right cosets (Hg)</td><td>'+rc.map((co,i)=>'<span class="coset-label" style="background:'+CC_PAS[i]+'">\\{{'+co.map(e=>L[e]).join(", ")+'\\}}</span>').join(" ")+'</td></tr>';
  d += '<tr><td>Lagrange</td><td>|G| = |H| \u00d7 [G:H]<br>'+N+' = '+bs+' \u00d7 '+nCosets+'</td></tr>';
  if (normal) {{
    d += '<tr><td>Normal?</td><td><span class="badge badge-ok">\u2713 Yes</span><br>Left = Right cosets</td></tr>';
  }} else {{
    d += '<tr><td>Normal?</td><td><span class="badge badge-fail">\u2717 No</span><br>Left \u2260 Right cosets</td></tr>';
  }}
  d += '</table>';

  // Factor group
  let factorHtml = '';
  if (normal && sd.factor) {{
    const nc = nCosets;
    const fLabels = lc.map((_,i) => "C"+i);
    let fh = '<table style="border-collapse:collapse;table-layout:fixed;font-size:{font_size}px"><tr><th class="corner" style="width:{cs}px;height:{cs}px">\u2218</th>';
    for (let i=0;i<nc;i++) fh += '<th style="width:{cs}px;height:{cs}px;'+("background:"+CC_HEX_H[i])+'">'+fLabels[i]+'</th>';
    fh += '</tr>';
    for (let i=0;i<nc;i++) {{
      fh += '<tr><th style="width:{cs}px;height:{cs}px;'+("background:"+CC_HEX_H[i])+'">'+fLabels[i]+'</th>';
      for (let j=0;j<nc;j++) {{
        const k = sd.factor[i][j];
        fh += '<td style="width:{cs}px;height:{cs}px;background:'+CC_PAS[k]+'">'+fLabels[k]+'</td>';
      }}
      fh += '</tr>';
    }}
    fh += '</table>';
    factorHtml = '<div class="factor-col"><div class="table-label">Factor Group G/H</div>'+fh;
    factorHtml += '<div class="factor-detail">'+lc.map((co,i)=>fLabels[i]+' = \\{{'+co.map(e=>L[e]).join(", ")+'\\}}').join("<br>")+'</div></div>';
  }} else if (!normal) {{
    factorHtml = '<div class="factor-col"><div class="no-factor">\u2717</div><div class="no-factor-text">No factor group<br>(not a normal subgroup)</div></div>';
  }}

  // Block borders
  let legText = normal
    ? "Blocks are uniform — each block's results belong to a single coset. The cosets form a valid factor group."
    : "Blocks have mixed colors — coset structure is not preserved. No factor group exists.";

  area.innerHTML = '<div class="left-col">'+btnHtml+'<div class="desc">'+d+'</div></div><div class="tbl-col"><div>'+tbl+'</div><div class="legend">'+legText+'</div></div>'+(factorHtml?'<div class="arrow-label">\u2192</div>'+factorHtml:'');

  // Add block borders
  const tblEl = area.querySelector(".tbl-std");
  if (tblEl) {{
    const rows = tblEl.querySelectorAll("tr");
    for (let ci2 = 0; ci2 < nCosets-1; ci2++) {{
      const bdr = (ci2+1)*bs;
      if (rows[bdr]) rows[bdr].querySelectorAll("td,th").forEach(c => c.classList.add("block-b"));
      rows.forEach(row => {{ const cs2 = row.children; if(cs2[bdr]) cs2[bdr].classList.add("block-r"); }});
    }}
  }}

  // Rebind buttons
  area.querySelectorAll(".sg-btn").forEach(b => {{
    b.addEventListener("click", function() {{ render(+this.dataset.si); }});
  }});
}}

render(0);
}})();
</script>
</div>
"""
    return html


# ===================================================================
# Function 3: compare_tables
# ===================================================================

def compare_tables(table1, table2, labels1=None, labels2=None, cell_size=None):
    """Side-by-side multiplication tables for isomorphism exploration.

    If both tables have the same order, also shows reordering controls.

    Args:
        table1, table2: np.arrays of shape [n, n].
        labels1, labels2: optional label lists.
        cell_size: optional int, pixel size of each table cell.

    Returns:
        HTML string.
    """
    table1 = np.asarray(table1)
    table2 = np.asarray(table2)
    n1, n2 = table1.shape[0], table2.shape[0]
    if labels1 is None:
        labels1 = _default_labels(n1)
    if labels2 is None:
        labels2 = _default_labels(n2)

    uid = _uid()
    cs1 = cell_size if cell_size is not None else _cell_size(n1)
    cs2 = cell_size if cell_size is not None else _cell_size(n2)
    hex1, txt1, pas1 = _plasma_colors(n1)
    hex2, txt2, pas2 = _plasma_colors(n2)
    font1 = max(10, 18 - max(0, n1 - 6))
    font2 = max(10, 18 - max(0, n2 - 6))

    html = f"""
<div id="{uid}" style="font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',Roboto,sans-serif;background:#fafafa;padding:10px 24px;border-radius:8px">
<style scoped>
#{uid} * {{ box-sizing:border-box }}
#{uid} .main-area {{ display:flex;gap:12px;align-items:flex-start;justify-content:center;flex-wrap:wrap }}
#{uid} table {{ border-collapse:collapse;table-layout:fixed }}
#{uid} th,#{uid} td {{ text-align:center;border:1px solid #ccc;overflow:hidden;position:relative;transition:all .25s;padding:0 }}
#{uid} th {{ background:#e0e0e0;font-weight:bold }}
#{uid} tr:first-child th {{ border-bottom:3px solid #666 }}
#{uid} tr th:first-child {{ border-right:3px solid #666 }}
#{uid} .corner {{ background:#ccc }}
#{uid} .table-col {{ display:flex;flex-direction:column;align-items:center }}
#{uid} .table-label {{ font-weight:bold;text-align:center;margin-bottom:4px;font-size:14px;color:#333 }}
#{uid} .eq-label {{ font-size:28px;color:#999;align-self:center;flex-shrink:0 }}
</style>

<div class="main-area" id="{uid}-area">
  <div class="table-col" id="{uid}-t1"></div>
  <div class="eq-label" id="{uid}-mid"></div>
  <div class="table-col" id="{uid}-t2"></div>
</div>

<script>
(function() {{
const T1={_json(table1.tolist())};
const T2={_json(table2.tolist())};
const L1={_json(labels1)};
const L2={_json(labels2)};
const N1={n1}, N2={n2};
const HEX1={_json(hex1)}, TXT1={_json(txt1)}, PAS1={_json(pas1)};
const HEX2={_json(hex2)}, TXT2={_json(txt2)}, PAS2={_json(pas2)};

function buildTbl(T, L, N, HEX, PAS, cs, fs) {{
  let h = '<table style="font-size:'+fs+'px;width:'+(cs*(N+1))+'px"><tr><th class="corner" style="width:'+cs+'px;height:'+cs+'px">\u2218</th>';
  for (let c=0;c<N;c++) h += '<th style="width:'+cs+'px;height:'+cs+'px;background:'+PAS[c]+'">'+L[c]+'</th>';
  h += '</tr>';
  for (let r=0;r<N;r++) {{
    h += '<tr><th style="width:'+cs+'px;height:'+cs+'px;background:'+PAS[r]+'">'+L[r]+'</th>';
    for (let c=0;c<N;c++) {{
      const v = T[r][c];
      h += '<td style="width:'+cs+'px;height:'+cs+'px;background:'+PAS[v]+'">'+L[v]+'</td>';
    }}
    h += '</tr>';
  }}
  return h + '</table>';
}}

const t1El = document.getElementById("{uid}-t1");
const t2El = document.getElementById("{uid}-t2");
const midEl = document.getElementById("{uid}-mid");

t1El.innerHTML = '<div class="table-label">Group 1</div>' + buildTbl(T1,L1,N1,HEX1,PAS1,{cs1},{font1});
t2El.innerHTML = '<div class="table-label">Group 2</div>' + buildTbl(T2,L2,N2,HEX2,PAS2,{cs2},{font2});

if (N1 === N2) {{
  midEl.textContent = "\u2194";
}} else {{
  midEl.textContent = "|";
}}
}})();
</script>
</div>
"""
    return html


# ===================================================================
# Function 4: matrix_grid
# ===================================================================

def matrix_grid(matrices, labels=None, cell_size=None):
    """Interactive grid of matrices with plasma coloring.

    Click an element to highlight it. Shows the matrix values.

    Args:
        matrices: np.array of shape [n, d, d].
        labels: optional list of n strings.
        cell_size: optional int, pixel size of each matrix cell.

    Returns:
        HTML string.
    """
    matrices = np.asarray(matrices, dtype=float)
    n = len(matrices)
    d = matrices.shape[1]
    if labels is None:
        labels = _default_labels(n)

    uid = _uid()
    hex_c, txt_c, pas_c = _plasma_colors(n)
    vmax = float(np.max(np.abs(matrices)))
    if vmax == 0:
        vmax = 1.0
    mat_cs = cell_size if cell_size is not None else max(28, 44 - 4 * max(0, d - 3))

    # Format matrix values
    def fmt(v):
        if abs(v) < 1e-9:
            return "0"
        if abs(v - 1) < 1e-9:
            return "1"
        if abs(v + 1) < 1e-9:
            return "-1"
        if abs(v - 0.5) < 1e-9:
            return "\u00bd"
        if abs(v + 0.5) < 1e-9:
            return "-\u00bd"
        s3 = np.sqrt(3) / 2
        if abs(v - s3) < 1e-9:
            return "\u221a3/2"
        if abs(v + s3) < 1e-9:
            return "-\u221a3/2"
        if abs(v - round(v)) < 1e-9:
            return str(int(round(v)))
        return f"{v:.2f}"

    # Pre-render matrices as HTML table strings
    mat_htmls = []
    for i in range(n):
        h = f'<table class="mat" style="border-collapse:collapse">'
        for r in range(d):
            h += "<tr>"
            for c in range(d):
                v = matrices[i, r, c]
                if abs(v) < 1e-9:
                    h += f'<td style="width:{mat_cs}px;height:{mat_cs}px;text-align:center;border:1px solid #ccc;font-size:12px;font-weight:bold;color:#ccc">{fmt(v)}</td>'
                else:
                    h += f'<td style="width:{mat_cs}px;height:{mat_cs}px;text-align:center;border:1px solid #ccc;font-size:12px;font-weight:bold;background:{hex_c[i]};color:{txt_c[i]}">{fmt(v)}</td>'
            h += "</tr>"
        h += "</table>"
        mat_htmls.append(h)

    cols = min(n, 6)
    grid_items = ""
    for i in range(n):
        grid_items += f'<div style="display:flex;flex-direction:column;align-items:center;gap:4px"><div style="font-size:12px;font-weight:bold;color:#333;padding:2px 8px;border-radius:4px;background:{pas_c[i]}">{labels[i]}</div>{mat_htmls[i]}</div>'

    html = f"""
<div id="{uid}" style="font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',Roboto,sans-serif;background:#fafafa;padding:10px 24px;border-radius:8px">
<div style="display:flex;flex-wrap:wrap;gap:12px;justify-content:center">
{grid_items}
</div>
</div>
"""
    return html


# ===================================================================
# Function 5: matrix_multiplication
# ===================================================================

def matrix_multiplication(matrices, table, labels=None, cell_size=None):
    """Interactive matrix multiplication explorer: D(g)·D(h) = D(g∘h).

    Pick g and h via buttons, see the matrix multiplication.

    Args:
        matrices: np.array of shape [n, d, d].
        table: np.array of shape [n, n].
        labels: optional list of n strings.
        cell_size: optional int, pixel size of each matrix cell.

    Returns:
        HTML string.
    """
    matrices = np.asarray(matrices, dtype=float)
    table = np.asarray(table)
    n = len(matrices)
    d = matrices.shape[1]
    if labels is None:
        labels = _default_labels(n)

    uid = _uid()
    hex_c, txt_c, pas_c = _plasma_colors(n)
    mat_cs = cell_size if cell_size is not None else max(28, 44 - 4 * max(0, d - 3))

    # Format values
    def fmt(v):
        if abs(v) < 1e-9:
            return "0"
        if abs(v - 1) < 1e-9:
            return "1"
        if abs(v + 1) < 1e-9:
            return "-1"
        if abs(v - 0.5) < 1e-9:
            return "\u00bd"
        if abs(v + 0.5) < 1e-9:
            return "-\u00bd"
        s3 = np.sqrt(3) / 2
        if abs(v - s3) < 1e-9:
            return "\u221a3/2"
        if abs(v + s3) < 1e-9:
            return "-\u221a3/2"
        if abs(v - round(v)) < 1e-9:
            return str(int(round(v)))
        return f"{v:.2f}"

    # Serialize matrices as formatted string arrays
    mat_strs = []
    for i in range(n):
        rows = []
        for r in range(d):
            row = []
            for c in range(d):
                row.append(fmt(matrices[i, r, c]))
            rows.append(row)
        mat_strs.append(rows)

    # Also need raw float values for JS multiplication
    mat_vals = matrices.tolist()

    html = f"""
<div id="{uid}" style="font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',Roboto,sans-serif;background:#fafafa;padding:10px 24px;border-radius:8px">
<style scoped>
#{uid} * {{ box-sizing:border-box }}
#{uid} .sel-row {{ display:flex;gap:4px;align-items:center;margin-bottom:6px }}
#{uid} .sel-label {{ font-size:13px;color:#666;width:70px;text-align:right;margin-right:4px }}
#{uid} .el-btn {{ width:32px;height:32px;border:none;border-radius:6px;cursor:pointer;font-size:14px;font-weight:bold;display:flex;align-items:center;justify-content:center;transition:all .15s }}
#{uid} .el-btn:hover {{ transform:scale(1.1) }}
#{uid} .comp-row {{ display:flex;gap:4px;align-items:center;margin-bottom:8px }}
#{uid} .comp-badge {{ width:32px;height:32px;border-radius:6px;display:inline-flex;align-items:center;justify-content:center;font-size:14px;font-weight:bold }}
#{uid} .comp-op {{ font-size:16px;color:#666 }}
#{uid} .mat-area {{ display:flex;gap:8px;align-items:center;justify-content:center;flex-wrap:wrap }}
#{uid} .mult-eq {{ font-size:18px;color:#666;margin:0 4px }}
#{uid} .mat td {{ width:{mat_cs}px;height:{mat_cs}px;text-align:center;border:1px solid #ccc;font-size:12px;font-weight:bold }}
</style>

<div id="{uid}-ctrl"></div>
<div class="mat-area" id="{uid}-mats"></div>

<script>
(function() {{
const T={_json(table.tolist())};
const L={_json(labels)};
const N={n}, D={d};
const HEX={_json(hex_c)}, TXT={_json(txt_c)}, PAS={_json(pas_c)};
const MS={_json(mat_strs)};
const MV={_json(mat_vals)};

let gIdx=0, hIdx=1;

function renderMat(strs, vals, elem) {{
  let h='<table class="mat" style="border-collapse:collapse">';
  for(let r=0;r<D;r++) {{
    h+='<tr>';
    for(let c=0;c<D;c++) {{
      const v=vals[r][c];
      if(Math.abs(v)<1e-9) h+='<td style="color:#ccc">'+strs[r][c]+'</td>';
      else h+='<td style="background:'+HEX[elem]+';color:'+TXT[elem]+'">'+strs[r][c]+'</td>';
    }}
    h+='</tr>';
  }}
  return h+'</table>';
}}

function matMul(a,b) {{
  const r=Array.from({{length:D}},()=>Array(D).fill(0));
  for(let i=0;i<D;i++) for(let j=0;j<D;j++) for(let k=0;k<D;k++) r[i][j]+=a[i][k]*b[k][j];
  return r;
}}

function fmtVal(v) {{
  if(Math.abs(v)<1e-9) return "0";
  if(Math.abs(v-1)<1e-9) return "1";
  if(Math.abs(v+1)<1e-9) return "-1";
  if(Math.abs(v-0.5)<1e-9) return "\u00bd";
  if(Math.abs(v+0.5)<1e-9) return "-\u00bd";
  const s3=Math.sqrt(3)/2;
  if(Math.abs(v-s3)<1e-9) return "\u221a3/2";
  if(Math.abs(v+s3)<1e-9) return "-\u221a3/2";
  if(Math.abs(v-Math.round(v))<1e-9) return ""+Math.round(v);
  return v.toFixed(2);
}}

function render() {{
  const res = T[gIdx][hIdx];
  const ctrl = document.getElementById("{uid}-ctrl");
  let ch = '';
  ch += '<div class="sel-row"><span class="sel-label">Select g:</span>';
  for(let i=0;i<N;i++) ch+='<div class="el-btn" data-role="g" data-i="'+i+'" style="background:'+(i===gIdx?HEX[i]:PAS[i])+';color:'+(i===gIdx?TXT[i]:'#333')+'">'+L[i]+'</div>';
  ch += '</div>';
  ch += '<div class="sel-row"><span class="sel-label">Select h:</span>';
  for(let i=0;i<N;i++) ch+='<div class="el-btn" data-role="h" data-i="'+i+'" style="background:'+(i===hIdx?HEX[i]:PAS[i])+';color:'+(i===hIdx?TXT[i]:'#333')+'">'+L[i]+'</div>';
  ch += '</div>';
  ch += '<div class="comp-row"><span class="sel-label">Result:</span>';
  ch += '<span class="comp-badge" style="background:'+HEX[gIdx]+';color:'+TXT[gIdx]+'">'+L[gIdx]+'</span>';
  ch += '<span class="comp-op">\u2218</span>';
  ch += '<span class="comp-badge" style="background:'+HEX[hIdx]+';color:'+TXT[hIdx]+'">'+L[hIdx]+'</span>';
  ch += '<span class="comp-op">=</span>';
  ch += '<span class="comp-badge" style="background:'+HEX[res]+';color:'+TXT[res]+'">'+L[res]+'</span>';
  ch += '</div>';
  ctrl.innerHTML = ch;

  // Matrix multiplication display
  const prod = matMul(MV[gIdx], MV[hIdx]);
  const prodStrs = prod.map(row => row.map(fmtVal));
  const mats = document.getElementById("{uid}-mats");
  mats.innerHTML = renderMat(MS[gIdx],MV[gIdx],gIdx) + '<span class="mult-eq">\u00b7</span>' + renderMat(MS[hIdx],MV[hIdx],hIdx) + '<span class="mult-eq">=</span>' + renderMat(prodStrs,prod,res);

  // Bind
  ctrl.querySelectorAll(".el-btn").forEach(b => {{
    b.addEventListener("click", function() {{
      if(this.dataset.role==="g") gIdx=+this.dataset.i;
      else hIdx=+this.dataset.i;
      render();
    }});
  }});
}}

render();
}})();
</script>
</div>
"""
    return html


# ===================================================================
# Matplotlib-based vibrational mode plotting
# ===================================================================

import matplotlib.pyplot as plt


def plot_single_mode(
    ax,
    vertices,
    displace_vec,
    bonds=None,
    atom_colors=None,
    atom_sizes=None,
    scale=1.0,
    projection=(0, 2),
    arrow_color="#c62828",
    title=None,
):
    """Draw one vibrational mode on a given matplotlib Axes.

    Parameters
    ----------
    ax : matplotlib Axes
    vertices : (n, 3) array of atom positions
    displace_vec : (n, 3) array of displacement vectors for this mode
    bonds : list of [i, j] pairs, optional
    atom_colors : list of colors per atom, optional (default: steelblue)
    atom_sizes : list of sizes per atom, optional (default: 120)
    scale : arrow length multiplier
    projection : tuple of two axis indices (default (0,2) = xz plane)
    arrow_color : color for displacement arrows
    title : subplot title string
    """
    n = len(vertices)
    ax0, ax1 = projection

    x = vertices[:, ax0]
    y = vertices[:, ax1]

    # Draw bonds
    if bonds is not None:
        for i, j in bonds:
            ax.plot([x[i], x[j]], [y[i], y[j]], color="#999999", linewidth=1.5, zorder=1)

    # Draw atoms
    if atom_colors is None:
        atom_colors = ["#1976D2"] * n
    if atom_sizes is None:
        atom_sizes = [120] * n
    ax.scatter(x, y, c=atom_colors, s=atom_sizes, zorder=3, edgecolors="white", linewidths=0.5)

    # Draw displacement arrows
    dx = displace_vec[:, ax0] * scale
    dy = displace_vec[:, ax1] * scale
    magnitudes = np.sqrt(dx**2 + dy**2)
    threshold = 0.02 * scale  # skip near-zero arrows

    for i in range(n):
        if magnitudes[i] > threshold:
            ax.annotate(
                "",
                xy=(x[i] + dx[i], y[i] + dy[i]),
                xytext=(x[i], y[i]),
                arrowprops=dict(
                    arrowstyle="->,head_width=0.25,head_length=0.15",
                    color=arrow_color,
                    lw=2.0,
                ),
                zorder=4,
            )

    # Set axis limits to include both atoms and arrow endpoints
    all_x = np.concatenate([x, x + dx])
    all_y = np.concatenate([y, y + dy])
    pad = 0.3
    ax.set_xlim(all_x.min() - pad, all_x.max() + pad)
    ax.set_ylim(all_y.min() - pad, all_y.max() + pad)

    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)

    if title is not None:
        ax.set_title(title, fontsize=12)


def plot_vibrational_modes(
    vertices,
    modes,
    irrep_labels=None,
    bonds=None,
    atom_colors=None,
    atom_sizes=None,
    scale=1.0,
    projection=(0, 2),
    figsize=None,
    title=None,
):
    """Plot all vibrational modes in a grid, organized by irrep.

    Parameters
    ----------
    vertices : (n, 3) array of atom positions
    modes : list of (rank, n*3) arrays — output of vibrational_modes()
    irrep_labels : list of str, optional — one per irrep (e.g. ["A1", "E", "T2"])
    bonds : list of [i, j] pairs, optional
    atom_colors : list of colors per atom, optional
    atom_sizes : list of sizes per atom, optional
    scale : displacement arrow scale factor
    projection : which axes to project onto: (0,2)=xz, (0,1)=xy, (1,2)=yz
    figsize : optional figure size
    title : optional overall title

    Returns
    -------
    matplotlib Figure
    """
    n = len(vertices)

    # Filter to irreps that have nonzero-rank modes
    active = []
    for i, m in enumerate(modes):
        if len(m) > 0 and m.shape[0] > 0:
            active.append(i)

    if len(active) == 0:
        fig, ax = plt.subplots(1, 1, figsize=(4, 4))
        ax.text(0.5, 0.5, "No vibrational modes", ha="center", va="center", transform=ax.transAxes)
        ax.axis("off")
        return fig

    nrows = len(active)
    ncols = max(modes[i].shape[0] for i in active)

    if figsize is None:
        figsize = (3.0 * ncols, 3.0 * nrows)

    fig, axes = plt.subplots(nrows, ncols, figsize=figsize, squeeze=False)

    for row, irrep_idx in enumerate(active):
        m = modes[irrep_idx]
        label = irrep_labels[irrep_idx] if irrep_labels is not None else f"Irrep {irrep_idx}"
        for col in range(ncols):
            ax = axes[row, col]
            if col < m.shape[0]:
                disp = m[col].reshape(n, -1)[:, :3]  # (n, 3) displacements
                mode_title = f"{label} mode {col + 1}" if m.shape[0] > 1 else label
                plot_single_mode(
                    ax,
                    vertices,
                    disp,
                    bonds=bonds,
                    atom_colors=atom_colors,
                    atom_sizes=atom_sizes,
                    scale=scale,
                    projection=projection,
                    title=mode_title,
                )
            else:
                ax.axis("off")

    if title is not None:
        fig.suptitle(title, fontsize=14, y=1.02)

    fig.tight_layout()
    return fig


# ===================================================================
# Projector equation plot
# ===================================================================

def plot_projectors(
    vertices,
    figsize=None,
    cmap=None,
):
    """Plot the projector equation I - P_trans - P_rot = P_vib as matrix heatmaps.

    Parameters
    ----------
    vertices : (n, 3) array of atom positions (should be centered)
    figsize : optional (width, height)
    cmap : colormap or name (default: blue-grey-red diverging)

    Returns
    -------
    matplotlib Figure
    """
    from matplotlib.colors import LinearSegmentedColormap
    from symm4ml import vib_modes as _vm

    if cmap is None:
        cmap = LinearSegmentedColormap.from_list(
            'BlueYellow', ['#1e64c8', '#fafafa', '#f5be28']
        )

    vertices = np.asarray(vertices, dtype=float)
    n = len(vertices)
    dim = n * 3

    I = np.eye(dim)
    P_trans = _vm.translation_projector(n)
    P_rot = _vm.rotation_projector(vertices)
    P_vib = _vm.vibration_projector(vertices)

    matrices = [I, P_trans, P_rot, P_vib]
    titles = [
        f"$I_{{{dim}}}$",
        r"$P^{\mathrm{trans}}$",
        r"$P^{\mathrm{rot}}$",
        r"$P^{\mathrm{vib}}$",
    ]
    ranks = [int(np.round(np.trace(m))) for m in matrices]
    operators = ["\u2212", "\u2212", "="]  # −, −, =

    if figsize is None:
        figsize = (3.2 * 4 + 1.5, 4.0)

    fig, axes = plt.subplots(
        1, 4,
        figsize=figsize,
        gridspec_kw={"wspace": 0.45},
    )

    for ax, mat, title, rank in zip(axes, matrices, titles, ranks):
        im = ax.imshow(mat, cmap=cmap, vmin=-1, vmax=1, origin="upper")

        # 3×3 block grid lines (separating per-atom blocks)
        for k in range(1, n):
            pos = k * 3 - 0.5
            ax.axhline(pos, color="black", linewidth=0.8, alpha=0.5)
            ax.axvline(pos, color="black", linewidth=0.8, alpha=0.5)

        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_title(title, fontsize=14, pad=8)
        ax.set_xlabel(f"rank {rank}", fontsize=11, color="#555")

    # Draw operator symbols between subplots
    for i, op in enumerate(operators):
        # Position between axes[i] and axes[i+1]
        pos_right = axes[i].get_position()
        pos_left = axes[i + 1].get_position()
        mid_x = (pos_right.x1 + pos_left.x0) / 2
        mid_y = (pos_right.y0 + pos_right.y1) / 2
        fig.text(mid_x, mid_y, op, fontsize=22, ha="center", va="center", color="#333")

    return fig


# ===================================================================
# Filter basis functions (matplotlib)
# ===================================================================

def plot_basis_functions(
    basis_dict,
    kernel_size=(3, 3),
    cmap="RdBu",
    vmax=None,
    cell_size=1.0,
    show_values=True,
    value_fmt=".2f",
    title=None,
):
    """Plot filter basis functions organized by irrep.

    Parameters
    ----------
    basis_dict : dict
        Mapping ``{irrep_label: basis_array}`` where *basis_array* has shape
        ``(n_solutions, d_irrep, n_pixels)`` as returned by
        ``linalg.infer_change_of_basis(irrep, perm_rep)``.
        For 1-D irreps ``d_irrep == 1``; for 2-D irreps ``d_irrep == 2``
        (partner functions shown side-by-side).
    kernel_size : (int, int)
        Height and width of the spatial filter grid.
    cmap : str
        Matplotlib colormap (default ``'RdBu'``).
    vmax : float or None
        Symmetric color range ``[-vmax, vmax]``.  If *None*, computed from data.
    cell_size : float
        Size multiplier per grid cell (controls figure dimensions).
    show_values : bool
        Whether to overlay numeric values on each pixel.
    value_fmt : str
        Format string for the overlaid numbers (e.g. ``'.1f'``).
    title : str or None
        Optional figure super-title.

    Returns
    -------
    fig : matplotlib.figure.Figure
    """
    kh, kw = kernel_size

    # Collect rows: each row is (label, list_of_2d_arrays)
    rows = []
    for label, basis in basis_dict.items():
        if basis.shape[0] == 0:
            rows.append((label, []))
            continue
        n_sol, d, n_pix = basis.shape
        filters = basis.reshape(n_sol, d, kh, kw)
        if d == 1:
            # 1D irrep: each solution is one filter
            grids = [filters[s, 0] for s in range(n_sol)]
            rows.append((label, grids))
        else:
            # Multi-D irrep: group partners, separate copies with a gap
            grids = []
            for s in range(n_sol):
                if grids:  # add None as spacer between copies
                    grids.append(None)
                for p in range(d):
                    grids.append(filters[s, p])
            rows.append((label, grids))

    # Compute layout
    max_cols = max((len(g) for _, g in rows), default=1)
    n_rows = len(rows)

    if vmax is None:
        all_vals = [v for _, gs in rows for v in gs if v is not None]
        vmax = max(np.max(np.abs(a)) for a in all_vals) if all_vals else 1.0

    fig_w = max_cols * kw * cell_size + 2.5  # extra for label
    fig_h = n_rows * kh * cell_size + (0.8 if title else 0.2)
    fig, axes = plt.subplots(
        n_rows, max_cols,
        figsize=(fig_w, fig_h),
        squeeze=False,
        gridspec_kw={"wspace": 0.15, "hspace": 0.35},
    )

    for r, (label, grids) in enumerate(rows):
        for c in range(max_cols):
            ax = axes[r, c]
            if c < len(grids) and grids[c] is not None:
                data = grids[c]
                ax.imshow(data, cmap=cmap, vmin=-vmax, vmax=vmax,
                          interpolation="nearest")
                if show_values:
                    for i in range(kh):
                        for j in range(kw):
                            v = data[i, j]
                            color = "k" if abs(v) < 0.45 * vmax else "w"
                            ax.text(j, i, f"{v:{value_fmt}}",
                                    ha="center", va="center",
                                    fontsize=7, fontweight="bold", color=color)
                ax.set_xticks([])
                ax.set_yticks([])
            else:
                ax.axis("off")

        # Row label on the left
        axes[r, 0].set_ylabel(label, fontsize=13, fontweight="bold",
                              rotation=0, labelpad=35, va="center")

    if title:
        fig.suptitle(title, fontsize=14, fontweight="bold", y=1.0)

    return fig


# ===================================================================
# 3D animated vibrational mode viewer (Plotly)
# ===================================================================

def plot_vibrational_modes_3d(
    vertices,
    modes,
    irrep_labels=None,
    bonds=None,
    atom_colors=None,
    atom_sizes=None,
    scale=0.5,
    n_frames=30,
    width=700,
    height=500,
):
    """Interactive 3D viewer for vibrational modes with oscillation animation.

    Parameters
    ----------
    vertices : (n, 3) array of atom positions
    modes : list of (rank, n*3) arrays — output of vibrational_modes()
    irrep_labels : list of str, one per irrep (e.g. ["A1", "E", "T2"])
    bonds : list of [i, j] pairs, optional
    atom_colors : list of colors per atom (default: 'steelblue')
    atom_sizes : list of sizes per atom (default: 8)
    scale : oscillation amplitude
    n_frames : frames per oscillation cycle
    width : figure width in pixels
    height : figure height in pixels

    Returns
    -------
    Plotly Figure
    """
    import plotly.graph_objects as go

    vertices = np.asarray(vertices, dtype=float)
    n = len(vertices)

    if atom_colors is None:
        atom_colors = ["steelblue"] * n
    if atom_sizes is None:
        atom_sizes = [8] * n

    # Build flat list of (label, displacement_vector (n,3)) tuples
    mode_list = []  # [(label, disp (n,3)), ...]
    for i, m in enumerate(modes):
        if m.shape[0] == 0:
            continue
        if irrep_labels is not None:
            base_label = irrep_labels[i]
        else:
            base_label = f"Irrep {i}"
        rank = m.shape[0]
        for j in range(rank):
            if rank == 1:
                label = base_label
            else:
                label = f"{base_label} #{j + 1}"
            disp = m[j].reshape(n, -1)[:, :3]
            mode_list.append((label, disp))

    if len(mode_list) == 0:
        fig = go.Figure()
        fig.add_annotation(text="No vibrational modes", showarrow=False,
                           font=dict(size=16))
        fig.update_layout(width=width, height=height)
        return fig

    M = len(mode_list)

    # Compute fixed axis ranges across all modes
    all_positions = [vertices + np.sin(2 * np.pi * f / n_frames) * scale * mode_list[mi][1]
                     for mi in range(M) for f in range(n_frames)]
    all_pos = np.concatenate(all_positions, axis=0)
    pad = 0.3
    x_range = [float(all_pos[:, 0].min() - pad), float(all_pos[:, 0].max() + pad)]
    y_range = [float(all_pos[:, 1].min() - pad), float(all_pos[:, 1].max() + pad)]
    z_range = [float(all_pos[:, 2].min() - pad), float(all_pos[:, 2].max() + pad)]

    # Helper to build bond line coords with None separators
    def bond_coords(pos):
        if bonds is None or len(bonds) == 0:
            return [], [], []
        bx, by, bz = [], [], []
        for i_atom, j_atom in bonds:
            bx.extend([pos[i_atom, 0], pos[j_atom, 0], None])
            by.extend([pos[i_atom, 1], pos[j_atom, 1], None])
            bz.extend([pos[i_atom, 2], pos[j_atom, 2], None])
        return bx, by, bz

    # Initial position (mode 0, frame 0 = equilibrium)
    init_pos = vertices.copy()
    bx, by, bz = bond_coords(init_pos)

    # Base traces
    atom_trace = go.Scatter3d(
        x=init_pos[:, 0], y=init_pos[:, 1], z=init_pos[:, 2],
        mode="markers",
        marker=dict(size=atom_sizes, color=atom_colors, opacity=0.9,
                    line=dict(width=0.5, color="white")),
        name="atoms",
    )
    bond_trace = go.Scatter3d(
        x=bx, y=by, z=bz,
        mode="lines",
        line=dict(color="#999999", width=4),
        name="bonds",
        hoverinfo="skip",
    )

    fig = go.Figure(data=[atom_trace, bond_trace])

    # Generate frames for all modes
    all_frames = []
    for mi in range(M):
        label_m, disp_m = mode_list[mi]
        for f in range(n_frames):
            t = 2 * np.pi * f / n_frames
            pos = vertices + np.sin(t) * scale * disp_m
            bxf, byf, bzf = bond_coords(pos)
            frame = go.Frame(
                data=[
                    go.Scatter3d(x=pos[:, 0], y=pos[:, 1], z=pos[:, 2],
                                 mode="markers",
                                 marker=dict(size=atom_sizes, color=atom_colors,
                                             opacity=0.9,
                                             line=dict(width=0.5, color="white"))),
                    go.Scatter3d(x=bxf, y=byf, z=bzf,
                                 mode="lines",
                                 line=dict(color="#999999", width=4),
                                 hoverinfo="skip"),
                ],
                traces=[0, 1],
                name=f"m{mi}_f{f}",
            )
            all_frames.append(frame)

    fig.frames = all_frames

    # Dropdown buttons (mode selector)
    dropdown_buttons = []
    for mi in range(M):
        label_m = mode_list[mi][0]
        frame_names = [f"m{mi}_f{f}" for f in range(n_frames)]
        dropdown_buttons.append(dict(
            label=label_m,
            method="animate",
            args=[frame_names,
                  {"frame": {"duration": 50, "redraw": True},
                   "mode": "immediate",
                   "fromcurrent": False,
                   "transition": {"duration": 0}}],
        ))

    # Play/Pause buttons
    play_pause_buttons = [
        dict(
            label="\u25B6 Play",
            method="animate",
            args=[None,
                  {"frame": {"duration": 50, "redraw": True},
                   "fromcurrent": True,
                   "mode": "immediate",
                   "transition": {"duration": 0}}],
        ),
        dict(
            label="\u23F8 Pause",
            method="animate",
            args=[[None],
                  {"frame": {"duration": 0, "redraw": False},
                   "mode": "immediate",
                   "transition": {"duration": 0}}],
        ),
    ]

    fig.update_layout(
        width=width,
        height=height,
        title=dict(text=f"Vibrational mode: {mode_list[0][0]}", font=dict(size=14)),
        updatemenus=[
            # Dropdown for mode selection
            dict(
                type="dropdown",
                buttons=dropdown_buttons,
                direction="down",
                showactive=True,
                x=0.0,
                xanchor="left",
                y=1.15,
                yanchor="top",
                font=dict(size=12),
            ),
            # Play/Pause
            dict(
                type="buttons",
                buttons=play_pause_buttons,
                direction="left",
                showactive=False,
                x=0.5,
                xanchor="center",
                y=1.15,
                yanchor="top",
                font=dict(size=12),
            ),
        ],
        scene=dict(
            xaxis=dict(range=x_range, title="x", showgrid=True, gridcolor="#eee",
                       backgroundcolor="#f8f8f8"),
            yaxis=dict(range=y_range, title="y", showgrid=True, gridcolor="#eee",
                       backgroundcolor="#f8f8f8"),
            zaxis=dict(range=z_range, title="z", showgrid=True, gridcolor="#eee",
                       backgroundcolor="#f8f8f8"),
            aspectmode="cube",
        ),
        showlegend=False,
    )

    return fig


# ===================================================================
# HTML animated vibrational mode viewer (mode cards with canvas)
# ===================================================================

_MODE_CARD_COLORS = [
    '#1565c0', '#2e7d32', '#e65100', '#6a00a8',
    '#c62828', '#00838f', '#4527a0', '#ef6c00',
    '#283593', '#00695c',
]


def vibrational_modes_viewer(
    vertices,
    modes,
    irrep_labels=None,
    bonds=None,
    atom_colors=None,
    atom_sizes=None,
    atom_labels=None,
    scale=0.25,
    default_projection='xz',
    canvas_size=220,
):
    """Interactive HTML viewer with animated vibrational mode cards.

    Each mode gets a card with a 2D canvas showing the molecule oscillating.
    Includes projection selector buttons (xy/xz/yz) and depth cueing so that
    atoms farther from the viewer appear lighter and smaller.

    Parameters
    ----------
    vertices : (n, 3) array of atom positions
    modes : list of (rank, n*3) arrays — output of vibrational_modes()
    irrep_labels : list of str, one per irrep
    bonds : list of [i, j] pairs, optional
    atom_colors : list of colors per atom
    atom_sizes : list of radii per atom (canvas pixels, default 13)
    atom_labels : list of str labels drawn on each atom
    scale : oscillation amplitude in world units
    default_projection : default viewing plane, one of 'xz', 'xy', 'yz'
    canvas_size : width/height of each canvas in pixels

    Returns
    -------
    HTML string for display via IPython.display.HTML()
    """
    vertices = np.asarray(vertices, dtype=float)
    n = len(vertices)

    if atom_colors is None:
        atom_colors = ['#1976D2'] * n
    if atom_sizes is None:
        atom_sizes = [13] * n
    if atom_labels is None:
        atom_labels = [''] * n
    if bonds is None:
        bonds = []

    # Build flat list of (label, irrep_label, color, disp_3d_scaled)
    mode_list = []
    color_idx = 0
    for i, m in enumerate(modes):
        if m.shape[0] == 0:
            continue
        base_label = irrep_labels[i] if irrep_labels is not None else f'Irrep {i}'
        color = _MODE_CARD_COLORS[color_idx % len(_MODE_CARD_COLORS)]
        color_idx += 1
        rank = m.shape[0]
        for j in range(rank):
            label = base_label if rank == 1 else f'{base_label} #{j + 1}'
            disp_3d = m[j].reshape(n, -1)[:, :3] * scale
            mode_list.append((label, base_label, color, disp_3d))

    if len(mode_list) == 0:
        return '<div style="padding:20px;text-align:center;color:#888;">No vibrational modes</div>'

    # Compute pixel scale using max extent across ALL axes and displacements
    max_ext = 0.0
    for _, _, _, disp in mode_list:
        for sign in [1.0, -1.0]:
            pts = vertices + sign * disp
            ext = float(np.abs(pts).max())
            if ext > max_ext:
                max_ext = ext
    max_ext = max(max_ext, 0.1)
    pixel_scale = (canvas_size / 2 - 25) / max_ext

    uid = _uid()

    # Serialize full 3D data for JS
    atoms_js = _json([{
        'x': float(vertices[i, 0]),
        'y': float(vertices[i, 1]),
        'z': float(vertices[i, 2]),
        'color': atom_colors[i],
        'r': atom_sizes[i],
        'label': atom_labels[i],
    } for i in range(n)])

    bonds_js = _json(bonds)

    modes_js = _json([{
        'label': label,
        'irrep': irrep_label,
        'color': color,
        'disp': disp.tolist(),
    } for label, irrep_label, color, disp in mode_list])

    # Build mode card HTML
    cards_html = ''
    for mi, (label, _, color, _) in enumerate(mode_list):
        cards_html += (
            f'<div class="mc" style="border-color:{color};">'
            f'<div class="mt" style="color:{color};">{label}</div>'
            f'<canvas id="{uid}_c{mi}" width="{canvas_size}" height="{canvas_size}"></canvas>'
            f'</div>'
        )

    html = f"""
<div id="{uid}" style="font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',Roboto,sans-serif;">
<style scoped>
#{uid} .mc {{
  border: 2px solid #ccc; border-radius: 10px;
  padding: 10px; text-align: center;
  min-width: {canvas_size + 20}px; max-width: {canvas_size + 40}px;
}}
#{uid} .mt {{
  font-size: 16px; font-weight: 700; margin-bottom: 4px;
}}
#{uid} .pb {{
  padding: 4px 12px; border: 1px solid #aaa; border-radius: 4px;
  background: white; cursor: pointer; font-size: 13px; margin: 0 4px;
  font-family: inherit;
}}
#{uid} .pb.active {{ background: #1565c0; color: white; border-color: #1565c0; }}
</style>
<div style="text-align:center;margin-bottom:12px;">
  <span style="font-size:13px;color:#666;margin-right:6px;">Projection:</span>
  <button class="pb{' active' if default_projection == 'xz' else ''}" data-proj="xz">xz</button>
  <button class="pb{' active' if default_projection == 'xy' else ''}" data-proj="xy">xy</button>
  <button class="pb{' active' if default_projection == 'yz' else ''}" data-proj="yz">yz</button>
</div>
<div style="display:flex;gap:16px;justify-content:center;flex-wrap:wrap;">
{cards_html}
</div>
<script>
(function() {{
const A={atoms_js};
const B={bonds_js};
const M={modes_js};
const S={pixel_scale};
const CW={canvas_size};
const cx=CW/2, cy=CW/2;

// Projection maps: [horiz_axis, vert_axis, depth_axis]
const projMap={{xz:[0,2,1], xy:[0,1,2], yz:[1,2,0]}};
let curProj=projMap['{default_projection}'];

// Projection buttons
const root=document.getElementById('{uid}');
root.querySelectorAll('.pb').forEach(function(btn){{
  btn.addEventListener('click',function(){{
    root.querySelectorAll('.pb').forEach(function(b){{b.classList.remove('active')}});
    btn.classList.add('active');
    curProj=projMap[btn.dataset.proj];
  }});
}});

// Lighten a hex color toward white by amount (0=original, 1=white)
function ltn(hex,amt){{
  var r=parseInt(hex.slice(1,3),16),g=parseInt(hex.slice(3,5),16),b=parseInt(hex.slice(5,7),16);
  var a=Math.max(0,Math.min(amt,1));
  return 'rgb('+Math.round(r+(255-r)*a)+','+Math.round(g+(255-g)*a)+','+Math.round(b+(255-b)*a)+')';
}}
const ME={max_ext};

function draw(cid, disp, amp) {{
  const cv=document.getElementById(cid);
  if(!cv) return;
  const ctx=cv.getContext('2d');
  ctx.clearRect(0,0,CW,CW);

  // Compute 3D displaced positions and project
  const pos=A.map(function(a,i){{
    const dx=a.x+disp[i][0]*amp;
    const dy=a.y+disp[i][1]*amp;
    const dz=a.z+disp[i][2]*amp;
    const coords=[dx,dy,dz];
    const d=coords[curProj[2]];
    // Depth cueing centered at 0: negative depth = behind screen = lighter
    var dn=ME>0.01?d/ME:0;
    var fade=Math.max(0,-dn)*0.65;
    return {{
      px:cx+coords[curProj[0]]*S,
      py:cy-coords[curProj[1]]*S,
      depth:d, fade:fade,
      rScale:1.0+Math.min(Math.max(dn,-1),1)*0.15,
      c:a.color, r:a.r, l:a.label, idx:i
    }};
  }});

  // Sort bonds and atoms back-to-front (painter's algorithm)
  var bondList=B.map(function(b){{
    var avgD=(pos[b[0]].depth+pos[b[1]].depth)/2;
    return {{i:b[0],j:b[1],avgD:avgD}};
  }});
  bondList.sort(function(a,b){{return a.avgD-b.avgD;}});

  ctx.lineWidth=3;
  for(var k=0;k<bondList.length;k++){{
    var bd=bondList[k];
    var p0=pos[bd.i], p1=pos[bd.j];
    var bf=(p0.fade+p1.fade)/2;
    ctx.strokeStyle=ltn('#999999',bf);
    ctx.beginPath();ctx.moveTo(p0.px,p0.py);
    ctx.lineTo(p1.px,p1.py);ctx.stroke();
  }}

  // Sort atoms back-to-front
  var sorted=pos.slice().sort(function(a,b){{return a.depth-b.depth;}});
  for(var k=0;k<sorted.length;k++){{
    var p=sorted[k];
    ctx.beginPath();ctx.arc(p.px,p.py,p.r*p.rScale,0,2*Math.PI);
    ctx.fillStyle=ltn(p.c,p.fade);ctx.fill();
    ctx.strokeStyle=ltn('#ffffff',p.fade);ctx.lineWidth=2;ctx.stroke();
    if(p.l){{
      ctx.fillStyle=ltn('#ffffff',p.fade);ctx.font='bold 11px sans-serif';
      ctx.textAlign='center';ctx.textBaseline='middle';
      ctx.fillText(p.l,p.px,p.py);
    }}
  }}
}}
let t=0;
function tick(){{
  t+=0.03;
  const amp=Math.sin(t);
  for(let i=0;i<M.length;i++) draw("{uid}_c"+i,M[i].disp,amp);
  requestAnimationFrame(tick);
}}
tick();
}})();
</script>
</div>
"""
    return html


# ===================================================================
# Function 8: filter_bank
# ===================================================================

def _puor_diverging(t):
    """Map a value t in [0, 1] to a PuOr diverging color.

    0 = dark orange, 0.5 = white, 1 = dark purple.
    Returns (hex_color, text_color).
    """
    _ANCHORS = [
        (127, 59, 8),      # dark orange
        (224, 153, 47),     # orange
        (254, 224, 182),    # light orange
        (247, 247, 247),    # white/neutral
        (216, 189, 226),    # light purple
        (153, 112, 171),    # purple
        (84, 39, 136),      # dark purple
    ]
    t = max(0.0, min(1.0, t))
    pos = t * (len(_ANCHORS) - 1)
    lo = int(pos)
    hi = min(lo + 1, len(_ANCHORS) - 1)
    f = pos - lo
    r = int(_ANCHORS[lo][0] * (1 - f) + _ANCHORS[hi][0] * f)
    g = int(_ANCHORS[lo][1] * (1 - f) + _ANCHORS[hi][1] * f)
    b = int(_ANCHORS[lo][2] * (1 - f) + _ANCHORS[hi][2] * f)
    hex_c = f"#{r:02x}{g:02x}{b:02x}"
    lum = 0.299 * r / 255 + 0.587 * g / 255 + 0.114 * b / 255
    txt_c = "#333" if lum > 0.45 else "white"
    return hex_c, txt_c


def _purple_sequential(n):
    """Interpolate *n* colors from light to dark purple.

    Returns (hex_colors, text_colors) — two lists of length *n*.
    """
    _ANCHORS = [
        (243, 229, 245),   # #f3e5f5
        (206, 147, 216),   # #ce93d8
        (171, 71, 188),    # #ab47bc
        (142, 36, 170),    # #8e24aa
        (106, 27, 154),    # #6a1b9a
        (74, 20, 140),     # #4a148c
    ]
    hex_c, txt_c = [], []
    for i in range(n):
        t = i / max(n - 1, 1) * (len(_ANCHORS) - 1)
        lo = int(t)
        hi = min(lo + 1, len(_ANCHORS) - 1)
        f = t - lo
        r = int(_ANCHORS[lo][0] * (1 - f) + _ANCHORS[hi][0] * f)
        g = int(_ANCHORS[lo][1] * (1 - f) + _ANCHORS[hi][1] * f)
        b = int(_ANCHORS[lo][2] * (1 - f) + _ANCHORS[hi][2] * f)
        hex_c.append(f"#{r:02x}{g:02x}{b:02x}")
        lum = 0.299 * r / 255 + 0.587 * g / 255 + 0.114 * b / 255
        txt_c.append("#333" if lum > 0.45 else "white")
    return hex_c, txt_c


def filter_bank(filter_bank, rep_2D=None, labels=None, cell_size=None,
                show_values=True, cmap='purple'):
    """Interactive filter bank viewer.

    Displays a set of 2D filters (one per group element) with buttons
    to select individual elements and a "Show All" overview.

    Args:
        filter_bank: array of shape ``[|G|, kh, kw]``.
            Typically a slice of ``image2D_group_convolution_filter_bank`` output,
            e.g. ``fb[:, 0, 0, 0, :, :]``.
        rep_2D: optional array of shape ``[|G|, 2, 2]``.
            If provided, shows the 2×2 matrix in the single-element view.
        labels: optional list of ``|G|`` strings (element names).
        cell_size: optional int, pixel size per filter cell.
        show_values: if True (default), display numeric values in each cell.
        cmap: ``'purple'`` (sequential, default) or ``'PuOr'`` (diverging,
            centered at zero — good for learned filters with +/- values).

    Returns:
        HTML string for display via ``IPython.display.HTML``.
    """
    fb = np.asarray(filter_bank, dtype=float)
    if fb.ndim != 3:
        raise ValueError(f"filter_bank must have shape [|G|, kh, kw], got {fb.shape}")
    n_elem, kh, kw = fb.shape

    if rep_2D is not None:
        rep_2D = np.asarray(rep_2D, dtype=float)

    if labels is None:
        labels = [str(i) for i in range(n_elem)]

    uid = _uid()
    cs = cell_size if cell_size is not None else max(40, 64 - 4 * max(0, max(kh, kw) - 3))

    # Compute color mapping
    all_vals = fb.ravel()
    if cmap == 'PuOr':
        vmax = max(abs(all_vals.min()), abs(all_vals.max()))
        if vmax < 1e-12:
            vmax = 1.0

        def _color_for(v):
            t = (v / vmax + 1.0) / 2.0  # map [-vmax, vmax] -> [0, 1]
            return _puor_diverging(t)
    else:
        unique_vals = np.unique(all_vals)
        n_colors = len(unique_vals)
        hex_c, txt_c = _purple_sequential(n_colors)
        _val_to_idx = {float(v): i for i, v in enumerate(unique_vals)}

        def _color_for(v):
            ci = _val_to_idx[float(v)]
            return hex_c[ci], txt_c[ci]

    # Grid coordinates: centered linspace with [1,-1] flip
    # Row r, Col c -> x = c - (kw-1)/2, y = (kh-1)/2 - r
    coords = []
    for r in range(kh):
        for c in range(kw):
            x = c - (kw - 1) / 2.0
            y = (kh - 1) / 2.0 - r
            coords.append((x, y))

    def fmt_val(v):
        if abs(v - round(v)) < 1e-9:
            return str(int(round(v)))
        return f"{v:.2f}"

    def fmt_coord(x, y):
        def _c(v):
            if abs(v - round(v)) < 1e-9:
                return str(int(round(v)))
            return f"{v:.1f}"
        return f"({_c(x)},{_c(y)})"

    def fmt_mat(v):
        if abs(v) < 1e-9:
            return "0"
        if abs(v - 1) < 1e-9:
            return "1"
        if abs(v + 1) < 1e-9:
            return "\u22121"
        if abs(v - round(v)) < 1e-9:
            return str(int(round(v)))
        return f"{v:.2f}"

    def grid_html(vals_2d, label=None, show_coords=False, small=False):
        cell = cs if not small else max(28, cs - 16)
        font = max(10, cell // 3)
        coord_font = max(7, cell // 7)
        h = '<div style="text-align:center;">'
        if label:
            h += (f'<div style="font-size:13px;font-weight:700;color:#555;'
                  f'text-align:center;margin-bottom:6px;letter-spacing:0.3px">{label}</div>')
        h += (f'<div style="display:inline-grid;grid-template-columns:repeat({kw},{cell}px);'
              f'grid-template-rows:repeat({kh},{cell}px);gap:2px;">')
        for r in range(kh):
            for c in range(kw):
                v = vals_2d[r, c]
                bg, fg = _color_for(v)
                x, y = coords[r * kw + c]
                coord_str = ""
                if show_coords and abs(v) > 1e-9:
                    coord_str = (f'<span style="position:absolute;bottom:1px;right:2px;'
                                 f'font-size:{coord_font}px;font-weight:400;'
                                 f'color:rgba(0,0,0,0.4)">{fmt_coord(x, y)}</span>')
                h += (f'<div style="display:flex;align-items:center;justify-content:center;'
                      f'font-size:{font}px;font-weight:700;border-radius:4px;'
                      f'border:1px solid rgba(0,0,0,0.1);position:relative;'
                      f'background:{bg};color:{fg}">'
                      f'{fmt_val(v) if show_values else ""}{coord_str}</div>')
        h += '</div></div>'
        return h

    # Pre-render single-element views
    single_views = []
    for gi in range(n_elem):
        sv = ('<div style="display:flex;align-items:center;gap:24px;'
              'justify-content:center;flex-wrap:wrap;">')
        sv += grid_html(fb[0], "Original filter", show_coords=True)
        if rep_2D is not None:
            mat = rep_2D[gi]
            mat_cs = 60
            sv += '<div style="text-align:center;">'
            sv += (f'<div style="font-size:13px;font-weight:700;color:#555;'
                   f'margin-bottom:6px">{labels[gi]}</div>')
            sv += '<div style="font-size:32px;color:#aaa">&rarr;</div>'
            sv += (f'<div style="display:inline-grid;grid-template-columns:{mat_cs}px {mat_cs}px;'
                   f'grid-template-rows:32px 32px;gap:2px;font-size:15px;font-weight:600;'
                   f'text-align:center;border-left:3px solid #333;border-right:3px solid #333;'
                   f'padding:4px 8px;border-radius:2px">')
            for mr in range(2):
                for mc in range(2):
                    sv += (f'<div style="display:flex;align-items:center;justify-content:center">'
                           f'{fmt_mat(mat[mr, mc])}</div>')
            sv += '</div></div>'
        sv += grid_html(fb[gi], "Rotated filter", show_coords=True)
        sv += '</div>'
        single_views.append(sv)

    # Show All view
    cols = min(n_elem, 4)
    all_view = (f'<div style="display:grid;grid-template-columns:repeat({cols},auto);'
                f'gap:20px;justify-content:center">')
    for gi in range(n_elem):
        all_view += f'<div style="text-align:center">{grid_html(fb[gi], labels[gi], small=True)}</div>'
    all_view += '</div>'

    single_views_json = _json(single_views)
    all_view_json = _json(all_view)
    labels_json = _json(labels)

    btn_html = ""
    for gi in range(n_elem):
        btn_html += (f'<div class="{uid}-btn" data-idx="{gi}" '
                     f'style="padding:5px 14px;border:2px solid #ccc;border-radius:6px;'
                     f'background:#f5f5f5;cursor:pointer;font-size:16px;font-weight:700;'
                     f'user-select:none">{labels[gi]}</div>')
    btn_html += (f'<div class="{uid}-btn" data-idx="{n_elem}" '
                 f'style="padding:5px 14px;border:2px solid #ccc;border-radius:6px;'
                 f'background:#f5f5f5;cursor:pointer;font-size:16px;font-weight:700;'
                 f'user-select:none;margin-left:8px">Show All</div>')

    html = f"""
<div id="{uid}" style="font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',Roboto,sans-serif;padding:18px;background:#fff">
<div style="display:flex;flex-direction:column;align-items:center">
<div style="display:inline-flex;flex-direction:column;align-items:flex-start">

<div style="margin-bottom:8px;align-self:stretch">
  <div style="display:flex;gap:6px;flex-wrap:wrap;align-items:center">
    <span style="font-size:15px;color:#666;margin-right:2px">Element:</span>
    {btn_html}
  </div>
  <hr style="border:none;border-top:1px solid #ddd;margin:10px 0">
  <div id="{uid}-desc" style="font-size:17px;line-height:1.5;color:#333;min-height:28px"></div>
</div>

<div id="{uid}-viz" style="padding-top:8px;min-height:200px"></div>

</div>
</div>

<script>
(function() {{
  var SV = {single_views_json};
  var AV = {all_view_json};
  var LB = {labels_json};
  var NE = {n_elem};
  var SHOW_ALL = NE;
  var sel = 0;

  var root = document.getElementById("{uid}");
  var btns = root.querySelectorAll(".{uid}-btn");
  var desc = document.getElementById("{uid}-desc");
  var viz = document.getElementById("{uid}-viz");

  btns.forEach(function(b) {{
    b.addEventListener("click", function() {{
      sel = parseInt(b.dataset.idx);
      render();
    }});
    b.addEventListener("mouseenter", function() {{
      if (!b.classList.contains("active")) b.style.borderColor = "#999";
    }});
    b.addEventListener("mouseleave", function() {{
      if (!b.classList.contains("active")) b.style.borderColor = "#ccc";
    }});
  }});

  function render() {{
    btns.forEach(function(b) {{
      var idx = parseInt(b.dataset.idx);
      if (idx === sel) {{
        b.classList.add("active");
        if (idx < NE) {{
          b.style.background = "#6a00a8"; b.style.color = "#fff"; b.style.borderColor = "#6a00a8";
        }} else {{
          b.style.background = "#333"; b.style.color = "#fff"; b.style.borderColor = "#333";
        }}
        b.style.boxShadow = "0 0 8px rgba(0,0,0,0.25)";
      }} else {{
        b.classList.remove("active");
        b.style.background = "#f5f5f5"; b.style.color = "#333"; b.style.borderColor = "#ccc";
        b.style.boxShadow = "none";
      }}
    }});

    if (sel === SHOW_ALL) {{
      desc.innerHTML = "All " + NE + " rotated filters forming the <b>filter bank</b>.";
      viz.innerHTML = AV;
    }} else {{
      desc.innerHTML = "<b>" + LB[sel] + "</b>" + (sel === 0 ? " &mdash; original filter" : "");
      viz.innerHTML = SV[sel];
    }}
  }}

  render();
}})();
</script>
</div>
"""
    return html


# ===================================================================
# Function 9: piece_orbit_viewer
# ===================================================================

def piece_orbit_viewer(pieces, groups, grid_size=5, cell_px=36, width=None):
    """Interactive orbit viewer for 2D pieces under symmetry groups.

    Displays buttons to select a piece and a group, then shows
    all distinct orientations (the orbit) of that piece under the
    selected group.

    Args:
        pieces: dict mapping piece name (str) to coordinates array
            of shape ``[n_cells, 2]`` with ``(row, col)`` entries
            relative to the piece center.
        groups: dict mapping group name (str) to array of shape
            ``[|G|, 2, 2]`` with the 2×2 matrix for each element.
        grid_size: side length of the display grid for each orientation.
        cell_px: pixel size of each grid cell.
        width: optional fixed width in pixels for the container.
            Prevents layout shifts when switching between selections.

    Returns:
        HTML string for display via ``IPython.display.HTML``.
    """
    uid = _uid()
    piece_names = list(pieces.keys())
    group_names = list(groups.keys())

    # Per-piece colors
    _COLORS = ['#e63946', '#457b9d', '#2a9d8f', '#e9c46a', '#f4a261', '#264653', '#6a4c93',
               '#d62828', '#003049', '#588157', '#bc6c25', '#8338ec', '#ff006e', '#3a86ff']
    colors = [_COLORS[i % len(_COLORS)] for i in range(len(piece_names))]

    # Compute equivalence classes for each group (for annotation)
    equiv_classes = {}
    for gname, gmats in groups.items():
        classes = {}
        class_id = 0
        for name, coords in pieces.items():
            if name in classes:
                continue
            orbit_keys = set()
            for g in gmats:
                rot = apply_group_element_2D(coords, g)
                rot = rot - rot.min(axis=0)
                orbit_keys.add(tuple(sorted(map(tuple, rot))))
            for name2, coords2 in pieces.items():
                norm2 = coords2 - coords2.min(axis=0)
                key2 = tuple(sorted(map(tuple, norm2)))
                if key2 in orbit_keys:
                    classes[name2] = class_id
            class_id += 1
        equiv_classes[gname] = classes

    def render_grid(coords, color):
        coords_norm = coords - coords.min(axis=0)
        h = coords_norm[:, 0].max() + 1
        w = coords_norm[:, 1].max() + 1
        # Center piece within grid_size × grid_size
        rows_h = max(h, grid_size)
        cols_w = max(w, grid_size)
        dr = (rows_h - h) // 2
        dc = (cols_w - w) // 2
        filled = set((r + dr, c + dc) for r, c in coords_norm)
        html = (f'<div style="display:inline-grid;'
                f'grid-template-columns:repeat({cols_w},{cell_px}px);'
                f'grid-template-rows:repeat({rows_h},{cell_px}px);gap:2px">')
        for r in range(rows_h):
            for c in range(cols_w):
                bg = color if (r, c) in filled else '#f0f0f0'
                html += (f'<div style="border-radius:4px;border:1px solid rgba(0,0,0,0.1);'
                         f'background:{bg}"></div>')
        html += '</div>'
        return html

    # Pre-render all views: views[piece_idx][group_idx] = html
    views = {}
    for pi, (pname, pcoords) in enumerate(pieces.items()):
        views[pi] = {}
        for gi, (gname, gmats) in enumerate(groups.items()):
            orbit = orbit_2D(pcoords, gmats)
            grids_html = [render_grid(o, colors[pi]) for o in orbit]
            v = ('<div style="display:flex;gap:16px;flex-wrap:wrap;'
                 'justify-content:flex-start;align-items:start">')
            for i, g in enumerate(grids_html):
                label = 'e' if i == 0 else f'g<sub>{i}</sub>'
                v += (f'<div style="text-align:center">'
                      f'<div style="font-size:12px;color:#888;margin-bottom:4px">{label}</div>'
                      f'{g}</div>')
            v += '</div>'
            # Equivalence annotation
            cls = equiv_classes[gname][pname]
            partners = [n for n, c in equiv_classes[gname].items() if c == cls and n != pname]
            if partners:
                v += (f'<div style="margin-top:12px;padding:8px 14px;background:rgba(106,0,168,0.08);'
                      f'border-radius:6px;font-size:15px;color:#6a00a8;display:inline-block">'
                      f'Under {gname}: <b>{pname}</b> and <b>{", ".join(partners)}</b> '
                      f'are in the same orbit \u2192 same class</div>')
            views[pi][gi] = v

    views_json = json.dumps({str(k): {str(k2): v2 for k2, v2 in v.items()}
                             for k, v in views.items()})
    names_json = json.dumps(piece_names)
    gnames_json = json.dumps(group_names)
    colors_json = json.dumps(colors)

    # Build button HTML
    piece_btns = ''
    for pi, name in enumerate(piece_names):
        piece_btns += (f'<div class="{uid}-pbtn" data-idx="{pi}" '
                       f'style="padding:5px 14px;border:2px solid #ccc;border-radius:6px;'
                       f'background:#f5f5f5;cursor:pointer;font-size:16px;font-weight:700;'
                       f'user-select:none">{name}</div>')
    group_btns = ''
    for gi, gname in enumerate(group_names):
        group_btns += (f'<div class="{uid}-gbtn" data-idx="{gi}" '
                       f'style="padding:5px 14px;border:2px solid #ccc;border-radius:6px;'
                       f'background:#f5f5f5;cursor:pointer;font-size:16px;font-weight:700;'
                       f'user-select:none">{gname}</div>')

    width_style = f'width:{width}px;' if width else ''

    html = f"""
<div id="{uid}" style="font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',Roboto,sans-serif;padding:18px;background:#fff;{width_style}">
<div style="display:flex;flex-direction:column;align-items:flex-start">

<div style="margin-bottom:8px;align-self:stretch">
  <div style="display:flex;gap:6px;flex-wrap:wrap;align-items:center;margin-bottom:8px">
    <span style="font-size:15px;color:#666;margin-right:2px">Piece:</span>
    {piece_btns}
  </div>
  <div style="display:flex;gap:6px;flex-wrap:wrap;align-items:center">
    <span style="font-size:15px;color:#666;margin-right:2px">Group:</span>
    {group_btns}
  </div>
  <hr style="border:none;border-top:1px solid #ddd;margin:10px 0">
  <div id="{uid}-desc" style="font-size:17px;line-height:1.5;color:#333;min-height:28px"></div>
</div>

<div id="{uid}-viz" style="padding-top:8px;min-height:200px"></div>

</div>

<script>
(function() {{
  var VIEWS = {views_json};
  var NAMES = {names_json};
  var GNAMES = {gnames_json};
  var COLORS = {colors_json};
  var selP = 0, selG = 0;

  var root = document.getElementById("{uid}");
  var pbtns = root.querySelectorAll(".{uid}-pbtn");
  var gbtns = root.querySelectorAll(".{uid}-gbtn");
  var desc = document.getElementById("{uid}-desc");
  var viz = document.getElementById("{uid}-viz");

  pbtns.forEach(function(b) {{
    b.addEventListener("click", function() {{ selP = parseInt(b.dataset.idx); render(); }});
    b.addEventListener("mouseenter", function() {{
      if (parseInt(b.dataset.idx) !== selP) b.style.borderColor = "#999";
    }});
    b.addEventListener("mouseleave", function() {{
      if (parseInt(b.dataset.idx) !== selP) b.style.borderColor = "#ccc";
    }});
  }});
  gbtns.forEach(function(b) {{
    b.addEventListener("click", function() {{ selG = parseInt(b.dataset.idx); render(); }});
    b.addEventListener("mouseenter", function() {{
      if (parseInt(b.dataset.idx) !== selG) b.style.borderColor = "#999";
    }});
    b.addEventListener("mouseleave", function() {{
      if (parseInt(b.dataset.idx) !== selG) b.style.borderColor = "#ccc";
    }});
  }});

  function render() {{
    pbtns.forEach(function(b) {{
      var idx = parseInt(b.dataset.idx);
      if (idx === selP) {{
        b.style.background = COLORS[idx]; b.style.color = "#fff";
        b.style.borderColor = COLORS[idx]; b.style.boxShadow = "0 0 8px rgba(0,0,0,0.25)";
      }} else {{
        b.style.background = "#f5f5f5"; b.style.color = "#333";
        b.style.borderColor = "#ccc"; b.style.boxShadow = "none";
      }}
    }});
    gbtns.forEach(function(b) {{
      var idx = parseInt(b.dataset.idx);
      if (idx === selG) {{
        b.style.background = "#6a00a8"; b.style.color = "#fff";
        b.style.borderColor = "#6a00a8"; b.style.boxShadow = "0 0 8px rgba(0,0,0,0.25)";
      }} else {{
        b.style.background = "#f5f5f5"; b.style.color = "#333";
        b.style.borderColor = "#ccc"; b.style.boxShadow = "none";
      }}
    }});

    desc.innerHTML = "<b>" + NAMES[selP] + "</b> piece &mdash; orbit under <b>" + GNAMES[selG] + "</b>";
    viz.innerHTML = VIEWS[String(selP)][String(selG)];
  }}

  render();
}})();
</script>
</div>
"""
    return html


# ===================================================================
# Cartesian tensor visualizations
# ===================================================================

# Categorical colors for equivalence classes (distinct, colorblind-friendly)
_EQ_COLORS = [
    "#4e79a7", "#f28e2b", "#e15759", "#76b7b2", "#59a14f",
    "#edc948", "#b07aa1", "#ff9da7", "#9c755f", "#bab0ac",
    "#af7aa1", "#86bcb6", "#d37295", "#a0cbe8", "#ffbe7d",
    "#8cd17d", "#b6992d", "#499894", "#f1ce63", "#d4a6c8",
    "#fabfd2",
]


def tensor_symmetry_grid(formula, dims=None, index_labels=None, cell_size=None):
    """Interactive visualization of Cartesian tensor index symmetries.

    Shows a grid of tensor entries colored by equivalence class under
    the index symmetry.  Entries constrained to be equal share a color;
    entries forced to zero by antisymmetry are grayed out.

    Tabs:

      - **Grid**: tensor entries as a colored grid with index labels.
        Click an entry to highlight its equivalence class.
      - **Basis**: the orthonormal basis vectors for the invariant
        subspace, shown as colored grids (purple for negative, orange
        for positive).

    Args:
        formula: str, e.g. ``'ij=ji'``, ``'ij=-ji'``,
            ``'ijkl=jikl=ijlk=klij'``
        dims: list of int per index (default ``[3]*n_indices``)
        index_labels: list of str for each dimension value
            (default ``['x','y','z']`` for dim 3)
        cell_size: optional int, pixel size of each grid cell

    Returns:
        HTML string for ``IPython.display.HTML()``.
    """
    from symm4ml import grids

    # ------------------------------------------------------------------
    # Compute symmetry data
    # ------------------------------------------------------------------
    perm_rep, sign_rep = grids.formula_to_perm_and_sign_group(formula)
    n_indices = perm_rep.shape[1]
    if dims is None:
        dims = [3] * n_indices
    if index_labels is None:
        index_labels = ["x", "y", "z"][:dims[0]]
    dof = int(np.prod(dims))

    grid_rep = grids.perm_to_grid_rep(perm_rep, dims)
    basis, proj = grids.perm_and_sign_to_tensor_basis_and_proj(
        perm_rep, sign_rep, dims
    )
    n_basis = basis.shape[0]

    # ------------------------------------------------------------------
    # Compute equivalence classes via union-find
    # ------------------------------------------------------------------
    G = grid_rep.shape[0]
    parent = list(range(dof))
    sign_to_parent = [1] * dof

    def find(x):
        if parent[x] == x:
            return x, 1
        root, s = find(parent[x])
        sign_to_parent[x] *= s
        parent[x] = root
        return root, sign_to_parent[x]

    forced_zero = set()
    for g in range(G):
        s = int(round(sign_rep[g]))
        for i in range(dof):
            j = int(np.argmax(grid_rep[g, :, i]))
            if i == j and s == -1:
                forced_zero.add(i)
            ri, si = find(i)
            rj, sj = find(j)
            if ri != rj:
                parent[rj] = ri
                sign_to_parent[rj] = si * s * sj

    class_map = {}
    for i in range(dof):
        r, _ = find(i)
        class_map.setdefault(r, []).append(i)

    color_idx = {}
    c = 0
    for rep_idx in sorted(class_map.keys()):
        members = class_map[rep_idx]
        if all(m in forced_zero for m in members):
            for m in members:
                color_idx[m] = -1
        else:
            for m in members:
                color_idx[m] = c
            c += 1

    n_classes = c
    n_colors = len(_EQ_COLORS)

    # ------------------------------------------------------------------
    # Labels
    # ------------------------------------------------------------------
    def flat_to_label(flat_idx):
        multi = np.unravel_index(flat_idx, dims)
        return "".join(index_labels[k] for k in multi)

    labels = [flat_to_label(i) for i in range(dof)]

    # ------------------------------------------------------------------
    # Render
    # ------------------------------------------------------------------
    uid = _uid()
    cs = cell_size or (48 if dof <= 9 else (40 if dof <= 27 else 32))
    font_sz = max(9, cs // 4)

    # Sample plasma colors for the equivalence classes
    eq_hex, eq_txt, _ = _plasma_colors(max(n_classes, 1))

    cells_json = []
    for i in range(dof):
        ci = color_idx[i]
        if ci == -1:
            bg = "#e0e0e0"; fg = "#999"
        else:
            bg = eq_hex[ci % len(eq_hex)]
            fg = eq_txt[ci % len(eq_txt)]
        cells_json.append({"label": labels[i], "bg": bg, "fg": fg, "cls": ci})

    def _basis_color(v, vmax):
        """PuOr diverging: purple for negative, orange for positive."""
        if abs(v) < 1e-8:
            return "#f5f5f5", "#ccc"
        t = min(abs(v) / max(vmax, 1e-9), 1.0)
        if v > 0:
            r = int(245 + (230 - 245) * t); g = int(245 + (100 - 245) * t); b = int(245 + (20 - 245) * t)
        else:
            r = int(245 + (106 - 245) * t); g = int(245 + (0 - 245) * t); b = int(245 + (168 - 245) * t)
        return f"rgb({r},{g},{b})", ("white" if t > 0.5 else "#333")

    def _grid_cell(flat_idx):
        c = cells_json[flat_idx]
        return f'<div class="cell" data-cls="{c["cls"]}" style="background:{c["bg"]};color:{c["fg"]}" onclick="window.{uid}_click({c["cls"]})">{c["label"]}</div>'

    def _labeled_grid(row_labs, col_labs, indices_2d, cell_sz=cs):
        nr = len(indices_2d); nc = len(indices_2d[0])
        g = 4  # gap between cells in px
        h = f'<div style="display:grid;grid-template-columns:auto auto;gap:0">'
        h += '<div></div>'
        h += f'<div style="display:grid;grid-template-columns:repeat({nc},{cell_sz}px);gap:{g}px;justify-items:center;font-size:13px;font-weight:600;color:#666;padding-bottom:2px">'
        for cl in col_labs: h += f'<div>{cl}</div>'
        h += '</div>'
        h += f'<div style="display:grid;grid-template-rows:repeat({nr},{cell_sz}px);gap:{g}px;align-items:center;font-size:13px;font-weight:600;color:#666;padding-right:6px">'
        for rl in row_labs: h += f'<div>{rl}</div>'
        h += '</div>'
        h += f'<div style="display:grid;grid-template-columns:repeat({nc},{cell_sz}px);gap:{g}px">'
        for r in range(nr):
            for cc in range(nc): h += _grid_cell(indices_2d[r][cc])
        h += '</div></div>'
        return h

    # ---- Start HTML ----
    html = f"""
<div id="{uid}" style="font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',Roboto,sans-serif;max-width:960px;margin:0 auto">
<style>
#{uid} .tabs {{display:flex;gap:6px;margin-bottom:10px}}
#{uid} .tab {{padding:6px 14px;border:2px solid #ccc;border-radius:8px;cursor:pointer;font-size:14px;font-weight:600;background:white;color:#555}}
#{uid} .tab:hover {{border-color:#aaa}}
#{uid} .tab.active {{border-color:#6a00a8;background:rgba(106,0,168,0.07);color:#6a00a8}}
#{uid} .panel {{display:none}} #{uid} .panel.active {{display:block}}
#{uid} .info {{font-size:15px;color:#555;margin:8px 0 12px;line-height:1.5}}
#{uid} .info b {{color:#333}}
#{uid} .cell {{display:flex;align-items:center;justify-content:center;width:{cs}px;height:{cs}px;font-size:{font_sz}px;font-weight:700;border-radius:3px;cursor:pointer;transition:opacity 0.15s;border:2px solid transparent;box-sizing:border-box}}
#{uid} .cell.highlight {{border-color:#333;z-index:1}}
#{uid} .cell.dim {{opacity:0.2}}
#{uid} .grid-wrap {{display:flex;gap:24px;flex-wrap:wrap;align-items:start;justify-content:center}}
#{uid} .grid-box {{display:flex;flex-direction:column;align-items:center;gap:4px}}
#{uid} .basis-cell {{display:flex;align-items:center;justify-content:center;width:{cs}px;height:{cs}px;font-size:{max(8, font_sz-2)}px;font-weight:600;border-radius:3px}}
#{uid} .basis-label {{font-size:13px;font-weight:600;color:#6a00a8;margin-bottom:4px}}
</style>
<div class="tabs">
  <button class="tab active" onclick="(function(){{document.querySelectorAll('#{uid} .tab').forEach(t=>t.classList.remove('active'));event.target.classList.add('active');document.querySelectorAll('#{uid} .panel').forEach(p=>p.classList.remove('active'));document.getElementById('{uid}_grid').classList.add('active')}})()">Grid</button>
  <button class="tab" onclick="(function(){{document.querySelectorAll('#{uid} .tab').forEach(t=>t.classList.remove('active'));event.target.classList.add('active');document.querySelectorAll('#{uid} .panel').forEach(p=>p.classList.remove('active'));document.getElementById('{uid}_basis').classList.add('active')}})()">Basis ({n_basis} d.o.f.)</button>
</div>
<div class="info">
  <b>{formula}</b> &mdash; {dof} entries, <b>{n_classes}</b> independent components ({dof - n_basis} constrained).
</div>
<div id="{uid}_grid" class="panel active"><div class="grid-wrap">
"""

    # ---- Grid panel ----
    if n_indices == 2:
        indices_2d = [[int(np.ravel_multi_index((i, j), dims)) for j in range(dims[1])] for i in range(dims[0])]
        html += _labeled_grid(index_labels[:dims[0]], index_labels[:dims[1]], indices_2d)
    elif n_indices == 3:
        for k in range(dims[2]):
            html += f'<div class="grid-box"><div style="font-size:13px;font-weight:600;color:#666">\u00b7\u00b7{index_labels[k]}</div>'
            indices_2d = [[int(np.ravel_multi_index((i, j, k), dims)) for j in range(dims[1])] for i in range(dims[0])]
            html += _labeled_grid(index_labels[:dims[0]], index_labels[:dims[1]], indices_2d)
            html += '</div>'
    elif n_indices == 4:
        d = dims[0]
        bcs = cs - 4
        html += f'<div style="display:grid;grid-template-columns:repeat({d},auto);gap:8px">'
        for bi in range(d):
            for bj in range(d):
                html += f'<div style="display:grid;grid-template-columns:repeat({d},{bcs}px);gap:1px;border:1px solid #ddd;border-radius:4px;padding:2px">'
                for ci_idx in range(d):
                    for cj_idx in range(d):
                        flat = int(np.ravel_multi_index((bi, ci_idx, bj, cj_idx), dims))
                        c = cells_json[flat]
                        html += f'<div class="cell" data-cls="{c["cls"]}" style="background:{c["bg"]};color:{c["fg"]};width:{bcs}px;height:{bcs}px;font-size:{max(7,font_sz-3)}px" onclick="window.{uid}_click({c["cls"]})">{c["label"]}</div>'
                html += '</div>'
        html += '</div>'
    else:
        html += f'<div style="display:grid;grid-template-columns:repeat({min(dof, 9)},{cs}px);gap:2px">'
        for i in range(dof): html += _grid_cell(i)
        html += '</div>'

    html += '</div></div>'

    # ---- Basis panel with toggle buttons ----
    html += f'<div id="{uid}_basis" class="panel">'

    # Toggle buttons: "All" + one per basis vector
    html += f'<div style="display:flex;gap:6px;margin-bottom:12px;flex-wrap:wrap">'
    html += f'<button class="{uid}_bbtn" data-idx="-1" style="padding:5px 12px;border:2px solid #6a00a8;border-radius:8px;cursor:pointer;font-size:13px;font-weight:600;background:rgba(106,0,168,0.07);color:#6a00a8" onclick="window.{uid}_bsel(-1)">All</button>'
    for b_idx in range(n_basis):
        html += f'<button class="{uid}_bbtn" data-idx="{b_idx}" style="padding:5px 12px;border:2px solid #ccc;border-radius:8px;cursor:pointer;font-size:13px;font-weight:600;background:white;color:#555" onclick="window.{uid}_bsel({b_idx})">e<sub>{b_idx+1}</sub></button>'
    html += '</div>'

    # Render each basis vector as a full labeled grid (same layout as main grid)
    html += f'<div class="grid-wrap">'

    def _render_basis_grid(b_idx, vec, vmax_b):
        """Render one basis vector in the same format as the main grid."""
        h = f'<div class="grid-box {uid}_bvec" data-bidx="{b_idx}">'
        h += f'<div class="basis-label">e<sub>{b_idx+1}</sub></div>'
        if n_indices == 2:
            g = 4
            h += f'<div style="display:grid;grid-template-columns:auto auto;gap:0">'
            h += '<div></div>'
            h += f'<div style="display:grid;grid-template-columns:repeat({dims[1]},{cs}px);gap:{g}px;justify-items:center;font-size:13px;font-weight:600;color:#666;padding-bottom:2px">'
            for cl in index_labels[:dims[1]]: h += f'<div>{cl}</div>'
            h += '</div>'
            h += f'<div style="display:grid;grid-template-rows:repeat({dims[0]},{cs}px);gap:{g}px;align-items:center;font-size:13px;font-weight:600;color:#666;padding-right:6px">'
            for rl in index_labels[:dims[0]]: h += f'<div>{rl}</div>'
            h += '</div>'
            h += f'<div style="display:grid;grid-template-columns:repeat({dims[1]},{cs}px);gap:{g}px">'
            for i in range(dof):
                bg, fg = _basis_color(vec[i], vmax_b)
                vstr = f"{vec[i]:.2f}" if abs(vec[i]) > 1e-8 else "0"
                h += f'<div class="basis-cell" style="background:{bg};color:{fg}">{vstr}</div>'
            h += '</div></div>'
        elif n_indices == 3:
            # Three slices side by side, same as main grid
            h += '<div style="display:flex;gap:12px">'
            for k in range(dims[2]):
                h += f'<div style="text-align:center"><div style="font-size:11px;font-weight:600;color:#666;margin-bottom:2px">\u00b7\u00b7{index_labels[k]}</div>'
                h += f'<div style="display:grid;grid-template-columns:repeat({dims[1]},{cs}px);gap:3px">'
                for i in range(dims[0]):
                    for j in range(dims[1]):
                        flat = int(np.ravel_multi_index((i, j, k), dims))
                        bg, fg = _basis_color(vec[flat], vmax_b)
                        vstr = f"{vec[flat]:.2f}" if abs(vec[flat]) > 1e-8 else "0"
                        h += f'<div class="basis-cell" style="background:{bg};color:{fg}">{vstr}</div>'
                h += '</div></div>'
            h += '</div>'
        elif n_indices == 4:
            d = dims[0]
            bcs = cs - 4
            h += f'<div style="display:grid;grid-template-columns:repeat({d},auto);gap:6px">'
            for bi in range(d):
                for bj in range(d):
                    h += f'<div style="display:grid;grid-template-columns:repeat({d},{bcs}px);gap:1px;border:1px solid #ddd;border-radius:4px;padding:2px">'
                    for ci_idx in range(d):
                        for cj_idx in range(d):
                            flat = int(np.ravel_multi_index((bi, ci_idx, bj, cj_idx), dims))
                            bg, fg = _basis_color(vec[flat], vmax_b)
                            vstr = f"{vec[flat]:.1f}" if abs(vec[flat]) > 1e-8 else ""
                            h += f'<div class="basis-cell" style="background:{bg};color:{fg};width:{bcs}px;height:{bcs}px;font-size:{max(7,font_sz-3)}px">{vstr}</div>'
                    h += '</div>'
            h += '</div>'
        else:
            h += f'<div style="display:flex;gap:4px;flex-wrap:wrap">'
            for i in range(dof):
                bg, fg = _basis_color(vec[i], vmax_b)
                vstr = f"{vec[i]:.1f}" if abs(vec[i]) > 1e-8 else ""
                h += f'<div class="basis-cell" style="background:{bg};color:{fg};width:24px;height:24px;font-size:7px">{vstr}</div>'
            h += '</div>'
        h += '</div>'
        return h

    for b_idx in range(n_basis):
        vec = basis[b_idx]
        vmax_b = float(np.max(np.abs(vec)))
        html += _render_basis_grid(b_idx, vec, vmax_b)

    html += '</div></div>'

    # ---- JS for click-to-highlight (grid) + basis toggle ----
    html += f"""
<script>
window.{uid}_click = function(cls) {{
  var cells = document.querySelectorAll('#{uid} .cell');
  var anyH = false;
  cells.forEach(function(c){{ if(parseInt(c.dataset.cls)===cls && c.classList.contains('highlight')) anyH=true; }});
  cells.forEach(function(c){{
    c.classList.remove('highlight','dim');
    if(!anyH && cls>=0){{ if(parseInt(c.dataset.cls)===cls) c.classList.add('highlight'); else c.classList.add('dim'); }}
  }});
}};
window.{uid}_bsel = function(idx) {{
  // Toggle buttons
  document.querySelectorAll('.{uid}_bbtn').forEach(function(b) {{
    var bi = parseInt(b.dataset.idx);
    if (bi === idx) {{
      b.style.borderColor = '#6a00a8';
      b.style.background = 'rgba(106,0,168,0.07)';
      b.style.color = '#6a00a8';
    }} else {{
      b.style.borderColor = '#ccc';
      b.style.background = 'white';
      b.style.color = '#555';
    }}
  }});
  // Show/hide basis grids
  document.querySelectorAll('.{uid}_bvec').forEach(function(g) {{
    var gi = parseInt(g.dataset.bidx);
    if (idx === -1 || gi === idx) {{
      g.style.display = '';
    }} else {{
      g.style.display = 'none';
    }}
  }});
}};
</script>
</div>
"""
    return html


def tensor_decomposition(formula, dims=None, o3_irreps=None, o3_labels=None,
                         pg_name=None, pg_vec=None, pg_irreps=None, pg_labels=None):
    """Visualize the O(3) irrep decomposition of a Cartesian tensor.

    Shows a block diagram of which O(3) irreps appear (with multiplicity)
    in the tensor's invariant subspace under the given index symmetry.
    Optionally shows point-group branching and highlights the trivial
    (A1) components that survive as independent physical degrees of freedom.

    Args:
        formula: str, index symmetry (e.g. ``'ij=ji'``)
        dims: list of int (default ``[3]*n_indices``)
        o3_irreps: list of arrays shape ``(N, d, d)`` — O(3) irrep
            matrices sampled at N group elements.  Required.
        o3_labels: list of str, e.g. ``['0e','0o','1e','1o',...]``
        pg_name: optional str, label for the point group (e.g. ``'Oh'``)
        pg_vec: optional ``(|G|, 3, 3)`` array of point group elements
        pg_irreps: optional list of irrep arrays for the point group
        pg_labels: optional list of str for point group irrep names

    Returns:
        HTML string for ``IPython.display.HTML()``.
    """
    from symm4ml import grids, linalg, rep, so3, lie

    # ------------------------------------------------------------------
    # Compute decomposition
    # ------------------------------------------------------------------
    perm_rep, sign_rep = grids.formula_to_perm_and_sign_group(formula)
    n_indices = perm_rep.shape[1]
    if dims is None:
        dims = [3] * n_indices
    dof = int(np.prod(dims))

    basis, _ = grids.perm_and_sign_to_tensor_basis_and_proj(
        perm_rep, sign_rep, dims
    )
    n_basis = basis.shape[0]

    # Build tensor product of 1o
    o3_1o = o3_irreps[o3_labels.index('1o')]
    tp = o3_1o
    for _ in range(n_indices - 1):
        tp = rep.tensor_product(tp, o3_1o)

    # Project to symmetric subspace
    sub = np.einsum('ij,njk,kl->nil', basis, tp, basis.T)

    # Decompose into O(3) irreps
    decomp = []  # list of (label, multiplicity, dim)
    for label, ir in zip(o3_labels, o3_irreps):
        cob = linalg.infer_change_of_basis(sub, ir)
        mult = cob.shape[0]
        if mult > 0:
            decomp.append((label, mult, ir.shape[1]))

    # ------------------------------------------------------------------
    # Optional point group branching
    # ------------------------------------------------------------------
    pg_data = None
    if pg_vec is not None and pg_irreps is not None:
        from symm4ml import vib_modes
        so3_irreps_gens = lie.infer_irreps_from_tensor_products(so3.so3_gens, 5)
        rot_params, sign_params = so3.vec_3d_rep_to_rot_and_sign_params(pg_vec)

        pg_data = []  # for each (o3_label, mult, dim): list of (pg_label, count)
        for o3_label, mult, dim in decomp:
            l = int(o3_label[:-1])
            p = 1 if o3_label[-1] == 'e' else -1
            if l < len(so3_irreps_gens):
                o3_on_pg = so3.o3_irrep(so3_irreps_gens[l], rot_params, sign_params, parity=p)
                branching = []
                for pg_lab, pg_ir in zip(pg_labels, pg_irreps):
                    cob = linalg.infer_change_of_basis(pg_ir, o3_on_pg)
                    if cob.shape[0] > 0:
                        branching.append((pg_lab, cob.shape[0]))
                pg_data.append(branching)
            else:
                pg_data.append([])

    # ------------------------------------------------------------------
    # Render HTML
    # ------------------------------------------------------------------
    uid = _uid()
    hex_c, txt_c, pas_c = _plasma_colors(len(o3_labels))

    # Map o3_label to color index
    label_to_ci = {lab: i for i, lab in enumerate(o3_labels)}

    # Total DOF check
    total = sum(m * d for _, m, d in decomp)

    html = f"""
<div id="{uid}" style="font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',Roboto,sans-serif;max-width:960px;margin:0 auto;padding:8px 0">
<div style="font-size:15px;color:#555;margin-bottom:12px;line-height:1.5">
  <b>{formula}</b> &mdash; {n_basis} d.o.f. = """

    parts = []
    for label, mult, dim in decomp:
        ci = label_to_ci.get(label, 0)
        prefix = f"{mult}\u00d7" if mult > 1 else ""
        parts.append(f'<span style="color:{hex_c[ci]};font-weight:700">{prefix}{label}</span>')
    html += " \u2295 ".join(parts)
    html += f" = {' + '.join(f'{m}\u00b7{d}' for _, m, d in decomp)} = {total}"
    html += "</div>"

    # Block diagram
    max_block_w = 600
    scale = max_block_w / max(total, 1)
    html += '<div style="display:flex;gap:2px;margin-bottom:16px;align-items:stretch;height:48px">'
    for label, mult, dim in decomp:
        ci = label_to_ci.get(label, 0)
        w = max(int(mult * dim * scale), 28)
        prefix = f"{mult}\u00d7" if mult > 1 else ""
        html += f'<div style="width:{w}px;background:{hex_c[ci]};color:{txt_c[ci]};display:flex;align-items:center;justify-content:center;border-radius:4px;font-size:13px;font-weight:700;padding:2px 4px">{prefix}{label}<br><span style="font-size:10px;font-weight:400">{mult*dim} d.o.f.</span></div>'
    html += '</div>'

    # Point group branching
    if pg_data is not None and pg_labels is not None:
        # Count total A1 (first irrep by convention)
        a1_total = 0
        for (o3_label, mult, dim), branching in zip(decomp, pg_data):
            for pg_lab, count in branching:
                if pg_lab == pg_labels[0]:  # A1 or A1g
                    a1_total += mult * count

        html += f'<div style="font-size:15px;color:#555;margin-bottom:8px">Branching under <b>{pg_name}</b> &mdash; <span style="color:#6a00a8;font-weight:700">{a1_total} independent component{"s" if a1_total != 1 else ""}</span> (trivial irrep {pg_labels[0]})</div>'

        html += '<div style="display:flex;flex-direction:column;gap:6px">'
        for (o3_label, mult, dim), branching in zip(decomp, pg_data):
            ci = label_to_ci.get(o3_label, 0)
            prefix = f"{mult}\u00d7" if mult > 1 else ""
            html += f'<div style="display:flex;align-items:center;gap:8px">'
            html += f'<div style="min-width:80px;text-align:right;font-size:14px;font-weight:700;color:{hex_c[ci]}">{prefix}{o3_label}</div>'
            html += '<div style="color:#999">\u2192</div><div style="display:flex;gap:4px;flex-wrap:wrap">'
            for pg_lab, count in branching:
                is_a1 = (pg_lab == pg_labels[0])
                bg = "#6a00a8" if is_a1 else "#f0f0f0"
                fg = "white" if is_a1 else "#555"
                border = "2px solid #6a00a8" if is_a1 else "1px solid #ddd"
                prefix_pg = f"{count}\u00d7" if count > 1 else ""
                for _ in range(mult):
                    html += f'<div style="padding:3px 10px;border-radius:6px;font-size:13px;font-weight:600;background:{bg};color:{fg};border:{border}">{prefix_pg}{pg_lab}</div>'
            html += '</div></div>'
        html += '</div>'

    html += '</div>'
    return html
