import React, { useEffect, useRef, useState } from 'react';
import { createRoot } from 'react-dom/client';
import './style.css';

// 前端只管理输入和展示，不执行数学运算；所有模式统一请求 /api/calculate。
// LABELS 用于把后端工具名转换成中文标题；MODES 同时定义切换按钮和模式说明。
const LABELS = { add: '加法', subtract: '减法', multiply: '乘法', divide: '除法', square: '平方', square_root: '平方根', power: '幂运算', percentage: '百分数', reciprocal: '倒数', negate: '变号', modulo: '取余', factorial: '阶乘', logarithm: '对数', sine: '正弦', cosine: '余弦' };
const EXAMPLES = ['(3 + 5) 的平方，再除以 4', '144 的平方根加上 7 × 8', '200 的 15% 是多少？'];
const KEYS = ['AC', '(', ')', '⌫', 'x²', '√', '%', '÷', '7', '8', '9', '×', '4', '5', '6', '−', '1', '2', '3', '+', '±', '0', '.', '='];
const MODES = {
  function_call: { label: 'Function Calling', hint: '模型选择运算函数，由后端直接执行。' },
  mcp: { label: 'MCP', hint: '连接独立工具服务，通过 MCP 发现并调用运算工具。' },
  cli: { label: 'CLI', hint: '模型生成计算命令，由独立 Python 子进程执行。' },
};

async function getJSON(url) {
  // 历史、配置状态等普通接口使用一次性 JSON；实时计算接口单独使用流式读取。
  const response = await fetch(url);
  if (!response.ok) throw new Error('读取失败，请检查后端服务');
  return response.json();
}

function App() {
  // input/mode 是下一次请求的输入；events 是运行中增量事件，trace 是最终完整快照。
  const [input, setInput] = useState('');
  const [health, setHealth] = useState(null);
  const [history, setHistory] = useState([]);
  const [events, setEvents] = useState([]);
  const [trace, setTrace] = useState(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState('');
  const [tab, setTab] = useState('steps');
  const [phase, setPhase] = useState('等待输入');
  const [tools, setTools] = useState([]);
  const [mode, setMode] = useState('function_call');
  const inputRef = useRef(null);
  // React 状态更新并非立即生效，用 ref 同步锁住请求，防止快速连按等号重复提交。
  const lock = useRef(false);

  async function refreshHistory() { setHistory(await getJSON('/api/trajectories')); }
  useEffect(() => {
    // 页面首次加载时并行读取独立信息；这里只判断配置存在，不会发起付费的模型请求。
    Promise.all([getJSON('/api/health'), getJSON('/api/tools'), getJSON('/api/trajectories')])
      .then(([h, t, rows]) => { setHealth(h); setTools(t); setHistory(rows); })
      .catch(e => setError(e.message));
  }, []);

  function onEvent(event) {
    // final 附带后端的完整轨迹；其他事件先增量展示，不必等整个计算结束。
    if (event.type === 'final') {
      setTrace(event.trajectory);
      setPhase(event.trajectory.status === 'completed' ? '计算完成' : '计算未完成');
      if (event.trajectory.error) setError(event.trajectory.error);
    } else {
      setEvents(old => [...old, event]);
      if (event.type === 'model_start') setPhase(`第 ${event.round} 轮 · 模型选择工具`);
      if (event.type === 'transport_start') setPhase(`正在连接 ${MODES[event.mode]?.label || event.mode}`);
      if (event.type === 'tool_start') setPhase(`正在执行 ${LABELS[event.tool] || event.tool}`);
      if (event.type === 'error') setError(event.message);
    }
  }

  async function calculate() {
    // 提交后锁定输入与模式。后端会在每一步落盘，断线后可从历史记录查看已完成部分。
    if (lock.current || !input.trim()) return;
    lock.current = true;
    setBusy(true); setError(''); setTrace(null); setEvents([]); setTab('steps'); setPhase('正在连接模型');
    let reader;
    try {
      const response = await fetch('/api/calculate', {
        method: 'POST', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ question: input.trim(), mode }),
      });
      if (!response.ok) throw new Error(`请求失败（${response.status}）`);
      reader = response.body.getReader();
      const decoder = new TextDecoder();
      let buffer = '', completed = false;
      while (true) {
        const { done, value } = await reader.read();
        // 网络数据块不等于 SSE 事件，也可能把一个中文字节拆开。
        // TextDecoder 的 stream 保留不完整字符，buffer 保留尚未收齐的事件。
        buffer += decoder.decode(value || new Uint8Array(), { stream: !done });
        const frames = buffer.split('\n\n'); buffer = frames.pop();
        for (const frame of frames) {
          // SSE 以空行分帧；仅处理 data 行，自动忽略后端发送的 heartbeat 注释。
          const line = frame.split('\n').find(line => line.startsWith('data: '));
          if (line) { const event = JSON.parse(line.slice(6)); onEvent(event); if (event.type === 'final') completed = true; }
        }
        if (done) break;
      }
      if (!completed) throw new Error('连接已结束。已执行步骤会保存在历史记录中，请刷新历史查看。');
    } catch (e) { setError(e.message); setPhase('连接或请求失败'); }
    finally {
      // 无论成功、断线或解析异常都释放读取器与提交锁，再刷新磁盘上的历史摘要。
      reader?.releaseLock(); lock.current = false; setBusy(false);
      try { await refreshHistory(); } catch (e) { setError(old => old || e.message); }
    }
  }

  function keypress(key) {
    // 按钮只是编辑表达式字符串；等号才发送请求，平方/平方根也不在浏览器内计算。
    if (key === '=') { calculate(); return; }
    if (key === 'AC') setInput('');
    else if (key === '⌫') setInput(old => old.slice(0, -1));
    else if (key === 'x²') setInput(old => old ? `(${old})²` : '');
    else if (key === '√') setInput(old => old ? `√(${old})` : '√(');
    else if (key === '±') setInput(old => old ? `-(${old})` : '-');
    else setInput(old => old + ({ '÷': '/', '×': '*', '−': '-' }[key] || key));
    inputRef.current?.focus();
  }

  async function openHistory(id) {
    // 回放时直接展示保存过的轨迹并恢复模式，不重新调用模型，也不重新执行工具。
    if (busy) return;
    try {
      const saved = await getJSON(`/api/trajectories/${id}`);
      setTrace(saved); setEvents(saved.events); setInput(saved.question); setError(saved.error || '');
      setMode(saved.mode || 'function_call');
      setPhase(saved.status === 'completed' ? '历史计算' : saved.status === 'running' ? '执行中 / 上次运行未结束' : '历史失败记录');
    } catch (e) { setError(e.message); }
  }

  // 执行中从事件提取已完成步骤；结束后以后端完整快照为准。
  const steps = trace?.steps || events.filter(e => e.type === 'tool_result');
  const lastResult = [...steps].reverse().find(s => s.ok);
  const traceId = trace?.id || events.find(e => e.trace_id)?.trace_id;
  return <div className="shell">
    <header className="topbar"><a className="brand" href="/"><span className="brand-mark">∑</span>Calculator<span className="brand-light">Lab</span></a><div className="header-right"><span className="lesson">WEEK 09 / TOOL TRANSPORTS</span><span className={`status ${health?.configured ? 'online' : ''}`}><i/>{health === null ? '连接中' : health.configured ? '模型已配置' : '待配置模型'}</span></div></header>
    <main>
      <div className="intro"><div><div className="eyebrow">THINK. CALL. CALCULATE.</div><h1>让计算，每一步都有迹可循<span>。</span></h1><p>用自然语言描述问题，看模型选择工具，再由函数完成准确运算。</p></div><div className="intro-index">01<span>智能计算工作台</span></div></div>
      {health && !health.configured && <div className="notice">开始前，请在 codeV1/.env 中配置 LLM_API_KEY 并重启服务。你仍然可以浏览界面和历史记录。</div>}
      <div className="mode-bar"><div className="mode-options" role="group" aria-label="工具调用方式">{Object.entries(MODES).map(([key, value]) => <button key={key} aria-pressed={mode === key} disabled={busy} className={mode === key ? 'active' : ''} onClick={() => { setMode(key); setTrace(null); setEvents([]); setError(''); setPhase('等待输入'); }}>{value.label}</button>)}</div><p>{MODES[mode].hint}</p></div>
      <div className="workspace">
        <section className="calculator panel"><div className="section-title"><span>计算器</span><span className="small-tag">AI POWERED</span></div>
          <label className="input-label" htmlFor="expression">输入表达式或用中文提问</label>
          <div className="display"><textarea id="expression" ref={inputRef} value={input} onChange={e => setInput(e.target.value)} disabled={busy} placeholder="例如：(12 + 8) × 3" maxLength={2000} onKeyDown={e => { if (e.key === 'Enter' && !e.shiftKey) { e.preventDefault(); calculate(); } }}/><div className="display-footer"><span>{busy ? '计算中…' : 'ENTER 开始计算'}</span><span className="mini-result">{lastResult ? `= ${lastResult.value}` : '准备就绪'}</span></div></div>
          <div className="keypad">{KEYS.map(key => <button key={key} disabled={busy || (key === '=' && !input.trim())} className={`key ${key === '=' ? 'equals' : ['÷', '×', '−', '+'].includes(key) ? 'operator' : ['AC', '(', ')', '⌫', 'x²', '√', '%', '±'].includes(key) ? 'utility' : ''}`} onClick={() => keypress(key)} aria-label={key === '⌫' ? '删除最后一个字符' : key}>{key}</button>)}</div>
          <div className="examples"><span className="input-label">试试这些问题 <span>↗</span></span>{EXAMPLES.map(example => <button key={example} disabled={busy} onClick={() => { setInput(example); inputRef.current?.focus(); }}>{example}<span>→</span></button>)}</div>
        </section>
        <section className="trajectory panel"><div className="section-title"><span>执行轨迹 <span className="count">{steps.length.toString().padStart(2, '0')}</span></span><span className={`live-label ${busy ? 'running' : ''}`}><i/>{phase}</span></div>
          <div className="tabs"><div>{[['steps','执行步骤'],['messages','完整记录'],['tools','可用工具']].map(([key, label]) => <button className={tab === key ? 'selected' : ''} key={key} onClick={() => setTab(key)}>{label}</button>)}</div>{traceId && <a href={`/api/trajectories/${traceId}?download=true`}>导出 JSON ↓</a>}</div>
          {error && <div className="error" role="alert">{error}</div>}
          <div className="trace-content" aria-live="polite">
            {tab === 'tools' ? <div className="tool-grid">{tools.map(tool => <div className="tool-card" key={tool.function.name}><strong>{LABELS[tool.function.name]}</strong><code>{tool.function.name}({tool.function.parameters.required.join(', ')})</code><p>{tool.function.description}</p></div>)}</div> : tab === 'messages' ? <pre className="raw">{JSON.stringify(trace || { events }, null, 2)}</pre> : <>
              {!steps.length && !busy && !error && <div className="empty"><div className="empty-art"><span>ƒ</span><span>→</span><span>✓</span></div><h2>从一个问题开始</h2><p>模型负责选择，工具负责计算。<br/>每次调用的参数、结果和耗时都会记录在这里。</p><div className="flow-label">模型决策 <b>→</b> 函数调用 <b>→</b> 结果观察</div></div>}
              {steps.map((step, i) => <article className={`step ${!step.ok ? 'failed' : ''}`} key={step.call_id || i}><div className="step-number">{String(i + 1).padStart(2, '0')}</div><div className="step-body"><div className="step-heading"><strong>{LABELS[step.operation || step.tool] || step.tool}</strong><span>{step.ok ? '执行成功' : '执行失败'} · {step.latency_ms} ms</span></div><code>{step.transport?.command || `${step.tool}(${step.arguments && typeof step.arguments === 'object' ? Object.entries(step.arguments).map(([k,v]) => `${k}=${v}`).join(', ') : step.raw_arguments})`}</code><div className="transport-detail">{MODES[step.transport?.kind || trace?.mode || mode]?.label}{step.transport?.kind === 'mcp' && ' · tools/call · calculator-tools'}{step.transport?.kind === 'cli' && ` · 子进程退出码 ${step.transport.exit_code ?? '—'}`}</div><div className="observation"><span>观察结果</span><strong>{step.ok ? String(step.value) : step.error}</strong></div></div></article>)}
              {busy && <div className="progress"><span className="spinner"/>{phase}<span className="dots">...</span></div>}
              {trace?.final_answer && <div className="answer"><div className="eyebrow">FINAL ANSWER</div><h2>计算结果</h2><p>{trace.final_answer}</p><div className="answer-meta">{trace.steps.length} 次工具调用 <span>·</span> {(trace.total_ms / 1000).toFixed(2)} 秒 <span>·</span> {trace.total_tokens.prompt + trace.total_tokens.completion} tokens</div></div>}
            </>}
          </div><div className="trace-footer"><span>◉ 轨迹逐步保存至本地</span><span>{health?.model || 'Function Calling'}</span></div>
        </section>
      </div>
      <section className="history-section"><div className="history-heading"><h2>最近的计算 <span>{history.length}</span></h2><button disabled={busy} onClick={() => refreshHistory().catch(e => setError(e.message))}>刷新记录 ↻</button></div>{!history.length ? <p className="history-empty">完成第一次计算后，记录会出现在这里。失败的尝试也会保留。</p> : <div className="history-list">{history.map(row => <button key={row.id} disabled={busy} onClick={() => openHistory(row.id)}><span className={`history-icon ${row.status}`}>{row.status === 'completed' ? '✓' : row.status === 'running' ? '…' : '!'}</span><span className="history-question">{row.question}</span><span className="history-mode">{MODES[row.mode || 'function_call']?.label || row.mode}</span><span className="history-time">{new Date(row.created_at).toLocaleString('zh-CN')}</span><span>↗</span></button>)}</div>}</section>
      <footer className="page-footer"><span>CALCULATOR LAB</span><span>React × ReAct × Function Calling / MCP / CLI</span><span>每一步计算，都有依据。</span></footer>
    </main>
  </div>;
}

createRoot(document.getElementById('root')).render(<App/>);
