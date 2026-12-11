"use client";
import { useEffect, useRef, useState, type FormEvent } from "react";
import { Markdown } from "./markdown";

const API = process.env.NEXT_PUBLIC_API_URL || "http://localhost:8000";

type Hop = { tool: string; input: Record<string, string> };
type Result = { question: string; answer: string; trace: Hop[]; failed?: boolean };

const CODE_FILE = /[\w./-]+\.(?:py|pyi|js|jsx|ts|tsx|go|rs|java|c|cpp|h|md|json|ya?ml)\b/g;

// From the README. An example only fills the field; nothing is spent until Ask.
const EXAMPLES = ["Where is authentication handled?", "What does raise_for_status do?", "Where is the signing logic?"];

// Step keys on the sequencer strip. Grows if an answer ever takes more hops.
const STEPS = 12;

/** Files the answer stands on: what the agent opened, plus paths it cites.
 *  Each carries the hop that read it, if one did, so the list keys back to the trace. */
function citedFiles(r: Result): { file: string; hop?: number }[] {
  const read = new Map<string, number>();
  r.trace.forEach((h, i) => {
    const f = Object.values(h.input)[0];
    if (h.tool === "read_file" && f && !read.has(f)) read.set(f, i + 1);
  });
  const cited = r.answer.replace(/\]\([^)]*\)/g, "]").match(CODE_FILE) ?? [];
  return [...new Set([...read.keys(), ...cited])].map((file) => ({ file, hop: read.get(file) }));
}

const pad = (n: number) => String(n).padStart(2, "0");
const clock = (s: number) => `${pad(Math.floor(s / 60))}:${pad(s % 60)}`;

function Mark() {
  return (
    <svg className="mark" width="18" height="18" viewBox="0 0 18 18" aria-hidden="true">
      <rect x="0.5" y="0.5" width="7.5" height="7.5" className="mark-lit" />
      <rect x="10" y="0.5" width="7.5" height="7.5" />
      <rect x="0.5" y="10" width="7.5" height="7.5" />
      <rect x="10" y="10" width="7.5" height="7.5" />
    </svg>
  );
}

export default function Home() {
  const [repoUrl, setRepoUrl] = useState("");
  const [indexNote, setIndexNote] = useState("");
  const [indexFailed, setIndexFailed] = useState(false);
  // The repo this visitor indexed, sent with every question so another
  // visitor indexing a different repo doesn't change our answers.
  const [repo, setRepo] = useState<string | undefined>();
  // Bring your own key: the API spends the visitor's OpenAI key, never the
  // owner's. Kept in this browser only so it survives a reload.
  const [apiKey, setApiKey] = useState("");
  // Starts from the saved choice, else the OS setting. Null until mounted.
  const [theme, setTheme] = useState<"light" | "dark" | null>(null);

  // Remember the repo across reloads. Storage can be blocked (private mode),
  // in which case we just fall back to the server's active repo.
  useEffect(() => {
    const t = document.documentElement.dataset.theme;
    setTheme(t === "light" || t === "dark" ? t : matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light");
    try {
      setApiKey(localStorage.getItem("openai_key") ?? "");
      const saved = localStorage.getItem("repo");
      if (saved) setRepo(saved);
    } catch {}
  }, []);
  const [q, setQ] = useState("");
  const [result, setResult] = useState<Result | null>(null);
  const [busy, setBusy] = useState(false);
  const [indexing, setIndexing] = useState(false);
  const [activeHop, setActiveHop] = useState<number | undefined>();
  const qRef = useRef<HTMLInputElement>(null);

  // Elapsed seconds for whichever request is running, shown on the display.
  const [secs, setSecs] = useState(0);
  const running = busy || indexing;
  useEffect(() => {
    if (!running) return;
    setSecs(0);
    const id = setInterval(() => setSecs((s) => s + 1), 1000);
    return () => clearInterval(id);
  }, [running]);

  function saveKey(k: string) {
    setApiKey(k);
    try {
      if (k) localStorage.setItem("openai_key", k);
      else localStorage.removeItem("openai_key");
    } catch {}
  }

  const hasKey = !!apiKey.trim();
  const headers = { "Content-Type": "application/json", "X-OpenAI-Key": apiKey.trim() };

  async function indexRepo(e?: FormEvent) {
    e?.preventDefault();
    if (!repoUrl || indexing || !hasKey) return;
    setIndexing(true);
    setIndexFailed(false);
    setResult(null);
    setIndexNote("");
    try {
      const res = await fetch(`${API}/index`, {
        method: "POST",
        headers,
        body: JSON.stringify({ github_url: repoUrl }),
      });
      const data = await res.json().catch(() => ({}));
      if (res.ok) {
        setRepo(data.repo);
        try {
          localStorage.setItem("repo", data.repo);
        } catch {}
      }
      setIndexFailed(!res.ok);
      setIndexNote(res.ok ? `Indexed ${data.chunks} chunks` : data.detail ?? "Indexing failed.");
    } catch {
      setIndexFailed(true);
      setIndexNote(`Could not reach the API at ${API}.`);
    }
    setIndexing(false);
  }

  async function ask(question: string) {
    if (!question || busy || !hasKey) return;
    setQ("");
    setBusy(true);
    setResult({ question, answer: "", trace: [] });
    setActiveHop(undefined);
    try {
      const res = await fetch(`${API}/ask`, {
        method: "POST",
        headers,
        body: JSON.stringify({ question, repo }),
      });
      const data = await res.json().catch(() => ({}));
      setResult({
        question,
        answer: data.answer ?? data.detail ?? "Something went wrong.",
        trace: data.trace ?? [],
        failed: !res.ok,
      });
    } catch {
      setResult({
        question,
        answer: `Could not reach the API at ${API}. Start it with \`uvicorn main:app --reload\`.`,
        trace: [],
        failed: true,
      });
    }
    setBusy(false);
  }

  const done = result && !busy ? result : null;
  const files = done ? citedFiles(done) : [];
  const hops = done?.trace ?? [];
  const steps = Math.max(STEPS, hops.length);
  function toggleTheme() {
    const next = theme === "dark" ? "light" : "dark";
    document.documentElement.dataset.theme = next;
    try {
      localStorage.setItem("theme", next);
    } catch {}
    setTheme(next);
  }

  const status = indexing ? "Indexing" : busy ? "Thinking" : "Ready";

  return (
    <div className="deck">
      <header className="bar">
        <h1 className="brand">
          <Mark />
          <span className="brand-name" aria-label="Repo Q&A Agent">
            repo<span className="brand-slash">/</span>qa
          </span>
        </h1>
        <p className="readout">
          <span className={`led${running ? " is-on" : ""}`} aria-hidden="true" />
          {status}
          {running && (
            <span className="num" aria-hidden="true">
              {clock(secs)}
            </span>
          )}
        </p>
        {theme && (
          <button
            type="button"
            className="theme"
            onClick={toggleTheme}
            aria-label={`Switch to ${theme === "dark" ? "light" : "dark"} mode`}
          >
            <span className="theme-mark" aria-hidden="true" />
            {theme === "dark" ? "Dark" : "Light"}
          </button>
        )}
        <a className="src" href="https://github.com/zaid-brk/repo-qa-agent" target="_blank" rel="noreferrer">
          Source
          <span aria-hidden="true">↗</span>
        </a>
      </header>

      <main className="grid">
        <section className="mod m-key">
          <div className="mod-h">
            <span className="mod-n">01</span>
            <label htmlFor="key">OpenAI key</label>
            <a className="mod-meta" href="https://platform.openai.com/api-keys" target="_blank" rel="noreferrer">
              Get one
            </a>
          </div>
          <input
            id="key"
            className="field"
            type="password"
            placeholder="sk-..."
            autoComplete="off"
            spellCheck={false}
            value={apiKey}
            onChange={(e) => saveKey(e.target.value)}
          />
        </section>

        <form className="mod m-repo" onSubmit={indexRepo}>
          <div className="mod-h">
            <span className="mod-n">02</span>
            <label htmlFor="repo-url">Repository</label>
            {repo && <span className="mod-meta path">{repo}</span>}
          </div>
          <div className="row">
            <input
              id="repo-url"
              className="field"
              inputMode="url"
              placeholder="https://github.com/pallets/itsdangerous"
              spellCheck={false}
              value={repoUrl}
              onChange={(e) => setRepoUrl(e.target.value)}
            />
            <button className="key" type="submit" disabled={!repoUrl || indexing || !hasKey}>
              Index
            </button>
          </div>
          <p className={`note${indexFailed ? " is-error" : ""}`} aria-live="polite">
            {indexing ? (
              <>
                <span className="led is-on" aria-hidden="true" />
                Indexing
              </>
            ) : (
              indexNote || (!hasKey && "Add your key first.")
            )}
          </p>
        </form>

        <form
          className="mod m-ask"
          onSubmit={(e) => {
            e.preventDefault();
            ask(q);
          }}
        >
          <div className="mod-h">
            <span className="mod-n">03</span>
            <label htmlFor="question">Question</label>
          </div>
          <div className="row">
            <input
              ref={qRef}
              id="question"
              className="field field-lg"
              placeholder="Where is the signing logic?"
              autoComplete="off"
              value={q}
              onChange={(e) => setQ(e.target.value)}
            />
            <button className="key key-go" type="submit" disabled={busy || !q || !hasKey}>
              Ask
            </button>
          </div>
        </form>

        <section className={`mod m-out${done?.failed ? " is-failed" : ""}`} aria-labelledby="out-h" aria-busy={busy}>
          <div className="mod-h">
            <span className="mod-n">04</span>
            <h2 id="out-h">Answer</h2>
          </div>
          {result ? (
            <div aria-live="polite">
              <p className="q">{result.question}</p>
              {busy ? (
                <p className="note">
                  <span className="led is-on" aria-hidden="true" />
                  Thinking
                </p>
              ) : (
                <>
                  {result.failed && <p className="flag">Error</p>}
                  <Markdown text={result.answer} />
                </>
              )}
            </div>
          ) : (
            <>
              <p className="empty" id="try-h">Try</p>
              <ul className="tries" aria-labelledby="try-h">
                {EXAMPLES.map((ex) => (
                  <li key={ex}>
                    <button
                      type="button"
                      className="try"
                      onClick={() => {
                        setQ(ex);
                        qRef.current?.focus();
                      }}
                    >
                      {ex}
                    </button>
                  </li>
                ))}
              </ul>
            </>
          )}
        </section>

        <section className="mod m-trace" aria-labelledby="trace-h">
          <div className="mod-h">
            <span className="mod-n">05</span>
            <h2 id="trace-h">Trace</h2>
            <span className="mod-meta num">
              {pad(hops.length)} {hops.length === 1 ? "hop" : "hops"}
            </span>
          </div>
          <ol className={`steps${busy ? " is-running" : ""}`} aria-hidden="true">
            {Array.from({ length: steps }, (_, i) => (
              <li
                key={i}
                className={`${i < hops.length ? "is-used" : ""}${activeHop === i + 1 ? " is-lit" : ""}`}
                style={{ animationDelay: `${i * 90}ms` }}
              />
            ))}
          </ol>
          {hops.length > 0 && (
            <ol className="hops">
              {hops.map((h, i) => (
                <li
                  key={i}
                  className={activeHop === i + 1 ? "is-lit" : undefined}
                  style={{ animationDelay: `${i * 50}ms` }}
                  onMouseEnter={() => setActiveHop(i + 1)}
                  onMouseLeave={() => setActiveHop(undefined)}
                >
                  <span className="hop-n num">{pad(i + 1)}</span>
                  <span className="hop-tool">{h.tool}</span>
                  <span className="hop-arg">{Object.values(h.input)[0] ?? ""}</span>
                </li>
              ))}
            </ol>
          )}
          {done && !done.failed && hops.length === 0 && <p className="note">No tool calls</p>}
        </section>

        <section className="mod m-files" aria-labelledby="files-h">
          <div className="mod-h">
            <span className="mod-n">06</span>
            <h2 id="files-h">Files</h2>
            <span className="mod-meta num">{pad(files.length)}</span>
          </div>
          {files.length > 0 && (
            <ol className="files">
              {files.map(({ file, hop }, i) => (
                <li
                  key={file}
                  className={hop && activeHop === hop ? "is-lit" : undefined}
                  onMouseEnter={() => setActiveHop(hop)}
                  onMouseLeave={() => setActiveHop(undefined)}
                >
                  <span className="num">{pad(i + 1)}</span>
                  <code>{file}</code>
                  <span className="file-hop num">{hop ? `hop ${pad(hop)}` : "cited"}</span>
                </li>
              ))}
            </ol>
          )}
        </section>
      </main>
    </div>
  );
}
