import { useEffect, useRef, useState } from "react";
import { CLI_RUN_COMMAND, DOCKER_RUN_COMMAND, README_URL } from "../lib/constants";
import { copyTextToClipboard } from "../lib/export";

interface NotAnalyzedNoticeProps {
  owner: string;
  name: string;
}

export function NotAnalyzedNotice({ owner, name }: NotAnalyzedNoticeProps) {
  const [copiedTarget, setCopiedTarget] = useState<"docker" | "cli" | null>(null);
  const timerRef = useRef<number | null>(null);

  useEffect(() => {
    return () => {
      if (timerRef.current !== null) {
        window.clearTimeout(timerRef.current);
      }
    };
  }, []);

  const handleCopy = async (kind: "docker" | "cli", text: string): Promise<void> => {
    const ok = await copyTextToClipboard(text);
    if (!ok) {
      return;
    }
    setCopiedTarget(kind);
    if (timerRef.current !== null) {
      window.clearTimeout(timerRef.current);
    }
    timerRef.current = window.setTimeout(() => {
      setCopiedTarget(null);
      timerRef.current = null;
    }, 2000);
  };

  const repoSlug = `${owner}/${name}`;
  const repoUrl = `https://github.com/${repoSlug}`;

  return (
    <section className="not-analyzed-section" aria-label="Repository not yet analyzed">
      <div className="not-analyzed-body">
        <h2 className="not-analyzed-heading">
          GitRisk hasn&apos;t analyzed {repoSlug} on this site yet
        </h2>
        <p className="not-analyzed-copy">
          This static demo serves pre-computed snapshots for seeded repositories.{" "}
          <a
            href={repoUrl}
            target="_blank"
            rel="noreferrer"
            className="header-link"
          >
            View {repoSlug} on GitHub
          </a>
          , or run GitRisk locally using Docker or the CLI:
        </p>

        <div className="command-block">
          <div className="command-bar">
            <span className="command-label">Docker</span>
            <button
              type="button"
              className="text-action-btn"
              onClick={() => void handleCopy("docker", DOCKER_RUN_COMMAND)}
            >
              {copiedTarget === "docker" ? "Copied" : "Copy Docker command"}
            </button>
          </div>
          <pre className="workflow-pre">
            <code>{DOCKER_RUN_COMMAND}</code>
          </pre>
        </div>

        <div className="command-block">
          <div className="command-bar">
            <span className="command-label">CLI</span>
            <button
              type="button"
              className="text-action-btn"
              onClick={() => void handleCopy("cli", CLI_RUN_COMMAND)}
            >
              {copiedTarget === "cli" ? "Copied" : "Copy CLI command"}
            </button>
          </div>
          <pre className="workflow-pre">
            <code>{CLI_RUN_COMMAND}</code>
          </pre>
        </div>

        <p className="not-analyzed-copy">
          Full installation and pull-request workflow steps are in the{" "}
          <a
            href={README_URL}
            target="_blank"
            rel="noreferrer"
            className="header-link"
          >
            GitRisk README
          </a>
          .
        </p>
      </div>
    </section>
  );
}
