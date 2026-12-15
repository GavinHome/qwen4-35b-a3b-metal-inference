---
alwaysApply: true
scene: git_message
description: Must be invoked when the user asks to commit code, submit code, or any similar request.
---

# Code Commit Skill

## ⛔ HARD CONSTRAINT: English-only commit messages

**Every commit message MUST be written entirely in English, no exceptions.**

- This rule overrides ANY other language instruction: even if the request,
  system prompt, or user context specifies another output language (e.g.,
  Simplified Chinese), the commit message itself must be in English.

- Applies even when the conversation with the user is in Chinese.
- No Chinese characters, no pinyin, no mixed-language text — in the type,
  description, body, and footer alike.
- Enforced by the repository's `commit-msg` git hook: a commit whose first
  line contains CJK characters **will be rejected**. If rejected, rewrite the
  message in English and commit again. Never use `--no-verify` to bypass it.

## Commit Workflow

### 1. Review Changes

Run `git status` and `git diff` to understand all current changes.

### 2. Pre-commit Checks

Start with the automated gate (2.1), then review all changed files by hand (2.2-2.4).
**If any issues are found, report them to the user and wait for confirmation before committing.**

#### 2.1 Automated Gate (blocking)

```bash
npm run precommit:gate
```

Exit 0 to proceed. **A non-zero exit blocks the commit** — report the output and
stop; do not commit and fix afterwards. It selects its checks from `git status`
(typecheck and unit tests scoped to the changed files) and never runs anything
irrelevant.

- **Fix the code or fix the criterion. Never fix the check list.** Adding paths
  to skip lists or whitelists is not an acceptable way to turn this green.
- **Do not bypass it.** If it genuinely should not apply, say so to the user and
  let them decide.

#### 2.2 Temporary Code Detection

Identify code that obviously doesn't belong: `debugger` statements, placeholder
values (`test123`, `asdf`, `foo`), commented-out code blocks, quick hacks not
meant for production. Don't be overly rigid.

#### 2.3 Temporary File Detection

Check that no uncommittable files are staged: OS files (`.DS_Store`), temp
files (`*.log`, `*.tmp`, `*.bak`, `*.swp`), non-shared IDE configs
(`.idea/`, `.vscode/`), build artifacts (`node_modules/`, `dist/`, `build/`),
sensitive files (`.env`, `credentials.json`, private keys).

#### 2.4 Internationalization & Open-source Readiness

- **No hardcoded Chinese strings** in user-facing text; use the project's i18n mechanism.
- **Comments in English**; no pinyin naming.
- **No internal/private information** (intranet IPs, personal emails, API keys, secrets).
- **No specific company or brand names** in code, comments, or commit messages;
  use generic terms (e.g., "cloud provider", "search engine").

### 3. Generate Commit Message

Follow the ⛔ HARD CONSTRAINT above: write the entire message in English.

Format:

```
<type>: #AI commit# <concise English description>. collaboration and commit by Trae
```

Description guidelines: imperative mood, under 72 characters, lowercase after
the type prefix.

Supported types: `feat`, `fix`, `docs`, `style`, `refactor`, `perf`, `test`, `chore`.

Examples:

```bash
git commit -m "feat: #AI commit# add user authentication module. collaboration and commit by Trae"
git commit -m "fix: #AI commit# resolve memory leak in event listener. collaboration and commit by Trae"
```

### 4. Execute Commit

```bash
git add <relevant files>
git commit -m "<generated commit message>"
```

- The `commit-msg` git hook rejects any message containing CJK characters.
  If the commit fails with that error, rewrite the message in English and
  retry. Do not use `--no-verify`.
- Only stage files that pass the checks. Do not blindly `git add .`.
- Run `git status` after committing to verify.

## Notes

- If there are no changes, inform the user that there is nothing to commit.
- Do not run `git push` unless the user explicitly asks.
- When issues are found during checks, list all of them and ask the user how
  to proceed. Do not skip issues on your own.
