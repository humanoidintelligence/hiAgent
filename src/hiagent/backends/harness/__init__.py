"""Harness runtimes: external CLI agents that hold their own loop.

The other runtime kind under :mod:`hiagent.backends`. Where a model runtime
(:mod:`hiagent.backends.model`) is driven one turn at a time by hiAgent's loop, a *harness* is an
external agent CLI (Claude Code, Codex CLI, dsh, or a user's own) that runs the whole episode
itself: hiAgent hands it the task, tools and workspace once and gets a result back, so these do not
go through :mod:`hiagent.agents._loop`.

Nothing is wired here yet — only :mod:`hiagent.backends.model` is implemented. This package holds
the interface (:mod:`hiagent.backends.harness.base`) that a concrete harness such as a
``claude_code`` adapter will implement when one is built.
"""
