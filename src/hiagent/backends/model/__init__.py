"""Model runtimes: the chat models hiAgent drives one turn at a time.

A model runtime exposes the :class:`~hiagent.backends.model.base.Backend` / ``Session`` interface
(``open()`` then ``begin``/``answer``/``nudge``); hiAgent holds the loop (:mod:`hiagent.agents._loop`).
This is one of two runtime kinds under :mod:`hiagent.backends`; the other, :mod:`hiagent.backends.harness`,
is an external CLI that holds its own loop.
"""
