"""Cockpit tab views. Each tab is a ttk.Frame subclass taking (master, app)
where `app` is the CockpitApp (exposes `.bridge`, `.root`). Module named
`jobqueue` (not `queue`) to avoid shadowing the stdlib queue module."""
