"""NANYTE cockpit GUI for the BeamXplorer SDK.

Launch with ``python -m beamxplorer.gui`` (or the ``beamxplorer-gui``
console script). ``--sim`` runs against the bundled offline simulator
(``python -m beamxplorer.gui.simserver`` starts it standalone).

IMPORTANT: this module must stay import-light. Importing ``beamxplorer.gui``
must NOT pull in tkinter (tests/test_import_clean.py enforces it) — all
tkinter imports live in the submodules that actually build UI (app, theme,
widgets, tabs), which only load when the GUI is launched.
"""
