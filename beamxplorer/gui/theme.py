"""NANYTE brand theme — the ONE place hex colours and the type scale live.

Canon: ClaudeOS wiki/brandbook.md. ONE orange #F47920 (pressed #D4640F).
The legacy in-app oranges and any generic web-orange are FORBIDDEN here —
tests/test_gui_theme.py greps gui/ source for those literals to enforce it,
so this file must never spell them out.

`theme` constants import without a Tk root. `apply_ttk_style(root)` wires a
'clam'-based ttk.Style once the root exists (and pulls font families from
beamxplorer.gui.fonts).
"""

from __future__ import annotations

# ---------------------------------------------------------------- palette

# The single brand orange and its pressed/hover shade.
ORANGE = "#F47920"
ORANGE_PRESSED = "#D4640F"
ORANGE_SOFT = "#FCE4D2"          # tint for subtle fills / selection bg

# Neutrals (brandbook graphite family).
GRAPHITE = "#1A1A1C"             # masthead / darkest chrome
SLATE = "#383D4E"               # secondary dark chrome
INK = "#1C1C1C"                 # primary text
INK_SECONDARY = "#4A4A4A"       # secondary text
MUTED = "#777777"               # muted text / disabled
BORDER = "#CCCCCC"              # card / control borders
BORDER_SOFT = "#E7E7E7"         # hairline separators
BG = "#F7F7F7"                  # window background
CARD = "#FFFFFF"                # section/card background
CARD_ALT = "#FAFAFA"            # zebra / inset panels

# Status accents (used sparingly, on controls only — never on chrome).
GREEN = "#27AE60"
RED = "#FF0000"
RED_BANNER = "#C8102E"          # e-stop banner fill (deep, legible on white)
AMBER = "#E8A317"

# On-dark text.
ON_DARK = "#FFFFFF"
ON_DARK_MUTED = "#B8B8BC"

# ---------------------------------------------------------------- spacing

# Even 8 px vertical rhythm (brandbook). Use these, not ad-hoc pixel values.
PAD = 8
PAD_S = 4
PAD_L = 16
PAD_XL = 24

ACCENT_BAR = 4                  # orange left border on section cards
MASTHEAD_TOP = 3                # orange top border on the masthead

# ---------------------------------------------------------------- type

# Tk negative sizes = pixels. Type scale 13/12/11/10 (integers — Tk rounds).
FS_LG = 13
FS_MD = 12
FS_SM = 11
FS_XS = 10
FS_DISPLAY = 20                 # masthead lockup / big Plex-Mono numerics
FS_TITLE = 12                   # UPPERCASE section titles

# Resolved at apply_ttk_style() time from fonts.load_brand_fonts().
FONT_FAMILY = {
    "display": "Segoe UI",      # heavy — masthead lockup, big numbers
    "bold": "Segoe UI",         # section titles, emphasis
    "semibold": "Segoe UI",     # buttons, chip text
    "body": "Segoe UI",         # labels, body
    "mono": "Consolas",         # positions, values, console
    "mono_med": "Consolas",     # emphasised mono
}


def font(role: str, size: int, *, bold: bool = False):
    """A Tk font tuple (family, -px, [weight]).

    role ∈ display/bold/semibold/body/mono/mono_med. Sizes are px (negated
    for Tk). `bold` only forces a synthetic weight for fallback families —
    the brand families already carry weight in the family name, so callers
    normally pick the role instead.
    """
    fam = FONT_FAMILY.get(role, FONT_FAMILY["body"])
    spec = [fam, -abs(int(size))]
    if bold:
        spec.append("bold")
    return tuple(spec)


# --------------------------------------------------------------- ttk style

def apply_ttk_style(root) -> "object":
    """Configure a 'clam' ttk.Style for the whole app. Idempotent-ish:
    safe to call once after the root window exists. Returns the Style."""
    from tkinter import ttk
    from . import fonts as _fonts

    fams = _fonts.load_brand_fonts()
    FONT_FAMILY.update(fams)

    style = ttk.Style(root)
    try:
        style.theme_use("clam")
    except Exception:               # pragma: no cover - clam is always present
        pass

    body = font("body", FS_MD)
    semibold = font("semibold", FS_MD)
    bold = font("bold", FS_SM)

    root.configure(background=BG)

    style.configure(".", background=BG, foreground=INK,
                    font=body, borderwidth=0, focuscolor=ORANGE)
    style.configure("TFrame", background=BG)
    style.configure("Card.TFrame", background=CARD)
    style.configure("CardAlt.TFrame", background=CARD_ALT)
    style.configure("Masthead.TFrame", background=GRAPHITE)
    style.configure("Accent.TFrame", background=ORANGE)
    style.configure("Sep.TFrame", background=BORDER_SOFT)

    style.configure("TLabel", background=BG, foreground=INK, font=body)
    style.configure("Card.TLabel", background=CARD, foreground=INK, font=body)
    style.configure("Muted.TLabel", background=CARD, foreground=MUTED,
                    font=font("body", FS_SM))
    style.configure("Secondary.TLabel", background=CARD,
                    foreground=INK_SECONDARY, font=font("body", FS_SM))
    style.configure("SectionTitle.TLabel", background=CARD, foreground=INK,
                    font=font("bold", FS_TITLE))
    style.configure("Masthead.TLabel", background=GRAPHITE,
                    foreground=ON_DARK, font=body)
    style.configure("MastheadMuted.TLabel", background=GRAPHITE,
                    foreground=ON_DARK_MUTED, font=font("mono", FS_SM))
    style.configure("Mono.TLabel", background=CARD, foreground=INK,
                    font=font("mono", FS_MD))
    style.configure("BigMono.TLabel", background=CARD, foreground=INK,
                    font=font("mono_med", FS_DISPLAY))
    style.configure("StatusBar.TLabel", background=SLATE,
                    foreground=ON_DARK, font=font("mono", FS_SM))

    # Buttons -------------------------------------------------------------
    style.configure("TButton", font=semibold, foreground=INK,
                    background=CARD, bordercolor=BORDER, borderwidth=1,
                    relief="solid", padding=(PAD_L, PAD))
    style.map("TButton",
              background=[("pressed", BORDER_SOFT), ("active", "#F5F5F5"),
                          ("disabled", CARD)],
              bordercolor=[("active", ORANGE), ("disabled", BORDER_SOFT)],
              foreground=[("disabled", MUTED)])

    style.configure("Accent.TButton", font=semibold, foreground=ON_DARK,
                    background=ORANGE, bordercolor=ORANGE, relief="flat",
                    padding=(PAD_L, PAD))
    style.map("Accent.TButton",
              background=[("pressed", ORANGE_PRESSED),
                          ("active", ORANGE_PRESSED),
                          ("disabled", "#E7C6AC")],
              foreground=[("disabled", "#FBEFE4")])

    style.configure("Danger.TButton", font=font("bold", FS_MD),
                    foreground=ON_DARK, background=RED_BANNER,
                    bordercolor=RED_BANNER, relief="flat",
                    padding=(PAD_L, PAD_L))
    style.map("Danger.TButton",
              background=[("pressed", "#9E0C24"), ("active", "#A50D26")])

    style.configure("Ghost.TButton", font=semibold, foreground=INK_SECONDARY,
                    background=CARD_ALT, bordercolor=BORDER, borderwidth=1,
                    relief="solid", padding=(PAD, PAD_S))
    style.map("Ghost.TButton",
              background=[("pressed", ORANGE_SOFT), ("active", "#F0F0F0")],
              bordercolor=[("active", ORANGE)],
              foreground=[("active", INK)])

    # Notebook ------------------------------------------------------------
    style.configure("TNotebook", background=BG, borderwidth=0, tabmargins=0)
    style.configure("TNotebook.Tab", font=font("bold", FS_SM),
                    padding=(PAD_L, PAD), background=BG, foreground=MUTED,
                    borderwidth=0)
    style.map("TNotebook.Tab",
              background=[("selected", CARD)],
              foreground=[("selected", INK)])

    # Entries / combos ----------------------------------------------------
    style.configure("TEntry", fieldbackground=CARD, foreground=INK,
                    bordercolor=BORDER, insertcolor=INK, padding=PAD_S)
    style.map("TEntry", bordercolor=[("focus", ORANGE)])
    style.configure("Mono.TEntry", fieldbackground=CARD, foreground=INK,
                    bordercolor=BORDER, insertcolor=INK, padding=PAD_S)
    style.map("Mono.TEntry", bordercolor=[("focus", ORANGE)])
    style.configure("TCombobox", fieldbackground=CARD, foreground=INK,
                    bordercolor=BORDER, padding=PAD_S, arrowcolor=INK_SECONDARY)
    style.map("TCombobox", bordercolor=[("focus", ORANGE)])

    style.configure("TCheckbutton", background=CARD, foreground=INK,
                    font=body, focuscolor=CARD)
    style.map("TCheckbutton",
              background=[("active", CARD)],
              indicatorcolor=[("selected", ORANGE), ("!selected", CARD)])

    # Treeview (queue) ----------------------------------------------------
    style.configure("Treeview", background=CARD, fieldbackground=CARD,
                    foreground=INK, font=font("mono", FS_SM),
                    rowheight=24, bordercolor=BORDER)
    style.configure("Treeview.Heading", font=font("bold", FS_XS),
                    background=CARD_ALT, foreground=INK_SECONDARY,
                    relief="flat", padding=PAD_S)
    style.map("Treeview",
              background=[("selected", ORANGE_SOFT)],
              foreground=[("selected", INK)])
    style.map("Treeview.Heading", background=[("active", BORDER_SOFT)])

    # Progressbar ---------------------------------------------------------
    style.configure("Brand.Horizontal.TProgressbar",
                    troughcolor=BORDER_SOFT, background=ORANGE,
                    bordercolor=BORDER_SOFT, lightcolor=ORANGE,
                    darkcolor=ORANGE)

    # Scrollbar (ScrollFrame rails) ---------------------------------------
    # Chrome, not content: a neutral thumb that does not compete with the one
    # orange. It only appears when a rail actually overflows.
    style.configure("Brand.Vertical.TScrollbar",
                    background=BORDER, troughcolor=BG, bordercolor=BG,
                    arrowcolor=INK_SECONDARY, relief="flat", borderwidth=0)
    style.map("Brand.Vertical.TScrollbar",
              background=[("pressed", MUTED), ("active", MUTED)])

    # Scale (fallback only; the cockpit uses BrandSlider canvas control) ---
    style.configure("TScale", background=CARD, troughcolor=BORDER_SOFT)

    return style
