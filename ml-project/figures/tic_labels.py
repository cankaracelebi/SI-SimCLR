"""Display-only relabelling of the pro-inflammatory treatment: data name "A1" -> report name "TIC".

The data (annotations, mut_cond strings, palettes, CSVs) keep "A1 high" / "A1 low"; only text drawn in a
figure is changed. Use `tic_label(s)` on a single string, or `relabel_figure_tic(fig)` right before
`fig.savefig(...)` to rewrite every title, axis/colorbar label, tick label, legend entry and annotation.
"""
import re

import matplotlib.ticker as mticker
from matplotlib.text import Text

_TIC_RULES = [
    (re.compile(r"(?<![A-Za-z0-9])A1H(?![A-Za-z0-9])"), "TIC-H"),   # "VCP_A1H"      -> "VCP_TIC-H"
    (re.compile(r"(?<![A-Za-z0-9])A1L(?![A-Za-z0-9])"), "TIC-L"),   # "CTRL_A1L"     -> "CTRL_TIC-L"
    (re.compile(r"(?<![A-Za-z0-9])A1(?=high|low)"), "TIC "),         # "A1high"       -> "TIC high"
    (re.compile(r"(?<![A-Za-z0-9])A1(?![0-9])"), "TIC"),             # "CTRL_A1 high" -> "CTRL_TIC high"
]


def tic_label(s):
    """Return `s` with the treatment name A1 replaced by TIC (non-strings are returned unchanged)."""
    if not isinstance(s, str):
        return s
    for pat, rep in _TIC_RULES:
        s = pat.sub(rep, s)
    return s


class _TicFormatter(mticker.Formatter):
    """Delegates to the original tick formatter and passes its labels through `tic_label`."""

    def __init__(self, inner):
        self.inner = inner

    def set_axis(self, axis):
        super().set_axis(axis)
        self.inner.set_axis(axis)

    def set_locs(self, locs):
        self.inner.set_locs(locs)

    def __call__(self, x, pos=None):
        return tic_label(self.inner(x, pos))

    def format_ticks(self, values):
        return [tic_label(s) for s in self.inner.format_ticks(values)]

    def get_offset(self):
        return tic_label(self.inner.get_offset())


def relabel_figure_tic(fig):
    """Rewrite all displayed text of `fig` with `tic_label`. Layout is left untouched (call after tight_layout)."""
    for t in fig.findobj(Text):
        new = tic_label(t.get_text())
        if new != t.get_text():
            t.set_text(new)
    # Tick labels are regenerated from the axis formatters at draw time: wrap the formatters that need it.
    for ax in fig.axes:
        for axis in (ax.xaxis, ax.yaxis):
            for fmt, locs, setter in (
                (axis.get_major_formatter(), axis.get_majorticklocs(), axis.set_major_formatter),
                (axis.get_minor_formatter(), axis.get_minorticklocs(), axis.set_minor_formatter),
            ):
                if isinstance(fmt, (_TicFormatter, mticker.NullFormatter)):
                    continue
                labels = fmt.format_ticks(locs)
                if any(tic_label(s) != s for s in labels):
                    setter(_TicFormatter(fmt))
    return fig
