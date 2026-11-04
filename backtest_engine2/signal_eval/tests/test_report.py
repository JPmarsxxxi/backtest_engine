from signal_eval import metrics as M
from signal_eval import report as RP
from signal_eval.engine import ScoreEngine
from signal_eval.signal import NamedFeature
from .helpers import ENGINE_KW, make_panel


def test_every_plot_has_labels_title_legend_and_reading_sentence(guard):
    p, _, _ = make_panel(guard, strength=0.1, seed=3)
    r = ScoreEngine(p, NamedFeature("signal", sign=1, min_history=0), **ENGINE_KW).run(["EXPLORE", "C1"])
    for fig in (RP.cumulative_score(r, "demo"), RP.block_means(r, "demo"), RP.rank_autocorr_curve(r, "demo", 5)):
        ax = fig.axes[0]
        assert ax.get_xlabel() and ax.get_ylabel() and ax.get_title(loc="left")
        assert ax.get_legend() is not None
        txt = " ".join(t.get_text() for t in fig.texts)
        assert "How to read" in txt and M.NO_PRICES_LINE in txt
