
"""One-page score report from the actual run tape."""
from matplotlib import dates as mdates
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure


def write_test_report(tape, report, output):
    title = "HedgingLab | Test score" if report["configuration"] == "test" else "HedgingLab | Training score"
    fig = Figure(figsize=(8.27, 11.69))
    FigureCanvasAgg(fig)
    fig.subplots_adjust(left=.16, right=.90, top=.79, bottom=.14, hspace=.40)
    fig.text(.10, .93, title, size=21, weight="bold", color="#173452")
    fig.text(.10, .89, f"{report['first']} to {report['last']}  |  {report['n']} sessions  |  {report['mode']}",
             size=11, color="#395369")
    fig.text(.10, .84, f"Mean squared daily P&L    {report['mse']:,.2f} USD²", size=13, weight="bold")
    value, squared = fig.subplots(2, 1, sharex=True)
    value.plot(tape.index, tape.portfolio_value / 1e6, color="#176b81", lw=1.5)
    value.set_title("Portfolio value", loc="left")
    value.set_ylabel("USD millions")
    squared.plot(tape.index, tape.hedged_pnl.pow(2) / 1e9, color="#9d4926", lw=1.3)
    squared.set_title("Squared daily P&L", loc="left")
    squared.set_ylabel("USD² billions")
    dates = mdates.AutoDateLocator(minticks=4, maxticks=8)
    squared.xaxis.set_major_locator(dates)
    squared.xaxis.set_major_formatter(mdates.ConciseDateFormatter(dates))
    for ax in (value, squared):
        ax.grid(axis="y", alpha=.22)
        ax.spines[["top", "right"]].set_visible(False)
    close = "Terminal inventory closed." if report["fully_closed"] else "Terminal inventory outstanding. See the run summary."
    fig.text(.10, .07, f"The score includes the inception session. {close}", size=9, color="#395369")
    fig.savefig(output, format="pdf")

