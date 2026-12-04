
import os
from pathlib import Path
from textwrap import fill
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib import dates as mdates

root=Path(os.environ["HEDGE_AUDIT_INPUT"])
out=root/"output/independent_final_audit/HedgingLab_Training_Report.pdf"
tape=pd.read_csv("replay_normal/submission_daily.csv",index_col="date",parse_dates=True,low_memory=False)
navy="#173452"
ink="#263c4d"
accent="#176b81"
fig=None

def page(n, title, caption):
    global fig
    fig=plt.figure(figsize=(8.27,11.69),facecolor="white")
    fig.text(.10,.945,"HEDGINGLAB  /  COMPUTATIONAL FINANCE",size=9,color=accent,weight="bold")
    fig.text(.10,.881,title,size=24,color=navy,weight="bold")
    fig.text(.10,.844,caption,size=10,color=ink)
    fig.text(.10,.05,f"PCHIP benchmark   /   Training sample   /   {n} of 4",size=9,color=ink)

def para(y,title,body):
    fig.text(.10,y,title,color=accent,size=13,weight="bold")
    text=fill(body,98)
    fig.text(.10,y-.025,text,va="top",linespacing=1.5,color=ink,size=10.4)
    return y-.083-.023*(text.count("\n")+1)

def chart(position,x,y,ylabel,title,color=accent):
    ax=fig.add_axes(position)
    ax.plot(x,y,color=color,lw=1.2)
    ax.set_ylabel(ylabel,color=ink)
    ax.set_title(title,loc="left",color=navy,pad=9)
    ax.spines[["top","right"]].set_visible(False)
    ax.grid(axis="y",alpha=.22)
    locator=mdates.AutoDateLocator(minticks=4,maxticks=7)
    ax.xaxis.set_major_locator(locator)
    ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(locator))

def save(pdf):
    pdf.savefig(fig)
    plt.close(fig)

with PdfPages(out) as pdf:
    page(1,"Asian collar and fixing rule","Trade date 6 January 2020   |   1,000,000 bbl   |   USD")
    y=para(.775,"Contract and signs","The market maker is long the Asian put and short the Asian call. The fixed call strike is USD 78/bbl, with the put strike set to USD 44.302772087/bbl so the two model premiums agree at inception. The settlement payoff per barrel is max(K_put - A, 0) - max(A - K_call, 0).")
    y=para(y,"Calendar","A is the equally weighted mean of 20 ICE settlements. Apr21 supplies the 18 business-day fixings through 24 February 2021. May21 supplies 25 and 26 February. The last fixing and scoring session is Friday 26 February. The 28 February deadline of the window falls on a Sunday. The replay has 297 sessions.")
    y=para(y,"Risk-neutral dynamics","Each futures price follows a driftless GBM between valuation and the remaining fixings. At each valuation a rolling Pearson correlation uses up to 60 paired log returns, with a minimum of 20 returns. The inception fallback is 0.8. For logs of two fixings, covariance equals rho_ij times the two volatilities times their shared time from valuation. The level covariance follows from multiplying the forwards by exp(log covariance) - 1.")
    para(y,"Moment matching","Known settlements are fixed. With N total and n remaining fixings, the option on the residual average uses strike (N K - sum of observed fixings) / n and scale n/N. Its fitted lognormal has mean equal to the residual average forward and log variance log(1 + Var/Mean^2). At maturity the signed intrinsic value is calculated from the realized arithmetic mean.")
    save(pdf)

    page(2,"Calibration and trading","Daily close   |   Distinct put and call hedges")
    y=para(.775,"Volatility","We invert undiscounted Black-76 on liquid options after excluding crossed markets and quotes outside pricing bounds. Under ideal futures-style margining and martingale futures, the convex exercise payoff has a submartingale value, motivating the European proxy for IV. Actual early exercise and discretionary assignment are unobserved. We fit separate PCHIP smiles with flat endpoint extrapolation and preserve log-moneyness when mapping each Asian leg to the equivalent vanilla strike.")
    y=para(y,"Positions","We offset the individual put and call vegas in integer vanilla lots. Options are selected by distance to their respective equivalent strikes, subject to liquidity, expiry and strike bands. If the second future lacks a suitable option, a proxy uses causal IV and price regressions. Theory and realized inventory are tracked separately. The second future offsets remaining delta. The front is normally zero voluntarily. Contracts arising from exercise stay in inventory until an actual close or final settlement.")
    y=para(y,"Funding and execution","All hedge contracts are treated as futures-style. Prior inventory earns settlement-to-settlement P&L. Trades contribute signed quantity times settlement less the relevant ask or bid. The strategy accrues USD cash using overnight SOFR ACT/360, with prior published SOFR as the flat short-rate proxy for discounting the collar.")
    para(y,"Missing quotes","The valuation of an option with no valid settlement can use a same-day, same-expiry estimate from other liquid strikes. Such marks feed simulated variation margin and are tracked. Orders still require an executable side. Benchmark results include 448 model marks on 224 days. Assumptions of sufficient quantity at the quoted price and contemporaneous EOD data apply.")
    save(pdf)

    page(3,"Training results","Score uses every session from 6 January 2020 to 26 February 2021")
    fig.text(.10,.775,"443.806m USD²",size=19,weight="bold",color=navy)
    fig.text(.10,.751,"Mean squared daily P&L",size=9,color=ink)
    fig.text(.43,.775,"21,067 USD",size=19,weight="bold",color=navy)
    fig.text(.43,.751,"Daily RMSE",size=9,color=ink)
    fig.text(.70,.775,"434,380 USD",size=17,weight="bold",color=navy)
    fig.text(.70,.751,"Execution cost",size=9,color=ink)
    chart([.16,.43,.75,.23],tape.index,tape.portfolio_value/1e6,"USD millions","Portfolio value")
    chart([.16,.16,.75,.20],tape.index,tape.hedged_pnl.pow(2)/1e9,"USD² billions","Squared daily P&L","#9d4926")
    fig.text(.10,.089,"The entry P&L is -292,620 USD. The opening cost contributes about 65% of the squared-P&L sum.",
             color=ink,size=9)
    save(pdf)

    page(4,"Replication and limitations","Use normal mode for the prescribed strategy")
    y=para(.775,"Reproduction","Use the accompanying Python 3.12 package and its README. Run the normal strategy from the raw Excel and Parquet market files and the included training SOFR series. The included reference tape is compared only after the orders and P&L are computed. All positions are closed by the last scoring session in this sample.")
    y=para(y,"Numerical validation","An independent exact GBM simulation with antithetic paths and a geometric-average control variate gives an inception collar value of about -0.00277 USD/bbl under the fitted vols and fixed strike. The difference is attributable to the moment approximation. Long maturities with extreme negative correlation and high volatility can produce materially larger approximation error.")
    y=para(y,"Out-of-sample setup","Issue on 6 April 2021. Use December 2022 and January 2023 futures, recalibrate with the same code, and solve the put strike again. The 21 October fixings roll on Friday 28 October and the score stops on Monday 31 October. The same runner generates the required one-page test report. No reserved market observations were used in this validation.")
    y=para(y,"Sources","HedgingLab, Sections 1–3 and Annexes A–B. Pricing the Energy Asian/Basket Zero-Cost Collar, Sections 1–7. ICE Brent Crude Futures (product 219) and Brent Crude American-style Options (product 218). Federal Reserve Bank of New York SOFR publication and methodology.")
    save(pdf)
print(out)

