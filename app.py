import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from traffic import forecast as fc

FORECAST, ACTUAL, MUTED, GRID, INK = "#00795c", "#c2570c", "#a9b8b1", "#e3e9e6", "#14211c"
DAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
MONTHS = ["January", "February", "March", "April", "May", "June", "July", "August", "September",
          "October", "November", "December"]

st.set_page_config(page_title="Next-hour traffic forecast", page_icon=":material/traffic:", layout="wide")
st.html("""<style>
.block-container{max-width:1080px;padding-top:4.2rem}
.sign{background:#00694f;color:#fff;border-radius:14px;padding:26px 30px;box-shadow:inset 0 0 0 5px #00694f,inset 0 0 0 7px #ffffffd9}
.sign h1{color:#fff;font-size:clamp(28px,4.6vw,46px);line-height:1.1;letter-spacing:-.02em;margin:0 0 8px;padding:0}
.sign p{margin:0;font-size:17px;max-width:62ch;line-height:1.5}
</style>""")


@st.cache_resource
def load():
    report, model, counts = fc.load_report(), fc.load_model(), fc.load_counts()
    return report, model, fc.unseen_hours(model, counts, report), fc.typical_week(counts, report)


report, model, unseen, week = load()
best = report["test"][report["best"]]["mae"]


def clock(hour: int) -> str:
    return f"{hour % 12 or 12} {'am' if hour < 12 else 'pm'}"


def show(figure: go.Figure, height: int, **layout) -> None:
    figure.update_layout(**{**dict(
        height=height, margin=dict(l=8, r=8, t=36, b=8), plot_bgcolor="#fff", paper_bgcolor="#fff",
        font=dict(color=INK, size=14), legend=dict(orientation="h", y=1.02, yanchor="bottom", x=0),
        hoverlabel=dict(bgcolor="#fff", font_size=14)), **layout})
    figure.update_xaxes(automargin=True, zeroline=False)
    figure.update_yaxes(automargin=True)
    st.plotly_chart(figure, width="stretch", config={"displayModeBar": False}, theme=None)


st.html(f"""<div class="sign"><h1>Next-hour traffic forecast</h1>
<p>Predicts how many vehicles will pass in the next hour on Interstate 94 westbound, between Minneapolis and St Paul.
On months it had never seen, it was off by {best:.0f} vehicles on average.</p></div>""")

replay, try_it, patterns, quality = st.tabs(["Replay a day", "What if", "Weekly pattern", "How good is it"])

with replay:
    full = unseen.groupby(unseen.index.date).size()
    full = full[full >= 20].index
    left, right = st.columns([1, 2], gap="large")
    day = left.selectbox("Day", full, index=list(full).index(pd.Timestamp("2018-06-14").date()),
                         format_func=lambda d: f"{d:%a} {d.day} {d:%b %Y}",
                         help="Only days the model did not learn from")
    rows = unseen[unseen.index.date == day]
    hours = list(rows["hour"])
    hour = right.select_slider("Hour", hours, value=17 if 17 in hours else hours[len(hours) // 2], format_func=clock)
    now = rows[rows["hour"] == hour].iloc[0]
    a, b, c = st.columns(3)
    a.metric("Forecast", f"{now.forecast:,.0f}")
    b.metric("Actually counted", f"{now.actual:,.0f}")
    c.metric("Off by", f"{abs(now.actual - now.forecast):,.0f}")

    grid = rows.set_index("hour").reindex(range(24))  # a missing hour stays a gap
    labels = [clock(h) for h in grid.index]
    figure = go.Figure()
    for _, part in rows.groupby((rows["hour"].diff() != 1).cumsum()):
        figure.add_scatter(x=[*part["hour"], *part["hour"][::-1]], y=[*part["high"], *part["low"][::-1]], fill="toself",
                           fillcolor="rgba(0,121,92,.14)", line_width=0, hoverinfo="skip", showlegend=False)
    figure.add_scatter(x=grid.index, y=grid["forecast"], name="Forecast", mode="lines", customdata=labels,
                       line=dict(color=FORECAST, width=2.5), hovertemplate="%{y:,.0f}")
    figure.add_scatter(x=grid.index, y=grid["actual"], name="Actually counted", mode="markers", customdata=labels,
                       marker=dict(color=ACTUAL, size=9, line=dict(color="#fff", width=1.5)), hovertemplate="%{y:,.0f}")
    figure.add_vline(x=hour, line=dict(color=INK, width=1, dash="dot"))
    show(figure, 400, hovermode="x unified",
         xaxis=dict(tickvals=list(range(0, 24, 4)), ticktext=[clock(h) for h in range(0, 24, 4)], range=[-.6, 23.6],
                    showgrid=False, fixedrange=True, unifiedhovertitle=dict(text="<b>%{customdata}</b>")),
         yaxis=dict(title="Vehicles per hour", rangemode="tozero", gridcolor=GRID, tickformat=",", fixedrange=True, zeroline=False))
    st.caption(f"Each forecast is made one hour ahead. The shaded band held the real count {report['margin_coverage']:.0%} "
               "of the time on unseen months.")
    with st.expander("See the numbers"):
        table = rows[["forecast", "low", "high", "actual"]].round().astype(int)
        table.insert(0, "hour", [clock(h) for h in rows["hour"]])
        st.dataframe(table, hide_index=True, width="stretch", column_config={
            "hour": "Hour", "forecast": "Forecast", "low": "Band from", "high": "Band to", "actual": "Actually counted"})

with try_it:
    st.write("Pick an hour, then make the road busier or quieter than usual in the two hours before it.")
    a, b, c = st.columns(3)
    weekday = a.selectbox("Weekday", range(7), format_func=DAYS.__getitem__, index=1)
    at = b.selectbox("Hour to forecast", range(24), format_func=clock, index=8)
    month = c.selectbox("Month", range(1, 13), format_func=lambda m: MONTHS[m - 1], index=4)
    change = st.slider("Traffic in the last two hours, compared with usual", -50, 50, 0, 5, format="%+d%%")
    result = fc.what_if(model, week, report, weekday, at, month, change / 100)
    normal = fc.what_if(model, week, report, weekday, at, month, 0)
    a, b = st.columns(2)
    a.metric(f"Forecast for {DAYS[weekday]}, {clock(at)}", f"{result.forecast:,.0f} vehicles",
             delta=f"{result.forecast - normal.forecast:+,.0f} compared with a usual day" if change else None, delta_color="off")
    b.metric("Likely between", f"{result.low:,.0f} and {result.high:,.0f}")
    st.caption("Yesterday and last week are taken as usual days. Big changes are rare in the data, so trust them less.")

with patterns:
    peak_day, peak_hour = week.stack().idxmax()
    st.write(f"The busiest hour of a usual week starts at **{clock(peak_hour)} on {DAYS[peak_day]}**, with about "
             f"{week.max().max():,.0f} vehicles.")
    figure = go.Figure(go.Heatmap(
        z=week.to_numpy(), x=list(range(24)), y=[d[:3] for d in DAYS], xgap=2, ygap=2,
        colorscale=[[0, "#eaf4f0"], [.35, "#93cdb9"], [.7, "#2b9678"], [1, "#00442f"]],
        customdata=[[f"{day}, {clock(h)}" for h in range(24)] for day in DAYS],
        hovertemplate="%{customdata}<br>%{z:,.0f} vehicles<extra></extra>",
        colorbar=dict(title="Vehicles<br>per hour", tickformat=",", thickness=12, outlinewidth=0)))
    show(figure, 360, yaxis=dict(autorange="reversed", showgrid=False, fixedrange=True),
         xaxis=dict(tickvals=list(range(0, 24, 4)), ticktext=[clock(h) for h in range(0, 24, 4)], showgrid=False, fixedrange=True))
    st.caption("Average of October 2012 to December 2017, holidays left out.")

with quality:
    st.write("Average miss on unseen months, in vehicles per hour. Shorter is better.")
    order = sorted(report["test"], key=lambda n: report["test"][n]["mae"], reverse=True)
    miss = [report["test"][n]["mae"] for n in order]
    figure = go.Figure(go.Bar(x=miss, y=[f"{n}  " for n in order], orientation="h", width=.55, text=[f"{m:.0f}" for m in miss],
                              textposition="outside", cliponaxis=False, hovertemplate="%{y}: %{x:.0f}<extra></extra>",
                              marker=dict(color=[FORECAST if n == report["best"] else MUTED for n in order], cornerradius=4)))
    show(figure, 260, xaxis=dict(visible=False, range=[0, max(miss) * 1.12], fixedrange=True),
         yaxis=dict(showgrid=False, fixedrange=True), margin=dict(l=8, r=8, t=8, b=8))
    n = report["rows"]
    st.markdown(f"""
**How it was tested.** The hours were kept in time order. The model learned from the oldest {n['train']:,} hours, was picked on the
next {n['choose']:,}, and was scored once on the newest {n['test']:,} (December 2017 to September 2018).

**What it uses.** The counts one hour, two hours, one day and one week earlier, plus the hour, weekday, month and US holidays.

**Limits.** This is one road and old data, not live traffic. It needs the latest count to make a forecast, it looks only one hour ahead,
and it does not know about accidents, roadworks or weather.""")
    st.dataframe(pd.DataFrame(report["test"]).T.sort_values("mae").rename_axis("Method").reset_index(), hide_index=True, width="stretch",
                 column_config={"mae": st.column_config.NumberColumn("Average miss", format="%.0f"),
                                "rmse": st.column_config.NumberColumn("RMSE", format="%.0f"),
                                "r2": st.column_config.NumberColumn("R²", format="%.3f")})

st.caption("Data: [Metro Interstate Traffic Volume](https://archive.ics.uci.edu/dataset/492/metro+interstate+traffic+volume), "
           "John Hogue, UCI Machine Learning Repository (CC BY 4.0), merged to one row per hour. "
           "Built by [Muhammed Ansar](https://xansar1.github.io/portfolio/).")
