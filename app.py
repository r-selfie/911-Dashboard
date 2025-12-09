# =======================================================
# app.py - Dash 911 Dashboard for Render Deployment
# =======================================================

import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import geopandas as gpd
import contextily as ctx
import matplotlib.pyplot as plt
import io
import base64
import os

from dash import Dash, dcc, html
from dash.dependencies import Input, Output
import dash_bootstrap_components as dbc

# =======================================================
# 1. LOAD DATA
# =======================================================

file_path = "Police_911_Calls_for_Service_01012023_to_12312023 1.csv"
data = pd.read_csv(file_path)

# Preprocess
data['Date'] = pd.to_datetime(data['Date'], errors='coerce')
data = data.dropna(subset=['Date'])
data['weekday'] = data['Date'].dt.day_name()
weekday_order = ["Monday", "Tuesday", "Wednesday","Thursday", "Friday", "Saturday", "Sunday"]
data = data.drop_duplicates()
data['Time'] = pd.to_numeric(data['Time'], errors='coerce')
data['hour'] = (data['Time'] // 100).astype('Int64')
data['month'] = data['Date'].dt.month
data = data.dropna(subset=['X', 'Y', 'Description', 'hour', 'weekday'])
data['weekday'] = pd.Categorical(data['weekday'], categories=weekday_order, ordered=True)
day_order = weekday_order
month_order = list(range(1,13))
priority_options = ["All"] + sorted(data["Priority"].dropna().unique().tolist())

# =======================================================
# 2. VISUALIZATION FUNCTIONS
# =======================================================

def create_top_n_chart_interactive(df_filtered, n):
    counts = df_filtered['Description'].value_counts()
    if n > 0:
        counts = counts.head(n)
    fig = px.bar(
        counts.sort_values(),
        x=counts.values,
        y=counts.index,
        orientation='h',
        title=f"Top {n if n>0 else 'All'} Call Types"
    )
    fig.update_layout(margin=dict(l=10, r=10, t=40, b=10))
    return fig

def create_clustered_heatmap(df_filtered, x_var):
    df2 = df_filtered.copy()
    df2['weekday'] = pd.Categorical(df2['weekday'], categories=day_order, ordered=True)
    pivot = df2.groupby(['weekday', x_var]).size().unstack(fill_value=0).reindex(index=day_order)
    fig = px.imshow(
        pivot.values,
        x=pivot.columns,
        y=pivot.index,
        color_continuous_scale="Viridis",
        labels={"x": x_var.capitalize(), "y": "Weekday"},
        title=f"911 Calls by Weekday × {x_var.capitalize()}"
    )
    fig.update_xaxes(type='category')
    fig.update_layout(margin=dict(l=10, r=10, t=40, b=10))
    return fig

def create_monthly_trends(df_full):
    top4 = df_full['Description'].value_counts().nlargest(4).index.tolist()
    df_top4 = df_full[df_full["Description"].isin(top4)]
    monthly = df_top4.groupby(["month", "Description"]).size().reset_index(name="Count")
    fig = px.line(
        monthly,
        x="month", y="Count", color="Description",
        facet_col="Description", facet_col_wrap=2,
        category_orders={"month": month_order},
        title="Monthly Trends for Top 4 Call Types"
    )
    return fig

def create_spatial_hotspot_map(df_filtered):
    gdf = gpd.GeoDataFrame(df_filtered, geometry=gpd.points_from_xy(df_filtered["X"], df_filtered["Y"]), crs="EPSG:2234").to_crs("EPSG:4326")
    fig, ax = plt.subplots(figsize=(10,8))
    priority_colors = {"A": "red","B": "blue","C": "green","D": "purple"}
    for pr, group in gdf.groupby("Priority"):
        group.plot(ax=ax, markersize=3, alpha=0.6, color=priority_colors.get(pr, "blue"), label=f"Priority {pr}")
    ctx.add_basemap(ax, crs=gdf.crs.to_string(), source=ctx.providers.CartoDB.Positron)
    ax.legend(title="Priority")
    ax.set_axis_off()
    buf = io.BytesIO()
    plt.savefig(buf, format="png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    buf.seek(0)
    img_b64 = base64.b64encode(buf.read()).decode("utf-8")
    fig_plotly = go.Figure()
    fig_plotly.add_layout_image(
        dict(source=f"data:image/png;base64,{img_b64}", xref="paper", yref="paper",
             x=0, y=1, sizex=1, sizey=1, sizing="contain")
    )
    fig_plotly.update_layout(xaxis=dict(domain=[0,1]), yaxis=dict(domain=[0,1]), plot_bgcolor="white",
                             paper_bgcolor="white", height=650, margin=dict(l=0,r=0,t=40,b=0))
    fig_plotly.update_xaxes(visible=False, fixedrange=True, range=[0,1])
    fig_plotly.update_yaxes(visible=False, fixedrange=True, range=[0,1], scaleanchor="x")
    return fig_plotly

def create_choropleth(df_filtered):
    gdf = gpd.GeoDataFrame(df_filtered, geometry=gpd.points_from_xy(df_filtered["X"], df_filtered["Y"]), crs="EPSG:2234").to_crs("EPSG:4326")
    ct_tracts = gpd.read_file("https://www2.census.gov/geo/tiger/TIGER2020/TRACT/tl_2020_09_tract.zip")
    hartford = ct_tracts[ct_tracts["COUNTYFP"]=="003"].to_crs(gdf.crs)
    calls_join = gpd.sjoin(gdf, hartford, predicate="within", how="left")
    tract_counts = calls_join.groupby("NAMELSAD").size().reset_index(name="call_count")
    merged = hartford.merge(tract_counts, on="NAMELSAD", how="left")
    fig, ax = plt.subplots(figsize=(12,10))
    merged.plot(ax=ax, column="call_count", cmap="YlOrRd", legend=True, edgecolor="black",
                missing_kwds={"color":"lightgrey","label":"No Calls"})
    ctx.add_basemap(ax, crs=merged.crs.to_string())
    ax.set_title("911 Call Density by Census Tract (Hartford)")
    ax.set_axis_off()
    buf = io.BytesIO()
    plt.savefig(buf, format="png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    buf.seek(0)
    img_b64 = base64.b64encode(buf.read()).decode("utf-8")
    fig_plotly = go.Figure()
    fig_plotly.add_layout_image(dict(source=f"data:image/png;base64,{img_b64}", xref="paper", yref="paper",
                                     x=0, y=1, sizex=1, sizey=1, sizing="contain"))
    fig_plotly.update_layout(height=650, margin=dict(l=0,r=0,t=40,b=0), title="Census Tract Choropleth")
    fig_plotly.update_xaxes(visible=False, fixedrange=True, range=[0,1])
    fig_plotly.update_yaxes(visible=False, fixedrange=True, range=[0,1], scaleanchor="x")
    fig_plotly.update_layout(xaxis=dict(domain=[0,1]), yaxis=dict(domain=[0,1]), plot_bgcolor="white",
                             paper_bgcolor="white", margin=dict(l=0,r=0,t=40,b=0), height=650)
    return fig_plotly

# =======================================================
# 3. DASH APP LAYOUT
# =======================================================

app = Dash(__name__, external_stylesheets=[dbc.themes.BOOTSTRAP])

app.layout = dbc.Container([
    dbc.Row([dbc.Col(html.H1("Dynamic 911 Call Visualization Dashboard", className="text-center mb-4"), width=12)]),
    dbc.Row([
        dbc.Col([
            html.Div([
                html.H3("Select View"),
                dcc.RadioItems(id="page-selector", options=[
                    {"label":"Distribution & Overview", "value":"overview"},
                    {"label":"Monthly Trends", "value":"trends"},
                    {"label":"Spatial Distribution", "value":"spatial"}
                ], value="overview"),
                html.Br(),
                html.Label("Filter by Priority"),
                dcc.Dropdown(id="priority-filter", options=[{"label":p, "value":p} for p in priority_options],
                             value="All", clearable=False),
                html.Br(),
                html.H4("View 1 Controls"),
                html.Label("Top-N Call Types"),
                dcc.Dropdown(id="top-n-selector", options=[
                    {"label": "Top 10", "value": 10},
                    {"label": "Top 20", "value": 20},
                    {"label": "Top 30", "value": 30},
                    {"label": "All", "value": -1}
                ], value=20, clearable=False),
                html.Br(),
                html.Label("Heatmap X-Axis"),
                dcc.RadioItems(id="heatmap-x-selector", options=[
                    {"label": "Hour", "value": "hour"},
                    {"label": "Month", "value": "month"}
                ], value="hour")
            ], id="sidebar")
        ], width=3),
        dbc.Col(id="page-content", width=9)
    ])
], fluid=True)

# =======================================================
# 4. CALLBACK
# =======================================================

@app.callback(
    Output("page-content","children"),
    Input("page-selector","value"),
    Input("priority-filter","value"),
    Input("top-n-selector","value"),
    Input("heatmap-x-selector","value")
)
def update_page(page, priority, top_n, heatmap_x):
    df_filtered = data if priority == "All" else data[data["Priority"] == priority]

    if page == "overview":
        return dbc.Row([
            dbc.Col(html.Div(dcc.Graph(figure=create_top_n_chart_interactive(df_filtered, top_n)), className="graph-card"), width=6),
            dbc.Col(html.Div(dcc.Graph(figure=create_clustered_heatmap(df_filtered, heatmap_x)), className="graph-card"), width=6)
        ])
    elif page == "trends":
        return html.Div([html.H2("Monthly Call Trends"), dcc.Graph(figure=create_monthly_trends(df_filtered))])
    elif page == "spatial":
        return dbc.Row([
            dbc.Col(html.Div(dcc.Graph(figure=create_choropleth(df_filtered)), className="graph-card"), width=6),
            dbc.Col(html.Div(dcc.Graph(figure=create_spatial_hotspot_map(df_filtered)), className="graph-card"), width=6)
        ])
    return html.Div("Select a visualization mode.")

# =======================================================
# 5. RUN SERVER
# =======================================================

if __name__ == "__main__":
    app.run(debug=True, host="0.0.0.0", port=int(os.environ.get("PORT", 8050)))
