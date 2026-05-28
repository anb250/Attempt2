
"""
Visual Streamlit dashboard for the explanatory variable compilation pipeline.

Expected data structure:

outputs/
└── explanatory_variables/
    ├── addis_ababa/
    ├── baghdad/
    ├── buenos_aires/
    ├── mexico_city/
    ├── new_york_city/
    ├── missingness/
    └── variable_coverage_summary.csv

Run:

streamlit run app.py
"""

from __future__ import annotations

import os
import re
import shutil
import tempfile
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import pandas as pd
import streamlit as st

try:
    import plotly.express as px
    import plotly.graph_objects as go
except Exception:
    px = None
    go = None


# ---------------------------------------------------------------------------
# Page setup
# ---------------------------------------------------------------------------

st.set_page_config(
    page_title="Global Explanatory Variables Dashboard",
    page_icon="🌍",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ---------------------------------------------------------------------------
# Styling
# ---------------------------------------------------------------------------

st.markdown(
    """
    <style>
    .main .block-container {
        padding-top: 1.25rem;
        padding-bottom: 2rem;
        max-width: 1500px;
    }

    .hero-card {
        padding: 1.35rem 1.5rem;
        border-radius: 1.2rem;
        background: linear-gradient(135deg, rgba(31, 78, 121, 0.95), rgba(36, 113, 163, 0.88));
        color: white;
        box-shadow: 0 14px 32px rgba(0,0,0,0.18);
        margin-bottom: 1rem;
    }

    .hero-title {
        font-size: 2.05rem;
        font-weight: 800;
        margin-bottom: 0.2rem;
        letter-spacing: -0.02em;
    }

    .hero-subtitle {
        font-size: 1rem;
        opacity: 0.92;
        line-height: 1.55;
        max-width: 980px;
    }

    .metric-card {
        padding: 1.05rem 1.1rem;
        border-radius: 1rem;
        background: rgba(255,255,255,0.78);
        border: 1px solid rgba(127,127,127,0.20);
        box-shadow: 0 8px 20px rgba(0,0,0,0.08);
        min-height: 115px;
    }

    .metric-label {
        font-size: 0.78rem;
        text-transform: uppercase;
        letter-spacing: 0.08em;
        color: #607080;
        font-weight: 700;
        margin-bottom: 0.35rem;
    }

    .metric-value {
        font-size: 1.65rem;
        font-weight: 800;
        line-height: 1.1;
        color: #1d2b3a;
    }

    .metric-note {
        font-size: 0.78rem;
        color: #64748b;
        margin-top: 0.4rem;
        line-height: 1.35;
    }

    .section-title {
        font-size: 1.22rem;
        font-weight: 800;
        margin: 0.35rem 0 0.5rem 0;
        letter-spacing: -0.015em;
    }

    .section-caption {
        color: #667085;
        font-size: 0.9rem;
        margin-bottom: 0.8rem;
    }

    div[data-testid="stDataFrame"] {
        border-radius: 0.75rem;
        overflow: hidden;
    }

    .stTabs [data-baseweb="tab-list"] {
        gap: 0.35rem;
    }

    .stTabs [data-baseweb="tab"] {
        border-radius: 999px;
        padding: 0.45rem 0.85rem;
    }

    .small-pill {
        display: inline-block;
        padding: 0.25rem 0.55rem;
        margin: 0.1rem 0.15rem 0.1rem 0;
        border-radius: 999px;
        background: rgba(31, 78, 121, 0.10);
        color: #1f4e79;
        font-size: 0.78rem;
        font-weight: 700;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

DYNAMIC_VARS = [
    "no2_col_mean",
    "lst_morn_mean",
    "lst_day_mean",
    "cloud_frac",
    "wind_speed_ms",
]

STATIC_VARS = [
    "road_len_total_m",
    "poi_commercial_count",
    "poi_education_count",
    "poi_business_count",
    "poi_other_count",
    "pop_density_km2",
    "pt_stop_count",
    "pt_dist_nearest_m",
]

CITY_DISPLAY = {
    "addis_ababa": "Addis Ababa",
    "baghdad": "Baghdad",
    "buenos_aires": "Buenos Aires",
    "mexico_city": "Mexico City",
    "new_york_city": "New York City",
}

CITY_META = {
    "addis_ababa": {"city": "Addis Ababa", "country": "Ethiopia", "lat": 9.0320, "lon": 38.7469, "region": "Africa"},
    "baghdad": {"city": "Baghdad", "country": "Iraq", "lat": 33.3152, "lon": 44.3661, "region": "Middle East"},
    "buenos_aires": {"city": "Buenos Aires", "country": "Argentina", "lat": -34.6037, "lon": -58.3816, "region": "South America"},
    "mexico_city": {"city": "Mexico City", "country": "Mexico", "lat": 19.4326, "lon": -99.1332, "region": "North America"},
    "new_york_city": {"city": "New York City", "country": "United States", "lat": 40.7128, "lon": -74.0060, "region": "North America"},
}

PRETTY_VARIABLES = {
    "no2_col_mean": "NO₂ column mean",
    "lst_morn_mean": "Morning land surface temperature",
    "lst_day_mean": "Daytime land surface temperature",
    "cloud_frac": "Cloud fraction",
    "wind_speed_ms": "Wind speed",
    "road_len_total_m": "Road length",
    "poi_commercial_count": "Commercial POIs",
    "poi_education_count": "Education POIs",
    "poi_business_count": "Business POIs",
    "poi_other_count": "Other POIs",
    "pop_density_km2": "Population density",
    "pt_stop_count": "Public transport stops",
    "pt_dist_nearest_m": "Nearest public transport distance",
}


@dataclass(frozen=True)
class OutputFile:
    path: Path
    kind: str
    city: str | None = None
    year: int | None = None
    suffix: str | None = None


# ---------------------------------------------------------------------------
# Utility functions
# ---------------------------------------------------------------------------

def pretty_var(name: str) -> str:
    return PRETTY_VARIABLES.get(name, name.replace("_", " ").title())


def display_city(city: str | None) -> str:
    if not city:
        return "All cities"
    return CITY_DISPLAY.get(city, city.replace("_", " ").title())


def human_file_size(path: Path) -> str:
    try:
        size = path.stat().st_size
    except OSError:
        return "Unknown"

    units = ["B", "KB", "MB", "GB"]
    value = float(size)
    for unit in units:
        if value < 1024:
            return f"{value:,.1f} {unit}"
        value /= 1024
    return f"{value:,.1f} TB"


def candidate_output_roots() -> list[Path]:
    env_root = os.environ.get("DASHBOARD_OUTPUT_ROOT")
    candidates = []
    if env_root:
        candidates.append(Path(env_root))

    candidates.extend(
        [
            Path("outputs/explanatory_variables"),
            Path("../outputs/explanatory_variables"),
            Path("explanatory_variables"),
            Path("outputs"),
        ]
    )

    seen = set()
    unique = []
    for path in candidates:
        key = str(path.expanduser())
        if key not in seen:
            seen.add(key)
            unique.append(path.expanduser())
    return unique


def find_default_output_root() -> Path | None:
    for root in candidate_output_roots():
        if root.exists() and any(root.rglob("*")):
            return root
    return None


def clear_uploaded_root() -> None:
    root = st.session_state.get("uploaded_output_root")
    if root:
        shutil.rmtree(root, ignore_errors=True)
    st.session_state.pop("uploaded_output_root", None)


def save_uploaded_zip(uploaded_file) -> Path:
    clear_uploaded_root()
    temp_root = Path(tempfile.mkdtemp(prefix="streamlit_outputs_"))
    zip_path = temp_root / uploaded_file.name
    zip_path.write_bytes(uploaded_file.getbuffer())

    extract_dir = temp_root / "extracted"
    extract_dir.mkdir(parents=True, exist_ok=True)

    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(extract_dir)

    st.session_state["uploaded_output_root"] = str(extract_dir)
    return extract_dir


def detect_output_root_from_extracted(root: Path) -> Path:
    candidates = [
        root / "outputs" / "explanatory_variables",
        root / "explanatory_variables",
        root,
    ]

    for candidate in candidates:
        if candidate.exists() and list(candidate.rglob("*.csv")):
            return candidate

    return root


def classify_file(path: Path) -> OutputFile:
    name = path.name

    match = re.match(r"daily_panel_(.+)_(\d{4})\.(csv|parquet)$", name)
    if match:
        return OutputFile(path=path, kind="daily", city=match.group(1), year=int(match.group(2)), suffix=match.group(3))

    match = re.match(r"weekly_panel_(.+)_(\d{4})\.(csv|parquet)$", name)
    if match:
        return OutputFile(path=path, kind="weekly", city=match.group(1), year=int(match.group(2)), suffix=match.group(3))

    match = re.match(r"static_variables_(.+)\.(csv|gpkg)$", name)
    if match:
        return OutputFile(path=path, kind="static", city=match.group(1), suffix=match.group(2))

    match = re.match(r"missingness_(.+)_(\d{4})\.png$", name)
    if match:
        return OutputFile(path=path, kind="missingness_image", city=match.group(1), year=int(match.group(2)), suffix="png")

    if name == "missing_summary_all.csv":
        return OutputFile(path=path, kind="missing_summary", suffix="csv")

    if name == "variable_coverage_summary.csv":
        return OutputFile(path=path, kind="coverage_summary", suffix="csv")

    return OutputFile(path=path, kind="other", suffix=path.suffix.lstrip("."))


@st.cache_data(show_spinner=False)
def scan_outputs(root_str: str) -> list[OutputFile]:
    root = Path(root_str)
    files = []
    extensions = {".csv", ".parquet", ".png", ".gpkg"}

    for path in root.rglob("*"):
        if path.is_file() and path.suffix.lower() in extensions:
            files.append(classify_file(path))

    return sorted(files, key=lambda item: (item.kind, item.city or "", item.year or 0, str(item.path)))


def choose_preferred_files(files: Iterable[OutputFile]) -> list[OutputFile]:
    chosen: dict[tuple, OutputFile] = {}
    priority = {"csv": 3, "parquet": 2, "png": 3, "gpkg": 1}

    for file in files:
        key = (file.kind, file.city, file.year, file.path.stem)
        if file.kind in {"daily", "weekly"}:
            key = (file.kind, file.city, file.year)
        elif file.kind == "static":
            key = (file.kind, file.city)
        elif file.kind == "missingness_image":
            key = (file.kind, file.city, file.year)

        current = chosen.get(key)
        if current is None:
            chosen[key] = file
        elif priority.get(file.suffix or "", 0) > priority.get(current.suffix or "", 0):
            chosen[key] = file

    return list(chosen.values())


@st.cache_data(show_spinner=False)
def read_table(path_str: str) -> pd.DataFrame:
    path = Path(path_str)
    if path.suffix.lower() == ".csv":
        df = pd.read_csv(path)
    elif path.suffix.lower() == ".parquet":
        df = pd.read_parquet(path)
    else:
        raise ValueError(f"Unsupported table format: {path.suffix}")

    if "date" in df.columns:
        df["date"] = pd.to_datetime(df["date"], errors="coerce")

    return df


def first_file(files: list[OutputFile], kind: str, city: str | None = None, year: int | None = None) -> OutputFile | None:
    matches = [f for f in files if f.kind == kind]
    if city is not None:
        matches = [f for f in matches if f.city == city]
    if year is not None:
        matches = [f for f in matches if f.year == year]
    return matches[0] if matches else None


def available_cities(files: list[OutputFile]) -> list[str]:
    return sorted({f.city for f in files if f.city})


def available_years(files: list[OutputFile], city: str | None = None) -> list[int]:
    years = []
    for file in files:
        if file.year is None:
            continue
        if city is not None and file.city != city:
            continue
        years.append(file.year)
    return sorted(set(years))


def numeric_columns(df: pd.DataFrame) -> list[str]:
    return [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])]


def dataframe_has_columns(df: pd.DataFrame, cols: Iterable[str]) -> bool:
    return all(c in df.columns for c in cols)


def metric_card(label: str, value: str, note: str = "") -> None:
    st.markdown(
        f"""
        <div class="metric-card">
            <div class="metric-label">{label}</div>
            <div class="metric-value">{value}</div>
            <div class="metric-note">{note}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def section(title: str, caption: str | None = None) -> None:
    st.markdown(f'<div class="section-title">{title}</div>', unsafe_allow_html=True)
    if caption:
        st.markdown(f'<div class="section-caption">{caption}</div>', unsafe_allow_html=True)


def styled_plotly_chart(fig, height: int = 420) -> None:
    if fig is None:
        return
    fig.update_layout(
        height=height,
        margin=dict(l=18, r=18, t=55, b=20),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        legend_title_text="",
        font=dict(size=12),
    )
    st.plotly_chart(fig, use_container_width=True)


@st.cache_data(show_spinner=False)
def panel_summary(files_data: list[tuple[str, str, int | None, str]]) -> pd.DataFrame:
    rows = []
    for path_str, city, year, kind in files_data:
        path = Path(path_str)
        if path.suffix.lower() not in {".csv", ".parquet"}:
            continue
        try:
            df = read_table(path_str)
        except Exception:
            continue

        row = {
            "city_key": city,
            "city": display_city(city),
            "year": year,
            "panel": kind,
            "rows": len(df),
            "columns": len(df.columns),
            "grid_cells": df["grid_id"].nunique() if "grid_id" in df.columns else None,
        }

        for var in DYNAMIC_VARS:
            if var in df.columns:
                row[f"{var}_mean"] = pd.to_numeric(df[var], errors="coerce").mean()
                row[f"{var}_missing_pct"] = pd.to_numeric(df[var], errors="coerce").isna().mean() * 100

        rows.append(row)

    return pd.DataFrame(rows)


@st.cache_data(show_spinner=False)
def static_summary(files_data: list[tuple[str, str]]) -> pd.DataFrame:
    rows = []
    for path_str, city in files_data:
        path = Path(path_str)
        if path.suffix.lower() != ".csv":
            continue
        try:
            df = read_table(path_str)
        except Exception:
            continue

        row = {
            "city_key": city,
            "city": display_city(city),
            "rows": len(df),
            "columns": len(df.columns),
        }

        for var in STATIC_VARS:
            if var in df.columns:
                row[f"{var}_mean"] = pd.to_numeric(df[var], errors="coerce").mean()
                row[f"{var}_missing_pct"] = pd.to_numeric(df[var], errors="coerce").isna().mean() * 100

        rows.append(row)

    return pd.DataFrame(rows)


def city_map_dataframe(cities: list[str], summary: pd.DataFrame | None = None) -> pd.DataFrame:
    rows = []
    for city in cities:
        meta = CITY_META.get(city)
        if not meta:
            continue

        row = {
            "city_key": city,
            "city": meta["city"],
            "country": meta["country"],
            "region": meta["region"],
            "lat": meta["lat"],
            "lon": meta["lon"],
        }

        if summary is not None and not summary.empty:
            city_rows = summary[summary["city_key"] == city]
            if not city_rows.empty:
                row["rows"] = int(city_rows["rows"].sum())
                row["grid_cells"] = int(city_rows["grid_cells"].dropna().max()) if city_rows["grid_cells"].notna().any() else None
                row["years"] = ", ".join(str(int(y)) for y in sorted(city_rows["year"].dropna().unique()))
            else:
                row["rows"] = 0
                row["grid_cells"] = None
                row["years"] = ""
        rows.append(row)

    return pd.DataFrame(rows)


def make_world_map(map_df: pd.DataFrame):
    if px is None or map_df.empty:
        return None

    size_col = "rows" if "rows" in map_df.columns else None
    fig = px.scatter_geo(
        map_df,
        lat="lat",
        lon="lon",
        hover_name="city",
        hover_data={
            "country": True,
            "region": True,
            "rows": ":,d" if "rows" in map_df.columns else False,
            "grid_cells": ":,d" if "grid_cells" in map_df.columns else False,
            "years": True if "years" in map_df.columns else False,
            "lat": False,
            "lon": False,
        },
        size=size_col,
        color="region",
        projection="natural earth",
        title="Global study locations",
        size_max=34,
    )
    fig.update_geos(
        showland=True,
        landcolor="rgb(242, 245, 248)",
        showocean=True,
        oceancolor="rgb(230, 240, 250)",
        showcountries=True,
        countrycolor="rgba(80, 90, 100, 0.35)",
        showcoastlines=True,
        coastlinecolor="rgba(80, 90, 100, 0.35)",
    )
    return fig


def make_missingness_long_from_summary(miss_df: pd.DataFrame) -> pd.DataFrame:
    pct_cols = [c for c in miss_df.columns if c.endswith("_pct_missing")]
    id_cols = [c for c in ["city", "year"] if c in miss_df.columns]
    if not pct_cols:
        return pd.DataFrame()
    long_df = miss_df.melt(id_vars=id_cols, value_vars=pct_cols, var_name="variable", value_name="pct_missing")
    long_df["variable"] = long_df["variable"].str.replace("_pct_missing", "", regex=False).map(pretty_var)
    if "city" in long_df.columns:
        long_df["city_display"] = long_df["city"].map(display_city)
    return long_df


def make_coverage_long(coverage_df: pd.DataFrame) -> pd.DataFrame:
    bool_cols = []
    for col in coverage_df.columns:
        values = coverage_df[col].dropna()
        if len(values) > 0 and values.isin([True, False]).all():
            bool_cols.append(col)

    id_cols = [c for c in ["city"] if c in coverage_df.columns]
    if not bool_cols or not id_cols:
        return pd.DataFrame()

    long_df = coverage_df.melt(id_vars=id_cols, value_vars=bool_cols, var_name="variable", value_name="available")
    long_df["city_display"] = long_df["city"].map(display_city)
    long_df["available_int"] = long_df["available"].astype(int)
    long_df["variable_pretty"] = long_df["variable"].map(pretty_var)
    return long_df


# ---------------------------------------------------------------------------
# Sidebar data loading
# ---------------------------------------------------------------------------

st.sidebar.title("Data source")
st.sidebar.caption("Use the zip upload for your 70 generated outputs, or keep `outputs/explanatory_variables` beside `app.py`.")

default_root = find_default_output_root()
uploaded_zip = st.sidebar.file_uploader(
    "Upload zipped outputs folder",
    type=["zip"],
    help="Zip the whole outputs folder from Google Drive, then upload it once here.",
)

if uploaded_zip is not None:
    extracted = save_uploaded_zip(uploaded_zip)
    root = detect_output_root_from_extracted(extracted)
    st.sidebar.success("Zip loaded.")
else:
    uploaded_root = st.session_state.get("uploaded_output_root")
    if uploaded_root:
        root = detect_output_root_from_extracted(Path(uploaded_root))
    else:
        root = default_root

manual_root = st.sidebar.text_input(
    "Output root path",
    value=str(root) if root else "outputs/explanatory_variables",
)

root_path = Path(manual_root).expanduser()

if not root_path.exists():
    st.markdown(
        """
        <div class="hero-card">
            <div class="hero-title">Global Explanatory Variables Dashboard</div>
            <div class="hero-subtitle">
                No output folder was found yet. Upload a zipped `outputs` folder in the sidebar, or place
                `outputs/explanatory_variables` beside this app.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.stop()

all_files = choose_preferred_files(scan_outputs(str(root_path)))

if not all_files:
    st.warning("The selected folder exists, but no supported dashboard files were found.")
    st.stop()

cities = available_cities(all_files)
years = available_years(all_files)

daily_files = [f for f in all_files if f.kind == "daily"]
weekly_files = [f for f in all_files if f.kind == "weekly"]
static_files = [f for f in all_files if f.kind == "static"]
missing_images = [f for f in all_files if f.kind == "missingness_image"]

summary_records = [(str(f.path), f.city or "", f.year, f.kind) for f in daily_files + weekly_files]
panel_df = panel_summary(summary_records)

static_records = [(str(f.path), f.city or "") for f in static_files if f.suffix == "csv"]
static_df_summary = static_summary(static_records)

map_df = city_map_dataframe(cities, panel_df)

with st.sidebar:
    st.divider()
    st.subheader("Filters")

    city_filter = st.multiselect(
        "Cities",
        options=cities,
        default=cities,
        format_func=display_city,
    )

    year_filter = st.multiselect(
        "Years",
        options=years,
        default=years,
    )

    selected_panel_for_summary = st.radio(
        "Summary panel basis",
        ["daily", "weekly"],
        horizontal=True,
        index=0 if daily_files else 1,
    )

    st.divider()
    st.subheader("Detected files")
    st.write(f"Total files: `{len(all_files)}`")
    st.write(f"Daily panels: `{len(daily_files)}`")
    st.write(f"Weekly panels: `{len(weekly_files)}`")
    st.write(f"Static files: `{len(static_files)}`")
    st.write(f"Missingness images: `{len(missing_images)}`")


# ---------------------------------------------------------------------------
# Header
# ---------------------------------------------------------------------------

st.markdown(
    """
    <div class="hero-card">
        <div class="hero-title">Global Explanatory Variables Dashboard</div>
        <div class="hero-subtitle">
            Interactive review of multi-city explanatory variables, including remote sensing panels,
            static urban-form indicators, missingness diagnostics, and variable coverage.
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

filtered_panel_df = panel_df.copy()
if not filtered_panel_df.empty:
    if city_filter:
        filtered_panel_df = filtered_panel_df[filtered_panel_df["city_key"].isin(city_filter)]
    if year_filter:
        filtered_panel_df = filtered_panel_df[filtered_panel_df["year"].isin(year_filter)]
    filtered_panel_df = filtered_panel_df[filtered_panel_df["panel"] == selected_panel_for_summary]

filtered_map_df = map_df.copy()
if not filtered_map_df.empty and city_filter:
    filtered_map_df = filtered_map_df[filtered_map_df["city_key"].isin(city_filter)]

m1, m2, m3, m4, m5 = st.columns(5)
with m1:
    metric_card("Cities", f"{len(city_filter) if city_filter else len(cities)}", "Study locations currently selected")
with m2:
    metric_card("Years", f"{len(year_filter) if year_filter else len(years)}", "Temporal coverage detected")
with m3:
    total_rows = int(filtered_panel_df["rows"].sum()) if not filtered_panel_df.empty and "rows" in filtered_panel_df else 0
    metric_card("Panel rows", f"{total_rows:,}", f"From selected {selected_panel_for_summary} panels")
with m4:
    grid_cells = int(filtered_panel_df["grid_cells"].dropna().sum()) if not filtered_panel_df.empty and filtered_panel_df["grid_cells"].notna().any() else 0
    metric_card("Grid cells", f"{grid_cells:,}", "Summed across selected city panels")
with m5:
    metric_card("Files", f"{len(all_files)}", "Detected tables, images, and supporting outputs")


# ---------------------------------------------------------------------------
# Tabs
# ---------------------------------------------------------------------------

tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs(
    [
        "Executive map",
        "Cross-city visuals",
        "City deep dive",
        "Missingness",
        "Static variables",
        "Output explorer",
    ]
)


# ---------------------------------------------------------------------------
# Tab 1: Executive map
# ---------------------------------------------------------------------------

with tab1:
    left, right = st.columns([1.65, 1])

    with left:
        section(
            "Interactive world map",
            "Drag, zoom, and hover over each point. Marker size reflects detected panel rows when available.",
        )
        if px is None:
            st.info("Install Plotly to render the world map.")
        else:
            fig = make_world_map(filtered_map_df)
            styled_plotly_chart(fig, height=560)

    with right:
        section("Study locations", "A quick visual inventory of the cities detected in the output folder.")
        if filtered_map_df.empty:
            st.info("No city metadata could be matched.")
        else:
            for _, row in filtered_map_df.sort_values("city").iterrows():
                st.markdown(
                    f"""
                    <div class="metric-card" style="margin-bottom:0.7rem; min-height:90px;">
                        <div class="metric-label">{row.get("country", "")} · {row.get("region", "")}</div>
                        <div class="metric-value" style="font-size:1.25rem;">{row["city"]}</div>
                        <div class="metric-note">
                            Rows: {int(row.get("rows", 0)):,} · Grid cells: {int(row["grid_cells"]) if pd.notna(row.get("grid_cells")) else "N/A"} · Years: {row.get("years", "")}
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

    section("Dataset footprint")
    if not filtered_panel_df.empty and px is not None:
        c1, c2 = st.columns(2)

        with c1:
            fig = px.bar(
                filtered_panel_df.sort_values("rows", ascending=False),
                x="city",
                y="rows",
                color="year",
                title="Detected panel rows by city",
                labels={"city": "City", "rows": "Rows", "year": "Year"},
            )
            styled_plotly_chart(fig, height=410)

        with c2:
            if "grid_cells" in filtered_panel_df.columns:
                fig = px.bar(
                    filtered_panel_df.sort_values("grid_cells", ascending=False),
                    x="city",
                    y="grid_cells",
                    color="year",
                    title="Detected grid cells by city",
                    labels={"city": "City", "grid_cells": "Grid cells", "year": "Year"},
                )
                styled_plotly_chart(fig, height=410)
    else:
        st.info("Upload output data to populate the footprint charts.")


# ---------------------------------------------------------------------------
# Tab 2: Cross-city visuals
# ---------------------------------------------------------------------------

with tab2:
    section(
        "Cross-city variable comparison",
        "Compare dynamic variables across cities and years using the selected daily or weekly panel basis.",
    )

    if filtered_panel_df.empty:
        st.info("No selected panel summaries are available.")
    else:
        available_means = [c for c in filtered_panel_df.columns if c.endswith("_mean")]
        available_missing = [c for c in filtered_panel_df.columns if c.endswith("_missing_pct")]

        if available_means:
            default_mean = "no2_col_mean_mean" if "no2_col_mean_mean" in available_means else available_means[0]
            selected_mean_col = st.selectbox(
                "Variable to compare",
                available_means,
                index=available_means.index(default_mean),
                format_func=lambda c: pretty_var(c.replace("_mean", "")),
            )

            c1, c2 = st.columns([1.1, 1])

            with c1:
                fig = px.bar(
                    filtered_panel_df.sort_values(selected_mean_col, ascending=False),
                    x="city",
                    y=selected_mean_col,
                    color="year",
                    barmode="group",
                    title=f"Average {pretty_var(selected_mean_col.replace('_mean', ''))} by city",
                    labels={"city": "City", selected_mean_col: pretty_var(selected_mean_col.replace("_mean", "")), "year": "Year"},
                )
                styled_plotly_chart(fig, height=430)

            with c2:
                if go is not None:
                    ranked = filtered_panel_df[["city", "year", selected_mean_col]].dropna().copy()
                    ranked["rank"] = ranked[selected_mean_col].rank(ascending=False, method="dense")
                    fig = px.scatter(
                        ranked,
                        x="rank",
                        y=selected_mean_col,
                        color="city",
                        symbol="year",
                        size=selected_mean_col,
                        title="Ranked city comparison",
                        labels={"rank": "Rank, highest value first", selected_mean_col: pretty_var(selected_mean_col.replace("_mean", ""))},
                    )
                    styled_plotly_chart(fig, height=430)

        if available_missing and px is not None:
            section("Missingness profile by city")
            miss_cols = [c for c in available_missing if c.replace("_missing_pct", "") in DYNAMIC_VARS]
            if miss_cols:
                miss_long = filtered_panel_df.melt(
                    id_vars=["city", "year"],
                    value_vars=miss_cols,
                    var_name="variable",
                    value_name="pct_missing",
                )
                miss_long["variable"] = miss_long["variable"].str.replace("_missing_pct", "", regex=False).map(pretty_var)

                fig = px.imshow(
                    miss_long.pivot_table(
                        index="city",
                        columns="variable",
                        values="pct_missing",
                        aggfunc="mean",
                    ),
                    aspect="auto",
                    title="Average missingness heatmap",
                    labels=dict(color="% missing"),
                )
                styled_plotly_chart(fig, height=430)


# ---------------------------------------------------------------------------
# Tab 3: City deep dive
# ---------------------------------------------------------------------------

with tab3:
    section(
        "City deep dive",
        "Inspect one city and year using time-series charts, distributions, and missingness diagnostics.",
    )

    panel_type = st.radio("Panel type", ["daily", "weekly"], horizontal=True, key="deep_panel_type")
    panel_files = [f for f in all_files if f.kind == panel_type]

    if not panel_files:
        st.info(f"No {panel_type} panels were found.")
    else:
        panel_cities = sorted({f.city for f in panel_files if f.city})
        selected_city = st.selectbox("City", panel_cities, format_func=display_city, key="deep_city")
        panel_years = available_years(panel_files, selected_city)
        selected_year = st.selectbox("Year", panel_years, key="deep_year")
        selected_file = first_file(panel_files, panel_type, selected_city, selected_year)

        if selected_file:
            df = read_table(str(selected_file.path))
            nums = numeric_columns(df)
            dynamic_available = [v for v in DYNAMIC_VARS if v in nums]
            default_var = dynamic_available[0] if dynamic_available else (nums[0] if nums else None)

            c1, c2, c3, c4 = st.columns(4)
            with c1:
                metric_card("Rows", f"{len(df):,}", selected_file.path.name)
            with c2:
                metric_card("Columns", f"{len(df.columns):,}", "Variables in loaded panel")
            with c3:
                metric_card("Grid cells", f"{df['grid_id'].nunique():,}" if "grid_id" in df.columns else "N/A", "Unique spatial units")
            with c4:
                if "date" in df.columns and df["date"].notna().any():
                    metric_card("Date span", f"{df['date'].min().date()} to {df['date'].max().date()}", "Detected from panel")
                elif "year_week" in df.columns:
                    metric_card("Weeks", f"{df['year_week'].nunique():,}", "Detected year-week values")
                else:
                    metric_card("Time span", "N/A", "No date column detected")

            if default_var is None:
                st.info("No numeric variables were found in this panel.")
            else:
                selected_var = st.selectbox(
                    "Variable",
                    nums,
                    index=nums.index(default_var),
                    format_func=pretty_var,
                    key="deep_variable",
                )

                c1, c2 = st.columns([1.35, 1])

                with c1:
                    if panel_type == "daily" and "date" in df.columns:
                        trend = df.groupby("date", as_index=False)[selected_var].mean(numeric_only=True).sort_values("date")
                        fig = px.line(
                            trend,
                            x="date",
                            y=selected_var,
                            markers=True,
                            title=f"{display_city(selected_city)}: {pretty_var(selected_var)} over time",
                            labels={"date": "Date", selected_var: pretty_var(selected_var)},
                        )
                        styled_plotly_chart(fig, height=430)
                    elif panel_type == "weekly" and "year_week" in df.columns:
                        trend = df.groupby("year_week", as_index=False)[selected_var].mean(numeric_only=True).sort_values("year_week")
                        fig = px.line(
                            trend,
                            x="year_week",
                            y=selected_var,
                            markers=True,
                            title=f"{display_city(selected_city)}: {pretty_var(selected_var)} over weeks",
                            labels={"year_week": "Year-week", selected_var: pretty_var(selected_var)},
                        )
                        styled_plotly_chart(fig, height=430)
                    else:
                        st.info("No time column was found for a trend chart.")

                with c2:
                    fig = px.histogram(
                        df,
                        x=selected_var,
                        nbins=45,
                        marginal="box",
                        title=f"Distribution of {pretty_var(selected_var)}",
                        labels={selected_var: pretty_var(selected_var)},
                    )
                    styled_plotly_chart(fig, height=430)

                section("Variable relationships")
                relational_vars = [v for v in DYNAMIC_VARS if v in df.columns and v != selected_var]
                c1, c2 = st.columns(2)
                with c1:
                    if relational_vars:
                        y_var = st.selectbox("Compare against", relational_vars, format_func=pretty_var, key="scatter_y")
                        sample_df = df[[selected_var, y_var]].dropna()
                        if len(sample_df) > 5000:
                            sample_df = sample_df.sample(5000, random_state=42)
                        fig = px.scatter(
                            sample_df,
                            x=selected_var,
                            y=y_var,
                            opacity=0.55,
                            title=f"{pretty_var(selected_var)} vs {pretty_var(y_var)}",
                            labels={selected_var: pretty_var(selected_var), y_var: pretty_var(y_var)},
                        )
                        styled_plotly_chart(fig, height=430)
                    else:
                        st.info("Need at least two dynamic numeric variables for a scatter plot.")

                with c2:
                    corr_vars = [v for v in DYNAMIC_VARS if v in df.columns]
                    if len(corr_vars) >= 2:
                        corr = df[corr_vars].corr(numeric_only=True)
                        corr.index = [pretty_var(i) for i in corr.index]
                        corr.columns = [pretty_var(c) for c in corr.columns]
                        fig = px.imshow(
                            corr,
                            text_auto=".2f",
                            zmin=-1,
                            zmax=1,
                            title="Dynamic variable correlation matrix",
                            labels=dict(color="Correlation"),
                        )
                        styled_plotly_chart(fig, height=430)
                    else:
                        st.info("Need at least two dynamic variables for a correlation heatmap.")

                with st.expander("Preview loaded panel"):
                    st.dataframe(df.head(700), use_container_width=True)


# ---------------------------------------------------------------------------
# Tab 4: Missingness
# ---------------------------------------------------------------------------

with tab4:
    section(
        "Missingness diagnostics",
        "Review variable completeness through summary charts and the exported missingness heatmap images.",
    )

    missing_summary_file = first_file(all_files, "missing_summary")
    if missing_summary_file:
        miss_df = read_table(str(missing_summary_file.path))
        long_miss = make_missingness_long_from_summary(miss_df)

        if not long_miss.empty and px is not None:
            c1, c2 = st.columns([1.25, 1])

            with c1:
                fig = px.bar(
                    long_miss,
                    x="city_display" if "city_display" in long_miss.columns else "city",
                    y="pct_missing",
                    color="variable",
                    facet_col="year" if "year" in long_miss.columns else None,
                    barmode="group",
                    title="Missingness by city, year, and variable",
                    labels={"city_display": "City", "pct_missing": "% missing", "variable": "Variable"},
                )
                styled_plotly_chart(fig, height=470)

            with c2:
                pivot_index = "city_display" if "city_display" in long_miss.columns else "city"
                pivot = long_miss.pivot_table(index=pivot_index, columns="variable", values="pct_missing", aggfunc="mean")
                fig = px.imshow(
                    pivot,
                    aspect="auto",
                    title="Average missingness heatmap",
                    labels=dict(color="% missing"),
                )
                styled_plotly_chart(fig, height=470)

        st.markdown("#### Missingness summary table")
        st.dataframe(miss_df, use_container_width=True, hide_index=True)
    else:
        st.info("No `missing_summary_all.csv` file was found.")

    section("Exported heatmap gallery")
    if not missing_images:
        st.info("No missingness heatmap PNG files were found.")
    else:
        img_cities = sorted({f.city for f in missing_images if f.city})
        selected_img_city = st.selectbox("City", img_cities, format_func=display_city, key="img_city")
        img_years = available_years(missing_images, selected_img_city)
        selected_img_year = st.selectbox("Year", img_years, key="img_year")
        image_file = first_file(missing_images, "missingness_image", selected_img_city, selected_img_year)

        if image_file:
            st.image(str(image_file.path), caption=image_file.path.name, use_container_width=True)


# ---------------------------------------------------------------------------
# Tab 5: Static variables
# ---------------------------------------------------------------------------

with tab5:
    section(
        "Static urban-form variables",
        "Explore road length, points of interest, population density, and public transport indicators.",
    )

    static_csv_files = [f for f in static_files if f.suffix == "csv"]
    if not static_csv_files:
        st.info("No static variable CSV files were found. The app ignores GPKG here for Streamlit portability.")
    else:
        if not static_df_summary.empty and px is not None:
            available_static_means = [c for c in static_df_summary.columns if c.endswith("_mean")]
            if available_static_means:
                static_col = st.selectbox(
                    "Cross-city static variable",
                    available_static_means,
                    index=0,
                    format_func=lambda c: pretty_var(c.replace("_mean", "")),
                )
                fig = px.bar(
                    static_df_summary.sort_values(static_col, ascending=False),
                    x="city",
                    y=static_col,
                    title=f"Average {pretty_var(static_col.replace('_mean', ''))} by city",
                    labels={"city": "City", static_col: pretty_var(static_col.replace("_mean", ""))},
                )
                styled_plotly_chart(fig, height=430)

        static_city_options = sorted({f.city for f in static_csv_files if f.city})
        selected_static_city = st.selectbox("Inspect one city", static_city_options, format_func=display_city, key="static_city")
        selected_static_file = first_file(static_csv_files, "static", selected_static_city)

        if selected_static_file:
            sdf = read_table(str(selected_static_file.path))
            nums = numeric_columns(sdf)

            c1, c2, c3 = st.columns(3)
            with c1:
                metric_card("Rows", f"{len(sdf):,}", "Static grid records")
            with c2:
                metric_card("Columns", f"{len(sdf.columns):,}", "Static variables and identifiers")
            with c3:
                metric_card("Mapped vars", f"{len([v for v in STATIC_VARS if v in sdf.columns])}", "Configured static variables present")

            if nums:
                c1, c2 = st.columns(2)

                with c1:
                    x_var = st.selectbox(
                        "Histogram variable",
                        nums,
                        index=nums.index("pop_density_km2") if "pop_density_km2" in nums else 0,
                        format_func=pretty_var,
                        key="static_hist",
                    )
                    fig = px.histogram(
                        sdf,
                        x=x_var,
                        nbins=45,
                        marginal="box",
                        title=f"{display_city(selected_static_city)}: {pretty_var(x_var)} distribution",
                        labels={x_var: pretty_var(x_var)},
                    )
                    styled_plotly_chart(fig, height=430)

                with c2:
                    scatter_options = [v for v in STATIC_VARS if v in sdf.columns]
                    if len(scatter_options) >= 2:
                        sx = st.selectbox("Scatter X", scatter_options, index=0, format_func=pretty_var, key="static_x")
                        sy = st.selectbox("Scatter Y", scatter_options, index=1, format_func=pretty_var, key="static_y")
                        plot_df = sdf[[sx, sy]].dropna()
                        if len(plot_df) > 5000:
                            plot_df = plot_df.sample(5000, random_state=42)
                        fig = px.scatter(
                            plot_df,
                            x=sx,
                            y=sy,
                            opacity=0.55,
                            title=f"{pretty_var(sx)} vs {pretty_var(sy)}",
                            labels={sx: pretty_var(sx), sy: pretty_var(sy)},
                        )
                        styled_plotly_chart(fig, height=430)
                    else:
                        st.info("Need at least two configured static variables for a scatter plot.")

                corr_vars = [v for v in STATIC_VARS if v in sdf.columns]
                if len(corr_vars) >= 2:
                    section("Static variable correlation")
                    corr = sdf[corr_vars].corr(numeric_only=True)
                    corr.index = [pretty_var(i) for i in corr.index]
                    corr.columns = [pretty_var(c) for c in corr.columns]
                    fig = px.imshow(
                        corr,
                        text_auto=".2f",
                        zmin=-1,
                        zmax=1,
                        title="Static variable correlation matrix",
                        labels=dict(color="Correlation"),
                    )
                    styled_plotly_chart(fig, height=520)

            with st.expander("Preview static data"):
                st.dataframe(sdf.head(700), use_container_width=True)


# ---------------------------------------------------------------------------
# Tab 6: Output explorer
# ---------------------------------------------------------------------------

with tab6:
    section(
        "Output explorer",
        "Use this as the data room. The polished visuals above should be your main dashboard view.",
    )

    kind_options = ["All"] + sorted({f.kind for f in all_files})
    selected_kind = st.selectbox("File type", kind_options)

    filtered_files = all_files
    if selected_kind != "All":
        filtered_files = [f for f in filtered_files if f.kind == selected_kind]

    explorer_df = pd.DataFrame(
        [
            {
                "kind": f.kind,
                "city": display_city(f.city),
                "year": f.year,
                "format": f.suffix,
                "file": f.path.name,
                "size": human_file_size(f.path),
                "path": str(f.path),
            }
            for f in filtered_files
        ]
    )
    st.dataframe(explorer_df, use_container_width=True, hide_index=True)

    selectable = [f for f in filtered_files if f.suffix in {"csv", "parquet", "png"}]
    if selectable:
        selected_name = st.selectbox("Open a file", [str(f.path) for f in selectable])
        selected_path = Path(selected_name)

        if selected_path.suffix.lower() == ".png":
            st.image(str(selected_path), caption=selected_path.name, use_container_width=True)
        else:
            opened = read_table(str(selected_path))
            st.caption(f"{selected_path.name}: {len(opened):,} rows, {len(opened.columns):,} columns")
            st.dataframe(opened.head(1000), use_container_width=True)
            st.download_button(
                "Download previewed table as CSV",
                data=opened.to_csv(index=False).encode("utf-8"),
                file_name=f"{selected_path.stem}_dashboard_export.csv",
                mime="text/csv",
            )
