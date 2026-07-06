import streamlit as st
import pandas as pd
import folium
from folium.plugins import Draw, AntPath
import numpy as np

from shapely.geometry import LineString, Point
from shapely.ops import transform
from shapely.strtree import STRtree
from shapely.prepared import prep

from pyproj import Transformer, CRS
from streamlit_folium import st_folium

# =========================================================
# PAGE CONFIG
# =========================================================

st.set_page_config(
    page_title="AI Mobility Dispatch Engine vFinal",
    layout="wide"
)

# =========================================================
# CONSTANTS
# =========================================================

EPSILON = 1e-6

DEFAULT_CENTER = [37.5665, 126.9780]

CSV_PATH = "법정동좌표_좌표완성.csv"

# =========================================================
# CRS
# =========================================================

WGS84 = CRS.from_epsg(4326)
UTMK = CRS.from_epsg(5179)

to_utmk = Transformer.from_crs(
    WGS84,
    UTMK,
    always_xy=True
).transform

to_wgs84 = Transformer.from_crs(
    UTMK,
    WGS84,
    always_xy=True
).transform

# =========================================================
# DATA LOAD
# =========================================================

@st.cache_data(show_spinner=False)
def load_base_db(path: str):

    try:
        df = pd.read_csv(
            path,
            encoding="utf-8-sig"
        )

    except Exception:
        df = pd.read_csv(
            path,
            encoding="cp949"
        )

    df = (
        df
        .dropna(subset=["위도", "경도"])
        .rename(columns={
            "위도": "lat",
            "경도": "lng"
        })
    )

    if "법정동구분코드" in df.columns:
        df = df[df["법정동구분코드"] != "시도"]

    df = df.reset_index(drop=True)

    return df


try:
    df_base = load_base_db(CSV_PATH)

except Exception as e:
    st.error(f"GIS DB 로드 실패: {e}")
    st.stop()

# =========================================================
# UTILS
# =========================================================

def safe_unit_vector(vec: np.ndarray):

    norm = np.linalg.norm(vec)

    if norm < EPSILON:
        return None

    return vec / norm


def get_nearest_segment(tree, segments, point):

    nearest_result = tree.nearest(point)

    # shapely 2.x
    if hasattr(nearest_result, "coords"):
        return nearest_result

    # shapely 1.x fallback
    return segments[nearest_result]


def select_recent_segments(segments, recent_n):

    if recent_n <= 0:
        return segments

    selected = []

    for seg in reversed(segments):

        selected.append(seg)

        if len(selected) >= recent_n:
            break

    return list(reversed(selected))


# =========================================================
# CORE ENGINE
# =========================================================

def run_dispatch_engine(
    df,
    path_coords,
    corridor_km=5.0,
    heading_angle_deg=60.0,
    simplify_m=15.0,
    recent_n=0,
    near_road_threshold_m=1500.0
):

    if not path_coords or len(path_coords) < 2:

        return {
            "result_df": pd.DataFrame(),
            "polygon_wgs84": None,
            "metrics": {}
        }

    # -----------------------------------------------------
    # RAW LINE
    # -----------------------------------------------------

    raw_line_wgs84 = LineString([
        (c[1], c[0])
        for c in path_coords
    ])

    raw_line_utmk = transform(
        to_utmk,
        raw_line_wgs84
    )

    # -----------------------------------------------------
    # SIMPLIFICATION
    # -----------------------------------------------------

    simplified_line_utmk = raw_line_utmk.simplify(
        simplify_m,
        preserve_topology=True
    )

    simplified_line_wgs84 = transform(
        to_wgs84,
        simplified_line_utmk
    )

    # -----------------------------------------------------
    # DISTANCE METRICS
    # -----------------------------------------------------

    raw_km = raw_line_utmk.length / 1000.0
    simplified_km = simplified_line_utmk.length / 1000.0

    # -----------------------------------------------------
    # CORRIDOR BUFFER
    # -----------------------------------------------------

    corridor_poly_utmk = simplified_line_utmk.buffer(
        corridor_km * 1000.0
    )

    corridor_poly_wgs84 = transform(
        to_wgs84,
        corridor_poly_utmk
    )

    prepared_corridor = prep(corridor_poly_utmk)

    # -----------------------------------------------------
    # BBOX PREFILTER
    # -----------------------------------------------------

    min_lng, min_lat, max_lng, max_lat = (
        corridor_poly_wgs84.bounds
    )

    bbox_df = df[
        (df["lng"] >= min_lng)
        & (df["lng"] <= max_lng)
        & (df["lat"] >= min_lat)
        & (df["lat"] <= max_lat)
    ].copy()

    if bbox_df.empty:

        return {
            "result_df": pd.DataFrame(),
            "polygon_wgs84": corridor_poly_wgs84,
            "metrics": {
                "raw_km": raw_km,
                "simplified_km": simplified_km,
                "matched_count": 0
            }
        }

    # -----------------------------------------------------
    # SEGMENTS
    # -----------------------------------------------------

    line_coords = list(
        simplified_line_utmk.coords
    )

    segments = [
        LineString([
            line_coords[i],
            line_coords[i + 1]
        ])
        for i in range(len(line_coords) - 1)
    ]

    segments = select_recent_segments(
        segments,
        recent_n
    )

    if len(segments) == 0:

        return {
            "result_df": pd.DataFrame(),
            "polygon_wgs84": corridor_poly_wgs84,
            "metrics": {
                "raw_km": raw_km,
                "simplified_km": simplified_km,
                "matched_count": 0
            }
        }

    tree = STRtree(segments)

    cos_threshold = np.cos(
        np.radians(heading_angle_deg)
    )

    # -----------------------------------------------------
    # MAIN FILTER LOOP
    # -----------------------------------------------------

    valid_indices = []

    for idx, row in bbox_df.iterrows():

        px, py = to_utmk(
            row["lng"],
            row["lat"]
        )

        point = Point(px, py)

        # ---------------------------------------------
        # Fast boundary rejection
        # ---------------------------------------------

        if not prepared_corridor.covers(point):
            continue

        # ---------------------------------------------
        # Nearest segment
        # ---------------------------------------------

        nearest_seg = get_nearest_segment(
            tree,
            segments,
            point
        )

        road_distance_m = nearest_seg.distance(
            point
        )

        # ---------------------------------------------
        # SHORT CIRCUIT FAST PASS
        # ---------------------------------------------

        if road_distance_m <= near_road_threshold_m:

            valid_indices.append(idx)
            continue

        # ---------------------------------------------
        # Heading vector
        # ---------------------------------------------

        seg_start = nearest_seg.coords[0]
        seg_end = nearest_seg.coords[1]

        heading_vector = np.array([
            seg_end[0] - seg_start[0],
            seg_end[1] - seg_start[1]
        ])

        heading_unit = safe_unit_vector(
            heading_vector
        )

        if heading_unit is None:
            continue

        # ---------------------------------------------
        # Target vector
        # ---------------------------------------------

        target_vector = np.array([
            px - seg_start[0],
            py - seg_start[1]
        ])

        target_unit = safe_unit_vector(
            target_vector
        )

        if target_unit is None:

            valid_indices.append(idx)
            continue

        # ---------------------------------------------
        # Dot product
        # ---------------------------------------------

        dot = np.clip(
            np.dot(
                heading_unit,
                target_unit
            ),
            -1.0,
            1.0
        )

        # ---------------------------------------------
        # Final cone filter
        # ---------------------------------------------

        if dot >= cos_threshold:

            valid_indices.append(idx)

    # -----------------------------------------------------
    # RESULT
    # -----------------------------------------------------

    result_df = df.loc[
        sorted(list(set(valid_indices)))
    ].copy()

    metrics = {
        "raw_km": raw_km,
        "simplified_km": simplified_km,
        "matched_count": len(result_df),
        "segment_count": len(segments)
    }

    return {
        "result_df": result_df,
        "polygon_wgs84": corridor_poly_wgs84,
        "metrics": metrics
    }

# =========================================================
# SESSION STATE
# =========================================================

if "map_instance_id" not in st.session_state:
    st.session_state.map_instance_id = 0

# =========================================================
# UI
# =========================================================

st.title("📦 AI Mobility Dispatch Engine vFinal")

st.caption(
    "EPSG:5179 + STRtree + Heading Cone + Corridor Buffer + "
    "Douglas-Peucker Simplification + Temporal Window"
)

st.write("---")

col_map, col_result = st.columns([13, 11])

# =========================================================
# LEFT PANEL
# =========================================================

with col_map:

    st.subheader("🗺️ Real-time Dispatch Corridor Map")

    if st.button(
        "🔄 전체 초기화",
        use_container_width=True
    ):

        st.session_state.map_instance_id += 1
        st.rerun()

    st.write("### ⚙️ Engine Parameters")

    corridor_km = st.slider(
        "Corridor Buffer Radius (km)",
        0.5,
        10.0,
        5.0,
        0.5
    )

    heading_angle_deg = st.slider(
        "Heading Cone Angle (deg)",
        30,
        180,
        60,
        5
    )

    with st.expander("🛠️ Advanced Settings"):

        simplify_m = st.slider(
            "GPS Simplification Tolerance (m)",
            0.0,
            50.0,
            15.0,
            1.0
        )

        recent_n = st.slider(
            "Recent Segment Window",
            0,
            30,
            0,
            1
        )

        near_road_threshold_m = st.slider(
            "Near-road Auto Accept Distance (m)",
            100.0,
            3000.0,
            1500.0,
            100.0
        )

    # -----------------------------------------------------
    # BASE MAP
    # -----------------------------------------------------

    base_map = folium.Map(
        location=DEFAULT_CENTER,
        zoom_start=11,
        control_scale=True
    )

    folium.TileLayer(
        "OpenStreetMap",
        name="Road Map"
    ).add_to(base_map)

    folium.TileLayer(
        "CartoDB Positron",
        name="Light Map"
    ).add_to(base_map)

    draw_plugin = Draw(
        export=False,
        position="topright",
        draw_options={
            "polyline": {
                "allowIntersection": True,
                "shapeOptions": {
                    "color": "#00B0FF",
                    "weight": 4,
                    "opacity": 0.9
                }
            },
            "polygon": False,
            "rectangle": False,
            "circle": False,
            "marker": False,
            "circlemarker": False
        }
    )

    draw_plugin.add_to(base_map)

    folium.LayerControl().add_to(base_map)

    map_placeholder = st.empty()

# =========================================================
# MAP RENDER
# =========================================================

with map_placeholder:

    map_data = st_folium(
        base_map,
        width="100%",
        height=700,
        key=f"draw_map_{st.session_state.map_instance_id}"
    )

# =========================================================
# PATH PARSE
# =========================================================

current_path = []

if map_data and map_data.get("all_drawings"):

    drawings = map_data["all_drawings"]

    if drawings:

        last_draw = drawings[-1]

        geom = last_draw.get("geometry")

        if geom and geom["type"] == "LineString":

            current_path = [
                [c[1], c[0]]
                for c in geom["coordinates"]
            ]

# =========================================================
# ENGINE EXECUTION
# =========================================================

result_df = pd.DataFrame()

polygon_wgs84 = None

metrics = {}

if current_path:

    result = run_dispatch_engine(
        df=df_base,
        path_coords=current_path,
        corridor_km=corridor_km,
        heading_angle_deg=heading_angle_deg,
        simplify_m=simplify_m,
        recent_n=recent_n,
        near_road_threshold_m=near_road_threshold_m
    )

    result_df = result["result_df"]
    polygon_wgs84 = result["polygon_wgs84"]
    metrics = result["metrics"]

# =========================================================
# RESULT MAP
# =========================================================

if current_path and polygon_wgs84 is not None:

    result_map = folium.Map(
        location=current_path[0],
        zoom_start=10,
        control_scale=True
    )

    folium.TileLayer(
        "CartoDB Positron"
    ).add_to(result_map)

    # Animated route
    AntPath(
        locations=current_path,
        color="#00796B",
        pulse_color="#00E5FF",
        weight=5,
        delay=1000
    ).add_to(result_map)

    # Corridor polygon
    poly_coords = [
        (p[1], p[0])
        for p in polygon_wgs84.exterior.coords
    ]

    folium.Polygon(
        locations=poly_coords,
        color="#FF1744",
        weight=2,
        fill_color="#FF1744",
        fill_opacity=0.12
    ).add_to(result_map)

    # Result markers
    for _, row in result_df.iterrows():

        folium.CircleMarker(
            location=[
                row["lat"],
                row["lng"]
            ],
            radius=5,
            color="#00E5FF",
            fill=True,
            fill_color="#0091EA",
            fill_opacity=0.7,
            tooltip=row["토지소재지명"]
        ).add_to(result_map)

    path_fingerprint = (
        len(current_path)
        + int(metrics.get("raw_km", 0) * 100)
    )

    with col_map:

        st.info(
            f"""
📊 실시간 노선 분석 리포트

- 원본 거리: {metrics.get("raw_km", 0):.2f} km
- 압축 거리: {metrics.get("simplified_km", 0):.2f} km
- 활성 세그먼트: {metrics.get("segment_count", 0)}
- 매핑 권역 수: {metrics.get("matched_count", 0)}
"""
        )

        _ = st_folium(
            result_map,
            width="100%",
            height=700,
            key=f"result_map_{st.session_state.map_instance_id}_{path_fingerprint}"
        )

# =========================================================
# RIGHT PANEL
# =========================================================

with col_result:

    st.subheader("📋 Dispatch Result Regions")

    if not result_df.empty:

        town_names = sorted(
            result_df["토지소재지명"]
            .dropna()
            .unique()
            .tolist()
        )

        csv_text = ",".join(town_names)

        st.success(
            f"✅ {len(town_names)}개 권역 매핑 완료"
        )

        st.code(
            csv_text,
            language="text"
        )

        # -------------------------------------------------
        # DOWNLOAD
        # -------------------------------------------------

        export_columns = [
            c for c in [
                "법정동코드",
                "관할소관청코드",
                "토지소재지명",
                "법정동구분코드"
            ]
            if c in result_df.columns
        ]

        csv_data = result_df[
            export_columns
        ].to_csv(
            index=False,
            encoding="utf-8-sig"
        )

        st.download_button(
            label="📥 CSV 다운로드",
            data=csv_data,
            file_name="dispatch_regions.csv",
            mime="text/csv",
            use_container_width=True
        )

        with st.expander("🔍 상세 데이터"):

            st.dataframe(
                result_df[export_columns],
                use_container_width=True,
                hide_index=True
            )

    else:

        st.info(
            """
💡 사용 방법

1. 지도 우측 상단 선 그리기 툴 선택
2. 배송/주행 경로 드로잉
3. 실시간 corridor + heading filtering 수행
4. 권역 자동 매핑 및 CSV 추출
"""
        )
