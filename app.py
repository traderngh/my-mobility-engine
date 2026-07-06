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
# 페이지 설정 (모바일 최적화 반응형 wide 레이아웃)
# =========================================================

st.set_page_config(
    page_title="AI 모빌리티 배차 관제 엔진 vFinal",
    layout="wide"
)

# =========================================================
# 상수 설정
# =========================================================

EPSILON = 1e-6

DEFAULT_CENTER = [37.5665, 126.9780]

CSV_PATH = "법정동좌표_좌표완성.csv"

# =========================================================
# 좌표계 정의 (WGS84 <-> UTM-K 수치 매핑)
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
# 데이터 로드 데이터베이스
# =========================================================

@st.cache_data(show_spinner=False)
def load_base_db(path: str):
    try:
        df = pd.read_csv(path, encoding="utf-8-sig")
    except Exception:
        df = pd.read_csv(path, encoding="cp949")

    df = (
        df
        .dropna(subset=["위도", "경도"])
        .rename(columns={"위도": "lat", "경도": "lng"})
    )

    if "법정동구분코드" in df.columns:
        df = df[df["법정동구분코드"] != "시도"]

    df = df.reset_index(drop=True)
    return df


try:
    df_base = load_base_db(CSV_PATH)
except Exception as e:
    st.error(f"GIS 데이터베이스 로드 실패: {e}")
    st.stop()

# =========================================================
# 유틸리티 함수
# =========================================================

def safe_unit_vector(vec: np.ndarray):
    norm = np.linalg.norm(vec)
    if norm < EPSILON:
        return None
    return vec / norm


def get_nearest_segment(tree, segments, point):
    nearest_result = tree.nearest(point)
    if hasattr(nearest_result, "coords"):
        return nearest_result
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
# 코어 관제 연산 엔진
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
        return {"result_df": pd.DataFrame(), "polygon_wgs84": None, "metrics": {}}

    raw_line_wgs84 = LineString([(c[1], c[0]) for c in path_coords])
    raw_line_utmk = transform(to_utmk, raw_line_wgs84)

    # 드래그 특성상 미세 좌표가 많이 찍히므로, Douglas-Peucker 가속이 필수적입니다.
    simplified_line_utmk = raw_line_utmk.simplify(simplify_m, preserve_topology=True)
    simplified_line_wgs84 = transform(to_wgs84, simplified_line_utmk)

    raw_km = raw_line_utmk.length / 1000.0
    simplified_km = simplified_line_utmk.length / 1000.0

    corridor_poly_utmk = simplified_line_utmk.buffer(corridor_km * 1000.0)
    corridor_poly_wgs84 = transform(to_wgs84, corridor_poly_utmk)
    prepared_corridor = prep(corridor_poly_utmk)

    min_lng, min_lat, max_lng, max_lat = corridor_poly_wgs84.bounds
    bbox_df = df[
        (df["lng"] >= min_lng) & (df["lng"] <= max_lng) & 
        (df["lat"] >= min_lat) & (df["lat"] <= max_lat)
    ].copy()

    if bbox_df.empty:
        return {
            "result_df": pd.DataFrame(),
            "polygon_wgs84": corridor_poly_wgs84,
            "metrics": {"raw_km": raw_km, "simplified_km": simplified_km, "matched_count": 0}
        }

    line_coords = list(simplified_line_utmk.coords)
    segments = [LineString([line_coords[i], line_coords[i + 1]]) for i in range(len(line_coords) - 1)]
    segments = select_recent_segments(segments, recent_n)

    if len(segments) == 0:
        return {
            "result_df": pd.DataFrame(),
            "polygon_wgs84": corridor_poly_wgs84,
            "metrics": {"raw_km": raw_km, "simplified_km": simplified_km, "matched_count": 0}
        }

    tree = STRtree(segments)
    cos_threshold = np.cos(np.radians(heading_angle_deg))
    valid_indices = []

    for idx, row in bbox_df.iterrows():
        px, py = to_utmk(row["lng"], row["lat"])
        point = Point(px, py)

        if not prepared_corridor.covers(point):
            continue

        nearest_seg = get_nearest_segment(tree, segments, point)
        road_distance_m = nearest_seg.distance(point)

        if road_distance_m <= near_road_threshold_m:
            valid_indices.append(idx)
            continue

        seg_start = nearest_seg.coords[0]
        seg_end = nearest_seg.coords[1]
        heading_vector = np.array([seg_end[0] - seg_start[0], seg_end[1] - seg_start[1]])
        heading_unit = safe_unit_vector(heading_vector)
        if heading_unit is None:
            continue

        target_vector = np.array([px - seg_start[0], py - seg_start[1]])
        target_unit = safe_unit_vector(target_vector)
        if target_unit is None:
            valid_indices.append(idx)
            continue

        dot = np.clip(np.dot(heading_unit, target_unit), -1.0, 1.0)
        if dot >= cos_threshold:
            valid_indices.append(idx)

    result_df = df.loc[sorted(list(set(valid_indices)))].copy()
    metrics = {
        "raw_km": raw_km,
        "simplified_km": simplified_km,
        "matched_count": len(result_df),
        "segment_count": len(segments)
    }

    return {"result_df": result_df, "polygon_wgs84": corridor_poly_wgs84, "metrics": metrics}

# =========================================================
# 세션 상태 초기화 및 관리
# =========================================================

if "map_instance_id" not in st.session_state:
    st.session_state.map_instance_id = 0
if "global_path" not in st.session_state:
    st.session_state.global_path = []

# =========================================================
# 사용자 인터페이스 (UI) 구성
# =========================================================

st.title("📦 AI 모빌리티 배차 관제 엔진 vFinal")
st.caption("정밀 투영계(EPSG:5179) + STRtree 공간 가속 + 모바일 연속 드래그(자유곡선) 그리기 연동")
st.write("---")

col_map, col_result = st.columns([13, 11])

with col_map:
    st.subheader("🗺️ 실시간 매핑 관제 지도")

    if st.button("🔄 전체 초기화", use_container_width=True):
        st.session_state.map_instance_id += 1
        st.session_state.global_path = []
        st.rerun()

    st.write("### ⚙️ 관제 파라미터 제어")
    corridor_km = st.slider("관제 회랑 반경 (km)", 0.5, 10.0, 5.0, 0.5)
    heading_angle_deg = st.slider("전방 진행 시야각 (도)", 30, 180, 60, 5)

    with st.expander("🛠️ 고급 엔진 세부 설정"):
        simplify_m = st.slider("GPS 데이터 압축 오차 (m)", 0.0, 50.0, 15.0, 1.0)
        recent_n = st.slider("최근 주행 세그먼트 탐색 창", 0, 30, 0, 1)
        near_road_threshold_m = st.slider("인접 도로 자동 매핑 거리 (m)", 100.0, 3000.0, 1500.0, 100.0)

    # -----------------------------------------------------
    # 지도 영역 국문 패치 및 프래그먼트 격리
    # -----------------------------------------------------
    @st.fragment
    def render_interactive_map():
        base_map = folium.Map(location=DEFAULT_CENTER, zoom_start=11, control_scale=True)
        
        # 100% 한글 브이월드(Vworld) 공공 배경지도
        folium.TileLayer(
            tiles="https://xdworld.vworld.kr/2d/Base/service/{z}/{x}/{y}.png",
            attr="Vworld",
            name="브이월드 한글 지도",
            overlay=False,
            control=True
        ).add_to(base_map)
        
        # 모바일 연속 드래그(그리기) 인식을 위한 플러그인 튜닝 옵션
        draw_plugin = Draw(
            export=False,
            position="topright",
            draw_options={
                "polyline": {
                    "allowIntersection": True,
                    "repeatMode": False,
                    "guidelineDistance": 10, # 드래그 감도 최적화
                    "maxPoints": 1000,
                    "shapeOptions": {
                        "color": "#00B0FF",
                        "weight": 6,
                        "opacity": 0.95,
                        "clickable": False
                    }
                },
                "polygon": False, "rectangle": False, "circle": False, "marker": False, "circlemarker": False
            }
        )
        draw_plugin.add_to(base_map)
        
        map_data = st_folium(
            base_map,
            height=500,
            use_container_width=True,
            key=f"input_map_{st.session_state.map_instance_id}"
        )
        
        if map_data and map_data.get("all_drawings"):
            drawings = map_data["all_drawings"]
            if drawings:
                last_draw = drawings[-1]
                geom = last_draw.get("geometry")
                if geom and geom["type"] == "LineString":
                    path = [[c[1], c[0]] for c in geom["coordinates"]]
                    if path != st.session_state.global_path:
                        st.session_state.global_path = path
                        st.rerun()

    render_interactive_map()

# =========================================================
# 백엔드 엔진 연산 및 결과 노출
# =========================================================

current_path = st.session_state.global_path
result_df = pd.DataFrame()
polygon_wgs84 = None
metrics = {}

if current_path:
    result = run_dispatch_engine(
        df=df_base, path_coords=current_path, corridor_km=corridor_km,
        heading_angle_deg=heading_angle_deg, simplify_m=simplify_m,
        recent_n=recent_n, near_road_threshold_m=near_road_threshold_m
    )
    result_df = result["result_df"]
    polygon_wgs84 = result["polygon_wgs84"]
    metrics = result["metrics"]

# 결과 지도 및 다운로드 뷰 레이아웃
if current_path and polygon_wgs84 is not None:
    result_map = folium.Map(location=current_path[0], zoom_start=11, control_scale=True)
    
    folium.TileLayer(
        tiles="https://xdworld.vworld.kr/2d/Base/service/{z}/{x}/{y}.png",
        attr="Vworld",
        name="브이월드 한글 지도"
    ).add_to(result_map)

    AntPath(locations=current_path, color="#00796B", pulse_color="#00E5FF", weight=5, delay=1000).add_to(result_map)
    
    poly_coords = [(p[1], p[0]) for p in polygon_wgs84.exterior.coords]
    folium.Polygon(locations=poly_coords, color="#FF1744", weight=2, fill_color="#FF1744", fill_opacity=0.12).add_to(result_map)

    for _, row in result_df.iterrows():
        folium.CircleMarker(location=[row["lat"], row["lng"]], radius=5, color="#00E5FF", fill=True, fill_color="#0091EA", fill_opacity=0.7, tooltip=row["토지소재지명"]).add_to(result_map)

    path_fingerprint = len(current_path) + int(metrics.get("raw_km", 0) * 100)

    with col_map:
        st.info(f"""
📊 실시간 노선 분석 리포트
- 원본 주행 거리: {metrics.get("raw_km", 0):.2f} km
- 알고리즘 압축 거리: {metrics.get("simplified_km", 0):.2f} km
- 최종 매핑 권역 수: {metrics.get("matched_count", 0)} 개
""")
        _ = st_folium(result_map, height=500, use_container_width=True, key=f"res_map_{st.session_state.map_instance_id}_{path_fingerprint}")

with col_result:
    st.subheader("📋 매핑 완료된 배차 대상 권역")
    if not result_df.empty:
        town_names = sorted(result_df["토지소재지명"].dropna().unique().tolist())
        csv_text = ",".join(town_names)

        st.success(f"✅ 총 {len(town_names)}개 법정동 권역 매핑 완료")
        st.code(csv_text, language="text")

        export_columns = [c for c in ["법정동코드", "관할소관청코드", "토지소재지명", "법정동구분코드"] if c in result_df.columns]
        csv_data = result_df[export_columns].to_csv(index=False, encoding="utf-8-sig")

        st.download_button(label="📥 매핑 데이터 CSV 다운로드", data=csv_data, file_name="dispatch_regions.csv", mime="text/csv", use_container_width=True)
        with st.expander("🔍 매핑 세부 데이터 테이블 보기"):
            st.dataframe(result_df[export_columns], use_container_width=True, hide_index=True)
    else:
        st.info("""
💡 **모바일 드래그 그리기 안내**
1. 지도의 우측 상단 **선 그리기 아이콘**을 터치합니다.
2. 손가락을 떼지 않고 지도 위에 주행 경로를 **그림 그리듯 부드럽게 슥 드래그**해 주세요.
3. 드래그가 끝나고 손을 떼면 그 궤적을 따라 관제 연산과 한글 매핑이 즉시 시작됩니다.
""")