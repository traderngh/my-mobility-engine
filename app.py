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
# 상수 및 상태 관리 설정
# =========================================================

EPSILON = 1e-6
DEFAULT_CENTER = [37.5665, 126.9780]
CSV_PATH = "법정동좌표_좌표완성.csv"

# 세션 상태 초기화 (모바일 터치 튕김 방지 버퍼 저장소)
if "map_instance_id" not in st.session_state:
    st.session_state.map_instance_id = 0
if "active_path" not in st.session_state:
    st.session_state.active_path = []
if "calculated_path" not in st.session_state:
    st.session_state.calculated_path = []

# =========================================================
# 좌표계 정의 (WGS84 <-> UTM-K 수치 매핑)
# =========================================================

WGS84 = CRS.from_epsg(4326)
UTMK = CRS.from_epsg(5179)

to_utmk = Transformer.from_crs(WGS84, UTMK, always_xy=True).transform
to_wgs84 = Transformer.from_crs(UTMK, WGS84, always_xy=True).transform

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
# 코어 관제 연산 엔진
# =========================================================

def run_dispatch_engine(df, path_coords, corridor_km=5.0, heading_angle_deg=60.0, simplify_m=15.0, recent_n=0, near_road_threshold_m=1500.0):
    if not path_coords or len(path_coords) < 2:
        return {"result_df": pd.DataFrame(), "polygon_wgs84": None, "metrics": {}}

    raw_line_wgs84 = LineString([(c[1], c[0]) for c in path_coords])
    raw_line_utmk = transform(to_utmk, raw_line_wgs84)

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
        return {"result_df": pd.DataFrame(), "polygon_wgs84": corridor_poly_wgs84, "metrics": {"raw_km": raw_km, "simplified_km": simplified_km, "matched_count": 0}}

    line_coords = list(simplified_line_utmk.coords)
    segments = [LineString([line_coords[i], line_coords[i + 1]]) for i in range(len(line_coords) - 1)]

    if len(segments) == 0:
        return {"result_df": pd.DataFrame(), "polygon_wgs84": corridor_poly_wgs84, "metrics": {"raw_km": raw_km, "simplified_km": simplified_km, "matched_count": 0}}

    tree = STRtree(segments)
    cos_threshold = np.cos(np.radians(heading_angle_deg))
    valid_indices = []

    for idx, row in bbox_df.iterrows():
        px, py = to_utmk(row["lng"], row["lat"])
        point = Point(px, py)

        if not prepared_corridor.covers(point):
            continue

        nearest_seg = tree.nearest(point)
        if not hasattr(nearest_seg, "coords"):
            nearest_seg = segments[nearest_seg]
            
        road_distance_m = nearest_seg.distance(point)

        if road_distance_m <= near_road_threshold_m:
            valid_indices.append(idx)
            continue

        seg_start = nearest_seg.coords[0]
        seg_end = nearest_seg.coords[1]
        heading_vector = np.array([seg_end[0] - seg_start[0], seg_end[1] - seg_start[1]])
        norm = np.linalg.norm(heading_vector)
        heading_unit = heading_vector / norm if norm > EPSILON else None
        if heading_unit is None:
            continue

        target_vector = np.array([px - seg_start[0], py - seg_start[1]])
        norm_t = np.linalg.norm(target_vector)
        target_unit = target_vector / norm_t if norm_t > EPSILON else None
        if target_unit is None:
            valid_indices.append(idx)
            continue

        dot = np.clip(np.dot(heading_unit, target_unit), -1.0, 1.0)
        if dot >= cos_threshold:
            valid_indices.append(idx)

    result_df = df.loc[sorted(list(set(valid_indices)))].copy()
    return {
        "result_df": result_df,
        "polygon_wgs84": corridor_poly_wgs84,
        "metrics": {"raw_km": raw_km, "simplified_km": simplified_km, "matched_count": len(result_df), "segment_count": len(segments)}
    }

# =========================================================
# UI 레이아웃 및 제어 구성
# =========================================================

st.title("📦 AI 모빌리티 배차 관제 엔진 vFinal")
st.caption("모바일 터치 튕김 현상 원천 차단 버전 (클릭 방식 복원 및 수동 연산 락 적용)")
st.write("---")

col_map, col_result = st.columns([13, 11])

with col_map:
    st.subheader("🗺️ 실시간 매핑 관제 지도")

    # 가로 배치 버튼으로 깔끔하게 정렬
    btn_col1, btn_col2 = st.columns(2)
    with btn_col1:
        if st.button("🔄 전체 초기화", use_container_width=True):
            st.session_state.map_instance_id += 1
            st.session_state.active_path = []
            st.session_state.calculated_path = []
            st.rerun()
            
    with btn_col2:
        # 사용자가 선을 다 그린 뒤 누르는 실행 마스터 버튼
        if st.button("🚀 관제 연산 실행 및 고정", type="primary", use_container_width=True):
            if st.session_state.active_path:
                st.session_state.calculated_path = st.session_state.active_path
                st.rerun()
            else:
                st.warning("먼저 지도에 선을 그려주세요!")

    st.write("### ⚙️ 관제 파라미터 제어")
    corridor_km = st.slider("관제 회랑 반경 (km)", 0.5, 10.0, 5.0, 0.5)
    heading_angle_deg = st.slider("전방 진행 시야각 (도)", 30, 180, 60, 5)

    with st.expander("🛠️ 고급 엔진 세부 설정"):
        simplify_m = st.slider("GPS 데이터 압축 오차 (m)", 0.0, 50.0, 15.0, 1.0)
        near_road_threshold_m = st.slider("인접 도로 자동 매핑 거리 (m)", 100.0, 3000.0, 1500.0, 100.0)

    # -----------------------------------------------------
    # 실시간 입력 지도 (Fragment 격리를 통한 불시 새로고침 방어)
    # -----------------------------------------------------
    @st.fragment
    def render_interactive_map():
        base_map = folium.Map(location=DEFAULT_CENTER, zoom_start=11, control_scale=True)
        
        # 100% 한글 지도 적용
        folium.TileLayer(
            tiles="https://xdworld.vworld.kr/2d/Base/service/{z}/{x}/{y}.png",
            attr="Vworld",
            name="브이월드 한글 지도",
            overlay=False,
            control=True
        ).add_to(base_map)
        
        draw_plugin = Draw(
            export=False,
            position="topright",
            draw_options={
                "polyline": {
                    "allowIntersection": True,
                    "shapeOptions": {"color": "#00B0FF", "weight": 5, "opacity": 0.9}
                },
                "polygon": False, "rectangle": False, "circle": False, "marker": False, "circlemarker": False
            }
        )
        draw_plugin.add_to(base_map)
        
        map_data = st_folium(
            base_map,
            height=450,
            use_container_width=True,
            key=f"input_map_{st.session_state.map_instance_id}"
        )
        
        # 점을 찍을 때마다 백그라운드 세션에 조용히 저장 (Rerun으로 끊기지 않음)
        if map_data and map_data.get("all_drawings"):
            drawings = map_data["all_drawings"]
            if drawings:
                last_draw = drawings[-1]
                geom = last_draw.get("geometry")
                if geom and geom["type"] == "LineString":
                    path = [[c[1], c[0]] for c in geom["coordinates"]]
                    st.session_state.active_path = path

    render_interactive_map()

# =========================================================
# 백엔드 엔진 연산 및 결과 노출
# =========================================================

current_path = st.session_state.calculated_path
result_df = pd.DataFrame()
polygon_wgs84 = None
metrics = {}

if current_path:
    result = run_dispatch_engine(
        df=df_base, path_coords=current_path, corridor_km=corridor_km,
        heading_angle_deg=heading_angle_deg, simplify_m=simplify_m,
        near_road_threshold_m=near_road_threshold_m
    )
    result_df = result["result_df"]
    polygon_wgs84 = result["polygon_wgs84"]
    metrics = result["metrics"]

# 결과 지도 및 데이터 리포트 출력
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
📊 **최종 노선 분석 리포트**
- 원본 주행 거리: {metrics.get("raw_km", 0):.2f} km
- 알고리즘 압축 거리: {metrics.get("simplified_km", 0):.2f} km
- 최종 매핑 권역 수: {metrics.get("matched_count", 0)} 개
""")
        _ = st_folium(result_map, height=450, use_container_width=True, key=f"res_map_{st.session_state.map_instance_id}_{path_fingerprint}")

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
💡 **모바일 사용 방법 (안정화 버전)**

1. 지도의 우측 상단 **선 그리기 아이콘**을 클릭합니다.
2. 모바일 화면의 원하는 도로 포인트들을 **차례대로 톡톡 터치(클릭)**하여 경로를 연결해 나갑니다.
3. 선 그리기가 중간에 멈추거나 끊길 염려 없이, 원하는 만큼 끝까지 점을 다 찍어줍니다.
4. 선 그리기가 완전히 끝났다면 지도 위에 있는 빨간색 **"🚀 관제 연산 실행 및 고정"** 버튼을 터치해 주세요.
5. 버튼을 누르는 순간 하단에 깔끔한 **한글 지도 분석 리포트**와 **CSV 다운로드 창**이 출력됩니다.
""")