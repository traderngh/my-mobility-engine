import streamlit as st
import pandas as pd
import folium
from folium.plugins import AntPath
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

# 세션 상태 초기화 (순수 좌표 누적형 데이터 구조)
if "map_instance_id" not in st.session_state:
    st.session_state.map_instance_id = 0
if "active_path" not in st.session_state:
    st.session_state.active_path = []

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
        .dropna(subset=["위도", "경度"])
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

def run_dispatch_engine(df, path_coords, corridor_km=5.0, heading_angle_deg=60.0, simplify_m=15.0, near_road_threshold_m=1500.0):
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
st.caption("모바일 초안정 버전 (Draw 플러그인 제거 및 지도 터치 클릭 큐 매핑 시스템)")
st.write("---")

col_map, col_result = st.columns([13, 11])

with col_map:
    st.subheader("🗺️ 실시간 매핑 관제 지도")

    # 상단 제어 버튼 배치
    btn_col1, btn_col2 = st.columns(2)
    with btn_col1:
        if st.button("🔄 전체 초기화", use_container_width=True):
            st.session_state.map_instance_id += 1
            st.session_state.active_path = []
            st.rerun()
            
    with btn_col2:
        if st.button("⬅️ 직전 점 취소", use_container_width=True):
            if st.session_state.active_path:
                st.session_state.active_path.pop()
                st.rerun()

    st.write("### ⚙️ 관제 파라미터 제어")
    corridor_km = st.slider("관제 회랑 반경 (km)", 0.5, 10.0, 5.0, 0.5)
    heading_angle_deg = st.slider("전방 진행 시야각 (도)", 30, 180, 60, 5)

    with st.expander("🛠️ 고급 엔진 세부 설정"):
        simplify_m = st.slider("GPS 데이터 압축 오차 (m)", 0.0, 50.0, 15.0, 1.0)
        near_road_threshold_m = st.slider("인접 도로 자동 매핑 거리 (m)", 100.0, 3000.0, 1500.0, 100.0)

    # -----------------------------------------------------
    # 실시간 좌표 축적형 지도 구성 (Fragment 격리 제거하여 즉각 반영)
    # -----------------------------------------------------
    # 사용자가 선을 입력할 베이스 지도 정의
    if st.session_state.active_path:
        start_center = st.session_state.active_path[-1]
    else:
        start_center = DEFAULT_CENTER

    base_map = folium.Map(location=start_center, zoom_start=11, control_scale=True)
    
    # 100% 한글 브이월드 지도 레이어 연동
    folium.TileLayer(
        tiles="https://xdworld.vworld.kr/2d/Base/service/{z}/{x}/{y}.png",
        attr="Vworld",
        name="브이월드 한글 지도",
        overlay=False,
        control=False
    ).add_to(base_map)

    # 사용자가 현재까지 누적한 경로와 점들을 지도 위에 직접 가시화
    if st.session_state.active_path:
        # 진행 경로 표시
        folium.PolyLine(
            st.session_state.active_path,
            color="#00B0FF",
            weight=5,
            opacity=0.85
        ).add_to(base_map)
        
        # 꼭짓점 마커 오버레이
        for i, pt in enumerate(st.session_state.active_path):
            folium.CircleMarker(
                location=pt,
                radius=4,
                color="#00E5FF",
                fill=True,
                fill_color="#00B0FF",
                fill_opacity=0.9,
                popup=f"{i+1}번째 경로점"
            ).add_to(base_map)

    # 실시간으로 동기화하되, Draw 인터페이스를 완전히 도려내어 충돌 유실을 차단
    map_data = st_folium(
        base_map,
        height=450,
        use_container_width=True,
        key=f"touch_input_map_{st.session_state.map_instance_id}"
    )

    # 모바일 브라우저의 가장 순수한 터치 다운(last_clicked) 이벤트 가로채기 적용
    if map_data and map_data.get("last_clicked"):
        clicked_pt = [map_data["last_clicked"]["lat"], map_data["last_clicked"]["lng"]]
        
        # 중복 이벤트 트리거 방지 로직 결합
        if not st.session_state.active_path or st.session_state.active_path[-1] != clicked_pt:
            st.session_state.active_path.append(clicked_pt)
            st.rerun()

# =========================================================
# 백엔드 엔진 연산 및 결과 노출
# =========================================================

current_path = st.session_state.active_path
result_df = pd.DataFrame()
polygon_wgs84 = None
metrics = {}

if len(current_path) >= 2:
    result = run_dispatch_engine(
        df=df_base, path_coords=current_path, corridor_km=corridor_km,
        heading_angle_deg=heading_angle_deg, simplify_m=simplify_m,
        near_road_threshold_m=near_road_threshold_m
    )
    result_df = result["result_df"]
    polygon_wgs84 = result["polygon_wgs84"]
    metrics = result["metrics"]

# 결과 지도 및 데이터 리포트 출력
if len(current_path) >= 2 and polygon_wgs84 is not None:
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
📊 **실시간 노선 분석 리포트**
- 입력된 총 경유지: {len(current_path)} 개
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
💡 **모바일 한글 지도 사용 방법**

1. 별도의 그리기 도구 아이콘을 누를 필요가 없습니다.
2. 지도의 원하는 도로망을 **손가락으로 순서대로 툭툭 터치(클릭)**하세요.
3. 터치할 때마다 실시간으로 파란색 경로선과 포인트가 누적 연산됩니다.
4. 최소 **2개 이상의 점**이 찍히는 순간 하단에 실시간 관제 리포트와 완벽한 **한글 지명 권역**이 도출됩니다.
5. 잘못 찍었을 경우 상단의 **"⬅️ 직전 점 취소"** 버튼을 누르면 마지막 좌표만 안전하게 제거됩니다.
""")