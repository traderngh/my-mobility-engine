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

    # shapely 2.x 가속 엔진 대응
    if hasattr(nearest_result, "coords"):
        return nearest_result

    # shapely 1.x 예외 처리 예비층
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

        return {
            "result_df": pd.DataFrame(),
            "polygon_wgs84": None,
            "metrics": {}
        }

    # -----------------------------------------------------
    # 원본 경로 생성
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
    # 모바일 가속을 위한 실시간 단순화 경로 (Douglas-Peucker)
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
    # 주행 거리 통계 산출
    # -----------------------------------------------------

    raw_km = raw_line_utmk.length / 1000.0
    simplified_km = simplified_line_utmk.length / 1000.0

    # -----------------------------------------------------
    # 관제 회랑 버퍼 영역 생성 (Prepared Geometry 최적화 적용)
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
    # 경계 상자(BBox) 고속 사전 필터링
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
    # 세그먼트 변환 및 탐색 트리(STRtree) 구축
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
    # 메인 필터링 연산 루프 (공간 가속 및 쇼트서킷 알고리즘)
    # -----------------------------------------------------

    valid_indices = []

    for idx, row in bbox_df.iterrows():

        px, py = to_utmk(
            row["lng"],
            row["lat"]
        )

        point = Point(px, py)

        # ---------------------------------------------
        # 1차 검증: 실시간 회랑 외부 경계 탐지 고속 거부
        # ---------------------------------------------

        if not prepared_corridor.covers(point):
            continue

        # ---------------------------------------------
        # 최인접 선분 검색 및 거리 산출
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
        # 2차 검증: 초인접 권역 검사 생략 자동 매핑 (쇼트서킷)
        # ---------------------------------------------

        if road_distance_m <= near_road_threshold_m:

            valid_indices.append(idx)
            continue

        # ---------------------------------------------
        # 진행 방향 벡터(Heading Vector) 연산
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
        # 목적지 벡터(Target Vector) 연산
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
        # 내적(Dot Product) 연산 및 클리핑 안전장치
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
        # 3차 검증: 전방 진행 시야각(Cone) 필터 통과 판단
        # ---------------------------------------------

        if dot >= cos_threshold:

            valid_indices.append(idx)

    # -----------------------------------------------------
    # 정렬 및 인덱스 매핑 최종 결과 도출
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
# 세션 상태 초기화 (모바일 라이프사이클 처리)
# =========================================================

if "map_instance_id" not in st.session_state:
    st.session_state.map_instance_id = 0

# =========================================================
# 사용자 인터페이스 (UI) 구성 요소 - 100% 국문 변환 완료
# =========================================================

st.title("📦 AI 모빌리티 배차 관제 엔진 vFinal")

st.caption(
    "정밀 투영계(EPSG:5179) + STRtree 공간 가속 + 진행 시야각 필터 + "
    "실시간 버퍼 회랑 + Douglas-Peucker 데이터 경량화 + 시계열 윈도우 팩터"
)

st.write("---")

# 모바일 세로 배치 자동 호환을 위한 컬럼 레이아웃 선언
col_map, col_result = st.columns([13, 11])

# =========================================================
# 좌측 제어반 및 관제 맵 구성
# =========================================================

with col_map:

    st.subheader("🗺️ 실시간 매핑 관제 지도")

    if st.button(
        "🔄 전체 초기화",
        use_container_width=True
    ):
        st.session_state.map_instance_id += 1
        st.rerun()

    st.write("### ⚙️ 관제 파라미터 제어")

    corridor_km = st.slider(
        "관제 회랑 반경 (km)",
        0.5,
        10.0,
        5.0,
        0.5
    )

    heading_angle_deg = st.slider(
        "전방 진행 시야각 (도)",
        30,
        180,
        60,
        5
    )

    with st.expander("🛠️ 고급 엔진 세부 설정"):

        simplify_m = st.slider(
            "GPS 데이터 압축 허용 오차 (m)",
            0.0,
            50.0,
            15.0,
            1.0
        )

        recent_n = st.slider(
            "최근 주행 세그먼트 탐색 창",
            0,
            30,
            0,
            1
        )

        near_road_threshold_m = st.slider(
            "인접 도로 영역 자동 매핑 거리 (m)",
            100.0,
            3000.0,
            1500.0,
            100.0
        )

    # -----------------------------------------------------
    # 베이스 지도 생성 (모바일 로딩 속도를 위해 가벼운 Positron 지정)
    # -----------------------------------------------------

    base_map = folium.Map(
        location=DEFAULT_CENTER,
        zoom_start=11,
        control_scale=True
    )

    folium.TileLayer(
        "CartoDB Positron",
        name="라이트 맵"
    ).add_to(base_map)

    folium.TileLayer(
        "OpenStreetMap",
        name="일반 도로망"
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
# 지도 컴포넌트 동적 렌더링
# =========================================================

with map_placeholder:

    map_data = st_folium(
        base_map,
        width="100%",
        height=550,  # 갤럭시 화면 비율에 최적화된 모바일 전용 높이 조정
        use_container_width=True,
        key=f"draw_map_{st.session_state.map_instance_id}"
    )

# =========================================================
# 수신된 노선 드로잉 데이터 파싱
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
# 백엔드 엔진 연산 실행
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
# 연산 결과 시각화 레이어 렌더링
# =========================================================

if current_path and polygon_wgs84 is not None:

    result_map = folium.Map(
        location=current_path[0],
        zoom_start=11,
        control_scale=True
    )

    folium.TileLayer(
        "CartoDB Positron"
    ).add_to(result_map)

    # 실시간 애니메이션 동선 표시
    AntPath(
        locations=current_path,
        color="#00796B",
        pulse_color="#00E5FF",
        weight=5,
        delay=1000
    ).add_to(result_map)

    # 관제 회랑 폴리곤 마스킹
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

    # 매핑된 법정동 중심 포인트 오버레이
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

    # 동적 고유 키 생성용 지문 연산
    path_fingerprint = (
        len(current_path)
        + int(metrics.get("raw_km", 0) * 100)
    )

    with col_map:

        st.info(
            f"""
📊 실시간 노선 분석 리포트

- 원본 주행 거리: {metrics.get("raw_km", 0):.2f} km
- 알고리즘 압축 거리: {metrics.get("simplified_km", 0):.2f} km
- 활성 주행 세그먼트: {metrics.get("segment_count", 0)} 개
- 최종 매핑 권역 수: {metrics.get("matched_count", 0)} 개
"""
        )

        _ = st_folium(
            result_map,
            width="100%",
            height=550,
            use_container_width=True,
            key=f"result_map_{st.session_state.map_instance_id}_{path_fingerprint}"
        )

# =========================================================
# 우측 매핑 결과 리포트 및 데이터 반환 패널
# =========================================================

with col_result:

    st.subheader("📋 매핑 완료된 배차 대상 권역")

    if not result_df.empty:

        town_names = sorted(
            result_df["토지소재지명"]
            .dropna()
            .unique()
            .tolist()
        )

        csv_text = ",".join(town_names)

        st.success(
            f"✅ 총 {len(town_names)}개 법정동 권역 매핑 완료"
        )

        st.code(
            csv_text,
            language="text"
        )

        # -------------------------------------------------
        # 데이터 내보내기용 컬럼 매칭 및 포맷팅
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
            label="📥 매핑 데이터 CSV 다운로드",
            data=csv_data,
            file_name="dispatch_regions.csv",
            mime="text/csv",
            use_container_width=True
        )

        with st.expander("🔍 매핑 세부 데이터 테이블 보기"):

            st.dataframe(
                result_df[export_columns],
                use_container_width=True,
                hide_index=True
            )

    else:

        st.info(
            """
💡 **모바일 사용 방법 안내**

1. 지도의 우측 상단 **선 그리기 아이콘(Polyline)**을 터치하세요.
2. 갤럭시 화면 위에 손가락으로 주행 경로를 슥슥 이어서 드로잉하세요.
3. 드로잉을 완료(마지막 점 다시 터치)하면, 실시간으로 회랑 영역과 전방 시야각 필터링이 계산됩니다.
4. 자동으로 추출된 하단 권역 리스트와 통계 리포트를 확인하고 CSV로 내보내세요.
"""
        )