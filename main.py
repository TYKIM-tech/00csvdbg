"""
CSV 데이터 분석 + AI 요약 웹앱
Streamlit을 사용한 데이터 분석 및 리포트 생성 애플리케이션
"""

import streamlit as st
import pandas as pd
import numpy as np
import os
from typing import Dict, Any
import plotly.express as px
import plotly.graph_objects as go

# 로컬 모듈 임포트
from data_analyzer import DataAnalyzer
from ai_summarizer import AISummarizer
from chart_generator import ChartGenerator
from risk_analyzer import RiskAnalyzer

# 페이지 설정
st.set_page_config(
    page_title="📊 데이터 분석 대시보드",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
    menu_items={
        'Get Help': 'https://github.com/your-repo',
        'Report a bug': "https://github.com/your-repo/issues",
        'About': "# 데이터 분석 도구\n\n이 도구는 CSV 데이터를 업로드하여 다양한 분석을 수행할 수 있습니다."
    }
)

# 간단한 CSS 스타일
st.markdown("""
<style>
    /* 기본 스타일 */
    .main .block-container {
        padding-top: 2rem;
        padding-bottom: 2rem;
        max-width: 1200px;
    }
    
    /* 헤더 스타일 */
    .main-header {
        font-size: 2.5rem;
        font-weight: 700;
        color: #1e40af;
        text-align: center;
        margin-bottom: 2rem;
    }
    
    /* 섹션 헤더 */
    .section-header {
        font-size: 1.5rem;
        font-weight: 600;
        color: #1e40af;
        margin-top: 2rem;
        margin-bottom: 1rem;
        padding-bottom: 0.5rem;
        border-bottom: 2px solid #3b82f6;
    }
    
    /* 메시지 스타일 */
    .success-message {
        background: #dcfce7;
        color: #166534;
        padding: 1rem;
        border-radius: 8px;
        border: 1px solid #86efac;
        margin: 1rem 0;
    }
    
    .warning-message {
        background: #fef3c7;
        color: #92400e;
        padding: 1rem;
        border-radius: 8px;
        border: 1px solid #fbbf24;
        margin: 1rem 0;
    }
    
    .error-message {
        background: #fee2e2;
        color: #991b1b;
        padding: 1rem;
        border-radius: 8px;
        border: 1px solid #f87171;
        margin: 1rem 0;
    }
    
    .info-message {
        background: #dbeafe;
        color: #1e40af;
        padding: 1rem;
        border-radius: 8px;
        border: 1px solid #60a5fa;
        margin: 1rem 0;
    }
    
    /* 버튼 스타일 */
    .stButton > button {
        background: #3b82f6;
        color: white;
        border: none;
        border-radius: 8px;
        padding: 0.5rem 1rem;
        font-weight: 600;
    }
    
    .stButton > button:hover {
        background: #2563eb;
    }
</style>
""", unsafe_allow_html=True)

def read_csv_with_encoding(uploaded_file):
    """다양한 인코딩을 시도하여 CSV 파일을 읽는 함수"""
    # 시도할 인코딩 목록 (한국어 파일에 자주 사용되는 인코딩들)
    encodings = ['cp949', 'euc-kr', 'utf-8', 'utf-8-sig', 'latin1', 'iso-8859-1']
    
    for encoding in encodings:
        try:
            # 파일 포인터를 처음으로 되돌리기
            uploaded_file.seek(0)
            df = pd.read_csv(uploaded_file, encoding=encoding)
            
            # 한글이 제대로 읽혔는지 확인 (첫 번째 행에 한글이 있는지 체크)
            first_row_text = ' '.join([str(val) for val in df.iloc[0].values if pd.notna(val)])
            if any('\uac00' <= char <= '\ud7af' for char in first_row_text):  # 한글 범위 체크
                print(f"✅ 성공적으로 읽음: {encoding} 인코딩 사용 (한글 감지됨)")
                return df
            elif encoding in ['cp949', 'euc-kr']:  # 한국어 인코딩인 경우 한글이 없어도 사용
                print(f"✅ 성공적으로 읽음: {encoding} 인코딩 사용")
                return df
            else:
                print(f"⚠️ {encoding} 인코딩으로 읽었지만 한글이 감지되지 않음, 다음 인코딩 시도...")
                continue
                
        except UnicodeDecodeError:
            print(f"❌ {encoding} 인코딩 실패, 다음 인코딩 시도...")
            continue
        except Exception as e:
            print(f"❌ {encoding} 인코딩에서 예상치 못한 오류: {str(e)}")
            continue
    
    # 모든 인코딩이 실패한 경우
    raise Exception("지원되는 인코딩을 찾을 수 없습니다. 파일이 손상되었거나 지원되지 않는 형식일 수 있습니다.")

def get_dynamic_button_title():
    """업로드된 파일명에 따라 동적 버튼 제목을 생성하는 함수"""
    if 'uploaded_file_name' in st.session_state:
        file_name = st.session_state.uploaded_file_name
        # 파일명에서 확장자 제거
        name_without_ext = file_name.replace('.csv', '')
        # 특수문자 제거 및 간단하게 만들기
        clean_name = name_without_ext.replace('(업로드용_CSV)+', '').replace('+', ' ')
        return f"📊 {clean_name} 분석하기"
    return "📊 데이터 분석하기"

def main():
    """메인 함수"""
    
    # 헤더
    st.markdown("""
    <div style="text-align: center; margin-bottom: 3rem;">
        <h1 class="main-header">📊 데이터 분석 대시보드</h1>
        <p style="font-size: 1.2rem; color: #64748b; margin-top: 1rem;">
            CSV 데이터를 업로드하여 AI 기반 분석과 시각화를 수행하세요
        </p>
    </div>
    """, unsafe_allow_html=True)
    
    st.markdown("---")
    
    # 사이드바 설정
    setup_sidebar()
    
    # 메인 컨텐츠
    if 'df' not in st.session_state:
        show_upload_section()
    else:
        show_analysis_section()

def setup_sidebar():
    """사이드바 설정"""
    st.sidebar.markdown("""
    <div style="text-align: center; padding: 1rem 0; border-bottom: 2px solid #3b82f6; margin-bottom: 2rem;">
        <h2 style="color: #1e40af; margin: 0; font-size: 1.5rem;">⚙️ 설정</h2>
    </div>
    """, unsafe_allow_html=True)
    
    # API 설정 (간단한 버전)
    st.sidebar.markdown("### 🤖 AI API 설정")
    
    # API 타입 선택
    api_type = st.sidebar.selectbox(
        "AI 서비스 선택",
        ["gemini", "openai"],
        help="Google Gemini (무료) 또는 OpenAI를 선택하세요"
    )
    
    # API 키 입력
    if api_type == "gemini":
        api_key = st.sidebar.text_input(
            "🔑 Google API Key",
            type="password",
            help="Google AI Studio에서 발급받은 API 키를 입력하세요",
            placeholder="AIzaSy..."
        )
        if api_key:
            os.environ["GOOGLE_API_KEY"] = api_key
            st.session_state.api_key = api_key
            st.session_state.api_type = "gemini"
            st.sidebar.success("✅ Google API 키가 설정되었습니다!")
    else:
        api_key = st.sidebar.text_input(
            "🔑 OpenAI API Key",
            type="password",
            help="OpenAI에서 발급받은 API 키를 입력하세요",
            placeholder="sk-..."
        )
        if api_key:
            os.environ["OPENAI_API_KEY"] = api_key
            st.session_state.api_key = api_key
            st.session_state.api_type = "openai"
            st.sidebar.success("✅ OpenAI API 키가 설정되었습니다!")
    
    # API 키가 없으면 기본값 설정
    if not api_key:
        st.session_state.api_key = None
    st.session_state.api_type = api_type
    else:
        # API 키 테스트 버튼
        if st.sidebar.button("🧪 API 연결 테스트", use_container_width=True):
            with st.sidebar.spinner("API 연결을 테스트하고 있습니다..."):
                try:
                    test_summarizer = AISummarizer(api_type=api_type, api_key=api_key)
                    st.sidebar.success("✅ API 연결 성공!")
                except Exception as e:
                    st.sidebar.error(f"❌ API 연결 실패: {str(e)}")
                    st.sidebar.info("💡 API 키를 다시 확인해주세요.")
    
    # 차트 설정
    st.sidebar.markdown("### 📊 차트 설정")
    chart_theme = st.sidebar.selectbox(
        "차트 테마",
        ["plotly", "plotly_white", "plotly_dark", "ggplot2", "seaborn", "simple_white"],
        index=0
    )
    st.session_state.chart_theme = chart_theme
    
    # 구분선
    st.sidebar.markdown("---")
    
    # 데이터 초기화 버튼
    if st.sidebar.button("🔄 새 데이터 업로드", use_container_width=True):
        clear_session_state()
    
    # 간단한 도움말
    st.sidebar.markdown("### 💡 사용 방법")
    st.sidebar.markdown("""
    **1단계**: CSV 파일 업로드  
    **2단계**: 데이터 분석 확인  
    **3단계**: AI 요약 생성 (선택)
    """)
    
    st.sidebar.markdown("### 🔑 API 키 발급")
    st.sidebar.markdown("""
    **Google Gemini (무료)**:
    1. [Google AI Studio](https://aistudio.google.com) 접속
    2. "Get API Key" 클릭
    3. API 키 복사하여 입력
    """)
    
    st.sidebar.markdown("### 📁 지원 파일")
    st.sidebar.markdown("""
    • CSV 파일 (한글 지원)  
    • 최대 200MB  
    • 자동 인코딩 감지
        """)

def show_upload_section():
    """파일 업로드 섹션"""
    st.markdown('<h2 class="section-header">📁 CSV 파일 업로드</h2>', unsafe_allow_html=True)
    
    # 업로드 안내 메시지
    st.markdown("""
    <div style="background: linear-gradient(145deg, #eff6ff 0%, #dbeafe 100%); 
                padding: 2rem; border-radius: 16px; margin-bottom: 2rem; 
                border: 2px dashed #3b82f6; text-align: center;">
        <h3 style="color: #1e40af; margin-bottom: 1rem;">📊 데이터 분석을 시작하세요</h3>
        <p style="color: #475569; margin-bottom: 0;">CSV 파일을 업로드하여 자동으로 데이터 분석을 수행합니다</p>
    </div>
    """, unsafe_allow_html=True)
    
    uploaded_file = st.file_uploader(
        "CSV 파일을 선택하거나 드래그하여 업로드하세요",
        type=['csv'],
        help="최대 200MB까지 업로드 가능합니다"
    )
    
    if uploaded_file is not None:
        try:
            # CSV 파일 읽기 - 다양한 인코딩 시도
            df = read_csv_with_encoding(uploaded_file)
            
            # 세션 상태에 저장
            st.session_state.df = df
            st.session_state.uploaded_file_name = uploaded_file.name
            
            st.markdown(f'<div class="success-message">✅ 파일이 성공적으로 업로드되었습니다: {uploaded_file.name}</div>', unsafe_allow_html=True)
            st.markdown(f'<div class="info-message">📊 데이터 크기: {df.shape[0]:,}행 × {df.shape[1]}열</div>', unsafe_allow_html=True)
            
            # 데이터 미리보기
            st.subheader("📋 데이터 미리보기")
            st.dataframe(df.head(10), use_container_width=True)
            
        except Exception as e:
            st.markdown(f'<div class="error-message">❌ 파일 업로드 중 오류가 발생했습니다: {str(e)}</div>', unsafe_allow_html=True)

def show_analysis_section():
    """데이터 분석 섹션"""
    df = st.session_state.df
    
    # 탭 생성 - 위험지역 분석 탭만 동적 제목 사용
    risk_tab_title = get_dynamic_button_title().replace("분석하기", "위험지역 분석")
    tab1, tab2, tab3, tab4, tab5 = st.tabs(["📊 데이터 개요", "📈 차트 분석", f"🚨 {risk_tab_title}", "🤖 AI 요약", "📋 상세 통계"])
    
    with tab1:
        show_data_overview(df)
    
    with tab2:
        show_chart_analysis(df)
    
    with tab3:
        show_risk_analysis(df)
    
    with tab4:
        show_ai_summary(df)
    
    with tab5:
        show_detailed_statistics(df)

def show_data_overview(df):
    """데이터 개요 표시"""
    st.markdown('<h2 class="section-header">📊 데이터 개요</h2>', unsafe_allow_html=True)
    
    # 데이터 분석기 초기화
    analyzer = DataAnalyzer(df)
    
    # 기본 정보
    basic_info = analyzer.get_basic_info()
    quality_report = analyzer.get_data_quality_report()
    
    # 메트릭 카드들
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("총 행 수", f"{basic_info['shape'][0]:,}")
    
    with col2:
        st.metric("총 열 수", basic_info['shape'][1])
    
    with col3:
        st.metric("수치형 변수", f"{quality_report['numeric_columns_count']}개")
    
    with col4:
        st.metric("데이터 완성도", f"{quality_report['completeness_rate']:.1f}%")
    
    # 데이터 품질 정보
    st.subheader("🔍 데이터 품질")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("**누락값 현황**")
        missing_data = pd.DataFrame({
            '컬럼': list(basic_info['missing_values'].keys()),
            '누락값 개수': list(basic_info['missing_values'].values())
        })
        missing_data = missing_data[missing_data['누락값 개수'] > 0].sort_values('누락값 개수', ascending=False)
        
        if len(missing_data) > 0:
            st.dataframe(missing_data, use_container_width=True)
        else:
            st.markdown('<div class="success-message">✅ 누락값이 없습니다!</div>', unsafe_allow_html=True)
    
    with col2:
        st.markdown("**데이터 타입**")
        dtype_data = pd.DataFrame({
            '컬럼': list(basic_info['dtypes'].keys()),
            '데이터 타입': [str(dtype) for dtype in basic_info['dtypes'].values()]
        })
        st.dataframe(dtype_data, use_container_width=True)
    
    # 이상치 탐지
    st.subheader("🚨 이상치 탐지")
    outliers = analyzer.detect_outliers()
    
    outlier_summary = []
    for col, indices in outliers.items():
        if indices:
            outlier_summary.append({
                '컬럼': col,
                '이상치 개수': len(indices),
                '비율': f"{len(indices)/len(df)*100:.2f}%"
            })
    
    if outlier_summary:
        outlier_df = pd.DataFrame(outlier_summary)
        st.dataframe(outlier_df, use_container_width=True)
    else:
        st.markdown('<div class="success-message">✅ 이상치가 발견되지 않았습니다!</div>', unsafe_allow_html=True)

def show_chart_analysis(df):
    """차트 분석 표시"""
    st.markdown('<h2 class="section-header">📈 차트 분석</h2>', unsafe_allow_html=True)
    
    # 차트 생성기 초기화
    chart_gen = ChartGenerator(df)
    
    # 차트 생성
    charts = chart_gen.create_summary_charts()
    
    # 대시보드
    if 'dashboard' in charts:
        st.subheader("📊 데이터 분석 대시보드")
        st.plotly_chart(charts['dashboard'], use_container_width=True)
    
    # 개별 차트들
    col1, col2 = st.columns(2)
    
    with col1:
        if 'distribution' in charts:
            st.subheader("📊 분포 차트")
            st.plotly_chart(charts['distribution'], use_container_width=True)
        
        if 'bar' in charts:
            st.subheader("📊 막대 차트")
            st.plotly_chart(charts['bar'], use_container_width=True)
    
    with col2:
        if 'correlation' in charts:
            st.subheader("🔥 상관관계 히트맵")
            st.plotly_chart(charts['correlation'], use_container_width=True)
        
        if 'pie' in charts:
            st.subheader("🥧 파이 차트")
            st.plotly_chart(charts['pie'], use_container_width=True)
    
    # 산점도 (수치형 변수가 2개 이상인 경우)
    if 'scatter' in charts:
        st.subheader("🔍 산점도")
        st.plotly_chart(charts['scatter'], use_container_width=True)

def show_ai_summary(df):
    """AI 요약 표시"""
    st.markdown('<h2 class="section-header">🤖 AI 요약 리포트</h2>', unsafe_allow_html=True)
    
    # 기본 인사이트 표시 (API 키 없이도)
    st.subheader("💡 주요 인사이트")
    analyzer = DataAnalyzer(df)
    basic_info = analyzer.get_basic_info()
    quality_report = analyzer.get_data_quality_report()
    
    # 분석 결과 수집
    analysis_results = {
        'descriptive_stats': analyzer.get_descriptive_stats(),
        'top_correlations': analyzer.get_top_correlations(),
        'outliers': analyzer.detect_outliers(),
        'categorical_summary': analyzer.get_categorical_summary()
    }
    
    # 데이터 요약 정보
    data_summary = {
        'shape': basic_info['shape'],
        'numeric_columns_count': quality_report['numeric_columns_count'],
        'categorical_columns_count': quality_report['categorical_columns_count'],
        'completeness_rate': quality_report['completeness_rate']
    }
    
    # 기본 인사이트 생성
    summarizer = AISummarizer(api_type="openai", api_key="dummy")  # 더미 키로 인사이트만 생성
    insights = summarizer.generate_insights(data_summary, analysis_results)
    st.markdown(insights)
    
    # 기본 요약 표시
    st.subheader("📋 기본 데이터 요약")
    basic_summary = summarizer.generate_summary(data_summary, analysis_results)
    st.markdown(basic_summary)
    
    # API 키 상태 확인
    if not st.session_state.api_key:
        st.markdown("""
        <div class="warning-message">
        ⚠️ <strong>AI 요약을 사용하려면 API 키가 필요합니다!</strong><br>
        사이드바에서 Google API 키를 입력해주세요. (무료)
        </div>
        """, unsafe_allow_html=True)
        
        st.markdown("""
        <div class="info-message">
        💡 <strong>API 키 없이도 사용 가능한 기능:</strong><br>
        • 데이터 개요 및 통계<br>
        • 차트 분석<br>
        • 위험지역 분석<br>
        • 기본 데이터 요약
        </div>
        """, unsafe_allow_html=True)
        return
    
    # AI 요약 생성 버튼
    button_title = get_dynamic_button_title().replace("분석하기", "AI 요약 생성")
    if st.button(button_title, type="primary", use_container_width=True):
        with st.spinner("🤖 AI가 데이터를 분석하고 있습니다..."):
            try:
                # 간단한 데이터 분석
                analyzer = DataAnalyzer(df)
                basic_info = analyzer.get_basic_info()
                quality_report = analyzer.get_data_quality_report()
                
                # 분석 결과 수집 (간단한 버전)
                analysis_results = {
                    'descriptive_stats': analyzer.get_descriptive_stats(),
                    'top_correlations': analyzer.get_top_correlations(),
                    'outliers': analyzer.detect_outliers(),
                    'categorical_summary': analyzer.get_categorical_summary()
                }
                
                # 데이터 요약 정보
                data_summary = {
                    'shape': basic_info['shape'],
                    'numeric_columns_count': quality_report['numeric_columns_count'],
                    'categorical_columns_count': quality_report['categorical_columns_count'],
                    'completeness_rate': quality_report['completeness_rate']
                }
                
                # AI 요약 생성 (간단한 버전)
                summarizer = AISummarizer(
                    api_type=st.session_state.api_type,
                    api_key=st.session_state.api_key
                )
                
                # 상세 요약 생성
                detailed_summary = summarizer.generate_summary(data_summary, analysis_results)
                
                # 인사이트 생성
                insights = summarizer.generate_insights(data_summary, analysis_results)
                
                # 결과 표시
                st.subheader("📝 AI 상세 요약")
                st.markdown(detailed_summary)
                
                st.subheader("💡 주요 인사이트")
                st.markdown(insights)
                
                # 성공 메시지
                st.success("✅ AI 요약이 성공적으로 생성되었습니다!")
                
                # 세션 상태에 저장
                st.session_state.ai_summary = detailed_summary
                st.session_state.insights = insights
                
            except Exception as e:
                st.error(f"❌ AI 요약 생성 실패: {str(e)}")
                st.info("💡 API 키가 올바른지 확인해주세요. Google AI Studio에서 발급받은 키를 사용하세요.")
    
    # 이전에 생성된 요약이 있는 경우 표시
    if 'ai_summary' in st.session_state:
        st.subheader("📝 상세 요약")
        st.markdown(st.session_state.ai_summary)
        
        st.subheader("💡 주요 인사이트")
        st.markdown(st.session_state.insights)

def show_detailed_statistics(df):
    """상세 통계 표시"""
    st.markdown('<h2 class="section-header">📋 상세 통계</h2>', unsafe_allow_html=True)
    
    analyzer = DataAnalyzer(df)
    
    # 기술통계
    st.subheader("📊 기술통계")
    desc_stats = analyzer.get_descriptive_stats()
    if not desc_stats.empty:
        st.dataframe(desc_stats, use_container_width=True)
    else:
        st.info("수치형 변수가 없습니다.")
    
    # 상관관계
    st.subheader("🔗 상관관계")
    corr_matrix = analyzer.get_correlation_matrix()
    if not corr_matrix.empty:
        st.dataframe(corr_matrix, use_container_width=True)
        
        # 상위 상관관계
        top_correlations = analyzer.get_top_correlations(5)
        if top_correlations:
            st.subheader("🔥 상위 상관관계")
            corr_data = []
            for var1, var2, corr in top_correlations:
                corr_data.append({
                    '변수1': var1,
                    '변수2': var2,
                    '상관계수': f"{corr:.3f}",
                    '강도': "강함" if abs(corr) > 0.7 else "보통" if abs(corr) > 0.3 else "약함"
                })
            st.dataframe(pd.DataFrame(corr_data), use_container_width=True)
    else:
        st.info("상관관계를 계산할 수 있는 수치형 변수가 충분하지 않습니다.")
    
    # 범주형 변수 요약
    cat_summary = analyzer.get_categorical_summary()
    if cat_summary:
        st.subheader("📝 범주형 변수 요약")
        for col, info in cat_summary.items():
            with st.expander(f"📋 {col}"):
                st.write(f"**고유값 개수:** {info['unique_count']}")
                st.write(f"**최빈값:** {info['most_frequent']}")
                st.write(f"**누락값 개수:** {info['missing_count']}")
                
                if info['frequency']:
                    st.write("**상위 빈도수:**")
                    freq_df = pd.DataFrame(list(info['frequency'].items()), 
                                         columns=['값', '빈도수'])
                    st.dataframe(freq_df, use_container_width=True)

def show_risk_analysis(df):
    """위험지역 분석 표시 (간소화된 버전)"""
    st.markdown('<h2 class="section-header">🚨 위험지역 분석</h2>', unsafe_allow_html=True)
    
    # 데이터 품질 안내 메시지
    st.markdown("""
    <div class="info-message">
    💡 위험도 분석을 위해 수치형 컬럼을 선택해주세요. 
    각 컬럼의 값이 높을수록 위험도가 높다고 가정합니다.
    </div>
    """, unsafe_allow_html=True)
    
    # 데이터 품질 경고 (데이터에 문제가 있는 경우)
    if 'df' in st.session_state:
        df = st.session_state.df
        missing_rate = (df.isnull().sum().sum() / (df.shape[0] * df.shape[1])) * 100
        
        if missing_rate > 20:
            st.markdown(f"""
            <div class="warning-message">
            ⚠️ <strong>데이터 품질 주의:</strong> 누락값이 {missing_rate:.1f}%로 높습니다. 
            분석 결과의 신뢰성을 위해 데이터 정리가 필요할 수 있습니다.
            </div>
            """, unsafe_allow_html=True)
    
    # 수치형 컬럼 선택
        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        
    if not numeric_cols:
        st.markdown('<div class="warning-message">⚠️ 위험도 분석을 위한 수치형 컬럼이 없습니다.</div>', unsafe_allow_html=True)
        return
    
    # 컬럼 선택
    selected_cols = st.multiselect(
        "위험도 지표로 사용할 컬럼을 선택하세요:",
        numeric_cols,
        help="여러 컬럼을 선택하면 평균 위험도를 계산합니다"
    )
    
    if not selected_cols:
        st.markdown('<div class="warning-message">⚠️ 최소 1개 이상의 컬럼을 선택해주세요.</div>', unsafe_allow_html=True)
        return
    
    # 위험도 계산 버튼
    button_title = get_dynamic_button_title().replace("분석하기", "위험도 분석 실행")
    if st.button(button_title, type="primary"):
        with st.spinner("위험도를 계산하고 있습니다..."):
            try:
                # 간단한 위험도 계산
                risk_df = calculate_simple_risk_score(df, selected_cols)
                
                # 세션 상태에 저장
                st.session_state.risk_df = risk_df
                
                st.markdown('<div class="success-message">✅ 위험도 분석이 완료되었습니다!</div>', unsafe_allow_html=True)
                
            except Exception as e:
                st.markdown(f'<div class="error-message">❌ 위험도 분석 중 오류가 발생했습니다: {str(e)}</div>', unsafe_allow_html=True)
    
    # 위험도 분석 결과 표시
    if 'risk_df' in st.session_state:
        risk_df = st.session_state.risk_df
        
        # 요약 정보
        st.subheader("📊 위험도 분석 요약")
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.metric("총 분석 지역", f"{len(risk_df)}개")
        
        with col2:
            st.metric("평균 위험도", f"{risk_df['risk_score'].mean():.2f}점")
        
        with col3:
            st.metric("최고 위험도", f"{risk_df['risk_score'].max():.2f}점")
        
        # 위험도 순위표 (상위 10개)
        st.subheader("🏆 위험도 순위 (상위 10개)")
        top_risky = risk_df.nlargest(10, 'risk_score')
        st.dataframe(top_risky, use_container_width=True)
        
        # CSV 다운로드 버튼
        st.subheader("💾 결과 다운로드")
        csv = risk_df.to_csv(index=False, encoding='utf-8-sig')
        st.download_button(
            label="📥 위험도 분석 결과 CSV 다운로드",
            data=csv,
            file_name="risk_analysis_results.csv",
            mime="text/csv"
        )

def calculate_simple_risk_score(df, selected_cols):
    """간단한 위험도 점수 계산"""
    # 각 컬럼을 0-100 점수로 정규화
    normalized_scores = []
    
    for col in selected_cols:
        # 최소-최대 정규화 (0-100 점수)
        min_val = df[col].min()
        max_val = df[col].max()
        
        if max_val > min_val:
            normalized = ((df[col] - min_val) / (max_val - min_val)) * 100
            else:
            normalized = pd.Series([50] * len(df), index=df.index)  # 모든 값이 같으면 50점
        
        normalized_scores.append(normalized)
    
    # 평균 위험도 점수 계산
    risk_score = pd.concat(normalized_scores, axis=1).mean(axis=1)
    
    # 결과 데이터프레임 생성
    result_df = df.copy()
    result_df['risk_score'] = risk_score.round(2)
    
    # 위험도 등급 분류
    def get_risk_level(score):
        if score >= 80:
            return "매우 위험"
        elif score >= 60:
            return "위험"
        elif score >= 40:
            return "보통"
        else:
            return "안전"
    
    result_df['risk_level'] = result_df['risk_score'].apply(get_risk_level)
    
    # 위험도 순위
    result_df['risk_rank'] = result_df['risk_score'].rank(ascending=False, method='min').astype(int)
    
    return result_df

def clear_session_state():
    """세션 상태 초기화"""
    keys_to_clear = ['df', 'uploaded_file_name', 'ai_summary', 'insights']
    for key in keys_to_clear:
        if key in st.session_state:
            del st.session_state[key]
    st.rerun()

if __name__ == "__main__":
    main()
