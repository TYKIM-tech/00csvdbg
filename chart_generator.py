"""
차트 생성 모듈
matplotlib과 plotly를 사용하여 다양한 차트를 생성하는 클래스
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import seaborn as sns
from typing import Dict, List, Any, Optional, Tuple
import warnings
warnings.filterwarnings('ignore')

# 한글 폰트 설정
plt.rcParams['font.family'] = 'DejaVu Sans'
plt.rcParams['axes.unicode_minus'] = False

class ChartGenerator:
    """다양한 차트를 생성하는 클래스"""
    
    def __init__(self, df: pd.DataFrame):
        """
        초기화
        
        Args:
            df (pd.DataFrame): 차트를 생성할 데이터프레임
        """
        self.df = df.copy()
        self.numeric_columns = self.df.select_dtypes(include=[np.number]).columns.tolist()
        self.categorical_columns = self.df.select_dtypes(include=['object']).columns.tolist()
        
    def create_distribution_chart(self, column: str, chart_type: str = "histogram") -> go.Figure:
        """
        분포 차트 생성
        
        Args:
            column (str): 차트를 생성할 컬럼명
            chart_type (str): 차트 타입 ("histogram", "box", "violin")
            
        Returns:
            go.Figure: Plotly 차트 객체
        """
        if column not in self.numeric_columns:
            raise ValueError(f"{column}은 수치형 컬럼이 아닙니다.")
        
        if chart_type == "histogram":
            fig = px.histogram(
                self.df, 
                x=column, 
                title=f"{column} 분포",
                nbins=30,
                color_discrete_sequence=['#1e40af']
            )
        elif chart_type == "box":
            fig = px.box(
                self.df, 
                y=column, 
                title=f"{column} 박스플롯"
            )
        elif chart_type == "violin":
            fig = px.violin(
                self.df, 
                y=column, 
                title=f"{column} 바이올린 플롯"
            )
        else:
            raise ValueError("chart_type은 'histogram', 'box', 'violin' 중 하나여야 합니다.")
        
        fig.update_layout(
            title_x=0.5,
            showlegend=False,
            height=400,
            plot_bgcolor='rgba(0,0,0,0)',
            paper_bgcolor='rgba(0,0,0,0)',
            font=dict(color='#1e40af'),
            title_font=dict(size=16, color='#1e40af')
        )
        
        return fig
    
    def create_correlation_heatmap(self) -> go.Figure:
        """
        상관관계 히트맵 생성
        
        Returns:
            go.Figure: Plotly 히트맵 객체
        """
        if len(self.numeric_columns) < 2:
            return go.Figure().add_annotation(
                text="상관관계를 계산할 수 있는 수치형 변수가 충분하지 않습니다.",
                xref="paper", yref="paper", x=0.5, y=0.5, showarrow=False
            )
        
        corr_matrix = self.df[self.numeric_columns].corr()
        
        fig = px.imshow(
            corr_matrix,
            text_auto=True,
            aspect="auto",
            title="상관관계 히트맵",
            color_continuous_scale="Blues"
        )
        
        fig.update_layout(
            title_x=0.5,
            height=500,
            width=600,
            plot_bgcolor='rgba(0,0,0,0)',
            paper_bgcolor='rgba(0,0,0,0)',
            font=dict(color='#1e40af'),
            title_font=dict(size=16, color='#1e40af')
        )
        
        return fig
    
    def create_scatter_plot(self, x_col: str, y_col: str, color_col: Optional[str] = None) -> go.Figure:
        """
        산점도 생성
        
        Args:
            x_col (str): X축 컬럼명
            y_col (str): Y축 컬럼명
            color_col (str, optional): 색상 구분 컬럼명
            
        Returns:
            go.Figure: Plotly 산점도 객체
        """
        if x_col not in self.numeric_columns or y_col not in self.numeric_columns:
            raise ValueError("X축과 Y축은 수치형 컬럼이어야 합니다.")
        
        if color_col and color_col in self.df.columns:
            fig = px.scatter(
                self.df, 
                x=x_col, 
                y=y_col, 
                color=color_col,
                title=f"{x_col} vs {y_col}",
                opacity=0.7
            )
        else:
            fig = px.scatter(
                self.df, 
                x=x_col, 
                y=y_col,
                title=f"{x_col} vs {y_col}",
                opacity=0.7
            )
        
        fig.update_layout(
            title_x=0.5,
            height=400,
            plot_bgcolor='rgba(0,0,0,0)',
            paper_bgcolor='rgba(0,0,0,0)',
            font=dict(color='#1e40af'),
            title_font=dict(size=16, color='#1e40af')
        )
        
        return fig
    
    def create_bar_chart(self, column: str, top_n: int = 10) -> go.Figure:
        """
        막대 차트 생성
        
        Args:
            column (str): 차트를 생성할 컬럼명
            top_n (int): 상위 N개 항목만 표시
            
        Returns:
            go.Figure: Plotly 막대 차트 객체
        """
        if column in self.categorical_columns:
            # 범주형 변수 - 빈도수
            value_counts = self.df[column].value_counts().head(top_n)
            fig = px.bar(
                x=value_counts.index, 
                y=value_counts.values,
                title=f"{column} 빈도수 (상위 {top_n}개)",
                labels={'x': column, 'y': '빈도수'}
            )
        elif column in self.numeric_columns:
            # 수치형 변수 - 평균값으로 그룹화
            if len(self.categorical_columns) > 0:
                group_col = self.categorical_columns[0]
                grouped = self.df.groupby(group_col)[column].mean().sort_values(ascending=False).head(top_n)
                fig = px.bar(
                    x=grouped.index,
                    y=grouped.values,
                    title=f"{column} 평균값 by {group_col}",
                    labels={'x': group_col, 'y': f'{column} 평균'}
                )
            else:
                # 수치형 변수만 있는 경우 히스토그램으로 대체
                return self.create_distribution_chart(column, "histogram")
        else:
            raise ValueError(f"{column} 컬럼을 찾을 수 없습니다.")
        
        fig.update_layout(
            title_x=0.5,
            height=400,
            xaxis_tickangle=-45
        )
        
        return fig
    
    def create_pie_chart(self, column: str, top_n: int = 8) -> go.Figure:
        """
        파이 차트 생성
        
        Args:
            column (str): 차트를 생성할 컬럼명
            top_n (int): 상위 N개 항목만 표시
            
        Returns:
            go.Figure: Plotly 파이 차트 객체
        """
        if column not in self.categorical_columns:
            raise ValueError(f"{column}은 범주형 컬럼이 아닙니다.")
        
        value_counts = self.df[column].value_counts().head(top_n)
        
        # 기타 항목 추가 (상위 N개를 제외한 나머지)
        if len(self.df[column].value_counts()) > top_n:
            others_count = self.df[column].value_counts().iloc[top_n:].sum()
            value_counts = pd.concat([value_counts, pd.Series([others_count], index=['기타'])])
        
        fig = px.pie(
            values=value_counts.values,
            names=value_counts.index,
            title=f"{column} 분포"
        )
        
        fig.update_layout(
            title_x=0.5,
            height=400,
            plot_bgcolor='rgba(0,0,0,0)',
            paper_bgcolor='rgba(0,0,0,0)',
            font=dict(color='#1e40af'),
            title_font=dict(size=16, color='#1e40af')
        )
        
        return fig
    
    def create_line_chart(self, x_col: str, y_col: str) -> go.Figure:
        """
        선 차트 생성
        
        Args:
            x_col (str): X축 컬럼명
            y_col (str): Y축 컬럼명
            
        Returns:
            go.Figure: Plotly 선 차트 객체
        """
        if x_col not in self.numeric_columns or y_col not in self.numeric_columns:
            raise ValueError("X축과 Y축은 수치형 컬럼이어야 합니다.")
        
        # 데이터 정렬
        sorted_df = self.df.sort_values(x_col)
        
        fig = px.line(
            sorted_df, 
            x=x_col, 
            y=y_col,
            title=f"{x_col} vs {y_col}",
            markers=True
        )
        
        fig.update_layout(
            title_x=0.5,
            height=400,
            plot_bgcolor='rgba(0,0,0,0)',
            paper_bgcolor='rgba(0,0,0,0)',
            font=dict(color='#1e40af'),
            title_font=dict(size=16, color='#1e40af')
        )
        
        return fig
    
    def create_subplot_dashboard(self) -> go.Figure:
        """
        대시보드 형태의 서브플롯 생성
        
        Returns:
            go.Figure: Plotly 서브플롯 객체
        """
        # 서브플롯 개수 결정
        num_plots = min(4, len(self.numeric_columns))
        if num_plots == 0:
            return go.Figure().add_annotation(
                text="차트를 생성할 수 있는 수치형 변수가 없습니다.",
                xref="paper", yref="paper", x=0.5, y=0.5, showarrow=False
            )
        
        # 2x2 서브플롯 생성
        fig = make_subplots(
            rows=2, cols=2,
            subplot_titles=[f"{col} 분포" for col in self.numeric_columns[:4]],
            specs=[[{"type": "histogram"}, {"type": "box"}],
                   [{"type": "scatter"}, {"type": "bar"}]]
        )
        
        # 각 서브플롯에 차트 추가
        for i, col in enumerate(self.numeric_columns[:4]):
            row = (i // 2) + 1
            col_pos = (i % 2) + 1
            
            if i == 0:  # 히스토그램
                fig.add_trace(
                    go.Histogram(x=self.df[col], name=col, showlegend=False),
                    row=row, col=col_pos
                )
            elif i == 1:  # 박스플롯
                fig.add_trace(
                    go.Box(y=self.df[col], name=col, showlegend=False),
                    row=row, col=col_pos
                )
            elif i == 2 and len(self.numeric_columns) > 1:  # 산점도
                x_col = self.numeric_columns[0]
                y_col = col
                fig.add_trace(
                    go.Scatter(x=self.df[x_col], y=self.df[y_col], 
                             mode='markers', name=f"{x_col} vs {y_col}", showlegend=False),
                    row=row, col=col_pos
                )
            elif i == 3:  # 막대차트 (평균값)
                if len(self.categorical_columns) > 0:
                    group_col = self.categorical_columns[0]
                    grouped = self.df.groupby(group_col)[col].mean()
                    fig.add_trace(
                        go.Bar(x=grouped.index, y=grouped.values, name=col, showlegend=False),
                        row=row, col=col_pos
                    )
        
        fig.update_layout(
            title_text="데이터 분석 대시보드",
            title_x=0.5,
            height=600,
            showlegend=False,
            plot_bgcolor='rgba(0,0,0,0)',
            paper_bgcolor='rgba(0,0,0,0)',
            font=dict(color='#1e40af'),
            title_font=dict(size=18, color='#1e40af')
        )
        
        return fig
    
    def create_summary_charts(self) -> Dict[str, go.Figure]:
        """
        요약 차트들 생성
        
        Returns:
            Dict[str, go.Figure]: 차트 타입별 차트 딕셔너리
        """
        charts = {}
        
        # 수치형 변수가 있는 경우
        if len(self.numeric_columns) > 0:
            # 첫 번째 수치형 변수의 분포
            charts['distribution'] = self.create_distribution_chart(self.numeric_columns[0])
            
            # 상관관계 히트맵
            charts['correlation'] = self.create_correlation_heatmap()
            
            # 산점도 (수치형 변수가 2개 이상인 경우)
            if len(self.numeric_columns) >= 2:
                charts['scatter'] = self.create_scatter_plot(
                    self.numeric_columns[0], 
                    self.numeric_columns[1]
                )
        
        # 범주형 변수가 있는 경우
        if len(self.categorical_columns) > 0:
            # 첫 번째 범주형 변수의 막대차트
            charts['bar'] = self.create_bar_chart(self.categorical_columns[0])
            
            # 파이차트 (고유값이 20개 이하인 경우)
            if self.df[self.categorical_columns[0]].nunique() <= 20:
                charts['pie'] = self.create_pie_chart(self.categorical_columns[0])
        
        # 대시보드
        charts['dashboard'] = self.create_subplot_dashboard()
        
        return charts
    
    def save_charts(self, charts: Dict[str, go.Figure], output_dir: str = "charts"):
        """
        차트들을 HTML 파일로 저장
        
        Args:
            charts (Dict[str, go.Figure]): 저장할 차트들
            output_dir (str): 저장할 디렉토리
        """
        import os
        
        os.makedirs(output_dir, exist_ok=True)
        
        for chart_name, fig in charts.items():
            file_path = os.path.join(output_dir, f"{chart_name}.html")
            fig.write_html(file_path)
            print(f"차트가 저장되었습니다: {file_path}")

