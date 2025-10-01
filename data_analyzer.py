"""
데이터 분석 모듈
CSV 파일을 읽어서 주요 통계, 이상치 탐지 등을 수행하는 클래스
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Tuple, Any
import warnings
warnings.filterwarnings('ignore')

class DataAnalyzer:
    """CSV 데이터를 분석하는 클래스"""
    
    def __init__(self, df: pd.DataFrame):
        """
        초기화
        
        Args:
            df (pd.DataFrame): 분석할 데이터프레임
        """
        self.df = df.copy()
        self.numeric_columns = self.df.select_dtypes(include=[np.number]).columns.tolist()
        self.categorical_columns = self.df.select_dtypes(include=['object']).columns.tolist()
        
    def get_basic_info(self) -> Dict[str, Any]:
        """
        기본 정보 반환
        
        Returns:
            Dict: 기본 정보 딕셔너리
        """
        return {
            'shape': self.df.shape,
            'columns': list(self.df.columns),
            'dtypes': self.df.dtypes.to_dict(),
            'missing_values': self.df.isnull().sum().to_dict(),
            'memory_usage': self.df.memory_usage(deep=True).sum()
        }
    
    def get_descriptive_stats(self) -> pd.DataFrame:
        """
        기술통계 반환
        
        Returns:
            pd.DataFrame: 기술통계 테이블
        """
        if len(self.numeric_columns) == 0:
            return pd.DataFrame()
        
        stats = self.df[self.numeric_columns].describe()
        # 추가 통계 계산
        additional_stats = pd.DataFrame({
            'skewness': self.df[self.numeric_columns].skew(),
            'kurtosis': self.df[self.numeric_columns].kurtosis(),
            'variance': self.df[self.numeric_columns].var()
        }).T
        
        return pd.concat([stats, additional_stats])
    
    def detect_outliers(self, method: str = 'iqr') -> Dict[str, List[int]]:
        """
        이상치 탐지
        
        Args:
            method (str): 이상치 탐지 방법 ('iqr' 또는 'zscore')
            
        Returns:
            Dict: 각 컬럼별 이상치 인덱스
        """
        outliers = {}
        
        for col in self.numeric_columns:
            if method == 'iqr':
                Q1 = self.df[col].quantile(0.25)
                Q3 = self.df[col].quantile(0.75)
                IQR = Q3 - Q1
                lower_bound = Q1 - 1.5 * IQR
                upper_bound = Q3 + 1.5 * IQR
                outlier_mask = (self.df[col] < lower_bound) | (self.df[col] > upper_bound)
            elif method == 'zscore':
                z_scores = np.abs((self.df[col] - self.df[col].mean()) / self.df[col].std())
                outlier_mask = z_scores > 3
            
            outliers[col] = self.df[outlier_mask].index.tolist()
        
        return outliers
    
    def get_correlation_matrix(self) -> pd.DataFrame:
        """
        상관관계 행렬 반환
        
        Returns:
            pd.DataFrame: 상관관계 행렬
        """
        if len(self.numeric_columns) < 2:
            return pd.DataFrame()
        
        return self.df[self.numeric_columns].corr()
    
    def get_categorical_summary(self) -> Dict[str, Any]:
        """
        범주형 변수 요약
        
        Returns:
            Dict: 범주형 변수 요약 정보
        """
        summary = {}
        
        for col in self.categorical_columns:
            summary[col] = {
                'unique_count': self.df[col].nunique(),
                'most_frequent': self.df[col].mode().iloc[0] if not self.df[col].mode().empty else None,
                'frequency': self.df[col].value_counts().head(10).to_dict(),
                'missing_count': self.df[col].isnull().sum()
            }
        
        return summary
    
    def get_data_quality_report(self) -> Dict[str, Any]:
        """
        데이터 품질 리포트
        
        Returns:
            Dict: 데이터 품질 정보
        """
        total_cells = self.df.shape[0] * self.df.shape[1]
        missing_cells = self.df.isnull().sum().sum()
        
        return {
            'total_rows': self.df.shape[0],
            'total_columns': self.df.shape[1],
            'total_cells': total_cells,
            'missing_cells': missing_cells,
            'completeness_rate': (total_cells - missing_cells) / total_cells * 100,
            'duplicate_rows': self.df.duplicated().sum(),
            'numeric_columns_count': len(self.numeric_columns),
            'categorical_columns_count': len(self.categorical_columns)
        }
    
    def get_top_correlations(self, n: int = 5) -> List[Tuple[str, str, float]]:
        """
        상위 상관관계 반환
        
        Args:
            n (int): 반환할 상관관계 개수
            
        Returns:
            List: (변수1, 변수2, 상관계수) 튜플 리스트
        """
        if len(self.numeric_columns) < 2:
            return []
        
        corr_matrix = self.get_correlation_matrix()
        
        # 상삼각 행렬에서 상관관계 추출
        correlations = []
        for i in range(len(corr_matrix.columns)):
            for j in range(i+1, len(corr_matrix.columns)):
                col1 = corr_matrix.columns[i]
                col2 = corr_matrix.columns[j]
                corr_value = corr_matrix.iloc[i, j]
                if not np.isnan(corr_value):
                    correlations.append((col1, col2, abs(corr_value)))
        
        # 상관계수 절댓값 기준으로 정렬
        correlations.sort(key=lambda x: x[2], reverse=True)
        
        return correlations[:n]
    
    def generate_summary_text(self) -> str:
        """
        데이터 요약 텍스트 생성
        
        Returns:
            str: 데이터 요약 텍스트
        """
        basic_info = self.get_basic_info()
        quality_report = self.get_data_quality_report()
        
        summary = f"""
📊 **데이터셋 개요**
- 총 {basic_info['shape'][0]:,}개 행, {basic_info['shape'][1]}개 열
- 수치형 변수: {quality_report['numeric_columns_count']}개
- 범주형 변수: {quality_report['categorical_columns_count']}개
- 데이터 완성도: {quality_report['completeness_rate']:.1f}%
- 중복 행: {quality_report['duplicate_rows']}개

📈 **주요 통계**
"""
        
        if len(self.numeric_columns) > 0:
            desc_stats = self.get_descriptive_stats()
            for col in self.numeric_columns[:3]:  # 상위 3개 컬럼만
                mean_val = desc_stats.loc['mean', col]
                std_val = desc_stats.loc['std', col]
                summary += f"- {col}: 평균 {mean_val:.2f}, 표준편차 {std_val:.2f}\n"
        
        return summary.strip()

