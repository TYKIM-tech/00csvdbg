"""
위험지역 분석 모듈
5점 척도로 위험도를 평가하고 순위를 매기는 클래스
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Tuple, Any
import warnings
warnings.filterwarnings('ignore')

class RiskAnalyzer:
    """위험지역을 분석하고 점수를 매기는 클래스"""
    
    def __init__(self, df: pd.DataFrame):
        """
        초기화
        
        Args:
            df (pd.DataFrame): 분석할 데이터프레임
        """
        self.df = df.copy()
        self.risk_scores = None
        self.risk_rankings = None
        
    def calculate_risk_score(self, 
                           population_col: str = None,
                           crime_col: str = None,
                           accident_col: str = None,
                           fire_col: str = None,
                           disaster_col: str = None,
                           custom_weights: Dict[str, float] = None) -> pd.DataFrame:
        """
        5점 척도로 위험도 점수 계산
        
        Args:
            population_col (str): 인구밀도 컬럼명
            crime_col (str): 범죄율 컬럼명
            accident_col (str): 사고율 컬럼명
            fire_col (str): 화재율 컬럼명
            disaster_col (str): 재해율 컬럼명
            custom_weights (Dict): 각 지표별 가중치
            
        Returns:
            pd.DataFrame: 위험도 점수가 포함된 데이터프레임
        """
        # 기본 가중치 설정
        default_weights = {
            'population': 0.2,
            'crime': 0.25,
            'accident': 0.2,
            'fire': 0.15,
            'disaster': 0.2
        }
        
        if custom_weights:
            default_weights.update(custom_weights)
        
        # 데이터프레임 복사
        result_df = self.df.copy()
        
        # 각 지표별 5점 척도 점수 계산
        risk_indicators = {}
        
        # 인구밀도 점수 (높을수록 위험)
        if population_col and population_col in self.df.columns:
            risk_indicators['population_score'] = self._normalize_to_5point(
                self.df[population_col], reverse=True
            )
        
        # 범죄율 점수 (높을수록 위험)
        if crime_col and crime_col in self.df.columns:
            risk_indicators['crime_score'] = self._normalize_to_5point(
                self.df[crime_col], reverse=True
            )
        
        # 사고율 점수 (높을수록 위험)
        if accident_col and accident_col in self.df.columns:
            risk_indicators['accident_score'] = self._normalize_to_5point(
                self.df[accident_col], reverse=True
            )
        
        # 화재율 점수 (높을수록 위험)
        if fire_col and fire_col in self.df.columns:
            risk_indicators['fire_score'] = self._normalize_to_5point(
                self.df[fire_col], reverse=True
            )
        
        # 재해율 점수 (높을수록 위험)
        if disaster_col and disaster_col in self.df.columns:
            risk_indicators['disaster_score'] = self._normalize_to_5point(
                self.df[disaster_col], reverse=True
            )
        
        # 가중 평균으로 최종 위험도 점수 계산
        total_weight = 0
        weighted_sum = 0
        
        for indicator, score in risk_indicators.items():
            weight_key = indicator.replace('_score', '')
            if weight_key in default_weights:
                weight = default_weights[weight_key]
                weighted_sum += score * weight
                total_weight += weight
                result_df[indicator] = score
        
        # 최종 위험도 점수 (1-5점)
        if total_weight > 0:
            result_df['risk_score'] = weighted_sum / total_weight
        else:
            # 지표가 없는 경우 기본 점수
            result_df['risk_score'] = 3.0
        
        # 위험도 등급 분류
        result_df['risk_level'] = result_df['risk_score'].apply(self._classify_risk_level)
        
        # 위험도 순위 (내림차순)
        result_df['risk_rank'] = result_df['risk_score'].rank(method='dense', ascending=False).astype(int)
        
        self.risk_scores = result_df
        return result_df
    
    def _normalize_to_5point(self, series: pd.Series, reverse: bool = False) -> pd.Series:
        """
        데이터를 1-5점 척도로 정규화
        
        Args:
            series (pd.Series): 정규화할 데이터
            reverse (bool): True면 높은 값이 낮은 점수 (위험도용)
            
        Returns:
            pd.Series: 1-5점으로 정규화된 데이터
        """
        # 결측값 제거
        clean_series = series.dropna()
        
        if len(clean_series) == 0:
            return pd.Series([3.0] * len(series), index=series.index)
        
        # 최솟값과 최댓값
        min_val = clean_series.min()
        max_val = clean_series.max()
        
        if min_val == max_val:
            return pd.Series([3.0] * len(series), index=series.index)
        
        # 1-5점으로 정규화
        normalized = (series - min_val) / (max_val - min_val) * 4 + 1
        
        if reverse:
            normalized = 6 - normalized  # 5점이 최고 위험도
        
        return normalized.round(2)
    
    def _classify_risk_level(self, score: float) -> str:
        """
        위험도 점수를 등급으로 분류
        
        Args:
            score (float): 위험도 점수 (1-5)
            
        Returns:
            str: 위험도 등급
        """
        if score >= 4.5:
            return "매우 위험"
        elif score >= 3.5:
            return "위험"
        elif score >= 2.5:
            return "보통"
        elif score >= 1.5:
            return "안전"
        else:
            return "매우 안전"
    
    def get_risk_summary(self) -> Dict[str, Any]:
        """
        위험도 분석 요약 정보
        
        Returns:
            Dict: 위험도 분석 요약
        """
        if self.risk_scores is None:
            return {"error": "위험도 점수가 계산되지 않았습니다."}
        
        df = self.risk_scores
        
        summary = {
            "total_areas": len(df),
            "average_risk_score": df['risk_score'].mean(),
            "highest_risk_score": df['risk_score'].max(),
            "lowest_risk_score": df['risk_score'].min(),
            "risk_distribution": df['risk_level'].value_counts().to_dict(),
            "top_5_risky_areas": df.nlargest(5, 'risk_score')[['risk_score', 'risk_level', 'risk_rank']].to_dict('records'),
            "safety_areas": df[df['risk_level'].isin(['안전', '매우 안전'])].shape[0]
        }
        
        return summary
    
    def get_risk_rankings(self, top_n: int = 10) -> pd.DataFrame:
        """
        위험도 순위 반환
        
        Args:
            top_n (int): 상위 N개 반환
            
        Returns:
            pd.DataFrame: 위험도 순위 테이블
        """
        if self.risk_scores is None:
            return pd.DataFrame()
        
        df = self.risk_scores
        
        # 순위별 정렬
        rankings = df.sort_values('risk_score', ascending=False).head(top_n)
        
        # 필요한 컬럼만 선택
        columns_to_show = ['risk_rank', 'risk_score', 'risk_level']
        
        # 원본 데이터의 첫 번째 컬럼 (지역명 등) 추가
        if len(df.columns) > 0:
            first_col = df.columns[0]
            columns_to_show = [first_col] + columns_to_show
        
        return rankings[columns_to_show]
    
    def generate_risk_report(self) -> str:
        """
        위험도 분석 리포트 생성
        
        Returns:
            str: 위험도 분석 리포트
        """
        if self.risk_scores is None:
            return "위험도 점수가 계산되지 않았습니다."
        
        summary = self.get_risk_summary()
        df = self.risk_scores
        
        report = f"""
🚨 **위험지역 분석 리포트**

📊 **전체 현황**
- 총 분석 지역: {summary['total_areas']}개
- 평균 위험도 점수: {summary['average_risk_score']:.2f}점
- 최고 위험도: {summary['highest_risk_score']:.2f}점
- 최저 위험도: {summary['lowest_risk_score']:.2f}점

⚠️ **위험도 분포**
"""
        
        for level, count in summary['risk_distribution'].items():
            percentage = (count / summary['total_areas']) * 100
            report += f"- {level}: {count}개 ({percentage:.1f}%)\n"
        
        report += f"\n🛡️ **안전 지역**: {summary['safety_areas']}개\n"
        
        report += "\n🔴 **상위 5개 위험 지역**\n"
        for i, area in enumerate(summary['top_5_risky_areas'], 1):
            report += f"{i}. 위험도 {area['risk_score']:.2f}점 ({area['risk_level']})\n"
        
        return report.strip()
