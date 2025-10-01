"""
AI 요약 생성 모듈
OpenAI GPT 또는 Google Gemini API를 사용하여 데이터 요약문을 생성하는 클래스
"""

import os
import json
from typing import Dict, Any, Optional
import pandas as pd

class AISummarizer:
    """AI를 사용하여 데이터 요약을 생성하는 클래스"""
    
    def __init__(self, api_type: str = "openai", api_key: Optional[str] = None):
        """
        초기화
        
        Args:
            api_type (str): 사용할 API 타입 ("openai" 또는 "gemini")
            api_key (str): API 키 (None이면 환경변수에서 가져옴)
        """
        self.api_type = api_type.lower()
        self.api_key = api_key
        
        # 더미 키인 경우 API 설정 건너뛰기
        if api_key == "dummy":
            self.client = None
            self.model = None
            return
        
        # API 키가 없으면 환경변수에서 가져오기
        if not self.api_key:
            try:
                self.api_key = self._get_api_key()
            except ValueError:
                # API 키가 없어도 인사이트 생성은 가능
                self.client = None
                self.model = None
                return
        
        if self.api_type == "openai":
            self._setup_openai()
        elif self.api_type == "gemini":
            self._setup_gemini()
        else:
            raise ValueError("api_type은 'openai' 또는 'gemini'여야 합니다.")
    
    def _get_api_key(self) -> str:
        """환경변수에서 API 키 가져오기"""
        if self.api_type == "openai":
            key = os.getenv("OPENAI_API_KEY")
            if not key:
                raise ValueError("OPENAI_API_KEY 환경변수를 설정해주세요.")
        else:  # gemini
            key = os.getenv("GOOGLE_API_KEY")
            if not key:
                raise ValueError("GOOGLE_API_KEY 환경변수를 설정해주세요.")
        
        return key
    
    def _setup_openai(self):
        """OpenAI 설정"""
        try:
            import openai
            self.client = openai.OpenAI(api_key=self.api_key)
        except ImportError:
            raise ImportError("openai 패키지를 설치해주세요: pip install openai")
    
    def _setup_gemini(self):
        """Google Gemini 설정 (간단한 버전)"""
        try:
            import google.generativeai as genai
            genai.configure(api_key=self.api_key)
            
            # 가장 기본적인 모델 사용
            self.model = genai.GenerativeModel('gemini-1.5-flash')
            self.client = self.model
            print("✅ Gemini API 설정 완료")
            
        except ImportError:
            raise ImportError("google-generativeai 패키지를 설치해주세요: pip install google-generativeai")
        except Exception as e:
            raise Exception(f"Gemini API 설정 실패: {str(e)}")
    
    def _create_prompt(self, data_summary: Dict[str, Any], analysis_results: Dict[str, Any]) -> str:
        """
        AI 프롬프트 생성
        
        Args:
            data_summary: 데이터 기본 정보
            analysis_results: 분석 결과
            
        Returns:
            str: AI 프롬프트
        """
        prompt = f"""
당신은 데이터 분석 전문가입니다. 다음 데이터 분석 결과를 바탕으로 한국어로 상세한 요약 리포트를 작성해주세요.

## 데이터셋 정보
- 데이터 크기: {data_summary.get('shape', 'N/A')} (행 x 열)
- 수치형 변수: {data_summary.get('numeric_columns_count', 0)}개
- 범주형 변수: {data_summary.get('categorical_columns_count', 0)}개
- 데이터 완성도: {data_summary.get('completeness_rate', 0):.1f}%

## 주요 통계
{self._format_statistics(analysis_results.get('descriptive_stats', {}))}

## 상관관계 분석
{self._format_correlations(analysis_results.get('top_correlations', []))}

## 이상치 정보
{self._format_outliers(analysis_results.get('outliers', {}))}

## 범주형 변수 요약
{self._format_categorical_summary(analysis_results.get('categorical_summary', {}))}

위 정보를 바탕으로 다음 형식으로 요약 리포트를 작성해주세요:

1. **데이터 개요**: 데이터셋의 전반적인 특성과 품질
2. **주요 발견사항**: 통계적 특징과 패턴
3. **인사이트**: 데이터에서 발견된 흥미로운 점이나 주의사항
4. **권장사항**: 추가 분석이나 개선 방향

각 섹션은 2-3문장으로 간결하게 작성해주세요.
"""
        return prompt
    
    def _format_statistics(self, stats: pd.DataFrame) -> str:
        """통계 정보 포맷팅"""
        if stats.empty:
            return "수치형 변수가 없습니다."
        
        formatted = "```\n"
        for col in stats.columns[:5]:  # 상위 5개 컬럼만
            formatted += f"{col}:\n"
            formatted += f"  평균: {stats.loc['mean', col]:.2f}\n"
            formatted += f"  표준편차: {stats.loc['std', col]:.2f}\n"
            formatted += f"  최솟값: {stats.loc['min', col]:.2f}\n"
            formatted += f"  최댓값: {stats.loc['max', col]:.2f}\n\n"
        formatted += "```"
        return formatted
    
    def _format_correlations(self, correlations: list) -> str:
        """상관관계 정보 포맷팅"""
        if not correlations:
            return "상관관계를 계산할 수 있는 수치형 변수가 충분하지 않습니다."
        
        formatted = "```\n"
        for var1, var2, corr in correlations[:3]:  # 상위 3개만
            formatted += f"{var1} ↔ {var2}: {corr:.3f}\n"
        formatted += "```"
        return formatted
    
    def _format_outliers(self, outliers: dict) -> str:
        """이상치 정보 포맷팅"""
        if not outliers:
            return "이상치가 발견되지 않았습니다."
        
        formatted = "```\n"
        for col, indices in outliers.items():
            if indices:
                formatted += f"{col}: {len(indices)}개 이상치 발견\n"
        formatted += "```"
        return formatted
    
    def _format_categorical_summary(self, cat_summary: dict) -> str:
        """범주형 변수 요약 포맷팅"""
        if not cat_summary:
            return "범주형 변수가 없습니다."
        
        formatted = "```\n"
        for col, info in list(cat_summary.items())[:3]:  # 상위 3개만
            formatted += f"{col}:\n"
            formatted += f"  고유값 개수: {info['unique_count']}\n"
            if info['most_frequent']:
                formatted += f"  최빈값: {info['most_frequent']}\n"
        formatted += "```"
        return formatted
    
    def generate_summary(self, data_summary: Dict[str, Any], analysis_results: Dict[str, Any]) -> str:
        """
        AI를 사용하여 데이터 요약 생성
        
        Args:
            data_summary: 데이터 기본 정보
            analysis_results: 분석 결과
            
        Returns:
            str: 생성된 요약문
        """
        # API 키가 없거나 더미 키인 경우 기본 요약 제공
        if not self.api_key or self.api_key == "dummy" or not hasattr(self, 'client') or not self.client:
            return self._generate_basic_summary(data_summary, analysis_results)
        
        prompt = self._create_prompt(data_summary, analysis_results)
        
        try:
            if self.api_type == "openai":
                return self._call_openai(prompt)
            else:  # gemini
                return self._call_gemini(prompt)
        except Exception as e:
            error_msg = str(e)
            if "API key not valid" in error_msg or "API_KEY_INVALID" in error_msg:
                return "❌ API 키가 유효하지 않습니다. 사이드바에서 올바른 API 키를 입력해주세요."
            elif "quota" in error_msg.lower() or "limit" in error_msg.lower():
                return "❌ API 사용 한도를 초과했습니다. 잠시 후 다시 시도해주세요."
            else:
                return f"❌ AI 요약 생성 중 오류가 발생했습니다: {error_msg}"
    
    def _call_openai(self, prompt: str) -> str:
        """OpenAI API 호출"""
        try:
            response = self.client.chat.completions.create(
                model="gpt-3.5-turbo",
                messages=[
                    {"role": "system", "content": "당신은 데이터 분석 전문가입니다. 한국어로 명확하고 전문적인 요약을 작성해주세요."},
                    {"role": "user", "content": prompt}
                ],
                max_tokens=1000,
                temperature=0.7
            )
            return response.choices[0].message.content
        except Exception as e:
            raise Exception(f"OpenAI API 호출 실패: {str(e)}")
    
    def _call_gemini(self, prompt: str) -> str:
        """Google Gemini API 호출"""
        try:
            if hasattr(self, 'model') and self.model:
                response = self.model.generate_content(prompt)
                if response.text:
                    return response.text
                else:
                    raise Exception("Gemini API에서 빈 응답을 받았습니다.")
            else:
                raise Exception("Gemini 모델이 초기화되지 않았습니다.")
        except Exception as e:
            error_msg = str(e)
            if "API key not valid" in error_msg or "API_KEY_INVALID" in error_msg:
                raise Exception("Gemini API 키가 유효하지 않습니다.")
            elif "quota" in error_msg.lower() or "limit" in error_msg.lower():
                raise Exception("Gemini API 사용 한도를 초과했습니다.")
            elif "404" in error_msg and "not found" in error_msg:
                raise Exception("Gemini 모델을 찾을 수 없습니다. API 키나 모델명을 확인해주세요.")
            else:
                raise Exception(f"Gemini API 호출 실패: {error_msg}")
    
    def generate_insights(self, data_summary: Dict[str, Any], analysis_results: Dict[str, Any]) -> str:
        """
        데이터 인사이트 생성 (간단한 버전)
        
        Args:
            data_summary: 데이터 기본 정보
            analysis_results: 분석 결과
            
        Returns:
            str: 인사이트 텍스트
        """
        insights = []
        
        # 데이터 품질 인사이트
        completeness = data_summary.get('completeness_rate', 0)
        if completeness < 80:
            insights.append("⚠️ 데이터 완성도가 낮아 추가적인 데이터 수집이 필요할 수 있습니다.")
        elif completeness > 95:
            insights.append("✅ 데이터 품질이 우수합니다.")
        
        # 이상치 인사이트
        outliers = analysis_results.get('outliers', {})
        total_outliers = sum(len(indices) for indices in outliers.values())
        if total_outliers > 0:
            insights.append(f"🔍 {total_outliers}개의 이상치가 발견되었습니다. 데이터 검증이 필요할 수 있습니다.")
        
        # 상관관계 인사이트
        correlations = analysis_results.get('top_correlations', [])
        if correlations:
            strongest_corr = correlations[0]
            if strongest_corr[2] > 0.7:
                insights.append(f"📊 {strongest_corr[0]}와 {strongest_corr[1]} 사이에 강한 양의 상관관계가 있습니다.")
            elif strongest_corr[2] < -0.7:
                insights.append(f"📊 {strongest_corr[0]}와 {strongest_corr[1]} 사이에 강한 음의 상관관계가 있습니다.")
        
        # 범주형 변수 인사이트
        cat_summary = analysis_results.get('categorical_summary', {})
        for col, info in cat_summary.items():
            if info['unique_count'] > 50:
                insights.append(f"📝 {col} 변수에 고유값이 많아 범주화를 고려해볼 수 있습니다.")
        
        if not insights:
            insights.append("📈 데이터에 특별한 이상사항이 발견되지 않았습니다.")
        
        return "\n".join(insights)
    
    def _generate_basic_summary(self, data_summary: Dict[str, Any], analysis_results: Dict[str, Any]) -> str:
        """
        API 키 없이 기본 요약 생성
        
        Args:
            data_summary: 데이터 기본 정보
            analysis_results: 분석 결과
            
        Returns:
            str: 기본 요약문
        """
        summary = f"""
## 📊 데이터 개요
- **데이터 크기**: {data_summary.get('shape', 'N/A')} (행 x 열)
- **수치형 변수**: {data_summary.get('numeric_columns_count', 0)}개
- **범주형 변수**: {data_summary.get('categorical_columns_count', 0)}개
- **데이터 완성도**: {data_summary.get('completeness_rate', 0):.1f}%

## 📈 주요 통계
"""
        
        # 기술통계 정보
        desc_stats = analysis_results.get('descriptive_stats', pd.DataFrame())
        if not desc_stats.empty:
            for col in desc_stats.columns[:3]:  # 상위 3개 컬럼만
                mean_val = desc_stats.loc['mean', col]
                std_val = desc_stats.loc['std', col]
                summary += f"- **{col}**: 평균 {mean_val:.2f}, 표준편차 {std_val:.2f}\n"
        
        # 상관관계 정보
        correlations = analysis_results.get('top_correlations', [])
        if correlations:
            summary += f"\n## 🔗 주요 상관관계\n"
            for var1, var2, corr in correlations[:3]:  # 상위 3개만
                summary += f"- **{var1} ↔ {var2}**: {corr:.3f}\n"
        
        # 이상치 정보
        outliers = analysis_results.get('outliers', {})
        total_outliers = sum(len(indices) for indices in outliers.values())
        if total_outliers > 0:
            summary += f"\n## ⚠️ 이상치 현황\n"
            summary += f"- 총 {total_outliers}개의 이상치가 발견되었습니다.\n"
            for col, indices in outliers.items():
                if indices:
                    summary += f"- **{col}**: {len(indices)}개 이상치\n"
        
        # 범주형 변수 정보
        cat_summary = analysis_results.get('categorical_summary', {})
        if cat_summary:
            summary += f"\n## 📝 범주형 변수 요약\n"
            for col, info in list(cat_summary.items())[:3]:  # 상위 3개만
                summary += f"- **{col}**: {info['unique_count']}개 고유값"
                if info['most_frequent']:
                    summary += f", 최빈값: {info['most_frequent']}"
                summary += "\n"
        
        summary += f"\n---\n*이 요약은 기본 분석 결과입니다. 더 상세한 AI 요약을 원하시면 사이드바에서 API 키를 입력해주세요.*"
        
        return summary.strip()
