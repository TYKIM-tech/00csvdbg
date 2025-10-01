"""
위험지역 분석을 위한 샘플 데이터 생성
"""

import pandas as pd
import numpy as np

def create_risk_sample_data():
    """위험지역 분석용 샘플 데이터 생성"""
    
    # 지역명 리스트
    regions = [
        "강남구", "강동구", "강북구", "강서구", "관악구", "광진구", "구로구", "금천구",
        "노원구", "도봉구", "동대문구", "동작구", "마포구", "서대문구", "서초구", "성동구",
        "성북구", "송파구", "양천구", "영등포구", "용산구", "은평구", "종로구", "중구", "중랑구"
    ]
    
    # 랜덤 시드 설정 (재현 가능한 결과)
    np.random.seed(42)
    
    # 각 지표별 데이터 생성
    data = {
        '지역': regions,
        '인구밀도': np.random.normal(15000, 5000, len(regions)).astype(int),
        '범죄율': np.random.exponential(2, len(regions)).round(2),
        '교통사고율': np.random.gamma(2, 1.5, len(regions)).round(2),
        '화재발생율': np.random.poisson(3, len(regions)).astype(float),
        '자연재해위험도': np.random.beta(2, 5, len(regions)).round(2),
        '경제수준': np.random.normal(100, 30, len(regions)).round(0),
        '의료시설수': np.random.poisson(5, len(regions)),
        '교육시설수': np.random.poisson(8, len(regions))
    }
    
    # 음수 값 제거 및 최소값 보장
    for col in ['인구밀도', '범죄율', '교통사고율', '화재발생율', '자연재해위험도']:
        data[col] = np.maximum(data[col], 0.1)
    
    # 경제수준은 0-200 범위로 제한
    data['경제수준'] = np.clip(data['경제수준'], 0, 200)
    
    # 의료시설과 교육시설은 0 이상
    data['의료시설수'] = np.maximum(data['의료시설수'], 0)
    data['교육시설수'] = np.maximum(data['교육시설수'], 0)
    
    df = pd.DataFrame(data)
    
    # 일부 지역을 의도적으로 위험하게 만들기
    high_risk_indices = [0, 5, 12, 18, 22]  # 강남구, 관악구, 마포구, 양천구, 종로구
    for idx in high_risk_indices:
        df.loc[idx, '범죄율'] *= 2.5
        df.loc[idx, '교통사고율'] *= 2.0
        df.loc[idx, '화재발생율'] *= 1.8
        df.loc[idx, '자연재해위험도'] *= 2.2
    
    # 일부 지역을 안전하게 만들기
    safe_indices = [1, 8, 15, 20, 23]  # 강동구, 노원구, 성동구, 용산구, 중구
    for idx in safe_indices:
        df.loc[idx, '범죄율'] *= 0.3
        df.loc[idx, '교통사고율'] *= 0.4
        df.loc[idx, '화재발생율'] *= 0.5
        df.loc[idx, '자연재해위험도'] *= 0.2
    
    return df

if __name__ == "__main__":
    # 샘플 데이터 생성 및 저장
    sample_data = create_risk_sample_data()
    sample_data.to_csv('risk_sample_data.csv', index=False, encoding='utf-8-sig')
    print("샘플 데이터가 'risk_sample_data.csv'로 저장되었습니다.")
    print("\n데이터 미리보기:")
    print(sample_data.head())
