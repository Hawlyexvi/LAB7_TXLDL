import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import skew, boxcox
from sklearn.preprocessing import PowerTransformer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
import warnings
warnings.filterwarnings('ignore')

# ==================== TẠO DỮ LIỆU MẪU (nếu chưa có file ITA105_Lab_7.csv) ====================
def create_sample_data():
    """Tạo dữ liệu mẫu giống bộ dữ liệu nhà ở"""
    np.random.seed(42)
    n = 1000
    
    data = {
        'SalePrice': np.random.gamma(2, 50000, n) + 50000,  # lệch phải
        'LotArea': np.random.exponential(5000, n) + 1000,   # lệch phải
        'GrLivArea': np.random.normal(1500, 400, n),        # gần chuẩn
        'TotalBsmtSF': np.random.exponential(500, n),       # lệch phải
        'YearBuilt': np.random.randint(1900, 2010, n),      # gần đều
        'BedroomAbvGr': np.random.poisson(3, n),            # đếm
        'PoolArea': np.random.exponential(50, n),           # nhiều 0
        'LowQualFinSF': np.random.exponential(30, n),       # lệch mạnh
        'MiscVal': np.random.exponential(1000, n),          # lệch cực mạnh
        'BsmtUnfSF': np.random.normal(400, 200, n),         # có thể âm sau khi xử lý
    }
    
    # Thêm nhiễu và giá trị âm cho 1 cột
    data['BsmtUnfSF'] = data['BsmtUnfSF'] - 200  # tạo giá trị âm
    
    df = pd.DataFrame(data)
    df.to_csv('ITA105_Lab_7.csv', index=False)
    print("Đã tạo file dữ liệu mẫu: ITA105_Lab_7.csv")
    return df

# ==================== ĐỌC DỮ LIỆU ====================
try:
    df = pd.read_csv('ITA105_Lab_7.csv')
    print("✅ Đã đọc dữ liệu từ file ITA105_Lab_7.csv")
    print(f"📊 Kích thước dataset: {df.shape}")
except FileNotFoundError:
    print("⚠️ Không tìm thấy file ITA105_Lab_7.csv, đang tạo dữ liệu mẫu...")
    df = create_sample_data()

print("\n" + "="*80)
print("THÔNG TIN DỮ LIỆU BAN ĐẦU")
print("="*80)
print(df.head())
print("\nThống kê mô tả:")
print(df.describe())

# ==================== BÀI 1: PHÂN TÍCH SKEWNESS ====================
def bai1_phan_tich_skewness(df):
    print("\n" + "="*80)
    print("BÀI 1: PHÂN TÍCH SKEWNESS & KHÁM PHÁ PHÂN PHỐI")
    print("="*80)
    
    # Chọn các cột số
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    
    # Tính skewness cho từng cột
    skewness_values = {}
    for col in numeric_cols:
        skewness_values[col] = skew(df[col].dropna())
    
    # Tạo DataFrame skewness
    skew_df = pd.DataFrame(list(skewness_values.items()), 
                           columns=['Cột', 'Skewness'])
    skew_df = skew_df.sort_values('Skewness', ascending=False, key=abs)
    
    # Bảng top 10 cột lệch nhất
    print("\n📊 TOP 10 CỘT LỆCH NHẤT (giá trị tuyệt đối lớn nhất):")
    print("="*60)
    top10 = skew_df.head(10)
    print(top10.to_string(index=False))
    
    # Chọn 3 cột lệch mạnh nhất
    top3_cols = top10['Cột'].iloc[:3].tolist()
    print(f"\n🔥 3 cột lệch mạnh nhất: {top3_cols}")
    print(f"   - {top3_cols[0]}: skew = {skewness_values[top3_cols[0]]:.3f}")
    print(f"   - {top3_cols[1]}: skew = {skewness_values[top3_cols[1]]:.3f}")
    print(f"   - {top3_cols[2]}: skew = {skewness_values[top3_cols[2]]:.3f}")
    
    # Vẽ Histogram + KDE cho 3 cột lệch mạnh nhất
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    for i, col in enumerate(top3_cols):
        sns.histplot(df[col], kde=True, ax=axes[i], bins=50, color='skyblue')
        axes[i].axvline(df[col].mean(), color='red', linestyle='--', label=f'Mean: {df[col].mean():.0f}')
        axes[i].axvline(df[col].median(), color='green', linestyle='--', label=f'Median: {df[col].median():.0f}')
        axes[i].set_title(f'{col}\nSkewness = {skewness_values[col]:.3f}', fontsize=12)
        axes[i].set_xlabel(col)
        axes[i].set_ylabel('Tần suất')
        axes[i].legend()
    
    plt.suptitle('Hình 1: Phân phối của 3 cột lệch mạnh nhất', fontsize=14)
    plt.tight_layout()
    plt.show()
    
    # Phân tích và đề xuất
    print("\n📝 PHÂN TÍCH CHI TIẾT:")
    print("-"*60)
    for col in top3_cols:
        s_value = skewness_values[col]
        if s_value > 1:
            print(f"\n• {col} (skew={s_value:.3f}): Phân phối lệch phải mạnh")
            print(f"  → Nguyên nhân: Có nhiều giá trị nhỏ, một số giá trị rất lớn (outlier)")
            print(f"  → Xu hướng: Đa số dữ liệu tập trung ở bên trái, đuôi dài bên phải")
        elif s_value < -1:
            print(f"\n• {col} (skew={s_value:.3f}): Phân phối lệch trái mạnh")
            print(f"  → Nguyên nhân: Có nhiều giá trị lớn, một số giá trị rất nhỏ")
    
    print("\n💡 ĐỀ XUẤT PHƯƠNG PHÁP BIẾN ĐỔI:")
    print("-"*60)
    print("1. Log transformation: phù hợp với dữ liệu dương, lệch phải")
    print("2. Box-Cox transformation: tự động tìm λ tối ưu, yêu cầu dữ liệu dương")
    print("3. Yeo-Johnson: tương tự Box-Cox nhưng chấp nhận cả giá trị âm/0")
    print("4. Square root: giảm nhẹ skewness, dễ giải thích")
    
    print("\n⚠️ TÁC ĐỘNG CỦA SKEWNESS LÊN MÔ HÌNH:")
    print("-"*60)
    print("• Hồi quy tuyến tính: giả định phân phối chuẩn của phần dư bị vi phạm")
    print("• Các mô hình dựa trên khoảng cách (SVM, KNN): bị ảnh hưởng bởi outlier")
    print("• Cây quyết định/Random Forest: ít nhạy cảm hơn với skewness")
    print("• Neural networks: học chậm hơn nếu dữ liệu không chuẩn")
    
    return top3_cols, skewness_values

# ==================== BÀI 2: BIẾN ĐỔI DỮ LIỆU NÂNG CAO ====================
def bai2_bien_doi_nang_cao(df, top3_cols):
    print("\n" + "="*80)
    print("BÀI 2: BIẾN ĐỔI DỮ LIỆU NÂNG CAO & ỨNG DỤNG KỸ THUẬT")
    print("="*80)
    
    # Chọn 2 cột dương và 1 cột có giá trị âm/0
    positive_cols = [col for col in top3_cols if (df[col] > 0).all()]
    if len(positive_cols) < 2:
        positive_cols = [col for col in df.select_dtypes(include=[np.number]).columns 
                        if (df[col] > 0).all()][:2]
    
    # Tìm cột có giá trị âm hoặc 0
    negative_cols = [col for col in df.select_dtypes(include=[np.number]).columns 
                    if (df[col] <= 0).any()]
    if not negative_cols:
        negative_cols = [positive_cols[0]]  # fallback
    
    col_pos1 = positive_cols[0]
    col_pos2 = positive_cols[1]
    col_mixed = negative_cols[0]
    
    print(f"\n✅ Chọn cột để biến đổi:")
    print(f"   • Cột dương 1: {col_pos1}")
    print(f"   • Cột dương 2: {col_pos2}")
    print(f"   • Cột có giá trị âm/0: {col_mixed}")
    
    # Tạo DataFrame kết quả
    results = []
    
    # Hàm vẽ biểu đồ trước-sau
    def plot_before_after(original, transformed, title, col_name):
        fig, axes = plt.subplots(1, 2, figsize=(12, 4))
        
        axes[0].hist(original, bins=50, color='skyblue', edgecolor='black')
        axes[0].set_title(f'Trước biến đổi\nSkew = {skew(original):.3f}')
        axes[0].set_xlabel(col_name)
        
        axes[1].hist(transformed, bins=50, color='lightgreen', edgecolor='black')
        axes[1].set_title(f'Sau biến đổi\nSkew = {skew(transformed):.3f}')
        axes[1].set_xlabel(f'{col_name} (transformed)')
        
        plt.suptitle(title)
        plt.tight_layout()
        plt.show()
    
    # 1. Log transform cho cột dương thứ nhất
    print(f"\n📊 Áp dụng Log transform cho {col_pos1}:")
    log_data = np.log(df[col_pos1])
    skew_after_log = skew(log_data)
    results.append({
        'Cột': col_pos1,
        'Phương pháp': 'Log',
        'Skew trước': skew(df[col_pos1]),
        'Skew sau': skew_after_log
    })
    plot_before_after(df[col_pos1], log_data, f'Log Transform - {col_pos1}', col_pos1)
    print(f"   Skew trước: {skew(df[col_pos1]):.3f} → Skew sau: {skew_after_log:.3f}")
    
    # 2. Box-Cox cho cột dương thứ hai
    print(f"\n📊 Áp dụng Box-Cox transform cho {col_pos2}:")
    # Dịch chuyển nếu có giá trị <= 0
    if (df[col_pos2] <= 0).any():
        shift = abs(df[col_pos2].min()) + 1e-6
        boxcox_data, lambda_opt = boxcox(df[col_pos2] + shift)
        print(f"   ⚠️ Có giá trị <=0, đã dịch chuyển thêm {shift:.2f}")
    else:
        boxcox_data, lambda_opt = boxcox(df[col_pos2])
    
    skew_after_boxcox = skew(boxcox_data)
    results.append({
        'Cột': col_pos2,
        'Phương pháp': 'Box-Cox',
        'Skew trước': skew(df[col_pos2]),
        'Skew sau': skew_after_boxcox,
        'λ': lambda_opt
    })
    plot_before_after(df[col_pos2], boxcox_data, f'Box-Cox Transform - {col_pos2} (λ={lambda_opt:.3f})', col_pos2)
    print(f"   Skew trước: {skew(df[col_pos2]):.3f} → Skew sau: {skew_after_boxcox:.3f}")
    print(f"   λ tối ưu: {lambda_opt:.4f}")
    print(f"   → Ý nghĩa: λ=1 (không biến đổi), λ=0 (log), λ=0.5 (sqrt), λ=-1 (nghịch đảo)")
    
    # 3. PowerTransformer (Yeo-Johnson) cho cột có giá trị âm/0
    print(f"\n📊 Áp dụng PowerTransformer (Yeo-Johnson) cho {col_mixed}:")
    pt = PowerTransformer(method='yeo-johnson', standardize=False)
    yeojohnson_data = pt.fit_transform(df[[col_mixed]]).ravel()
    skew_after_yeojohnson = skew(yeojohnson_data)
    results.append({
        'Cột': col_mixed,
        'Phương pháp': 'Yeo-Johnson',
        'Skew trước': skew(df[col_mixed]),
        'Skew sau': skew_after_yeojohnson
    })
    plot_before_after(df[col_mixed], yeojohnson_data, f'Yeo-Johnson Transform - {col_mixed}', col_mixed)
    print(f"   Skew trước: {skew(df[col_mixed]):.3f} → Skew sau: {skew_after_yeojohnson:.3f}")
    
    # Bảng so sánh
    print("\n📋 BẢNG SO SÁNH KẾT QUẢ BIẾN ĐỔI:")
    print("="*80)
    compare_df = pd.DataFrame(results)
    print(compare_df.to_string(index=False))
    
    # Nhận xét
    print("\n💡 NHẬN XÉT & PHÂN TÍCH:")
    print("-"*60)
    for _, row in compare_df.iterrows():
        improvement = row['Skew trước'] - row['Skew sau']
        print(f"\n• {row['Cột']} - {row['Phương pháp']}:")
        print(f"  Giảm skew từ {row['Skew trước']:.3f} → {row['Skew sau']:.3f} (giảm {improvement:.3f})")
        
        if abs(row['Skew sau']) < 0.5:
            print(f"  ✅ Rất tốt! Dữ liệu đã gần chuẩn.")
        elif abs(row['Skew sau']) < 1:
            print(f"  👍 Khá tốt, có thể chấp nhận.")
        else:
            print(f"  ⚠️ Vẫn còn lệch, cần phương pháp khác mạnh hơn.")
    
    print("\n📖 GIẢI THÍCH λ TRONG BOX-COX:")
    print("-"*60)
    print("Công thức: x(λ) = (x^λ - 1)/λ nếu λ ≠ 0, và log(x) nếu λ = 0")
    print("• λ = 1: không biến đổi")
    print("• λ = 0: log transform")
    print("• λ = 0.5: square root transform")
    print("• λ = -1: nghịch đảo (1/x)")
    print("• λ tối ưu được tìm bằng MLE để phân phối gần chuẩn nhất")
    
    return results

# ==================== BÀI 3: ỨNG DỤNG VÀO MÔ HÌNH HOÁ ====================
def bai3_ung_dung_mo_hinh(df, target='SalePrice'):
    print("\n" + "="*80)
    print("BÀI 3: ỨNG DỤNG VÀO MÔ HÌNH HOÁ - LINEAR REGRESSION")
    print("="*80)
    
    # Chuẩn bị dữ liệu
    feature_cols = [col for col in df.columns if col != target]
    X = df[feature_cols]
    y = df[target]
    
    # Chia train/test
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    print(f"\n📊 Chia dữ liệu: Train={len(X_train)}, Test={len(X_test)}")
    
    results = []
    
    # Version A: Dữ liệu gốc
    print("\n" + "-"*60)
    print("VERSION A: Linear Regression trên dữ liệu GỐC")
    print("-"*60)
    lr_a = LinearRegression()
    lr_a.fit(X_train, y_train)
    y_pred_a = lr_a.predict(X_test)
    
    rmse_a = np.sqrt(mean_squared_error(y_test, y_pred_a))
    r2_a = r2_score(y_test, y_pred_a)
    results.append({'Mô hình': 'A - Raw data', 'RMSE': rmse_a, 'R²': r2_a})
    print(f"RMSE: {rmse_a:.2f}")
    print(f"R²: {r2_a:.4f}")
    
    # Version B: Log transform ở biến mục tiêu
    print("\n" + "-"*60)
    print("VERSION B: Log transform ở biến mục tiêu (SalePrice)")
    print("-"*60)
    y_train_log = np.log(y_train)
    y_test_log = np.log(y_test)
    
    lr_b = LinearRegression()
    lr_b.fit(X_train, y_train_log)
    y_pred_log = lr_b.predict(X_test)
    
    # Dịch ngược dự đoán
    y_pred_b = np.exp(y_pred_log)
    
    rmse_b = np.sqrt(mean_squared_error(y_test, y_pred_b))
    r2_b = r2_score(y_test, y_pred_b)
    results.append({'Mô hình': 'B - Log target', 'RMSE': rmse_b, 'R²': r2_b})
    print(f"RMSE (sau dịch ngược): {rmse_b:.2f}")
    print(f"R²: {r2_b:.4f}")
    
    # Version C: PowerTransformer cho các cột skew cao
    print("\n" + "-"*60)
    print("VERSION C: PowerTransformer (Yeo-Johnson) cho các cột skew cao")
    print("-"*60)
    
    # Xác định cột skew cao (>1 hoặc <-1)
    skewness_cols = {col: skew(df[col]) for col in X.columns}
    high_skew_cols = [col for col, s in skewness_cols.items() if abs(s) > 1]
    print(f"Các cột skew cao (>1): {high_skew_cols}")
    
    # Áp dụng PowerTransformer
    X_train_c = X_train.copy()
    X_test_c = X_test.copy()
    
    pt = PowerTransformer(method='yeo-johnson')
    X_train_c[high_skew_cols] = pt.fit_transform(X_train_c[high_skew_cols])
    X_test_c[high_skew_cols] = pt.transform(X_test_c[high_skew_cols])
    
    lr_c = LinearRegression()
    lr_c.fit(X_train_c, y_train)
    y_pred_c = lr_c.predict(X_test_c)
    
    rmse_c = np.sqrt(mean_squared_error(y_test, y_pred_c))
    r2_c = r2_score(y_test, y_pred_c)
    results.append({'Mô hình': 'C - PowerTransform features', 'RMSE': rmse_c, 'R²': r2_c})
    print(f"RMSE: {rmse_c:.2f}")
    print(f"R²: {r2_c:.4f}")
    
    # Bảng so sánh
    print("\n📋 BẢNG SO SÁNH 3 MÔ HÌNH:")
    print("="*80)
    compare_models = pd.DataFrame(results)
    print(compare_models.to_string(index=False))
    
    # Phân tích
    print("\n💡 PHÂN TÍCH & KẾT LUẬN:")
    print("-"*60)
    
    best_model = compare_models.loc[compare_models['RMSE'].idxmin()]
    print(f"✅ Mô hình tốt nhất: {best_model['Mô hình']} với RMSE={best_model['RMSE']:.2f}, R²={best_model['R²']:.4f}")
    
    print("\n📊 SO SÁNH CÁC VERSION:")
    print(f"• Version A (Raw): RMSE={rmse_a:.2f} - Đường cơ sở")
    print(f"• Version B (Log target): RMSE={rmse_b:.2f} - Giảm {((rmse_a-rmse_b)/rmse_a*100):.1f}% so với raw")
    print(f"• Version C (PowerTransform): RMSE={rmse_c:.2f} - Giảm {((rmse_a-rmse_c)/rmse_a*100):.1f}% so với raw")
    
    print("\n📝 NHẬN XÉT:")
    if rmse_b < rmse_a:
        print("✓ Log-transform giúp giảm RMSE đáng kể do làm phân phối target gần chuẩn hơn")
    if rmse_c < rmse_a:
        print("✓ Power transform giảm nhiễu và ảnh hưởng của outlier lên features")
    
    print("\n🏆 Mô hình ổn định nhất: Version B hoặc C tùy vào dataset")
    print("   → Transform giúp cải thiện mô hình vì vi phạm giả định phân phối chuẩn của Linear Regression")
    
    return results, lr_a, lr_b, lr_c

# ==================== BÀI 4: ỨNG DỤNG NGHIỆP VỤ THỰC TẾ ====================
def bai4_ung_dung_nghiep_vu(df, top3_cols):
    print("\n" + "="*80)
    print("BÀI 4: ỨNG DỤNG NGHIỆP VỤ THỰC TẾ & RA QUYẾT ĐỊNH")
    print("="*80)
    
    # Chọn 2 biến lệch mạnh
    col1 = top3_cols[0]
    col2 = top3_cols[1] if len(top3_cols) > 1 else 'SalePrice'
    
    print(f"\n📊 Chọn 2 biến lệch mạnh để phân tích:")
    print(f"   • {col1} (skew={skew(df[col1]):.3f})")
    print(f"   • {col2} (skew={skew(df[col2]):.3f})")
    
    # Vẽ biểu đồ raw vs transformed
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    # Raw data
    axes[0, 0].hist(df[col1], bins=50, color='skyblue', edgecolor='black')
    axes[0, 0].set_title(f'{col1} - Raw Data\nSkew={skew(df[col1]):.3f}')
    axes[0, 0].set_xlabel(col1)
    axes[0, 0].set_ylabel('Frequency')
    
    axes[0, 1].hist(df[col2], bins=50, color='lightcoral', edgecolor='black')
    axes[0, 1].set_title(f'{col2} - Raw Data\nSkew={skew(df[col2]):.3f}')
    axes[0, 1].set_xlabel(col2)
    axes[0, 1].set_ylabel('Frequency')
    
    # Transformed data (chọn log cho cột dương)
    transformed1 = np.log(df[col1]) if (df[col1] > 0).all() else np.log(df[col1] - df[col1].min() + 1)
    transformed2 = np.log(df[col2]) if (df[col2] > 0).all() else np.log(df[col2] - df[col2].min() + 1)
    
    axes[1, 0].hist(transformed1, bins=50, color='lightgreen', edgecolor='black')
    axes[1, 0].set_title(f'{col1} - Log Transformed\nSkew={skew(transformed1):.3f}')
    axes[1, 0].set_xlabel(f'log({col1})')
    axes[1, 0].set_ylabel('Frequency')
    
    axes[1, 1].hist(transformed2, bins=50, color='lightgreen', edgecolor='black')
    axes[1, 1].set_title(f'{col2} - Log Transformed\nSkew={skew(transformed2):.3f}')
    axes[1, 1].set_xlabel(f'log({col2})')
    axes[1, 1].set_ylabel('Frequency')
    
    plt.suptitle('Hình 4: So sánh Raw Data vs Transformed Data', fontsize=14)
    plt.tight_layout()
    plt.show()
    
    # Insight cho người không chuyên
    print("\n💡 INSIGHT CHO NGƯỜI KHÔNG CHUYÊN:")
    print("="*80)
    print("""
1. TẠI SAO CẦN BIẾN ĐỔI DỮ LIỆU?
   • Dữ liệu thực tế thường không đẹp như lý thuyết (bị lệch, có outlier)
   • Biến đổi giúp chúng ta "nhìn rõ" hơn các xu hướng chính của dữ liệu
   • Giúp mô hình dự đoán chính xác hơn, đặc biệt là các mô hình tuyến tính

2. BIỂU ĐỒ TRANSFORM GIÚP NHÌN DỮ LIỆU TỐT HƠN THẾ NÀO?
   • Raw data: bị "nén" về bên trái, khó thấy phân phối thực
   • Transformed: dàn trải đều hơn, dễ nhận ra các nhóm khách hàng
   • Giúp phát hiện outlier dễ dàng hơn

3. ẢNH HƯỞNG ĐẾN HIỂU VỀ THỊ TRƯỜNG/KHÁCH HÀNG:
   • Raw data: cho thấy đa số giao dịch ở phân khúc thấp
   • Transformed: giúp thấy rõ sự chênh lệch giữa các phân khúc
   • Hỗ trợ ra quyết định: nên tập trung vào phân khúc nào
    """)
    
    # Tạo metric mới: log-price-index
    df['log_price_index'] = np.log(df['SalePrice'] - df['SalePrice'].min() + 1)
    df['price_quartile'] = pd.qcut(df['log_price_index'], 4, labels=['Thấp', 'Trung bình thấp', 'Trung bình cao', 'Cao'])
    
    print("\n📊 TẠO METRIC MỚI: LOG-PRICE-INDEX")
    print("="*80)
    print("Công thức: log_price_index = log(SalePrice - min(SalePrice) + 1)")
    print("\nỨNG DỤNG:")
    print("• PHÂN NHÓM KHÁCH HÀNG:")
    print(df['price_quartile'].value_counts().to_string())
    
    print("\n• PHÁT HIỆN KHU VỰC GIÁ CAO BẤT THƯỜNG:")
    high_price_outliers = df[df['log_price_index'] > df['log_price_index'].quantile(0.95)]
    print(f"  Có {len(high_price_outliers)} giao dịch ở mức giá cao bất thường (top 5%)")
    
    print("\n💼 KHUYẾN NGHỊ KINH DOANH:")
    print("="*80)
    print("""
1. CHIẾN LƯỢC GIÁ:
   • Tập trung vào phân khúc trung bình (chiếm đa số thị trường)
   • Phát triển sản phẩm cao cấp cho top 10% khách hàng có thu nhập cao

2. MARKETING:
   • Dùng log-price-index để phân nhóm khách hàng mục tiêu
   • Cá nhân hóa chiến dịch theo từng phân khúc giá

3. ĐẦU TƯ:
   • Ưu tiên khu vực có price index tăng trưởng ổn định
   • Tránh đầu tư vào các outlier giá quá cao (rủi ro thanh khoản)

4. DỰ BÁO:
   • Sử dụng mô hình với log transform để dự báo giá chính xác hơn
   • Theo dõi biến động của log-price-index theo thời gian
    """)
    
    return df

# ==================== MAIN: CHẠY TẤT CẢ BÀI ====================
if __name__ == "__main__":
    print("\n" + "="*80)
    print("KHỞI ĐỘNG CHƯƠNG TRÌNH PHÂN TÍCH SKEWNESS & BIẾN ĐỔI DỮ LIỆU")
    print("="*80)
    
    # Bài 1
    top3_cols, skew_values = bai1_phan_tich_skewness(df)
    input("\n✅ Nhấn Enter để tiếp tục Bài 2...")
    
    # Bài 2
    transform_results = bai2_bien_doi_nang_cao(df, top3_cols)
    input("\n✅ Nhấn Enter để tiếp tục Bài 3...")
    
    # Bài 3
    model_results, lr_a, lr_b, lr_c = bai3_ung_dung_mo_hinh(df)
    input("\n✅ Nhấn Enter để tiếp tục Bài 4...")
    
    # Bài 4
    df_transformed = bai4_ung_dung_nghiep_vu(df, top3_cols)
    
    print("\n" + "="*80)
    print("🎉 HOÀN THÀNH TẤT CẢ 4 BÀI TẬP!")
    print("="*80)
    print("✅ Đã phân tích skewness")
    print("✅ Đã biến đổi dữ liệu với 3 phương pháp")
    print("✅ Đã xây dựng và so sánh 3 mô hình Linear Regression")
    print("✅ Đã đưa ra insight và khuyến nghị kinh doanh")