import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
# bước 1 : đọc dữ liệu
train = pd.read_csv('train.csv')
test = pd.read_csv('test.csv')

count_data = train['Survived'].value_counts()
count_data = count_data.rename({0: 'Không qua khỏi', 1: 'Sống sót'})

# Vẽ hình
plt.figure(figsize=(8, 6))
bars = plt.bar(count_data.index, count_data.values, color=['red', 'green'])

# Trang trí
plt.title('Thống kê số lượng hành khách trên tàu Titanic')
plt.ylabel('Số người')
plt.grid(axis='y', linestyle='--', alpha=0.7)

# Lưu biểu đồ thành ảnh (để không bị dừng chương trình)
plt.savefig('bieu_do_song_chet.png')
print("   -> Đã lưu biểu đồ vào file 'bieu_do_song_chet.png'. Bạn mở ra xem nhé!")

# bước 2 : xử lý dữ liệu

# những cột Age trống ta điền bằng tuổi trung bình(median)
train['Age'] = train['Age'].fillna(train['Age'].median())
test['Age'] = test['Age'].fillna(test['Age'].median())
# có 1 cột Fare trống
test['Fare'] = test['Fare'].fillna(test['Fare'].median())

# chuyển chữ thành số
train['Sex'] = train['Sex'].map({'male': 0, 'female': 1})
test['Sex'] = test['Sex'].map({'male': 0, 'female': 1})

# bước 3 : chọn các đặc trương để học
features = ['Pclass','Sex','Age','SibSp','Parch','Fare']
x_train = train[features]
y_train = train['Survived']
x_test = test[features]

# bước 4 : huấn luyện mô hình

#khởi tạo mô hình
model = LogisticRegression(max_iter = 1000)

# học dữ liệu từ train
model.fit(x_train,y_train)

# bước 5 : dự đoán , kết quả

#dự đoán file
predictions = model.predict(x_test)

so_nguoi_song =  (predictions == 1 ).sum()
so_nguoi_chet = (predictions == 0 ).sum()
print(f'số người sống sót : {so_nguoi_song}')
print(f'số người chết : {so_nguoi_chet}')

# tạo bảng kết quả
output = pd.DataFrame({'Id du khách' : test['PassengerId'], 'đã sống sót ' : predictions})

# Lưu ra file
output.to_csv('ket_qua.csv', index=False)
print("đã chạy xong! , kiểm tra file ket_qua.csv")



