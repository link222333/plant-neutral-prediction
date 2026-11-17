import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.utils import shuffle

# 加载梯度分类的特征和标签（对应第一步的输出文件）
all_feat = np.load('all_features_gradient.npy')
all_label = np.load('all_labels_gradient.npy')

# 打乱数据（避免类别聚集）
all_feat, all_label = shuffle(all_feat, all_label, random_state=42)

# 划分训练集（70%）、验证集（15%）、测试集（15%）
X_train, X_temp, y_train, y_temp = train_test_split(all_feat, all_label, test_size=0.3, random_state=42, stratify=all_label)
X_val, X_test, y_val, y_test = train_test_split(X_temp, y_temp, test_size=0.5, random_state=42, stratify=y_temp)

# 适配CNN输入格式（添加通道维度：[样本数, 11, 11, 1]）
X_train = X_train[..., np.newaxis]
X_val = X_val[..., np.newaxis]
X_test = X_test[..., np.newaxis]

# 保存梯度分类的预处理数据（文件名加gradient区分，避免覆盖原有二分类数据）
np.save('X_train_gradient.npy', X_train)
np.save('y_train_gradient.npy', y_train)
np.save('X_val_gradient.npy', X_val)
np.save('y_val_gradient.npy', y_val)
np.save('X_test_gradient.npy', X_test)
np.save('y_test_gradient.npy', y_test)

print(f"梯度分类数据预处理完成：")
print(f"  训练集：{X_train.shape}, 标签分布：{np.bincount(y_train)}（对应0=中性，1=弱，2=强）")
print(f"  验证集：{X_val.shape}, 标签分布：{np.bincount(y_val)}")
print(f"  测试集：{X_test.shape}, 标签分布：{np.bincount(y_test)}")