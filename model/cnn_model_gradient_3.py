import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input, Conv2D, MaxPooling2D, Dropout, Flatten, Dense, Concatenate
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint
import matplotlib.pyplot as plt
# 补充多分类评估指标库
from sklearn.metrics import classification_report, confusion_matrix
import warnings
# 过滤无关警告，让输出更整洁
warnings.filterwarnings('ignore')

# -------------------------- 关键：设置随机种子，保证训练结果可复现 --------------------------
np.random.seed(42)
tf.random.set_seed(42)

# 加载梯度分类的预处理数据
X_train = np.load('X_train_gradient.npy')
y_train = np.load('y_train_gradient.npy')
X_val = np.load('X_val_gradient.npy')
y_val = np.load('y_val_gradient.npy')
X_test = np.load('X_test_gradient.npy')
y_test = np.load('y_test_gradient.npy')

# 验证数据形状（可选，方便排查数据问题）
print("数据形状验证：")
print(f"训练集：X={X_train.shape}, y={y_train.shape}")
print(f"验证集：X={X_val.shape}, y={y_val.shape}")
print(f"测试集：X={X_test.shape}, y={y_test.shape}")
print(f"类别标签：{np.unique(y_test)}（0=中性|1=弱选择|2=强选择）\n")

# -------------------------- 梯度分类CNN模型（调整类别数为3） --------------------------
def build_gradient_cnn(input_shape, num_classes=3):
    inputs = Input(shape=input_shape)

    # 三分支多尺度卷积架构（主体不变，保证特征提取能力）
    branch1 = Conv2D(128, (3, 3), activation='relu', padding='same')(inputs)
    branch1 = Conv2D(128, (3, 3), activation='relu', padding='same')(branch1)
    branch1 = MaxPooling2D((2, 2), padding='same')(branch1)
    branch1 = Dropout(0.3)(branch1)

    branch2 = Conv2D(64, (2, 2), dilation_rate=(1, 3), activation='relu', padding='same')(inputs)
    branch2 = Conv2D(64, (2, 2), dilation_rate=(1, 3), activation='relu', padding='same')(branch2)
    branch2 = MaxPooling2D((2, 2), padding='same')(branch2)
    branch2 = Dropout(0.3)(branch2)

    branch3 = Conv2D(64, (2, 2), dilation_rate=(1, 4), activation='relu', padding='same')(inputs)
    branch3 = Conv2D(64, (2, 2), dilation_rate=(1, 4), activation='relu', padding='same')(branch3)
    branch3 = MaxPooling2D((2, 2), padding='same')(branch3)
    branch3 = Dropout(0.3)(branch3)

    # 拼接三分支特征
    concatenated = Concatenate()([Flatten()(branch1), Flatten()(branch2), Flatten()(branch3)])

    # 全连接层
    dense1 = Dense(512, activation='relu')(concatenated)
    dense1 = Dropout(0.5)(dense1)
    dense2 = Dense(128, activation='relu')(dense1)
    dense2 = Dropout(0.5)(dense2)

    # 输出层：softmax激活，3类概率
    outputs = Dense(num_classes, activation='softmax')(dense2)

    # 编译模型：稀疏交叉熵+Adam优化器（适配整数标签）
    model = Model(inputs=inputs, outputs=outputs)
    model.compile(
        optimizer=Adam(learning_rate=1e-4),
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']  # 多分类准确率
    )
    return model

# 初始化模型（输入格式不变，类别数=3）
input_shape = (11, 11, 1)
model = build_gradient_cnn(input_shape, num_classes=3)
model.summary()

# 训练回调（早停+保存最优模型）
# 核心修改：保存为.keras原生格式，消除HDF5遗留警告
callbacks = [
    EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True, verbose=1),
    ModelCheckpoint('best_gradient_classifier.keras', monitor='val_accuracy', save_best_only=True, verbose=1)
]

# 训练模型（调整class_weight为3类平衡）
print("\n==================== 开始训练模型 ====================")
history = model.fit(
    X_train, y_train,
    batch_size=32,
    epochs=50,
    validation_data=(X_val, y_val),
    callbacks=callbacks,
    class_weight={0:1.0, 1:1.0, 2:1.0},
    verbose=1
)

# -------------------------- 可视化训练过程（适配服务器无界面运行） --------------------------
plt.rcParams['font.sans-serif'] = ['DejaVu Sans']  # 解决服务器字体问题
plt.figure(figsize=(12, 4))
# 损失曲线
plt.subplot(1, 2, 1)
plt.plot(history.history['loss'], label='Train Loss', linewidth=2)
plt.plot(history.history['val_loss'], label='Val Loss', linewidth=2)
plt.xlabel('Epochs')
plt.ylabel('Loss')
plt.legend()
plt.title('Training & Validation Loss', fontsize=12)
plt.grid(alpha=0.3)
# 准确率曲线
plt.subplot(1, 2, 2)
plt.plot(history.history['accuracy'], label='Train Acc', linewidth=2)
plt.plot(history.history['val_accuracy'], label='Val Acc', linewidth=2)
plt.xlabel('Epochs')
plt.ylabel('Accuracy')
plt.legend()
plt.title('Training & Validation Accuracy', fontsize=12)
plt.grid(alpha=0.3)
# 紧凑布局，保存图片
plt.tight_layout()
plt.savefig('training_history_gradient.png', dpi=300, bbox_inches='tight')
plt.close()  # 关闭画布，释放内存，适配服务器
print("\n训练曲线已保存为：training_history_gradient.png")

# -------------------------- 补充：测试集完整评估（梯度分类关键！） --------------------------
print("\n==================== 测试集模型评估 ====================")
# 测试集损失和准确率
test_loss, test_acc = model.evaluate(X_test, y_test, verbose=0)
print(f"测试集损失：{test_loss:.4f}")
print(f"测试集准确率：{test_acc:.4f}")

# 预测测试集类别，生成分类报告（精准率/召回率/F1，3类细分）
y_pred = model.predict(X_test, verbose=0)
y_pred_label = np.argmax(y_pred, axis=1)  # 概率转整数标签
# 打印分类报告，标注类别名称，更直观
class_names = ['中性(0)', '弱选择(1)', '强选择(2)']
print("\n三类梯度分类详细报告：")
print(classification_report(y_test, y_pred_label, target_names=class_names, digits=4))

# 打印混淆矩阵，查看类别误分情况
print("\n混淆矩阵（行=真实标签，列=预测标签）：")
cm = confusion_matrix(y_test, y_pred_label)
print(cm)

# 保存测试集评估结果到文本文件，方便后续查看
with open('model_test_evaluation_gradient.txt', 'w', encoding='utf-8') as f:
    f.write(f"测试集损失：{test_loss:.4f}\n")
    f.write(f"测试集准确率：{test_acc:.4f}\n\n")
    f.write("三类梯度分类详细报告：\n")
    f.write(classification_report(y_test, y_pred_label, target_names=class_names, digits=4))
    f.write("\n混淆矩阵（行=真实标签，列=预测标签）：\n")
    f.write(str(cm))
print("\n测试集评估结果已保存为：model_test_evaluation_gradient.txt")

print("\n==================== 模型训练&评估完成 ====================")
print(f"最优模型保存为：best_gradient_classifier.keras")
print(f"训练曲线保存为：training_history_gradient.png")
print(f"评估报告保存为：model_test_evaluation_gradient.txt")