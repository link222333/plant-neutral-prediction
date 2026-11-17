import numpy as np
import allel
import scipy.stats as stats
import tensorflow as tf
from tensorflow.keras.models import load_model
import argparse
import os
import pandas as pd
import warnings

warnings.filterwarnings('ignore')


# -------------------------- 1. 命令行参数解析（用户仅需命令行传参，无需改代码） --------------------------
def parse_args():
    parser = argparse.ArgumentParser(description="梯度分类模型一站式预测（中性/弱/强选择），直接输出CSV结果")
    parser.add_argument("--vcf-dir", required=True, help="待预测的VCF文件所在文件夹路径（必填，如：./new_samples_vcf）")
    parser.add_argument("--model-path", default="best_gradient_classifier.keras",
                        help="训练好的模型路径（默认：./best_gradient_classifier.keras）")
    parser.add_argument("--out-csv", default="predict_result_gradient.csv",
                        help="预测结果CSV输出路径（默认：./predict_result_gradient.csv）")
    parser.add_argument("--window-size", type=int, default=10000, help="特征提取窗口大小（与训练一致，勿改，默认9000）")
    parser.add_argument("--n-windows", type=int, default=11, help="特征提取子窗口数（与训练一致，勿改，默认11）")
    return parser.parse_args()


# -------------------------- 2. 特征提取函数（与训练时完全一致，低版本allel兼容，自定义max_omega） --------------------------
def calculate_stats(vcf_path, window_size=10000, n_windows=11):
    """复用训练时的特征提取逻辑，保证特征一致性，低版本allel兼容"""
    standard_shape = (11, n_windows)
    try:
        # 读取VCF
        callset = allel.read_vcf(vcf_path, fields=['calldata/GT', 'variants/POS'])
        gt = allel.GenotypeArray(callset['calldata/GT'])
        pos = callset['variants/POS']
        n_snp, n_sample, ploidy = gt.shape

        # 过滤无位点/无样本
        if n_snp == 0 or n_sample == 0:
            return None, "无变异位点/样本"

    except Exception as e:
        return None, f"读取失败：{str(e)[:50]}..."

    # 初始化特征矩阵
    stats_matrix = np.zeros(standard_shape, dtype=np.float32)
    region_length = pos.max() - pos.min() if pos.max() > pos.min() else window_size * n_windows
    window_starts = np.linspace(pos.min(), pos.max() - window_size, n_windows,
                                dtype=int) if region_length > 0 else np.zeros(n_windows, dtype=int)

    # 遍历每个窗口
    for w in range(n_windows):
        window_mask = (pos >= window_starts[w]) & (pos <= window_starts[w] + window_size)
        window_pos = pos[window_mask]
        window_gt = gt[window_mask]
        n_snp_w = window_gt.shape[0]

        if n_snp_w == 0:
            stats_matrix[:, w] = 0.0
            continue

        # 转换为2维等位基因计数数组
        window_ac = window_gt.count_alleles()
        bi_allele_mask = window_ac[:, 2:].sum(axis=1) == 0
        window_ac_bi = window_ac[bi_allele_mask]
        window_pos_bi = window_pos[bi_allele_mask]
        window_gt_bi = window_gt[bi_allele_mask]
        if window_ac_bi.shape[0] < 2:
            stats_matrix[:, w] = 0.0
            continue

        # 1. SFS相关统计量
        pi = allel.sequence_diversity(window_pos_bi, window_ac_bi)
        theta_w = allel.watterson_theta(window_pos_bi, window_ac_bi)
        tajimas_d = allel.tajima_d(window_ac_bi) if window_ac_bi.shape[0] >= 5 else 0.0

        # 2. 基因型距离矩
        gt_numeric = window_gt.to_n_alt()
        geno_dist = []
        for i in range(n_sample):
            for j in range(i + 1, n_sample):
                dist = np.sum(gt_numeric[:, i] != gt_numeric[:, j])
                geno_dist.append(dist)
        dist_var = np.var(geno_dist) if geno_dist else 0.0
        dist_skew = stats.skew(geno_dist) if len(geno_dist) >= 3 else 0.0
        dist_kurt = stats.kurtosis(geno_dist) if len(geno_dist) >= 4 else 0.0

        # 3. 双体型频率统计量
        diplo_types = gt_numeric
        diplo_unique, diplo_idx = np.unique(diplo_types.T, axis=0, return_inverse=True)
        J1 = len(diplo_unique)
        diplo_counts = np.bincount(diplo_idx)
        diplo_freq = diplo_counts / diplo_counts.sum() if diplo_counts.sum() > 0 else 0.0
        J12 = np.sum(diplo_freq ** 2) if len(diplo_freq) > 0 else 0.0
        J2_J1 = np.sum((diplo_freq - np.max(diplo_freq)) ** 2) / J12 if (len(diplo_freq) > 1 and J12 != 0) else 0.0

        # 4. LD相关统计量（低版本allel兼容，自定义max_omega）
        gt_2d = window_gt_bi.to_n_alt()
        ld = allel.rogers_huff_r(gt_2d)
        zns = np.mean(ld) if ld.size > 0 else 0.0
        max_omega = np.max(ld) if ld.size > 0 else 0.0

        # 填充统计量
        stats_matrix[:, w] = [
            pi, theta_w, tajimas_d,
            dist_var, dist_skew, dist_kurt,
            J1, J12, J2_J1,
            zns, max_omega,
        ]

    # 标准化
    for i in range(11):
        row = stats_matrix[i, :]
        if np.min(row) < 0:
            row -= np.min(row)
        row_sum = np.sum(row)
        if row_sum != 0:
            row /= row_sum
        stats_matrix[i, :] = row

    return stats_matrix.reshape(standard_shape), "成功"


# -------------------------- 3. 一站式预测主函数 --------------------------
def main():
    args = parse_args()
    # 配置映射关系（移除中等选择，强选择对应标签2）
    CLASS_MAP = {0: "中性", 1: "弱选择", 2: "强选择"}
    result_list = []  # 存储所有样本预测结果
    vcf_files = [f for f in os.listdir(args.vcf_dir) if f.lower().endswith(".vcf")]  # 过滤仅VCF文件

    # 校验输入
    if not vcf_files:
        print(f"❌ 错误：{args.vcf_dir} 中未找到任何.vcf格式文件！")
        return
    if not os.path.exists(args.model_path):
        print(f"❌ 错误：模型文件 {args.model_path} 不存在！")
        return

    # 加载模型
    print(f"✅ 正在加载模型：{args.model_path}")
    try:
        model = load_model(args.model_path)
    except Exception as e:
        print(f"❌ 错误：模型加载失败！{str(e)}")
        return

    # 批量处理VCF文件
    print(
        f"\n📊 开始处理：共发现 {len(vcf_files)} 个VCF文件，特征提取窗口大小={args.window_size}，子窗口数={args.n_windows}")
    print("-" * 80)
    for idx, vcf_file in enumerate(vcf_files, 1):
        vcf_path = os.path.join(args.vcf_dir, vcf_file)
        # 1. 提取特征
        feat, status = calculate_stats(vcf_path, args.window_size, args.n_windows)
        if feat is None:
            # 异常样本，标记结果（移除中等选择概率列）
            result_list.append({
                "VCF文件名": vcf_file,
                "处理状态": status,
                "预测结果": None,
                "中性概率": None,
                "弱选择概率": None,
                "强选择概率": None
            })
            print(f"[{idx}/{len(vcf_files)}] ❌ {vcf_file} | {status}")
            continue
        # 2. 预处理：补通道维度（匹配模型输入：11,11 → 11,11,1）
        feat_input = np.expand_dims(feat, axis=(0, -1))  # 增加批次维+通道维：(1,11,11,1)
        # 3. 模型预测
        pred_prob = model.predict(feat_input, verbose=0)[0]  # 取预测概率
        pred_label = np.argmax(pred_prob)  # 取最大概率标签
        # 4. 整理结果（概率保留4位小数，移除中等选择概率）
        result_list.append({
            "VCF文件名": vcf_file,
            "处理状态": status,
            "预测结果": CLASS_MAP[pred_label],
            "中性概率": round(float(pred_prob[0]), 4),
            "弱选择概率": round(float(pred_prob[1]), 4),
            "强选择概率": round(float(pred_prob[2]), 4)
        })
        print(f"[{idx}/{len(vcf_files)}] ✅ {vcf_file} | 处理成功 | 预测：{CLASS_MAP[pred_label]}")

    # 保存CSV结果
    print("-" * 80)
    df = pd.DataFrame(result_list)
    df.to_csv(args.out_csv, index=False, encoding="utf-8-sig")  # 兼容Excel中文无乱码

    # 统计汇总
    success_num = len([r for r in result_list if r["处理状态"] == "成功"])
    fail_num = len(vcf_files) - success_num
    print(f"\n📁 处理完成：成功{success_num}个 | 失败{fail_num}个")
    print(f"💾 预测结果已保存至：{os.path.abspath(args.out_csv)}")
    print(f"\n🔍 结果说明：")
    print(f"  1. 仅处理成功的样本会输出预测结果和概率，失败样本标记具体原因；")
    print(f"  2. 概率保留4位小数，和为1.0，预测结果为置信度最高的类别（中性/弱选择/强选择）；")
    print(f"  3. CSV文件可直接用Excel/记事本打开，中文无乱码。")


if __name__ == "__main__":
    main()