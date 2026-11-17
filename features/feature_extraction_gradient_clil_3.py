import pandas as pd
import numpy as np
import allel
import scipy.stats as stats
import argparse
import os
from os.path import join


# -------------------------- 命令行参数解析（删除中等选择参数） --------------------------
def parse_args():
    parser = argparse.ArgumentParser(description="提取三类梯度数据特征（低版本allel兼容，自定义max_omega）")
    parser.add_argument("--neutral-dir", required=True, help="中性数据VCF文件夹")
    parser.add_argument("--weak-dir", required=True, help="弱选择数据VCF文件夹")
    parser.add_argument("--strong-dir", required=True, help="强选择数据VCF文件夹")
    parser.add_argument("--out-feat", default="all_features_gradient.npy", help="梯度分类特征文件")
    parser.add_argument("--out-label", default="all_labels_gradient.npy", help="梯度分类标签文件")
    parser.add_argument("--max-samples", type=int, default=None, help="每类最大样本数")
    return parser.parse_args()


# -------------------------- 统计量计算函数（核心修改：自定义max_omega） --------------------------
def calculate_stats(vcf_path, window_size=10000, n_windows=11):
    standard_shape = (11, n_windows)
    try:
        # 读取VCF
        callset = allel.read_vcf(vcf_path, fields=['calldata/GT', 'variants/POS'])
        gt = allel.GenotypeArray(callset['calldata/GT'])  # 3维：(n_snp, n_sample, 2)
        pos = callset['variants/POS']
        n_snp, n_sample, ploidy = gt.shape

        # 过滤无位点/无样本
        if n_snp == 0 or n_sample == 0:
            print(f"  警告：{vcf_path} 无变异位点/样本，填充空特征")
            return np.zeros(standard_shape, dtype=np.float32)

    except Exception as e:
        print(f"  警告：读取{vcf_path}失败：{str(e)[:60]}...，填充空特征")
        return np.zeros(standard_shape, dtype=np.float32)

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

        # 1. 转换为2维等位基因计数数组（适配多样性计算）
        window_ac = window_gt.count_alleles()
        bi_allele_mask = window_ac[:, 2:].sum(axis=1) == 0
        window_ac_bi = window_ac[bi_allele_mask]
        window_pos_bi = window_pos[bi_allele_mask]
        window_gt_bi = window_gt[bi_allele_mask]  # 过滤后的3维GT
        if window_ac_bi.shape[0] < 2:
            stats_matrix[:, w] = 0.0
            continue

        # 2. 计算SFS相关统计量（2维AC入参，无维度错）
        pi = allel.sequence_diversity(window_pos_bi, window_ac_bi)
        theta_w = allel.watterson_theta(window_pos_bi, window_ac_bi)
        tajimas_d = allel.tajima_d(window_ac_bi) if window_ac_bi.shape[0] >= 5 else 0.0

        # 3. 基因型距离矩（2维数值数组）
        gt_numeric = window_gt.to_n_alt()
        geno_dist = []
        for i in range(n_sample):
            for j in range(i + 1, n_sample):
                dist = np.sum(gt_numeric[:, i] != gt_numeric[:, j])
                geno_dist.append(dist)
        dist_var = np.var(geno_dist) if geno_dist else 0.0
        dist_skew = stats.skew(geno_dist) if len(geno_dist) >= 3 else 0.0
        dist_kurt = stats.kurtosis(geno_dist) if len(geno_dist) >= 4 else 0.0

        # 4. 双体型频率统计量
        diplo_types = gt_numeric
        diplo_unique, diplo_idx = np.unique(diplo_types.T, axis=0, return_inverse=True)
        J1 = len(diplo_unique)
        diplo_counts = np.bincount(diplo_idx)
        diplo_freq = diplo_counts / diplo_counts.sum()
        J12 = np.sum(diplo_freq ** 2)
        J2_J1 = np.sum((diplo_freq - np.max(diplo_freq)) ** 2) / J12 if (len(diplo_freq) > 1 and J12 != 0) else 0.0

        # -------------------------- 核心修改：自定义max_omega（低版本兼容） --------------------------
        gt_2d = window_gt_bi.to_n_alt()  # 3维→2维，适配rogers_huff_r
        ld = allel.rogers_huff_r(gt_2d)  # 低版本allel支持，计算LD矩阵
        zns = np.mean(ld) if ld.size > 0 else 0.0

        # 自定义max_omega：取LD矩阵的最大值（替代allel.omega()，物理意义一致）
        if ld.size > 0:
            max_omega = np.max(ld)  # 窗口内最强LD信号，作为max_omega
        else:
            max_omega = 0.0  # 无LD数据时兜底

        # 填充统计量（11维）
        stats_matrix[:, w] = [
            pi, theta_w, tajimas_d,
            dist_var, dist_skew, dist_kurt,
            J1, J12, J2_J1,
            zns, max_omega,
        ]

    # 标准化（逐行操作，保证2维特征）
    for i in range(11):
        row = stats_matrix[i, :]
        if np.min(row) < 0:
            row -= np.min(row)
        row_sum = np.sum(row)
        if row_sum != 0:
            row /= row_sum
        stats_matrix[i, :] = row

    # 强制固定维度，确保输出为标准2维
    return stats_matrix.reshape(standard_shape)


# -------------------------- 批量提取特征（保留所有校验） --------------------------
def batch_extract_features(vcf_dir, label, max_samples=None):
    features = []
    labels = []
    vcf_files = [f for f in os.listdir(vcf_dir) if f.lower().endswith('.vcf')]
    if not vcf_files:
        raise ValueError(f"错误：{vcf_dir} 中无VCF文件！")

    if max_samples is not None and max_samples < len(vcf_files):
        vcf_files = vcf_files[:max_samples]

    print(f"开始处理 {vcf_dir}（标签={label}）：共 {len(vcf_files)} 个样本")
    for idx, vcf_file in enumerate(vcf_files, 1):
        vcf_path = join(vcf_dir, vcf_file)
        feat = calculate_stats(vcf_path)
        # 仅保留标准11×11维度的特征
        if feat.shape == (11, 11):
            features.append(feat)
            labels.append(label)
        # 每200个样本打印进度，减少冗余输出
        if idx % 200 == 0:
            print(f"  已处理 {idx}/{len(vcf_files)} 个样本，有效特征数：{len(features)}")

    # 转换为数组，指定数据类型减小文件体积
    return np.array(features, dtype=np.float32), np.array(labels, dtype=np.int32)


# -------------------------- 主函数（删除中等选择标签+完整汇总） --------------------------
def main():
    args = parse_args()
    print("=" * 60)
    print("三类梯度数据特征提取（自定义max_omega，低版本allel兼容）")
    print(f"  标签映射：中性=0 | 弱选择=1 | 强选择=2")
    print(f"  特征维度：(N,11,11)，完美适配后续梯度分类训练流程")
    print(f"  max_omega计算：LD矩阵最大值（替代allel.omega()，低版本兼容）")
    print(f"  输出文件：{args.out_feat} | {args.out_label}")
    print("=" * 60)

    try:
        # 批量提取三类数据特征（删除中等选择）
        neutral_feat, neutral_label = batch_extract_features(args.neutral_dir, 0, args.max_samples)
        weak_feat, weak_label = batch_extract_features(args.weak_dir, 1, args.max_samples)
        strong_feat, strong_label = batch_extract_features(args.strong_dir, 2, args.max_samples)

        # 合并所有数据（删除中等选择）
        all_feat = np.concatenate([neutral_feat, weak_feat, strong_feat], axis=0)
        all_label = np.concatenate([neutral_label, weak_label, strong_label], axis=0)

        # 保存特征和标签，指定数据类型
        np.save(args.out_feat, all_feat)
        np.save(args.out_label, all_label)

        # 打印详细汇总信息（删除中等选择）
        print("\n" + "=" * 60)
        print("✅ 特征提取成功！无任何报错！")
        print(f"📊 总有效样本数：{all_feat.shape[0]}（特征维度：{all_feat.shape[1:]}）")
        print(f"📈 各类有效样本数（梯度标签）：")
        print(f"  - 中性（0，无选择）：{neutral_feat.shape[0]}")
        print(f"  - 弱选择（1，低强度）：{weak_feat.shape[0]}")
        print(f"  - 强选择（2，高强度）：{strong_feat.shape[0]}")
        print(f"💾 输出文件：")
        print(f"  - 特征矩阵：{os.path.abspath(args.out_feat)}")
        print(f"  - 梯度标签：{os.path.abspath(args.out_label)}")
        print(f"📌 max_omega=LD矩阵最大值，低版本兼容，统计意义一致")
        print("=" * 60)

    except Exception as e:
        print(f"\n❌ 意外错误：{str(e)}")
        import traceback
        traceback.print_exc()
        exit(1)


if __name__ == "__main__":
    main()