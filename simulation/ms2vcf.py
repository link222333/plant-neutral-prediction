#!/usr/bin/env python3
import sys
import argparse
import numpy as np


def parse_ms(ms_file):
    """
    修复核心：解析discoal的ms格式文件，完美兼容 segsites=0、基因型行长度不一致的问题
    返回：所有有效多态位点的信息 + 对应基因型矩阵
    """
    all_segsites = []
    all_positions = []
    all_genotypes = []
    current_segsites = 0
    current_pos = []
    current_geno = []

    with open(ms_file, 'r') as f:
        for line in f:
            line = line.strip()
            # 1. 读取当前样本的多态位点数
            if line.startswith('segsites:'):
                # 处理上一个样本的结果
                if current_segsites > 0 and len(current_geno) > 0:
                    all_segsites.append(current_segsites)
                    all_positions.append(current_pos)
                    all_genotypes.append(current_geno)
                # 重置当前样本的参数
                current_segsites = int(line.split()[1])
                current_pos = []
                current_geno = []
            # 2. 读取当前样本的相对位置
            elif line.startswith('positions:') and current_segsites > 0:
                current_pos = [float(p) for p in line.split()[1:]]
                # 容错：位置数和segsites不一致时，重置
                if len(current_pos) != current_segsites:
                    current_segsites = 0
                    current_pos = []
            # 3. 读取基因型行，核心修复：过滤空行+长度不匹配的行
            elif current_segsites > 0 and len(line) > 0:
                # 只保留：纯0/1组成、长度等于当前segsites的基因型行
                if line.replace('0', '').replace('1', '') == '' and len(line) == current_segsites:
                    current_geno.append(list(line))
        # 处理最后一个样本
        if current_segsites > 0 and len(current_geno) > 0:
            all_segsites.append(current_segsites)
            all_positions.append(current_pos)
            all_genotypes.append(current_geno)

    return all_segsites, all_positions, all_genotypes


def ms2vcf(ms_path, vcf_path, region, ref_allele='A', alt_allele='T'):
    """
    核心转换函数：适配任意样本数/任意片段长度，无报错
    :param ms_path: 输入discoal的ms文件路径
    :param vcf_path: 输出VCF文件路径
    :param region: 目标区域 chr3:10910000-10921000 (你的11kb片段)
    :param ref_allele: 参考等位基因
    :param alt_allele: 突变等位基因
    """
    # 解析你的11kb目标区域
    chrom, coord = region.split(':')
    start, end = map(int, coord.split('-'))
    seq_len = end - start  # 你的片段长度：11000 bp

    # 读取ms文件（修复后的解析函数）
    all_segsites, all_positions, all_genotypes = parse_ms(ms_path)
    if len(all_segsites) == 0:
        print(f"Warning: {ms_path} 中无有效多态位点，生成空VCF")
        open(vcf_path, 'w').close()
        return

    # 写入VCF标准头部
    with open(vcf_path, 'w') as vcf:
        vcf.write('##fileformat=VCFv4.2\n')
        vcf.write(f'##contig=<ID={chrom},length={end}>\n')
        vcf.write('##INFO=<ID=AF,Number=1,Type=Float,Description="Allele Frequency">\n')
        vcf.write('##FORMAT=<ID=GT,Number=1,Type=String,Description="Genotype">\n')

        # 自动获取样本数，并生成样本名 (完美适配任意样本数！)
        total_samples = len(all_genotypes[0]) if len(all_genotypes) > 0 else 0
        samples = [f'Sample_{i + 1}' for i in range(total_samples)]
        header = ['#CHROM', 'POS', 'ID', 'REF', 'ALT', 'QUAL', 'FILTER', 'INFO', 'FORMAT'] + samples
        vcf.write('\t'.join(header) + '\n')

        # 遍历每个样本的多态位点，写入VCF
        var_id = 1  # 位点ID自增
        for s_idx in range(len(all_segsites)):
            segsites = all_segsites[s_idx]
            rel_pos = all_positions[s_idx]
            genotypes = all_genotypes[s_idx]

            if segsites == 0 or len(genotypes) == 0:
                continue

            # 转置基因型矩阵：位点在前，样本在后
            genotypes = np.array(genotypes).T
            # 遍历每个多态位点，转换为VCF行
            for i, pos in enumerate(rel_pos):
                # 相对位置 → 你的11kb片段物理坐标 (精准换算)
                phys_pos = int(start + pos * seq_len)
                gt_list = []
                alt_count = 0
                # 生成每个样本的基因型 GT:0/0=参考，1/1=突变
                for gt in genotypes[i]:
                    if gt == '0':
                        gt_list.append('0/0')
                    else:
                        gt_list.append('1/1')
                        alt_count += 1
                # 计算等位基因频率
                af = alt_count / len(genotypes[i]) if len(genotypes[i]) > 0 else 0.0
                info = f'AF={af:.4f}'
                # 组装VCF行
                vcf_line = [
                               chrom, str(phys_pos), f'var_{var_id}', ref_allele, alt_allele,
                               '20', 'PASS', info, 'GT'
                           ] + gt_list
                vcf.write('\t'.join(vcf_line) + '\n')
                var_id += 1

    print(f"✅ 转换成功！{ms_path} → {vcf_path}")
    print(f"✅ 共处理 {len(all_segsites)} 个样本，生成 {var_id - 1} 个多态位点")


def main():
    parser = argparse.ArgumentParser(
        description='Convert discoal ms format to VCF (修复版：兼容任意样本数/片段长度，解决形状不均匀报错)')
    parser.add_argument('-i', '--input', required=True, help='Input ms file (discoal output)')
    parser.add_argument('-o', '--output', required=True, help='Output VCF file path')
    parser.add_argument('-r', '--region', required=True, help='Target region chr3:start-end')
    args = parser.parse_args()

    ms2vcf(args.input, args.output, args.region)


if __name__ == '__main__':
    main()