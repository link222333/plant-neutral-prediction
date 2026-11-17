#!/bin/bash
# ============================================================
# discoal 模拟：生成中性 / 弱选择 / 强选择三类训练数据
# Generic（普通）模型
# ============================================================
LENGTH=110000          # 目标片段长度 110 kb
THETA=31               # 突变率参数 θ = 4Nμ
RHO=9                  # 重组率参数 ρ = 4Nr
NE=200000              # 有效种群大小 N_e
REGION="chr3:10910000-11020000" # 目标区域坐标（ms2vcf -r 参数，格式 chr:start-end）

# ========== 1. 中性模拟（2000 个独立样本）==========
mkdir -p neutral_ms neutral_vcf
for i in {1..2000}; do
    ./discoal/discoal 100 1 $LENGTH -t $THETA -r $RHO -N $NE -d $((123+i)) 123 > neutral_ms/neutral_$i.ms
    # 每个 MS 文件转独立 VCF
    python3 ms2vcf.py -i neutral_ms/neutral_$i.ms -o neutral_vcf/neutral_$i.vcf -r $REGION
done

# ========== 2. 弱选择模拟（2000 个独立样本）==========
mkdir -p weak_ms weak_vcf
for i in {1..2000}; do
    ./discoal/discoal 100 1 $LENGTH -t $THETA -r $RHO -N $NE -a 50 -ws 0.02 -f 0.00002 -x 0.5 -d $((541+i)) 541 > weak_ms/weak_$i.ms
    python3 ms2vcf.py -i weak_ms/weak_$i.ms -o weak_vcf/weak_$i.vcf -r $REGION
done

# ========== 3. 强选择模拟（2000 个独立样本）==========
mkdir -p strong_ms strong_vcf
for i in {1..2000}; do
    ./discoal/discoal 100 1 $LENGTH -t $THETA -r $RHO -N $NE -a 500 -ws 0.02 -f 0.00002 -x 0.5 -d $((678+i)) 678 > strong_ms/strong_$i.ms
    python3 ms2vcf.py -i strong_ms/strong_$i.ms -o strong_vcf/strong_$i.vcf -r $REGION
done
