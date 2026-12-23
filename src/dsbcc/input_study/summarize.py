"""Validate complete experiment outputs and assemble the local results report."""
from pathlib import Path
import csv
from datetime import datetime
from statistics import mean

ROOT = Path(__file__).resolve().parent
NAMES = {
    'prefix': '开头', 'ends': '首尾各半', 'tail': '末尾',
    'uniform': '八段均匀抽取', 'template': '训练集高频片段过滤',
    'tfidf': 'TF-IDF 片段排序', 'slim': 'SlimCode 适配版',
    'anchor': '语法锚点',
}
MAIN = (('fresh', 'cb'), ('fresh', 'ds'), ('bcb_test', 'cb'))
VALIDATION = (('val', 'cb'), ('val', 'ds'), ('bcb_val', 'cb'))
LABELS = ('CodeNet CodeBERT', 'CodeNet DeepSeek LoRA', 'BigCloneBench CodeBERT')


def read(name):
    with (ROOT / (name + '.csv')).open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def pct(value):
    return f'{100 * float(value):.2f}'


def table(header, rows):
    return ['| ' + ' | '.join(row) + ' |' for row in
            [header, ['---'] * len(header), *rows]]


def main():
    log = (ROOT / 'suite.log').read_text(encoding='utf-8')
    assert log.rstrip().endswith('ALL DONE')
    results, seeds, paired = (read(s) for s in ('results', 'by_seed', 'paired'))
    audit, accounts, diag, selector = (
        read(s) for s in ('audit', 'account_groups', 'diagnostic', 'selection_seconds'))
    assert len(results) == 48 and len(seeds) == 96 and len(paired) == 30
    expected = {f"{r['dataset']}_{r['model']}_{r['seed']}_{r['policy']}.npz" for r in seeds}
    actual = {f.name for f in (ROOT / 'pred').glob('*.npz')}
    assert len(expected) == 96 and expected == actual
    agg = {(r['dataset'], r['model'], r['policy']): r for r in results}
    assert len(agg) == 48
    pair = {(r['dataset'], r['model'], r['compare']): r for r in paired}
    assert len(pair) == 30 and sum(bool(r['low_adj']) for r in paired) == 9
    by_seed = {}
    for r in seeds:
        by_seed.setdefault((r['dataset'], r['model'], r['policy']), []).append(r)
    for k, r in agg.items():
        assert len(by_seed[k]) == int(r['seeds'])
        assert abs(float(r['primary']) - mean(float(s['primary']) for s in by_seed[k])) < 1e-12

    def v(k, p, metric='primary'):
        return agg[(*k, p)][metric]

    sections = [
        '# 固定 token 预算下的代码输入实验',
        '',
        f'{datetime.now():%Y-%m-%d} 在本地 RTX 5070 Ti 完成。共核验 96 份预测、48 行汇总、96 行逐种子结果和 30 项配对区间。本轮复用固定权重，正文未改动。',
        '',
        '## 八种策略的表现',
        '',
        'CodeNet 使用同源留出的 8,614 条 C++ 提交，来自 5,510 个与原三份数据均无重合的提交账号，覆盖 996 题。每题等权计算准确率，预算 512 token，两个模型各三个种子。BigCloneBench 使用 415,416 个官方测试对，CodeBERT 的三个检查点均使用全量官方训练对，每个函数 400 token，沿用各自原验证阈值，报告正类 F1。',
        '',
        *table(['输入策略', *LABELS], [
            [name, *['%s ± %s' % (pct(v(k, p)), pct(v(k, p, 'seed_sd'))) for k in MAIN]]
            for p, name in NAMES.items()]),
        '',
        '分数以百分数表示，± 后为种子间样本标准差。主结果用全部测试样本。三组均用原任务权重，短输入保持不变。SlimCode 一列是按官方排序思路实现的 Tree-sitter 与模型子词预算适配版，复现边界见实验约定。',
        '',
        '![三种子相对开头的得分变化](window_deltas.png)',
        '',
        '对应单种子验证集结果如下，指标与上表一致。BigCloneBench 验证使用固定的 10% 验证子集（41,541 对）。',
        '',
        *table(['输入策略', *LABELS], [
            [name, *[pct(v(k, p)) for k in VALIDATION]] for p, name in NAMES.items()]),
        '',
        '详细汇总还提供 Macro-F1、样本准确率和长输入子集分数。CodeNet 的长输入子集按提交计算准确率。BigCloneBench 的长输入子集包含至少一端超出预算的函数对。',
        '',
        *table(['输入策略', 'CodeNet CodeBERT 长代码准确率', 'CodeNet DeepSeek 长代码准确率', 'BigCloneBench 长函数对 F1', 'BigCloneBench 排除训练重合 F1'], [
            [name, *[pct(v(k, p, 'long_score')) for k in MAIN], pct(v(MAIN[-1], p, 'no_overlap_f1'))]
            for p, name in NAMES.items()]),
        '',
        'BigCloneBench 排除训练重合的子集有 308,505 个测试对，要求两端的原始代码哈希均未出现在训练函数中。它仍可能包含近重复或同一项目的函数。',
        '',
        '## 锚点与基本窗口的配对比较',
        '',
        '对 CodeNet 按题重采样，对 BigCloneBench 按函数重采样。每次先算三种子平均差值，共 5,000 次。下表区间按总体 95% 置信水平对九项主要比较做 Bonferroni 调整，单位为百分点。',
        '',
        *table(['评估', '锚点减去', '差值', '调整后区间'], [
            [label, NAMES[q], f"{float(r['delta_pp']):+.2f}",
             f"[{float(r['low_adj']):+.2f}, {float(r['high_adj']):+.2f}]"]
            for k, label in zip(MAIN, LABELS) for q in ('prefix', 'ends', 'tail')
            for r in [pair[(*k, 'anchor - ' + q)]]]),
        '',
    ]
    winners = [max(NAMES, key=lambda p: float(v(k, p))) for k in MAIN]
    sections += [
        '三个设置的最高点估计依次为' + '、'.join('**' + NAMES[p] + '**' for p in winners) + '。',
        '这一轮未发现跨三个设置均领先的输入策略。' if len(set(winners)) > 1
        else '同一策略在三组中点估计最高。策略间差异仍须结合配对区间判断。',
        '',
        '## 截断造成的输入冲突',
        '',
        '将完整 token 序列按预算截断后，完全相同的模型输入归为一组。只根据该输入进行确定性预测，每组至少会错“组内总数减去最多标签的样本数”条。把各组下限相加，就得到这批数据上的错误数下限。',
        '',
    ]
    audited = {(r['dataset'], r['model'], r['policy'], int(r['budget'])): r for r in audit}
    sections.extend(table(['CodeNet 全局账号隔离测试集策略', '128', '256', '512', '1024', '2048'], [
        [label + ' ' + NAMES[p], *[audited[('test', m, p, b)]['minimum_errors']
          for b in (128, 256, 512, 1024, 2048)]]
        for m, label in [('cb', 'CodeBERT'), ('ds', 'DeepSeek')]
        for p in ('prefix', 'ends', 'tail')]))
    sections += [
        '',
        '全局隔离测试集有 18,809 份代码。CodeNet 的验证、测试和同源留出三个集合内，原始文本、预处理文本和完整 token 分别均无重复。预算 512 时，全局隔离测试集的开头截断使 CodeBERT 最少出错 1,094 条，使 DeepSeek 最少出错 548 条。末尾策略分别降到 8 条。其他预算的数字来自输入审计，无对应推理成绩。',
        '',
        *table(['集合', '模型', '冲突行', '其中属于单账号冲突组的行',
                '错误数下限'], [
            [{'test': '全局隔离测试', 'fresh': '同源账号留出'}[r['tag']],
             {'cb': 'CodeBERT', 'ds': 'DeepSeek'}[r['model']],
             r['conflicts'], r['single_account_rows'],
             str(int(r['single_account_minimum_errors']) + int(r['multiple_account_minimum_errors']))]
            for r in accounts if r['budget'] == '512' and r['tag'] in ('test', 'fresh')]),
        '',
        '冲突集中在单个提交账号内部，和同一账号复用代码片段的解释一致。模板来源及作者是否为同一真人仍无法从账号 ID 确定。',
        '',
        *table(['数据和模型', '预算', '超长输入数', '开头截断错误数下限'], [
            [label, str(b), r['long'], r['minimum_errors']]
            for tag, m, b, label in [
                ('poj_raw', 'cb', 512, 'POJ-104 原始 CodeBERT'),
                ('poj_clean', 'cb', 512, 'POJ-104 清洗 CodeBERT'),
                ('poj_raw', 'ds', 512, 'POJ-104 原始 DeepSeek'),
                ('poj_clean', 'ds', 512, 'POJ-104 清洗 DeepSeek'),
                ('bcb_test', 'cb', 400, 'BigCloneBench CodeBERT 函数')]
            for r in [audited[(tag, m, 'prefix', b)]]]),
        '',
        'POJ-104 两种表示基于同一批 9,966 条有原始代码配对的提交，覆盖 104 类。该批只有审计，暂无可复用的本地分类检查点。BigCloneBench 表里的超长数以唯一函数为单位，错误数下限按有序函数对计算。',
        '',
        '去掉输入冲突不能保证预测更准。CodeNet 的 CodeBERT 留出结果中，均匀抽取和 SlimCode 适配版都消除了标签冲突，主分数分别为 ' +
        f"{pct(v(MAIN[0], 'uniform'))}% 和 {pct(v(MAIN[0], 'slim'))}%，低于末尾的 {pct(v(MAIN[0], 'tail'))}%。",
        '',
        '## 锚点具体改变了什么',
        '',
    ]
    sections.extend(table(['评估', '参照', '超长单元', '改变的单元', '逐种子净增正确数', '解析有警告的超长单元'], [
        [label, NAMES[ref], all_rows[0]['long_units'], all_rows[0]['changed_units'],
         ' / '.join(f"{int(r['net']):+d}" for r in all_rows), parse]
        for key, label in zip(MAIN, LABELS)
        for ref in [('prefix' if key[0] == 'bcb_test' else 'tail')]
        for all_rows in [[r for r in diag if (r['dataset'], r['model']) == key
                          and r['policy'] == 'anchor' and r['reference'] == ref and r['group'] == 'all']]
        for parse in [next(r['parse_warnings'] for r in selector if (r['tag'], r['model']) == key)]]))
    sections += [
        '',
        '代码分类以提交为单位，种子依次为 42、123、2025。克隆检测以函数为输入单元，种子依次为 42、123456、2025。净增正确数按提交或函数对计算，BigCloneBench 的净增正确数与正类 F1 可能方向不同。解析警告子组的逐种子变化见诊断表。',
        '',
        '## 末尾相对开头的净增正确数',
        '',
        '按开头截断是否出现异标签冲突分组。下表数字是三个种子平均的改对条数减去改错条数，按提交计数。各组相加等于全部提交的净增，舍入可能造成微小差异。',
        '',
        *table(['模型', '开头冲突组', '超长且开头无冲突', '全部提交'], [
            [label, *[f"{mean(int(r['net']) for r in diag if (r['dataset'], r['model']) == key and r['reference'] == 'prefix' and r['policy'] == 'tail' and r['group'] == g):+.1f}"
                      for g in ('prefix_conflict','long_no_conflict','all')]]
            for key, label in zip(MAIN[:2],LABELS[:2])]),
        '',
        '把三种子的净增正确数分别合计，CodeBERT 有 980 / 1,429（68.6%）、DeepSeek 有 1,022 / 1,367（74.8%）来自原本就没有开头冲突的长代码。消除完全相同的输入只能解释部分收益。分母按种子累加，同一条提交可计入多次。',
        '',
        '## 可写入论文的结论与适用范围',
        '',
        '- 同预算下为何开头截断可能丢失分类信息，有可直接复核的证据。CodeNet 的输入冲突给出了必然错误的下限，账号分布补充了对冲突来源的解释。',
        '- 末尾是 CodeNet 的关键基线。语法锚点在 CodeBERT 上有额外收益，其跨模型和跨任务表现应按上表报告。BigCloneBench 上应保留开头结果及训练重合敏感性分析。',
        '- 两组任务的语言、语料、分类头与预算都不同。排序差异只能用于这两套评估设置。检查点沿用原输入协议，比较主要回答推理时替换输入会发生什么。此前已看过这批测试数据，区间反映配对重采样的不确定性，不能把本轮描述为独立盲测。CodeNet 同一账号可能跨题，按题抽样也可能低估跨题相关性。此外，本轮未验证端到端吞吐。',
        '- 建议把固定预算下的输入冲突和跨设置对照作为现有实证论文的主结果。锚点适合作为有边界的改进对照。面向 CCF B 时仍需评估贡献门槛，本轮数据无法确保达到录用要求。',
        '',
        '完整材料见 [实验约定](plan.md)、[输入审计](audit.csv)、[汇总结果](results.csv)、[逐种子结果](by_seed.csv)、[配对区间](paired.csv) 和 [诊断表](diagnostic.csv)。',
        '复核时依次运行 `analysis.py`、`diagnostics.py`、`summarize.py` 和 `plot_results.py`，均使用已有预测。需要补跑推理时，`suite.py` 会跳过已有预测文件。',
        '',
    ]
    (ROOT / '本地实验结果.md').write_text('\n'.join(sections), encoding='utf-8')
    print('Verified 96 prediction files, 48 means, 96 seed rows, and 30 paired intervals.')
    for key, label, winner in zip(MAIN, LABELS, winners):
        print(label, winner, pct(v(key, winner)))


if __name__ == '__main__':
    main()
