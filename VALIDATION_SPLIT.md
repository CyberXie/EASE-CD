# 独立验证集

本地实际使用的数据目录为 `scripts/data/middata/assist-0910/`，不是上一级 middata。

从原 8000 条训练记录中按标签比例抽取 800 条验证记录，随机种子 2024；每个原训练学生至少保留一条训练记录。得到训练 7200、验证 800，测试文件保持原始字节不变（2000 条）。无学生-题目对跨训练/验证重复，列和编号保持不变。

原训练集备份为 `assist-0910-train.inter.csv.before_validation.bak`；划分信息和 SHA256 保存在 `validation_split.json`。再次执行 `python scripts/split_validation.py` 只校验已完成的划分，不会重复抽样。

早停和最佳模型选择使用验证 AUC；停止后加载最佳检查点，再评估测试集。早停耐心值从 2 改为 10，可在 ease.yaml 的 num_stop_rounds 修改。修复了每轮验证后没有恢复训练模式的问题。

图缓存和诊断缓存按训练文件 SHA256 分开存储，避免复用旧训练集的图/诊断结果。首次运行会重建图，原来的诊断缓存不再复用，可能产生新 API 调用。不要覆盖或删除旧缓存。

现有学生/题目 idcard 未重生成：如果这些特征或文本报告曾使用原 8000 条记录的答案生成，验证答案仍可能间接泄漏。正式实验应仅使用新的 7200 条训练记录重新生成这些特征；独立交互文件划分本身不能消除既有特征中的信息。

通过 PyCharm 同步以下文件后重启训练：

- `scripts/data/middata/assist-0910/assist-0910-train.inter.csv`
- `scripts/data/middata/assist-0910/assist-0910-val.inter.csv`
- `scripts/data/middata/assist-0910/validation_split.json`
- `scripts/split_validation.py`
- `EduCWO/datatmp/ease_inter_datatmp.py`
- `EduCWO/traintmp/ease_inter_traintmp.py`
- `EduCWO/model/ease.py`
- `confs/exMatCons/assist-0910/ease.yaml`

数据目录被 Git 忽略，不能仅靠 Git 提交同步；请在 PyCharm Deployment 确认训练和验证 CSV 均已上传。
