#!/usr/bin/env bash
set -euo pipefail



# 你需要在运行前确保当前工作目录是 hw2 根目录
ROOT_DIR=$(cd "$(dirname "$0"); pwd)
cd "$ROOT_DIR"

# 配置项：请按需修改
# 1) 超参数网格（示例）
EMBEDDING_DIMS=(64 128)
HIDDEN_DIMS=(64 128)
DROPOUTS=(0.3 0.5)
LRs=(0.001 0.0005)

# 2) 训练轮次
EPOCHS=10

# 3) 数据与模型
# 确保 utils.py 可以提供 prep 对象，且 model/ner.py 中提供的模型可以被 model_class 构造

PREP_MODULE="prep"  # 具体导入请根据你项目结构调整
MODEL_CLASS="model.ner:LSTMTagger"  # 你也可以改为 BiLSTMTagger 等

# 4) 日志与结果
LOG_DIR="runs"  # TensorBoard 日志根目录
BEST_MODEL_PATH="best_model.pt"

# 5) 设备
CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-}
DEVICE="cuda"  # 如需改为 cpu，可改为 cpu

PYTHON_CMD="python3"

# 6) 运行网格搜索
python3 -m hw2.hyperparam_search \
  --prep_module ${PREP_MODULE} \
  --best_model_path ${BEST_MODEL_PATH} \
  --model_class ${MODEL_CLASS} \
  --epochs ${EPOCHS} \
  --log_dir ${LOG_DIR} \
  --embedding_dims "${EMBEDDING_DIMS[*]}" \
  --hidden_dims "${HIDDEN_DIMS[*]}" \
  --dropouts "${DROPOUTS[*]}" \
  --lrs "${LRs[*]}" \
  --device ${DEVICE}
